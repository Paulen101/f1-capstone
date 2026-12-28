"""Simulate every candidate pit lap for one driver and pick the best one (use .venv-tum).

    label_generator.py --race pars_Spielberg_2019.ini --driver VER --compound A3 --deterministic
    label_generator.py --race pars_Spielberg_2019.ini --driver VER --compound A3 --runs 10
    label_generator.py --race integration/parameters/pars_Spielberg_2019_fitted.ini --driver VER --compound A3 --runs 300 --jobs 16

Output in integration/output/labels/<race>_<driver>_<mode>/:
    runs.csv       one row per simulated race
    summary.csv    one row per candidate pit lap
    manifest.json  settings, race-file hash, runtime, label

The label is a pit lap: best mean finishing position, then more laps completed, then lower
mean race time. Turning it into per-lap pit/stay training rows is a later step.

Every candidate lap uses the same seeds, so runs are paired: summary.csv also gives each lap's mean
position and race time difference to the label lap over the runs where both finished, with standard
errors. --jobs splits the candidate laps over worker processes; results do not depend on it.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TUM = ROOT / "race-simulation"
MAX_ATTEMPTS = 5  # TUM's own Monte Carlo loop also re-runs races it marks invalid
ATTEMPT_SEED_STEP = 1000003


def run_seed(base: int, run: int, attempt: int = 0) -> int:
    """Every candidate lap uses the same seed for a given run, so they share random events."""
    return base + run + attempt * ATTEMPT_SEED_STEP


def clear_recorded_events(event_pars: dict) -> None:
    """Make TUM draw safety cars and retirements in each run; empty lists request that.

    A decision model cannot know future events, so labels should not depend on the real ones.
    """
    event_pars["fcy_data"]["phases"] = []
    event_pars["retire_data"]["retirements"] = []


def complete_background_strategies(pars: dict, target: str) -> list:
    """Give background drivers who really retired a strategy TUM accepts when they now finish.

    With sampled events a driver who really retired drives to the end on the stops made before
    retiring. TUM rejects a race in which a finisher used only one compound, so every run fails
    (Monza 2019: SAI stopped soft to soft; Austin 2019: VET retired before stopping). Such a driver's
    last stop goes onto the compound most other drivers used last, on new tyres; a driver with no stop
    gets one at the median first-stop lap of the others. Returns the changes.
    """
    strategies = pars["vse_pars"]["real_strategy"]
    complete = {d: s for d, s in strategies.items() if len({stint[1] for stint in s}) > 1}
    changes = []
    for driver, strategy in strategies.items():
        if driver == target or driver in complete:
            continue
        finals = [s[-1][1] for s in complete.values() if s[-1][1] != strategy[0][1]]
        compound = max(sorted(set(finals)), key=finals.count)
        if len(strategy) > 1:
            new = strategy[:-1] + [[strategy[-1][0], compound, 0, strategy[-1][3]]]
        else:
            lap = int(statistics.median(s[1][0] for s in complete.values()))
            new = strategy + [[lap, compound, 0, 0.0]]
        changes.append({"driver": driver, "real": strategy, "used": new})
        strategies[driver] = new
        pars["driver_pars"][driver]["strategy_info"] = [list(stint) for stint in new]
    return changes


def check_stop(stops: list, pit_lap: int, compound: str, finished: bool) -> bool:
    """Return whether the requested stop ran; raise if the simulator did anything else."""
    if not stops and not finished:
        return False  # retired before reaching the pit lap
    if len(stops) != 1 or stops[0][0] != pit_lap or stops[0][1] != compound:
        raise AssertionError("Expected one stop on lap %s onto %s, got %s" % (pit_lap, compound, stops))
    return True


def summarize(rows: list, tot_no_laps: int) -> list:
    """Reduce run rows to one row per pit lap. Retired runs have no finishing position."""
    by_lap = {}
    for row in rows:
        by_lap.setdefault(row["PitLap"], []).append(row)
    summary = []
    for pit_lap in sorted(by_lap):
        runs = by_lap[pit_lap]
        finished = [row for row in runs if row["Finished"]]
        if not finished:
            summary.append({"PitLap": pit_lap, "Runs": len(runs), "FinishedRuns": 0, "MeanPosition": "",
                            "StdPosition": "", "MeanLaps": "", "MeanRaceTime_s": "",
                            "FullDistanceRuns": 0, "MeanFullDistanceTime_s": ""})
            continue
        positions = [row["Position"] for row in finished]
        full = [row["RaceTime_s"] for row in finished if row["SimulatedLaps"] >= tot_no_laps]
        summary.append({
            "PitLap": pit_lap, "Runs": len(runs), "FinishedRuns": len(finished),
            "MeanPosition": round(statistics.mean(positions), 6),
            "StdPosition": round(statistics.stdev(positions), 6) if len(positions) > 1 else 0.0,
            "MeanLaps": round(statistics.mean(row["SimulatedLaps"] for row in finished), 6),
            "MeanRaceTime_s": round(statistics.mean(row["RaceTime_s"] for row in finished), 3),
            "FullDistanceRuns": len(full),
            "MeanFullDistanceTime_s": round(statistics.mean(full), 3) if full else ""})
    return summary


def pick_label(summary: list):
    """Best mean position; a lapped car's shorter race time must not win the tie-break."""
    candidates = [row for row in summary if row["FinishedRuns"]]
    if not candidates:
        return None
    return min(candidates, key=lambda row: (row["MeanPosition"], -row["MeanLaps"],
                                            row["MeanRaceTime_s"]))["PitLap"]


def pick_fastest(summary: list):
    """Lowest race time using only full-distance runs. Diagnostic: time and position can disagree."""
    candidates = [row for row in summary
                  if row["FinishedRuns"] and row["FullDistanceRuns"] * 2 >= row["FinishedRuns"]]
    if not candidates:
        return None
    return min(candidates, key=lambda row: row["MeanFullDistanceTime_s"])["PitLap"]


def paired_differences(rows: list, label_lap, tot_no_laps: int) -> dict:
    """Per pit lap: mean difference to the label lap in position and full-distance race time, over
    runs (same seed) where both finished, with the standard error of each mean."""
    if label_lap is None:
        return {}
    by_key = {(row["PitLap"], row["Run"]): row for row in rows}
    result = {}
    for pit_lap in sorted({row["PitLap"] for row in rows}):
        pos, time_ = [], []
        for (lap, run), row in by_key.items():
            ref = by_key.get((label_lap, run))
            if lap != pit_lap or ref is None or not (row["Finished"] and ref["Finished"]):
                continue
            pos.append(row["Position"] - ref["Position"])
            if row["SimulatedLaps"] >= tot_no_laps and ref["SimulatedLaps"] >= tot_no_laps:
                time_.append(row["RaceTime_s"] - ref["RaceTime_s"])
        se = lambda x: statistics.stdev(x) / math.sqrt(len(x)) if len(x) > 1 else ""
        result[pit_lap] = {"PairedRuns": len(pos),
                           "PosDiffVsLabel": round(statistics.mean(pos), 4) if pos else "",
                           "PosDiffSE": round(se(pos), 4) if pos and se(pos) != "" else "",
                           "TimeDiffVsLabel_s": round(statistics.mean(time_), 3) if time_ else "",
                           "TimeDiffSE_s": round(se(time_), 3) if time_ and se(time_) != "" else ""}
    return result


def close_to_label(paired: dict) -> list:
    """Pit laps whose mean position is within two standard errors of the label lap's."""
    return [lap for lap, d in paired.items()
            if d["PosDiffVsLabel"] != "" and (d["PosDiffSE"] in ("", 0)
                                              and d["PosDiffVsLabel"] == 0
                                              or d["PosDiffSE"] not in ("", 0)
                                              and d["PosDiffVsLabel"] <= 2 * d["PosDiffSE"])]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def simulate_run(race_class, pars, paths, driver, policy, policy_vse, seed, stochastic, situation_laps=()):
    """Simulate one race; return its target-driver outcome and whether TUM marked it valid.

    For every lap in `situation_laps` the driver was still racing at, the result also carries the race
    situation at that decision lap (integration/situations.py) under "_situations".
    """
    import numpy as np
    # Seed before building the race: TUM draws random events in the constructor.
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    race = race_class(**pars, vse_paths=paths, use_prob_infl=stochastic, create_rand_events=stochastic)
    # CAPSTONE HOOK: public property injection; upstream source stays unchanged.
    race.vse = policy_vse(race.vse, driver, policy)
    race.simulate_race()
    if race.result_status != 0:
        return None, race.result_status
    idx = next(i for i, d in enumerate(race.drivers_list) if d.initials == driver)
    finished = bool(race.bool_driving[-1, idx])
    stops = [(stop[0], stop[1]) for stop in race.drivers_list[idx].strategy_info[1:]]
    laps = float(race.progress[idx])
    result = {"Position": int(race.positions[-1, idx]), "SimulatedLaps": laps,
              "RaceTime_s": round(float(race.racetimes[int(laps), idx]), 3), "Finished": finished,
              "StopExecuted": check_stop(stops, policy.pit_lap, policy.compound, finished)}
    if situation_laps:
        from integration.situations import features
        track, team = pars["track_pars"], pars["driver_pars"][driver]["team"]
        pit_loss = (track["t_pitdrive_inlap"] + track["t_pitdrive_outlap"] + track["t_pit_tirechange_min"]
                    + pars["car_pars"][team]["t_pit_tirechange_add"])
        result["_situations"] = [
            features(race, idx, lap, pars["vse_pars"]["param_dry_compounds"],
                     pars["vse_pars"]["location_cat"], round(pit_loss, 3))
            for lap in situation_laps if lap >= 2 and race.bool_driving[lap - 1, idx]]
    return result, 0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--race", default="pars_Spielberg_2019.ini",
                        help="TUM race file name, or the path of one of our fitted files")
    parser.add_argument("--driver", required=True)
    parser.add_argument("--compound", required=True, help="fixed compound for the single stop")
    parser.add_argument("--deterministic", action="store_true",
                        help="one run per lap, no randomness, events exactly as in the race file")
    parser.add_argument("--runs", type=int, default=10, help="Monte Carlo runs per candidate lap")
    parser.add_argument("--events", choices=["sampled", "recorded"], default="sampled",
                        help="Monte Carlo only: draw safety cars and retirements each run, or keep the "
                             "race file's real ones (random ones are still drawn where the file has none)")
    parser.add_argument("--first-lap", type=int, default=2)
    parser.add_argument("--last-lap", type=int, help="default: second-to-last lap of the race")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=1, help="worker processes, 0 = as many as fit in free memory; results do not depend on it")
    parser.add_argument("--situations", action="store_true",
                        help="also write situations.csv: the race situation at every candidate lap of every "
                             "run (notes/situation_sampling.md)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 8):
        parser.error("Run this script with the .venv-tum Python (3.8)")
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    return parser, args


def setup():
    # One maths thread per process. Without this every process reserves buffers for every CPU thread:
    # about 5.5 GB of commit each on a 32-thread machine, so 16 workers exhausted memory. With it: 81 MB.
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".tools" / "matplotlib"))
    for path in (str(ROOT), str(TUM)):
        if path not in sys.path:
            sys.path.insert(0, path)
    from integration.optional_tensorflow import defer_tensorflow
    defer_tensorflow()


def load(args):
    """Race file, parameters prepared for the label runs, TUM paths and FCY changes."""
    from racesim.src.import_pars import import_pars
    from integration.race_files import allow_recorded_fcy, resolve_race_file
    source = resolve_race_file(args.race)
    pars, paths = import_pars(use_print=False, use_vse=True, race_pars_file=str(source),
                              mcs_pars_file="pars_mcs.ini")
    fcy_changes = allow_recorded_fcy(pars)
    pars["vse_pars"]["vse_type"] = dict.fromkeys(pars["race_pars"]["participants"], "realstrategy")
    if not args.deterministic and args.events == "sampled":
        clear_recorded_events(pars["event_pars"])
        strategy_changes = complete_background_strategies(pars, args.driver)
    else:
        strategy_changes = []
    return source, pars, paths, fcy_changes, strategy_changes


def simulate_laps(task):
    """Simulate every run for the pit laps in `task` = (settings dict, pit laps). Runs in a worker."""
    settings, pit_laps = task
    args = argparse.Namespace(**settings)
    setup()
    from racesim.src.race import Race
    from integration.fixed_lap_policy import FixedLapPolicy, FixedLapVSE
    source, pars, paths, _, _ = load(args)
    stochastic = not args.deterministic
    runs = 1 if args.deterministic else args.runs
    tot_no_laps = pars["race_pars"]["tot_no_laps"]
    last_lap = args.last_lap if args.last_lap is not None else tot_no_laps - 1
    rows, invalid, situations = [], 0, []
    started = time.perf_counter()
    for pit_lap in pit_laps:
        policy = FixedLapPolicy(pit_lap, args.compound)
        # the latest candidate's race has no stop before any other candidate: record situations there
        situation_laps = range(args.first_lap, last_lap + 1) if args.situations and pit_lap == last_lap else ()
        for run in range(runs):
            for attempt in range(MAX_ATTEMPTS):
                seed = run_seed(args.seed, run, attempt)
                result, status = simulate_run(Race, pars, paths, args.driver, policy, FixedLapVSE,
                                              seed, stochastic, situation_laps)
                if result is not None:
                    break
                if not stochastic:
                    raise RuntimeError("TUM rejected the simulation: result_status=%s" % status)
                invalid += 1
            else:
                raise RuntimeError("No valid race in %d attempts: lap %d, run %d"
                                   % (MAX_ATTEMPTS, pit_lap, run))
            situations += [{"Run": run, "Seed": seed, **f} for f in result.pop("_situations", [])]
            rows.append({"Race": source.name, "Driver": args.driver, "Compound": args.compound,
                         "PitLap": pit_lap, "Run": run, "Seed": seed, **result})
        print("lap %d done (%.0f s)" % (pit_lap, time.perf_counter() - started), flush=True)
    return rows, invalid, situations


def main():
    parser, args = parse_args()
    setup()
    source, pars, paths, fcy_changes, strategy_changes = load(args)
    stochastic = not args.deterministic
    runs = 1 if args.deterministic else args.runs
    events = "file" if args.deterministic else args.events
    participants = pars["race_pars"]["participants"]
    if args.driver not in participants:
        parser.error("Unknown driver for this race: %s" % args.driver)
    if any(stint[1] in ("I", "W") for strategy in pars["vse_pars"]["real_strategy"].values()
           for stint in strategy):
        parser.error("Dry races only")
    if pars["vse_pars"]["real_strategy"][args.driver][0][1] == args.compound:
        parser.error("Choose a fixed compound different from the start compound")

    tot_no_laps = pars["race_pars"]["tot_no_laps"]
    last_lap = args.last_lap if args.last_lap is not None else tot_no_laps - 1
    if not 1 <= args.first_lap <= last_lap < tot_no_laps:
        parser.error("Pit laps must lie between 1 and %d" % (tot_no_laps - 1))

    mode = "deterministic" if args.deterministic else "mc%d" % runs
    out = args.out or ROOT / "integration" / "output" / "labels" / (
        "%s_%s_%s" % (source.stem.replace("pars_", ""), args.driver, mode))
    out.mkdir(parents=True, exist_ok=True)

    laps = list(range(args.first_lap, last_lap + 1))
    from integration.workers import worker_count
    jobs = max(1, min(worker_count(args.jobs), len(laps)))
    settings = dict(vars(args))
    tasks = [(settings, laps[i::jobs]) for i in range(jobs)]     # interleaved: early and late laps mixed
    started = time.perf_counter()
    if jobs == 1:
        results = [simulate_laps(tasks[0])]
    else:
        # ProcessPoolExecutor raises if a worker dies; multiprocessing.Pool would wait forever.
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(simulate_laps, tasks))
    elapsed = time.perf_counter() - started
    rows = sorted((row for part, _, _ in results for row in part), key=lambda r: (r["PitLap"], r["Run"]))
    invalid = sum(part for _, part, _ in results)
    situations = sorted((row for _, _, part in results for row in part), key=lambda r: (r["Run"], r["Lap"]))

    summary = summarize(rows, tot_no_laps)
    label = pick_label(summary)
    fastest = pick_fastest(summary)
    paired = paired_differences(rows, label, tot_no_laps)
    for row in summary:
        row.update(paired.get(row["PitLap"], {}))
    close = close_to_label(paired)
    write_csv(out / "runs.csv", rows)
    write_csv(out / "summary.csv", summary)
    if situations:
        write_csv(out / "situations.csv", [{"Race": source.name, "Driver": args.driver,
                                             "StopCompound": args.compound, **row} for row in situations])
    manifest = {"race_file": source.name,
                "race_file_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "python": sys.version, "driver": args.driver, "compound": args.compound,
                "first_lap": args.first_lap, "last_lap": last_lap, "runs_per_lap": runs,
                "use_prob_infl": stochastic, "create_rand_events": stochastic, "events": events,
                "background_vse": "realstrategy",
                "fcy_min_dist_lowered": fcy_changes, "background_strategies_completed": strategy_changes,
                "seed": args.seed, "races_simulated": len(rows), "situations": len(situations),
                "invalid_races_rerun": invalid, "jobs": jobs, "runtime_s": round(elapsed, 1),
                "ms_per_race": round(elapsed / len(rows) * 1000, 1),
                "label_pit_lap": label, "fastest_pit_lap": fastest,
                "laps_within_2se_of_label": close}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Label: pit on lap %s. Fastest: lap %s. Within 2 SE of the label: %s. %d races, %d invalid re-run, "
          "%.1f ms per race (wall clock, %d jobs). Output: %s"
          % (label, fastest, close, len(rows), invalid, manifest["ms_per_race"], jobs, out))


if __name__ == "__main__":
    main()
