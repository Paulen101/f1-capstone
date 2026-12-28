"""Race the pit-timing network against TUM's VSE, the real strategy and the best fixed lap (.venv-tum).

    evaluate_pit_network.py --model integration/models/pit_network_v1.npz --runs 100 --jobs 28

For every driver of the fitted 2019 races it simulates the same Monte Carlo runs (same seeds: same random
safety cars, retirements and lap-time noise) once per policy for that driver; every other driver keeps their
real strategy, as in the training data, or with --rivals tum reacts through TUM's supervised VSE (pit timing and
compound from the race situation, so rivals can cover an undercut or stop under a safety car):

    network   integration/pit_network.py decides each lap; one stop onto the driver's training stop compound
    network_tum  the same network for the timing, the compound from TUM's compound-choice network
              (integration/tum_compound_choice.py), as the project scope plans
    network_two  the network may also make a second stop (window and compound as in
              integration/two_stop_generator.py); needs a network trained with StopsMade
    network_choice  as network_two, and the network also chooses the first stop's compound among the legal
              ones (integration/compound_runs.py); a second stop only after a stop onto the stored compound
    network_head  as network_two for the timing; when it stops, --compound-head picks the compound
              (data_pipeline/train_compound_head.py)
    network_rule  as network_head with the head's per-driver rule (always or never the other compound)
    network_head_tumsc  as network_head, but on SC/VSC laps the driver does what TUM's supervised VSE decides
    network_limited  as network_two, inside the plausibility limits of integration/race_file_plan.py (windows
              around the race file's plan, widths per track from --widths)
    race_file_plan  the race file's best one- or two-stop plan (integration/race_file_plan.py) as fixed stops
    real      the driver's real 2019 strategy (pit laps and compounds)
    tum       TUM's supervised VSE (nn_supervised_tirechange + compoundchoice) for this driver
    fixed     one stop on the Monte Carlo label lap (best mean position over the training runs), same compound

With --tyre-error moderate or large, the network and race_file_plan policies believe a wrong tyre model drawn
per race (integration/tyre_uncertainty.py); the simulator, TUM's VSE and the other drivers keep the true one.

With --safety-car closed_up the field catches the safety car (integration/safety_car_queue.py); the default is TUM's own,
which leaves cars up to a lap behind. This changes races with a safety car only, so --reuse FOLDER copies the
other races of an earlier run with the same settings instead of simulating them again.

Seeds start at --seed (default 500000), far from the training runs' 0-199, so these are new random races.
Output in --out (default integration/output/evaluation/<model>_mc<runs>/): runs.csv (one row per simulated
race) and manifest.json. data_pipeline/summarise_evaluation.py compares the policies.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from integration.label_generator import (MAX_ATTEMPTS, complete_background_strategies, load, pick_label,  # noqa: E402
                                         run_seed, setup)
from integration.run_situations import stop_compounds  # noqa: E402
from integration.write_fitted_pars import parse_pars  # noqa: E402

POLICIES = ["network", "network_tum", "network_two", "network_choice", "network_head", "network_rule",
            "network_head_tumsc", "network_limited", "race_file_plan", "real", "tum", "fixed"]
YEAR = 2019
SITUATIONS = ROOT / "integration/output/situations"


def race_file(track: str, folder: Path = None) -> Path:
    """The fitted race file; one in `folder` (--race-files) goes first."""
    name = "pars_%s_%d_fitted.ini" % (track, YEAR)
    if folder and (Path(folder) / name).exists():
        return Path(folder) / name
    return ROOT / "integration/parameters" / ("pars_%s_%d_fitted.ini" % (track, YEAR))


def label_lap(track: str, driver: str, runs: int = 200):
    """Best fixed pit lap of the training Monte Carlo runs (label_generator.pick_label)."""
    path = SITUATIONS / ("%s_%d_fitted_%s_mc%d" % (track, YEAR, driver, runs)) / "summary.csv"
    rows = []
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream):
            finished = int(row["FinishedRuns"])
            rows.append({"PitLap": int(row["PitLap"]), "FinishedRuns": finished,
                         "MeanPosition": float(row["MeanPosition"]) if finished else 0.0,
                         "MeanLaps": float(row["MeanLaps"]) if finished else 0.0,
                         "MeanRaceTime_s": float(row["MeanRaceTime_s"]) if finished else 0.0})
    return pick_label(rows)


def reusable(folders: list, seed: int, tyre_error: str, rivals: str) -> dict:
    """{(track, driver, policy, run): row} of earlier races without a safety car. A race counts only if its first seed
    was valid: an earlier rejected attempt could have had a safety car."""
    rows = {}
    for folder in folders:
        with open(Path(folder) / "runs.csv", newline="") as stream:
            for row in csv.DictReader(stream):
                error, others = row.setdefault("TyreError", "exact"), row.setdefault("Rivals", "real")
                same = others == rivals and (error == tyre_error or row["Policy"] in ("tum", "real", "fixed"))
                if same and int(row["SCPhases"]) == 0 and int(row["Seed"]) == run_seed(seed, int(row["Run"]), 0):
                    rows[row["Track"], row["Driver"], row["Policy"], int(row["Run"])] = row
    return rows


def simulate(task):
    """All runs of one (track, driver, policy). Runs in a worker process."""
    settings, track, driver, policy, runs = task
    setup()
    import numpy as np
    from racesim.src.race import Race
    from integration.fixed_lap_policy import FixedLapPolicy, FixedLapVSE
    from integration.pit_network import NetworkVSE, PitNetwork, load_model
    source = race_file(track, settings.get("race_files"))
    args = argparse.Namespace(race=str(source), driver=driver, deterministic=False, events="sampled")
    _, pars, paths, _, _ = load(args)
    if policy == "real":
        complete_background_strategies(pars, target=None)   # a driver who really retired must now finish legally
    from integration.fixed_lap_policy import set_rivals
    set_rivals(pars, driver, settings["rivals"])
    if policy in ("tum", "network_head_tumsc"):
        pars["vse_pars"]["vse_type"][driver] = "supervised"
    stop = stop_compounds(parse_pars(source.read_bytes().decode("utf-8")))[driver]
    team = pars["driver_pars"][driver]["team"]
    track_pars = pars["track_pars"]
    pit_loss = round(track_pars["t_pitdrive_inlap"] + track_pars["t_pitdrive_outlap"]
                     + track_pars["t_pit_tirechange_min"] + pars["car_pars"][team]["t_pit_tirechange_add"], 3)
    network = load_model(settings["model"]) if policy.startswith("network") else None
    choice, second, others, head = None, None, None, None
    file_pars = parse_pars(source.read_bytes().decode("utf-8"))
    level = settings["tyre_error"]
    uses_tyre_model = policy.startswith("network") or policy == "race_file_plan"
    width = (json.loads(Path(settings["widths"]).read_text())["widths"][track]
             if policy == "network_limited" else None)

    def race_file_setup(tire_pars: dict):
        """(limits, planned stops) from the race file's plan with these tyre parameters."""
        if policy not in ("network_limited", "race_file_plan"):
            return None, None
        from integration import race_file_plan
        plan = race_file_plan.race_plans(dict(file_pars, tireset_pars=tire_pars),
                                         min_stint=settings["min_stint"])[driver]
        if policy == "race_file_plan":
            laps = race_file_plan.planned_stops(plan)
            return None, tuple(zip(laps, [plan["C1"], plan["C2"]][:len(laps)]))
        return race_file_plan.limits(plan, width["early"], width["late"], settings["min_stint"]), None

    limits, planned = race_file_setup(file_pars["tireset_pars"])
    believed = None
    if policy in ("network_two", "network_choice", "network_head", "network_rule", "network_limited",
                  "network_head_tumsc"):
        from integration.two_stop_generator import second_stop_compounds
        second = second_stop_compounds(parse_pars(source.read_bytes().decode("utf-8")))[driver]
    if policy in ("network_choice", "network_head", "network_rule", "network_head_tumsc"):
        from integration.compound_runs import other_compounds
        others = other_compounds(parse_pars(source.read_bytes().decode("utf-8")))[driver]
    if policy in ("network_head", "network_head_tumsc"):
        head = load_model(settings["compound_head"])
    if policy == "network_rule":
        from integration.pit_network import FixedHead
        report = ROOT / "notes/evidence/pit_network" / (Path(settings["compound_head"]).stem + ".json")
        rules = json.loads(report.read_text())["PerDriverRule"]
        head = FixedHead(rules["%s %s" % (track, driver)])
    if policy == "network_tum":
        from integration.tum_compound_choice import TumCompoundChoice
        choice = TumCompoundChoice(paths, track_pars["name"], pars["vse_pars"]["available_compounds"],
                                   pars["vse_pars"]["param_dry_compounds"])
    fixed_lap = label_lap(track, driver) if policy == "fixed" else None
    tot = pars["race_pars"]["tot_no_laps"]
    rows, invalid = [], 0
    for run in runs:
        if uses_tyre_model and level != "exact":
            from integration.tyre_uncertainty import believed_tires
            all_believed = believed_tires(file_pars["tireset_pars"], pars["vse_pars"]["param_dry_compounds"],
                                          track, run, level)
            believed = all_believed[driver]
            limits, planned = race_file_setup(all_believed)
        for attempt in range(MAX_ATTEMPTS):
            seed = run_seed(settings["seed"], run, attempt)
            random.seed(seed)
            np.random.seed(seed % 2 ** 32)
            race = Race(**pars, vse_paths=paths, use_prob_infl=True, create_rand_events=True)
            # CAPSTONE HOOK: public property injection; upstream source stays unchanged.
            if policy.startswith("network"):
                race.vse = NetworkVSE(race.vse, race, driver, network, None if choice else stop,
                                      pars["vse_pars"]["location_cat"], pit_loss, compound_choice=choice,
                                      second_compound=second, min_stint=settings["min_stint"],
                                      other_compounds=others, compound_head=head, limits=limits,
                                      believed_tires=believed,
                                      tum_when_neutral=policy == "network_head_tumsc")
            elif policy == "race_file_plan":
                from integration.fixed_lap_policy import PlannedStopsPolicy
                race.vse = FixedLapVSE(race.vse, driver, PlannedStopsPolicy(planned))
            elif policy == "fixed":
                race.vse = FixedLapVSE(race.vse, driver, FixedLapPolicy(fixed_lap, stop))
            if settings.get("safety_car") == "closed_up":
                from integration.safety_car_queue import SafetyCarQueue
                race.vse = SafetyCarQueue(race)
            race.simulate_race()
            if race.result_status == 0:
                break
            invalid += 1
        else:
            raise RuntimeError("No valid race in %d attempts: %s %s %s run %d"
                               % (MAX_ATTEMPTS, track, driver, policy, run))
        idx = next(i for i, d in enumerate(race.drivers_list) if d.initials == driver)
        stops = [(s[0], s[1]) for s in race.drivers_list[idx].strategy_info[1:]]
        laps = float(race.progress[idx])
        rows.append({"Track": track, "Driver": driver, "Policy": policy, "Run": run, "Seed": seed,
                     "TyreError": level if uses_tyre_model else "exact", "Rivals": settings["rivals"],
                     "Position": int(race.positions[-1, idx]), "SimulatedLaps": laps, "TotLaps": tot,
                     "RaceTime_s": round(float(race.racetimes[int(laps), idx]), 3),
                     "Finished": bool(race.bool_driving[-1, idx]), "Stops": len(stops),
                     "FirstStopLap": stops[0][0] if stops else "",
                     "StopPlan": " ".join("%d:%s" % s for s in stops),
                     # random events of this race (the same for every policy with this seed)
                     "SCPhases": sum(1 for p in race.fcy_data["phases"] if p[2] == "SC"),
                     "VSCPhases": sum(1 for p in race.fcy_data["phases"] if p[2] == "VSC"),
                     "FirstStopFlag": race.flagstates[stops[0][0]] if stops else ""})
    return rows, invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=ROOT / "integration/models/pit_network_v1.npz")
    parser.add_argument("--tracks", nargs="+", default=["Spielberg", "Monza", "Singapore", "Austin"])
    parser.add_argument("--drivers", nargs="+", help="default: every driver of the race")
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=500000)
    parser.add_argument("--jobs", type=int, default=0, help="worker processes; 0 = as many as fit in free memory (integration/workers.py)")
    parser.add_argument("--chunk", type=int, default=25, help="runs per worker task")
    parser.add_argument("--min-stint", type=int, default=10, help="network_two: laps between stops and after the last")
    parser.add_argument("--compound-head", type=Path, default=ROOT / "integration/models/pit_compound_head_v1.npz",
                        help="network_head: the head; network_rule: its report in notes/evidence/pit_network/")
    parser.add_argument("--widths", type=Path, default=ROOT / "notes/evidence/pit_network/plausibility_widths.json",
                        help="network_limited: window widths per track (integration/race_file_plan.py --widths)")
    parser.add_argument("--tyre-error", choices=["exact", "moderate", "large"], default="exact",
                        help="network and race_file_plan policies believe a wrong tyre model "
                             "(integration/tyre_uncertainty.py); the simulator keeps the true one")
    parser.add_argument("--rivals", choices=["real", "tum"], default="real",
                        help="other drivers: their real strategy, or TUM's supervised VSE reacting to the race")
    parser.add_argument("--safety-car", choices=["tum", "closed_up"], default="tum",
                        help="closed_up: the field catches the safety car, as in reality")
    parser.add_argument("--reuse", nargs="*", default=[], help="folders of earlier runs (same model, seeds, race "
                        "files) whose races without a safety car are copied")
    parser.add_argument("--race-files", type=Path, help="folder with race files that replace the committed ones")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 8):
        parser.error("Run this script with the .venv-tum Python (3.8)")
    out = args.out or ROOT / "integration/output/evaluation" / ("%s_mc%d" % (args.model.stem, args.runs))
    out.mkdir(parents=True, exist_ok=True)
    settings = {"model": str(args.model.resolve()), "seed": args.seed, "min_stint": args.min_stint,
                "compound_head": str(args.compound_head.resolve()), "widths": str(args.widths.resolve()),
                "tyre_error": args.tyre_error, "rivals": args.rivals,
                "safety_car": args.safety_car, "race_files": str(args.race_files.resolve()) if args.race_files else None}
    done = reusable(args.reuse, args.seed, args.tyre_error, args.rivals)
    rows = []
    tasks = []
    for track in args.tracks:
        drivers = sorted(stop_compounds(parse_pars(race_file(track, args.race_files).read_bytes().decode("utf-8"))))
        for driver in args.drivers or drivers:
            if driver not in drivers:
                continue
            for policy in args.policies:
                old = {run: done[track, driver, policy, run] for run in range(args.runs)
                       if (track, driver, policy, run) in done}
                rows += old.values()
                left = [run for run in range(args.runs) if run not in old]
                for first in range(0, len(left), args.chunk):
                    tasks.append((settings, track, driver, policy, left[first:first + args.chunk]))
    started = time.perf_counter()
    invalid, reused = 0, len(rows)
    from integration.workers import worker_count
    jobs = worker_count(args.jobs)
    print("%d worker processes" % jobs, flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, (part, bad) in enumerate(pool.map(simulate, tasks), 1):
            rows += part
            invalid += bad
            if i % 20 == 0 or i == len(tasks):
                print("%d/%d tasks (%.0f s)" % (i, len(tasks), time.perf_counter() - started), flush=True)
    with open(out / "runs.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {"model": str(args.model), "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
                "tracks": args.tracks, "drivers": args.drivers, "policies": args.policies, "runs": args.runs,
                "seed": args.seed, "tyre_error": args.tyre_error, "rivals": args.rivals,
                "safety_car": args.safety_car, "race_files": str(args.race_files) if args.race_files else None,
                "reused_races": reused, "reused_from": args.reuse, "invalid_attempts": invalid, "races": len(rows),
                "seconds": round(time.perf_counter() - started)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("wrote %s: %d races, %d invalid attempts re-run (%.0f s)"
          % (out / "runs.csv", len(rows), invalid, time.perf_counter() - started))


if __name__ == "__main__":
    main()
