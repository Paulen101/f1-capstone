"""Validate a 2022+ race file against the real race (.venv-tum): workflow Stage 2, step 5.

    check_new_race.py --race Monza_2025 --folder integration/output/parameters --jobs 6

Every car drives its real strategy. For each variant written by write_new_race_file.py:
  recorded safety-car phases and the real age of every fitted set of tyres are used
  one race without randomness: finishing order and race time (as in check_races.py), passes, race position after every
      lap, lap times on the laps that were clean in reality, stint pace trend and pit loss (same formula on both sides)
  Monte Carlo races (random lap times, starts and stop times, no safety cars): how often the real finishing position
      lies inside the simulated 10-90 % range
  a pit-lap sweep for --sweep drivers: the stop laps with the lowest race time, which is what labels depend on. Without
      the safety car, because nobody knows it is coming when the plan is made
For a race with a safety car also: the same race with TUM's own safety car (_tum_sc) and without one (_no_sc), and what each driver's stop under the
safety car was worth (_reaction.csv)
"finish = grid" is the baseline a useful simulator has to beat.

Output: notes/evidence/race_inputs/<race>_checks.csv, _drivers.csv and _sweep.csv.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from integration.tune_traffic import count_passes, score, setup  # noqa: E402

EVIDENCE = ROOT / "notes/evidence/race_inputs"
FAR_BEHIND_S = 40.0


class RealTyreAges(list):
    """A driver's strategy list. TUM's VSE names a compound only and fits every set as new; this puts the real age in."""

    def __init__(self, rows, ages: dict):
        super().__init__(rows)
        self.ages = ages

    def append(self, row):
        super().append([row[0], row[1], self.ages.get(row[0], row[2]), row[3]])


def simulate(source: Path, seed=None, change: tuple = None, safety_car: bool = True, close_up: bool = True):
    """One race. A seed switches TUM's random lap, start and stop times on. `change` = (driver, strategy). `close_up`
    lets the field catch the safety car (safety_car_queue.py); False is TUM's own behaviour."""
    setup()
    import numpy as np
    from racesim.src.import_pars import import_pars
    from racesim.src.race import Race
    random.seed(seed or 0)
    np.random.seed(seed or 0)
    race_name = "_".join(source.stem.split("_")[1:3])
    pars, paths = import_pars(use_print=False, use_vse=True, race_pars_file=str(source.resolve()),
                             mcs_pars_file=str((source.parent / ("pars_mcs_%s.ini" % race_name)).resolve()))
    from integration.race_files import allow_recorded_fcy
    from integration.safety_car_queue import SafetyCarQueue
    allow_recorded_fcy(pars)
    if not safety_car:
        pars["event_pars"]["fcy_data"]["phases"] = []
    if change:
        for key, plan in (("real_strategy", change[1]), ("base_strategy", change[1][:4])):    # TUM: base at most 3 stops
            pars["vse_pars"][key] = dict(pars["vse_pars"][key], **{change[0]: plan})
    race = Race(**pars, vse_paths=paths, use_prob_infl=seed is not None, create_rand_events=False)
    for driver in race.drivers_list:
        plan = pars["vse_pars"]["real_strategy"][driver.initials]
        driver.strategy_info = RealTyreAges(driver.strategy_info, {row[0]: row[2] for row in plan[1:]})
    if close_up:
        race.vse = SafetyCarQueue(race)
    race.simulate_race()
    if race.result_status != 0:
        raise RuntimeError("TUM rejected the race: result_status=%s" % race.result_status)
    return race


def lap_table(race):
    import pandas as pd
    rows = []
    for i, driver in enumerate(race.drivers_list):
        in_laps = [row[0] for row in driver.strategy_info[1:]]
        for lap in range(1, int(race.progress[i]) + 1):
            rows.append({"Driver": driver.initials, "LapNumber": lap, "LapTime_s": float(race.laptimes[lap, i]),
                         "Position": int(race.positions[lap, i]), "Stint": 1 + sum(lap > n for n in in_laps),
                         "IsInLap": lap in in_laps, "IsOutLap": lap - 1 in in_laps[0:] and lap > 1})
    return pd.DataFrame(rows)


def pit_losses(laps, reference: int = 3):
    """In-lap plus out-lap against the median of the driver's `reference` laps before and after the stop."""
    out = {}
    for driver, own in laps.groupby("Driver"):
        times = own.set_index("LapNumber").LapTime_s
        for lap in own.LapNumber[own.IsInLap.astype(bool)]:
            around = [times.reindex(range(lap - reference, lap)).median(), times.reindex(range(lap + 2, lap + 2 + reference)).median()]
            out[(driver, int(lap))] = times.get(lap, float("nan")) + times.get(lap + 1, float("nan")) - sum(around)
    return out


def compare_laps(sim, real) -> dict:
    import numpy as np
    both = real.merge(sim, on=["Driver", "LapNumber"], suffixes=("", "_sim"))
    clean = both[both.CleanLap.astype(bool) & ~both.IsInLap_sim & ~both.IsOutLap_sim].copy()
    clean["Error"] = clean.LapTime_s_sim - clean.LapTime_s
    bias = clean.Error.mean()
    trends = []
    for _, stint in clean.groupby(["Driver", "Stint"]):
        if len(stint) >= 8:
            trends.append(np.polyfit(stint.LapNumber, stint.Error, 1)[0])
    a, b = pit_losses(sim), pit_losses(real)
    neutral = set(real.LapNumber[real.Neutral.astype(bool)])
    # own green laps are the reference, so the stop and the three laps around it must be free of a safety car
    keys = [k for k in a if k in b and np.isfinite(b[k]) and not neutral & set(range(k[1] - 3, k[1] + 5))]
    extra = {}
    if neutral:
        n = both.LapNumber.isin(neutral)
        extra = {"SCLapSim_s": round(float(both.LapTime_s_sim[n].median()), 1), "SCLapReal_s": round(float(both.LapTime_s[n].median()), 1)}
        for name, table in (("Sim", sim), ("Real", real)):
            total = table.assign(Total=table.sort_values("LapNumber").groupby("Driver").LapTime_s.cumsum())
            total = total[total.LapNumber == max(neutral)].Total.dropna()
            extra["CarsFarBehindAfterSC" + name] = int((total > total.min() + FAR_BEHIND_S).sum())
    return {**extra, "LapBias_s": round(float(bias), 3), "LapMAE_bias_removed_s": round(float((clean.Error - bias).abs().mean()), 3),
            "StintTrendError_s_per_lap": round(float(np.mean(trends)), 4),
            "PitLossSim_s": round(float(np.median([a[k] for k in keys])), 2),
            "PitLossReal_s": round(float(np.median([b[k] for k in keys])), 2),
            "LapPositionMAE": round(float((both.Position_sim - both.Position).abs().mean()), 2)}


def random_positions(job):
    source, seed = job
    race = simulate(source, seed=seed)
    return {d.initials: int(race.positions[-1, i]) for i, d in enumerate(race.drivers_list)}


def full_distance_time(race, i: int) -> float:
    """Race time over the full distance. A lapped car stops a lap early, so its missing laps are added at the pace of
    its last lap; otherwise being lapped would look like a gain of a whole lap."""
    done = int(race.progress[i])
    return float(race.racetimes[done, i] + (race.race_pars["tot_no_laps"] - done) * race.laptimes[done, i])


def finishers_only(position, truth, retired) -> dict:
    """Order errors without the retired cars: their place is given to the simulator, so it proves nothing."""
    keep = [d for d in truth.index if d not in retired]
    a, b = position[keep].rank(), truth[keep].rank()
    return {"FinisherPositionMAE": round(float((a - b).abs().mean()), 2),
            "FinisherRankCorrelation": round(float(a.corr(b)), 3)}


def sweep_time(job):
    source, driver, strategy, safety_car = job
    race = simulate(source, change=(driver, strategy), safety_car=safety_car)
    i = next(i for i, d in enumerate(race.drivers_list) if d.initials == driver)
    return full_distance_time(race, i), int(race.positions[-1, i])


def react(pool, files: dict, inputs: dict, args):
    """What stopping under the safety car was worth: each driver who did so races once with and once without that stop,
    everybody else on the real strategy."""
    import pandas as pd
    neutral, rows = set(inputs["neutral_laps"]), []
    for variant in args.random:
        plans = json.loads(json.dumps(_strategies(files[variant])))
        chosen = [d for d, plan in plans.items() if d not in inputs["retirements"] and any(row[0] in neutral for row in plan[1:])]
        jobs = [(files[variant], d, plan, True) for d in chosen
                for plan in (plans[d], [row for k, row in enumerate(plans[d]) if k == 0 or row[0] not in neutral])]
        results = list(pool.map(sweep_time, jobs))
        for d, stop, stay in zip(chosen, results[::2], results[1::2]):
            rows.append({"Variant": variant, "Driver": d, "PlacesGainedByStopping": stay[1] - stop[1],
                         "SecondsGainedByStopping": round(stay[0] - stop[0], 1)})
    table = pd.DataFrame(rows)
    table.to_csv(EVIDENCE / ("%s_reaction.csv" % args.race), index=False)
    print("Stop under the safety car against staying out, mean over drivers:")
    print(table.groupby("Variant")[["PlacesGainedByStopping", "SecondsGainedByStopping"]].agg(["mean", "min", "max", "count"]).round(2).to_string())


def _strategies(source: Path) -> dict:
    from integration.write_fitted_pars import parse_pars
    return parse_pars(source.read_bytes().decode("utf-8"))["vse_pars"]["real_strategy"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--race", default="Monza_2025")
    parser.add_argument("--folder", type=Path, default=ROOT / "integration/parameters")
    parser.add_argument("--variants", nargs="+", default=["forecast", "own_tyres", "own_pace", "own_pit", "own_traffic", "insample"])
    parser.add_argument("--runs", type=int, default=200, help="Monte Carlo races per variant in --random")
    parser.add_argument("--random", nargs="*", default=["forecast", "insample"])
    parser.add_argument("--sweep", nargs="*", default=["VER", "LEC", "RUS", "SAI", "ALB", "BEA"])
    parser.add_argument("--middle", default="HARD", help="race tyre used in the sweep after the first stop")
    parser.add_argument("--last", default="MEDIUM", help="tyre of the last stint in the sweep")
    parser.add_argument("--sweep-laps", type=int, nargs=2, default=[8, 48])
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 8):
        parser.error("Run this script with .venv-tum (Python 3.8)")
    setup()
    import numpy as np
    import pandas as pd
    files = {v: args.folder / ("pars_%s_%s.ini" % (args.race, v)) for v in args.variants}
    real = pd.read_csv(EVIDENCE / ("%s_results.csv" % args.race))
    real_laps = pd.read_csv(EVIDENCE / ("%s_laps.csv" % args.race))
    inputs = json.loads((EVIDENCE / ("%s_inputs.json" % args.race)).read_text(encoding="utf-8"))
    truth = real.set_index("Abbreviation").Position
    grid = pd.Series({d: e["grid"] or 99 for d, e in inputs["entries"].items()}).rank(method="first")
    rows = [{"Variant": "finish = grid", "PositionMAE": round(float((grid - truth).abs().mean()), 2),
             "ExactPositions": int((grid == truth).sum()), "RankCorrelation": round(float(grid.corr(truth, method="spearman")), 3),
             **finishers_only(grid, truth, inputs["retirements"])}]
    drivers = pd.DataFrame({"Real": truth, "Grid": grid.astype(int)})
    sweeps = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for variant, source in files.items():
            race = simulate(source)
            row = {"Variant": variant, **score(race, real), "Passes": count_passes(race), **compare_laps(lap_table(race), real_laps)}
            drivers[variant] = pd.Series({d.initials: int(race.positions[-1, i]) for i, d in enumerate(race.drivers_list)})
            row.update(finishers_only(drivers[variant], truth, inputs["retirements"]))
            if variant in args.random and args.runs:
                table = pd.DataFrame(list(pool.map(random_positions, [(source, s) for s in range(1, args.runs + 1)], chunksize=5)))
                table = table[truth.index]
                low, high = table.quantile(0.1), table.quantile(0.9)
                inside = (truth >= low) & (truth <= high)
                row.update(RandomRuns=args.runs, RandomMeanPositionMAE=round(float((table.mean() - truth).abs().mean()), 2),
                           RealInside10to90=round(float(inside.mean()), 2), Width10to90=round(float((high - low).mean()), 1))
                drivers[variant + "_p10"], drivers[variant + "_p90"] = low, high
            rows.append(row)
            print({k: v for k, v in row.items() if k != "Positions"}, flush=True)
        if inputs["neutral_phases"]:
            for variant, label, options in [(v, v + n, o) for v in args.random for n, o in
                                            (("_tum_sc", {"close_up": False}), ("_no_sc", {"safety_car": False}))]:
                race = simulate(files[variant], **options)
                drivers[label] = pd.Series({d.initials: int(race.positions[-1, i]) for i, d in enumerate(race.drivers_list)})
                rows.append({"Variant": label, **score(race, real), "Passes": count_passes(race),
                             **compare_laps(lap_table(race), real_laps),
                             **finishers_only(drivers[label], truth, inputs["retirements"])})
                print({k: v for k, v in rows[-1].items() if k != "Positions"}, flush=True)
            react(pool, files, inputs, args)
        codes = json.loads((files["forecast"].with_suffix(".manifest.json")).read_text())["compounds"]
        from integration.write_new_race_file import PIRELLI_TO_TUM
        for driver in args.sweep:
            start = inputs["strategies"][driver][0]
            code = lambda name: PIRELLI_TO_TUM[codes[name]]
            second = args.last if start[1] == args.middle else args.middle
            laps = list(range(args.sweep_laps[0], args.sweep_laps[1] + 1))
            first = [0, code(start[1]), start[2], 0.0]
            plans = [[first, [n, code(second), 0, 0.0]] for n in laps]
            end = args.sweep_laps[1]
            plans += [[first, [a, code(args.middle), 0, 0.0], [b, code(args.last), 0, 0.0]]
                      for a in range(10, 31, 4) for b in range(a + 10, end + 1, 4)]
            plans += [[first, [a, code(args.middle), 0, 0.0], [b, code(args.middle), 0, 0.0], [c, code(args.last), 0, 0.0]]
                      for a in range(8, 21, 4) for b in range(a + 10, end, 4) for c in range(b + 10, end + 1, 4)]
            for variant in ("forecast", "insample"):
                times = pool.map(sweep_time, [(files[variant], driver, plan, False) for plan in plans], chunksize=4)
                for plan, (seconds, position) in zip(plans, times):
                    sweeps.append({"Driver": driver, "Variant": variant, "Stops": len(plan) - 1, "PitLap": plan[1][0],
                                   "SecondPitLap": plan[2][0] if len(plan) > 2 else None,
                                   "ThirdPitLap": plan[3][0] if len(plan) > 3 else None,
                                   "RaceTime_s": round(seconds, 3), "Position": position})
    pd.DataFrame(rows).to_csv(EVIDENCE / ("%s_checks.csv" % args.race), index=False)
    drivers.sort_values("Real").to_csv(EVIDENCE / ("%s_drivers.csv" % args.race), index_label="Driver")
    if sweeps:
        table = pd.DataFrame(sweeps)
        table.to_csv(EVIDENCE / ("%s_sweep.csv" % args.race), index=False)
        plan = ["Stops", "PitLap", "SecondPitLap", "ThirdPitLap"]
        for driver, own in table.fillna({"SecondPitLap": 0, "ThirdPitLap": 0}).groupby("Driver"):
            wide = own.pivot_table(index=plan, columns="Variant", values="RaceTime_s")
            best, by_stops = wide.idxmin(), wide.groupby(level="Stops").min()
            show = lambda key: "-".join(str(int(n)) for n in key[1:] if n)
            print("%s best plan: forecast %s, insample %s, real %s. Taking the forecast plan costs %.2f s in the insample race. "
                  "Best time by number of stops, against the best: forecast %s, insample %s"
                  % (driver, show(best.forecast), show(best.insample), [row[0] for row in inputs["strategies"][driver][1:]],
                     wide.insample[best.forecast] - wide.insample.min(),
                     (by_stops.forecast - by_stops.forecast.min()).round(1).to_dict(),
                     (by_stops.insample - by_stops.insample.min()).round(1).to_dict()))
    print(drivers.sort_values("Real").to_string())


if __name__ == "__main__":
    main()
