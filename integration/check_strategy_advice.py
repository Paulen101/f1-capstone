"""What does planning with old data cost? Averaged over random races (.venv-tum, after check_new_race.py).

    check_strategy_advice.py --race Singapore_2025 --folder integration/output/parameters/Singapore --middle HARD --last HARD

One simulated race is a poor judge of a plan: moving a stop by one lap can change the race time by more than 20 s, because
the car comes out in front of or behind a slow one. So every plan is raced over many random races here (random lap, start
and stop times, the same seeds for every plan, no safety car, everybody else on the real strategy):

    1. choose, for each driver, the best plan in the forecast race and the best in the insample race, on --seeds races
    2. race both plans in the insample race on --seeds NEW races; the difference is what the forecast plan costs

New races in step 2, because the winner of step 1 is partly just lucky. Candidates: every third one-stop lap and the best
three two-stop and two three-stop plans of the sweep. Output: notes/evidence/race_inputs/<race>_advice.csv.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from integration.check_new_race import EVIDENCE, full_distance_time, simulate  # noqa: E402
from integration.write_new_race_file import COMPOUNDS, PIRELLI_TO_TUM  # noqa: E402


def one(job):
    source, driver, plan, seed = job
    race = simulate(source, seed=seed, change=(driver, plan), safety_car=False)
    i = next(i for i, d in enumerate(race.drivers_list) if d.initials == driver)
    return full_distance_time(race, i), int(race.positions[-1, i])


def candidates(sweep, driver: str, variant: str) -> list:
    """Stop laps of the plans to race: a grid of one-stop plans and the best few with more stops."""
    own = sweep[(sweep.Driver == driver) & (sweep.Variant == variant)]
    laps = [(int(n),) for n in sorted(own[own.Stops == 1].PitLap)[::3]]
    for stops, keep in ((2, 3), (3, 2)):
        best = own[own.Stops == stops].nsmallest(keep, "RaceTime_s")
        laps += [tuple(int(n) for n in (r.PitLap, r.SecondPitLap, r.ThirdPitLap)[:stops]) for r in best.itertuples()]
    return laps


def full_plan(start: list, laps: tuple, middle: str, last: str, code: dict) -> list:
    """The strategies of check_new_race.py's sweep. `start` = [0, compound, tyre age]."""
    if len(laps) == 1:
        tyres = [last if start[1] == middle else middle]
    else:
        tyres = [middle] * (len(laps) - 1) + [last]
    return [[0, code[start[1]], start[2], 0.0]] + [[n, code[c], 0, 0.0] for n, c in zip(laps, tyres)]


def main():
    import pandas as pd
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--race", required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--middle", default="HARD")
    parser.add_argument("--last", default="MEDIUM")
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    files = {v: args.folder / ("pars_%s_%s.ini" % (args.race, v)) for v in ("forecast", "insample")}
    inputs = json.loads((EVIDENCE / (args.race + "_inputs.json")).read_text(encoding="utf-8"))
    sweep = pd.read_csv(EVIDENCE / (args.race + "_sweep.csv"))
    code = {name: PIRELLI_TO_TUM[c] for name, c in COMPOUNDS[args.race].items()}
    drivers = list(dict.fromkeys(sweep.Driver))
    plan = lambda d, laps: full_plan(inputs["strategies"][d][0], laps, args.middle, args.last, code)
    seeds, fresh = range(1, args.seeds + 1), range(101, 101 + args.seeds)
    with ProcessPoolExecutor(args.jobs) as pool:
        def race_all(keys, seeds):
            """Mean race time and finishing place per (variant, driver, stop laps)."""
            jobs = [(files[v], d, plan(d, laps), s) for v, d, laps in keys for s in seeds]
            out = list(pool.map(one, jobs, chunksize=6))
            n = len(seeds)
            return {key: out[k * n:(k + 1) * n] for k, key in enumerate(keys)}
        mean = lambda runs, item=0: sum(r[item] for r in runs) / len(runs)
        times = race_all([(v, d, laps) for d in drivers for v in files for laps in candidates(sweep, d, v)], seeds)
        best = {(v, d): min((mean(runs), key[2]) for key, runs in times.items() if key[:2] == (v, d))[1]
                for v in files for d in drivers}
        # both chosen plans on new races, with the race's own values
        final = race_all(sorted({("insample", d, best[v, d]) for v in files for d in drivers}), fresh)
    rows = []
    for d in drivers:
        a, b = (final["insample", d, best[v, d]] for v in ("forecast", "insample"))
        gaps = pd.Series([x[0] - y[0] for x, y in zip(a, b)])
        by_stops = {}
        for v in files:
            own = {}
            for key, runs in times.items():
                if key[:2] == (v, d):
                    own[len(key[2])] = min(own.get(len(key[2]), 1e9), mean(runs))
            by_stops[v] = {n: round(t - min(own.values()), 1) for n, t in sorted(own.items())}
        rows.append({"Driver": d, "ForecastPlan": "-".join(map(str, best["forecast", d])),
                     "InsamplePlan": "-".join(map(str, best["insample", d])),
                     "RealPlan": "-".join(str(row[0]) for row in inputs["strategies"][d][1:]),
                     "Cost_s": round(gaps.mean(), 1), "CostSE_s": round(gaps.sem(), 1),
                     "PlacesLost": round(mean(a, 1) - mean(b, 1), 1),
                     "ForecastByStops_s": by_stops["forecast"], "InsampleByStops_s": by_stops["insample"]})
    table = pd.DataFrame(rows)
    table.to_csv(EVIDENCE / (args.race + "_advice.csv"), index=False)
    print(table.to_string())
    print("mean cost %.1f s, places lost %.2f" % (table.Cost_s.mean(), table.PlacesLost.mean()))


if __name__ == "__main__":
    main()
