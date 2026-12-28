"""Simulator inputs for a 2022+ race, measured only on earlier races (.venv-data).

    forecast_inputs.py --track Monza --circuit Monza --train 2022 2023 2024 --test 2025

Two sets of values are written, in the same format:
    forecast   what was known before the test race: tyres, fuel trend, pit loss, traffic and start losses from the
               training years at this track; car pace from qualifying and the test season's earlier races
    insample   the same values measured on the test race itself. Not a prediction: it shows how good the simulator
               can get with the right numbers, so the difference between the two is the cost of carrying values over
Entry list, grid, retirements, safety-car phases and the real strategies come from the test race in both, because validation replays
what the teams did.

Needs notebooks/output/laps_features.pkl and pit_stops_measured.csv (notebooks 1 and 2_4) and
notes/evidence/session_results/ (fetch_session_results.py). Output: notes/evidence/race_inputs/<Track>_<year>_inputs.json,
<Track>_<year>_results.csv and <Track>_<year>_laps.csv (real laps, for the checks). Method: notes/monza_2025.md and notes/barcelona_2025.md.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_pipeline import fit_parameters as fp, fit_traffic as ft  # noqa: E402
from integration.write_fitted_pars import TUM_PARAMETERS, parse_pars  # noqa: E402

FEATURES = ROOT / "notebooks/output/laps_features.pkl"
STOPS = ROOT / "notebooks/output/pit_stops_measured.csv"
SESSIONS = ROOT / "notes/evidence/session_results"
OUT = ROOT / "notes/evidence/race_inputs"
MIN_LAPS, MIN_STINTS = 40, 3        # a compound needs this much free-air data to be fitted (as in notebook 2_4)
MIN_PIT_STOPS = 5
MIN_DRIVER_LAPS = fp.MIN_DRIVER_LAPS
MIN_ROUNDS = 3                      # earlier races needed for a driver's season pace
MIN_FIRST_LAPS = 10                 # green first laps needed to measure the start loss
# Pit-lane speed limits changed before the test race: old and new limit in km/h, length of the limited part in m.
# Known before the race, so the forecast may use it. Singapore 2025: speedcafe.com and Wikipedia ("2025 Singapore Grand Prix").
PIT_LIMIT_CHANGE = {("Singapore", 2025): (60, 80, 400)}


def session(track: str, year: int) -> pd.DataFrame:
    data = json.loads((SESSIONS / ("%s_%d.json" % (track, year))).read_text(encoding="utf-8"))
    return pd.DataFrame(data["drivers"]).set_index("driver")


def fill_first_lap(race: pd.DataFrame, official: pd.Series) -> pd.DataFrame:
    """The 2025 workbook has no lap 1 times. The recorded start and end of the lap give them, minus the delay
    between that start and the official one: the median over drivers of (all laps - official race time)."""
    if race.LapTime_s[race.LapNumber == 1].notna().any():
        return race
    race = race.assign(LapTime_s=race.LapTime_s.where(race.LapNumber != 1, race.LapEndTime_s - race.LapStartTime_s))
    total = race.groupby("Driver").LapTime_s.agg(lambda t: t.sum(skipna=False))
    delay = float((total - official).median())
    return race.assign(LapTime_s=race.LapTime_s.where(race.LapNumber != 1, race.LapTime_s - delay))


def free_laps(race: pd.DataFrame) -> pd.DataFrame:
    free = fp.free_air(fp.add_gaps(race))
    return free[~free.PaceOutlier.astype(bool) & free.TyreLife.notna()]


def enough_data(free: pd.DataFrame) -> pd.DataFrame:
    n = free.groupby("Compound").size()
    stints = free.drop_duplicates(["Driver", "Stint"]).groupby("Compound").size()
    return free[free.Compound.isin(n[(n >= MIN_LAPS) & (stints >= MIN_STINTS)].index)]


def fit_tyres(races: dict) -> dict:
    """One tyre and fuel model over several races, with a level per driver and race (named DRIVER_year)."""
    free = pd.concat([free_laps(r).assign(Driver=lambda d, y=year: d.Driver + "_%d" % y) for year, r in races.items()])
    free = enough_data(free)
    cv = fp.stint_cv(free)
    quad = cv["quad"] < cv["lin"] - fp.QUAD_MIN_GAIN_S
    fit = fp.solve(free, quad=quad)
    return {"trend": fit["trend"], "tyres": fit["tyres"], "rmse": fit["rmse"], "cv": cv,
            "wear_model": "quad" if quad else "lin", "laps": free.groupby("Compound").size().to_dict()}


def levels(race: pd.DataFrame, fit: dict) -> pd.Series:
    """Each driver's lap time alone on a new hard tyre on lap 1, given the tyre and fuel values. Median, so that
    single odd laps do not matter. Drivers with too few free-air laps are left out."""
    free = free_laps(race)
    free = free[free.Compound.isin(fit["tyres"])]
    zero = dict(fit, levels={d: 0.0 for d in free.Driver.unique()})
    rest = pd.Series(free.LapTime_s.values - fp.predict_free_air(zero, free), index=free.Driver.values)
    grouped = rest.groupby(level=0)
    return grouped.median()[grouped.size() >= MIN_DRIVER_LAPS]


def qualifying_gap(entries: pd.DataFrame) -> pd.Series:
    """Gap to the fastest car in the last qualifying part a driver reached, so the track getting faster from
    Q1 to Q3 does not count against drivers who went out early."""
    times = pd.DataFrame(entries.qualifying_s.tolist(), index=entries.index, dtype=float)
    last = times.notna().iloc[:, ::-1].idxmax(axis=1)
    return pd.Series({d: times.at[d, last[d]] - times[last[d]].min() if times.loc[d].notna().any() else np.nan
                      for d in times.index})


def season_gap(laps: pd.DataFrame, year: int, before: int) -> pd.Series:
    """Race pace against the field median, in % of a lap: median over the season's dry races before round `before`."""
    rounds = []
    for number, race in laps[(laps.Year == year) & (laps.Round < before)].groupby("Round"):
        free = enough_data(free_laps(race))
        if free.empty:
            continue
        own = levels(race, fp.solve(free))
        rounds.append(100 * (own - own.median()) / own.median())
    table = pd.concat(rounds, axis=1)
    return table.median(axis=1)[table.notna().sum(axis=1) >= MIN_ROUNDS]


def pace_guess(entries: pd.DataFrame, season: pd.Series, pole: float, weight: float) -> pd.Series:
    """Gap to the field median in seconds: `weight` on qualifying, the rest on earlier races of the season."""
    quali = qualifying_gap(entries)
    quali = quali - quali.median()
    earlier = (season * pole / 100).reindex(quali.index)
    guess = weight * quali + (1 - weight) * earlier
    return guess.fillna(quali).fillna(earlier).fillna(0.0)


def choose_pace_weight(laps, track, circuit_laps, fit, years) -> dict:
    """Which mix of qualifying and season pace predicted race pace best in the TRAINING years."""
    table = {}
    for year in years:
        race = circuit_laps[circuit_laps.Year == year]
        real = levels(race, fit)
        real = real - real.median()
        entries = session(track, year)
        season = season_gap(laps, year, int(race.Round.iloc[0]))
        for weight in (0.0, 0.25, 0.5, 0.75, 1.0):
            guess = pace_guess(entries, season, entries.qualifying_s.map(lambda q: min(x or 999 for x in q)).min(), weight)
            table.setdefault(weight, []).append(float((guess.reindex(real.index) - real).abs().mean()))
    return {w: [round(e, 3) for e in errors] for w, errors in table.items()}


def pit_loss(stops: pd.DataFrame, all_stops: pd.DataFrame) -> dict:
    """Median green in-lap and out-lap loss at the track, plus the VSC and SC shift over all tracks."""
    green = stops[stops.StopStatus == "green"]
    if len(green) < MIN_PIT_STOPS:
        raise ValueError("Only %d green stops" % len(green))
    out = {"green_stops": int(len(green)), "in": float(green.loss_in_s.median()), "out": float(green.loss_out_s.median()),
           "by_year": {int(y): round(float(v), 2) for y, v in green.groupby("Year").loss_field_s.median().items()}}
    reference = all_stops[all_stops.StopStatus == "green"].groupby("Location")[["loss_in_s", "loss_out_s"]].median()
    for status, name in (("VSC", "fcy"), ("SC", "sc")):
        own = all_stops[all_stops.StopStatus == status].join(reference, on="Location", rsuffix="_green")
        out["shift_%s" % name] = [float((own.loss_in_s - own.loss_in_s_green).median()),
                                  float((own.loss_out_s - own.loss_out_s_green).median())]
    return out


def limit_change_s(track: str, year: int) -> float:
    """Seconds a stop gets shorter through a new pit-lane speed limit."""
    old, new, metres = PIT_LIMIT_CHANGE.get((track, year), (80, 80, 0))
    return 3.6 * metres * (1 / old - 1 / new)


def tum_drs(track: str) -> tuple:
    """TUM's DRS values of the track. The race file keeps them, so the pass threshold must be measured with the same ones.
    The top-speed term is zero because the race file gives all cars the same top speed."""
    pars = parse_pars((TUM_PARAMETERS / ("pars_%s_2019.ini" % track)).read_bytes().decode("utf-8"))
    return ({"t_drseffect": pars["track_pars"]["t_drseffect"], "t_gap_overtake_vel": 0.0},
            {"drs_window": pars["race_pars"]["drs_window"]})


def traffic(races: dict, fit: dict, track: str) -> dict:
    frames = []
    for year, race in races.items():
        level = levels(race, fit)
        own = {"driver_level_s": level.to_dict(), "trend_s_per_lap": fit["trend"],
               "tyres": {c: {"k0_s": t["k0"], "k1_s_per_lap": t["k1"], "k2_s_per_lap2": t.get("k2", 0.0)}
                         for c, t in fit["tyres"].items()}}
        frames.append(ft.pairs(race, own, {d: 0.0 for d in race.Driver.unique()}))
    p = pd.concat(frames).dropna(subset=["pace_advantage_s"])
    found = ft.measure(p, *tum_drs(track))
    found["t_duel"] = max(found["t_duel"], 0.0)
    return found


def start_loss(races: dict, fit: dict, track: str) -> dict:
    """Lap 1 against the free-air lap: a fixed loss for the standing start and one more per grid place. Green first laps
    only; if there are too few (Austin 2025), first laps with a local yellow flag count too, never a neutralised lap."""
    rows = []
    green = sum(int((r.GreenFlag.astype(bool) & (r.LapNumber == 1)).sum()) for r in races.values())
    for year, race in races.items():
        level = levels(race, fit)
        flag = race.GreenFlag.astype(bool)
        if green < MIN_FIRST_LAPS:
            flag = ~(race.SC.astype(bool) | race.VSC.astype(bool) | race.RedFlag.astype(bool))
        first = race[(race.LapNumber == 1) & flag & ~race.IsInLap.astype(bool)
                     & race.LapTime_s.notna() & race.Compound.isin(fit["tyres"])]
        grid = session(track, year).grid
        alone = fp.predict_free_air(dict(fit, levels=level.to_dict()), first)
        rows.append(pd.DataFrame({"grid": first.Driver.map(grid).values, "loss": first.LapTime_s.values - alone}))
    table = pd.concat(rows).dropna()
    table = table[table.grid > 0]                       # 0 = pit lane
    slope, at_zero, _, _ = stats.theilslopes(table.loss, table.grid)
    rest = table.loss - at_zero - slope * table.grid
    return {"t_loss_firstlap": float(at_zero + slope), "t_loss_pergridpos": float(slope),
            "sigma": float(stats.median_abs_deviation(rest, scale="normal")), "laps": int(len(table))}


def lap_noise(races: dict, fit: dict) -> float:
    """Lap-to-lap scatter: change between consecutive free-air laps of a stint, tyre and fuel change removed."""
    steps = []
    for race in races.values():
        free = free_laps(race)
        free = free[free.Compound.isin(fit["tyres"])].sort_values(["Driver", "LapNumber"])
        rest = free.LapTime_s - fp.predict_free_air(dict(fit, levels={d: 0.0 for d in free.Driver.unique()}), free)
        same = free.Driver.eq(free.Driver.shift()) & free.Stint.eq(free.Stint.shift()) & free.LapNumber.diff().eq(1)
        steps.append(rest.diff()[same])
    return float(stats.median_abs_deviation(pd.concat(steps), scale="normal") / np.sqrt(2))


def strategies(race: pd.DataFrame) -> dict:
    """[[in-lap, compound, tyre age], ...] per driver; the first entry is the start tyre with in-lap 0."""
    out = {}
    for driver, own in race.dropna(subset=["Stint", "TyreLife"]).sort_values("LapNumber").groupby("Driver"):
        stints = own.groupby("Stint").agg(first=("LapNumber", "min"), compound=("Compound", "first"),
                                          age=("TyreLife", "first"))
        out[driver] = [[int(s["first"]) - 1, s.compound, int(s.age) - 1] for _, s in stints.iterrows()
                       if isinstance(s.compound, str)]
    return out


def neutral_phases(status: pd.DataFrame, race: pd.DataFrame) -> list:
    """Safety-car phases as TUM wants them: [[start, end, "SC" or "VSC"], ...] in laps driven by the leader.

    FastF1 status codes: 4 safety car, 6 virtual safety car, 7 virtual safety car ending, 5 red flag. A VSC that turns
    into a safety car is written as two phases that touch; TUM needs one lap between phases, so it is then refused.
    """
    kinds = {"4": "SC", "6": "VSC", "7": "VSC"}
    ends = race.groupby("LapNumber").LapEndTime_s.min()        # the leader's time at the end of every lap
    times = np.concatenate([[race.LapStartTime_s[race.LapNumber == 1].min()], ends.values])
    progress = lambda t: round(float(np.interp(t, times, np.arange(len(times)))), 3)
    phases, open_phase = [], None
    for row in status.sort_values("SessionTime_s", kind="stable").itertuples():
        if str(row.Status) == "5" and times[0] < row.SessionTime_s < times[-1]:
            raise ValueError("Red-flag races are not supported: TUM's simulator has no race stop")
        kind = kinds.get(str(row.Status))
        if open_phase and kind != open_phase[1]:
            start, end = progress(open_phase[0]), progress(row.SessionTime_s)
            if end > start:                                    # equal: before the start or after the finish
                phases.append([start, end, open_phase[1]])
            open_phase = None
        if kind and not open_phase:
            open_phase = (row.SessionTime_s, kind)
    if open_phase and progress(open_phase[0]) < len(ends):
        phases.append([progress(open_phase[0]), float(len(ends)), open_phase[1]])
    return phases


def complete_tyres(fit: dict, fallback: dict) -> dict:
    """A compound the test race cannot identify gets the training step from the next harder compound."""
    tyres = {c: dict(t) for c, t in fit["tyres"].items()}
    for i, compound in enumerate(fp.ORDER):
        if compound not in tyres:
            other = fp.ORDER[i - 1] if i else fp.ORDER[1]
            tyres[compound] = {k: tyres[other].get(k, 0.0) + fallback[compound].get(k, 0.0) - fallback[other].get(k, 0.0)
                               for k in ("k0", "k1", "k2")}
    return tyres


def usual_step(laps: pd.DataFrame, years: list, compound: str) -> dict:
    """Median step from the next harder compound to `compound` over all dry races of the training years. For a compound
    that was hardly raced at the track before (Austin: soft). Few races have enough laps of both, so this is weak."""
    harder, steps = fp.ORDER[fp.ORDER.index(compound) - 1], []
    for _, race in laps[laps.Year.isin(years)].groupby(["Year", "Round"]):
        free = enough_data(free_laps(race))
        if {harder, compound} <= set(free.Compound):
            t = fp.solve(free)["tyres"]
            steps.append({k: t[compound][k] - t[harder][k] for k in ("k0", "k1")})
    if not steps:
        raise ValueError("No race to take the %s tyre from" % compound)
    return {harder: {}, compound: {**pd.DataFrame(steps).median().to_dict(), "races": len(steps)}}


def rounded(value):
    if isinstance(value, dict):
        return {str(k): rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    return round(float(value), 5) if isinstance(value, (float, np.floating)) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--track", default="Monza", help="TUM track name")
    parser.add_argument("--circuit", default="Monza", help="name in the Circuit column of notebook 1")
    parser.add_argument("--train", type=int, nargs="+", default=[2022, 2023, 2024])
    parser.add_argument("--test", type=int, default=2025)
    args = parser.parse_args()
    if max(args.train) >= args.test:
        parser.error("The training years must come before the test year")
    laps = pd.read_pickle(FEATURES)
    here = laps[laps.Circuit == args.circuit]
    races = {y: here[here.Year == y] for y in args.train}
    test = fill_first_lap(here[here.Year == args.test], session(args.track, args.test).query("status == 'Finished'").time_s)
    if any(r.empty for r in races.values()) or test.empty:
        parser.error("A race is missing (wet races are not in the data)")
    test_round = int(test.Round.iloc[0])
    entries = session(args.track, args.test)
    started = entries[entries.laps > 0]
    pole = min(t for q in entries.qualifying_s for t in q if t)

    # --- forecast: training years only, plus 2025 qualifying and the 2025 races before this one
    fit = fit_tyres(races)
    borrowed = {}
    for compound in fp.ORDER[1:]:
        if compound not in fit["tyres"]:
            step = usual_step(laps, args.train, compound)
            borrowed[compound] = step[compound]
            fit["tyres"] = complete_tyres({"tyres": {**fit["tyres"]}}, {c: step.get(c, {}) for c in fp.ORDER})
    fit["borrowed_from_other_tracks"] = borrowed
    weights = choose_pace_weight(laps, args.track, here, fit, args.train)
    weight = min(weights, key=lambda w: np.mean(weights[w]))
    guess = pace_guess(entries, season_gap(laps, args.test, test_round), pole, weight)
    over_pole = {}
    for year, race in races.items():
        times = [t for q in session(args.track, year).qualifying_s for t in q if t]
        over_pole[year] = float(levels(race, fit).median() - min(times))
    forecast_level = pole + float(np.mean(list(over_pole.values()))) + guess - guess.median()

    stops = pd.read_csv(STOPS)
    stops = stops[(stops.StopStatus != "red flag") & stops.tyre_change.eq(True) & stops.loss_field_s.notna()
                  & ~stops.long_stop.astype(bool)]
    # the SC/VSC shift and the stop-time spread use every track, also in a year this track itself was wet
    train_stops = stops[stops.Year.between(min(args.train), args.test - 1)]
    own_train = train_stops[(train_stops.Location == str(test.Location.iloc[0])) & train_stops.Year.isin(args.train)]
    location = str(test.Location.iloc[0])
    lane = train_stops[(train_stops.StopStatus == "green")].dropna(subset=["PitLaneTime_s"])
    lane = lane.PitLaneTime_s - lane.LaneMedian_s
    c, loc, scale = stats.fisk.fit(lane, loc=lane.min() - 0.5)
    forecast = {"fit": fit, "levels": forecast_level, "traffic": traffic(races, fit, args.track),
                "pit": pit_loss(own_train, train_stops),
                "start": start_loss(races, fit, args.track)}

    faster = limit_change_s(args.track, args.test)
    if faster:                      # half before the line, half after it
        forecast["pit"].update({k: forecast["pit"][k] - faster / 2 for k in ("in", "out")}, speed_limit_change_s=-faster)

    # --- insample: the same measurements on the test race
    own_fit = fit_tyres({args.test: test})
    own_fit["tyres"] = complete_tyres(own_fit, fit["tyres"])
    own_races = {args.test: test}

    def own_levels(tyre_fit):
        level = levels(test, tyre_fit)
        missing = [d for d in started.index if d not in level.index]
        shift = float((level - forecast_level.reindex(level.index)).median())
        return pd.concat([level, forecast_level.reindex(missing) + shift]), missing
    level, missing = own_levels(own_fit)
    insample = {"fit": own_fit, "levels": level, "traffic": traffic(own_races, own_fit, args.track),
                "pit": pit_loss(stops[(stops.Year == args.test) & (stops.Location == location)], train_stops),
                "start": start_loss(own_races, own_fit, args.track),
                "levels_with_forecast_tyres": own_levels(fit)[0], "drivers_without_own_level": missing}

    status = pd.read_excel(fp.find_workbook(args.test), sheet_name="TrackStatus")
    phases = neutral_phases(status[status.Round == test_round], test)
    neutral_lap = (test.SC.astype(bool) | test.VSC.astype(bool)).groupby(test.LapNumber).any()

    result = {
        "track": args.track, "location": location, "train_years": args.train, "test_year": args.test, "round": test_round,
        "total_laps": int(started.laps.max()), "pole_s": pole,
        "entries": {d: {"name": e["name"], "number": int(e.number), "grid": int(e.grid),
                        "team": str(test[test.Driver == d].Team.iloc[0])} for d, e in started.iterrows()},
        "did_not_start": sorted(set(entries.index) - set(started.index)),
        "retirements": {d: int(e.laps) for d, e in started.iterrows() if e.status not in ("Finished", "Lapped")
                        and not e.status.startswith("+")},
        "strategies": {d: s for d, s in strategies(test).items() if d in started.index},
        "neutral_laps": [int(n) for n in neutral_lap.index[neutral_lap]], "neutral_phases": phases,
        "forecast": forecast, "insample": insample,
        "pace_choice": {"weight_on_qualifying": weight, "training_error_s_by_weight": weights,
                        "median_level_over_pole_s": over_pole},
        "monte_carlo": {"stop_time_vs_race_median_fisk": [c, loc, scale], "lap_noise_s": lap_noise(races, fit),
                        "start_noise_s": forecast["start"]["sigma"]}}
    for part in (forecast, insample):
        part["levels"] = part["levels"].reindex(started.index).to_dict()
    insample["levels_with_forecast_tyres"] = insample["levels_with_forecast_tyres"].reindex(started.index).to_dict()
    result = rounded(result)
    if not all(np.isfinite(v) for part in ("forecast", "insample") for v in result[part]["levels"].values()):
        raise ValueError("A driver has no pace")
    OUT.mkdir(parents=True, exist_ok=True)
    name = "%s_%d" % (args.track, args.test)
    (OUT / (name + "_inputs.json")).write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    winner = started.time_s[started.position == 1].iloc[0]
    pd.DataFrame({"Abbreviation": started.index, "Position": started.position, "Laps": started.laps,
                  "Status": started.status, "ResultTime_s": [
                      t if p == 1 else round(t - winner, 3) if n == started.laps.max() and t else np.nan
                      for t, p, n in zip(started.time_s, started.position, started.laps)]}
                 ).to_csv(OUT / (name + "_results.csv"), index=False)
    test = test.assign(Neutral=test.SC.astype(bool) | test.VSC.astype(bool))
    test.sort_values(["LapNumber", "Position"])[["Driver", "LapNumber", "LapTime_s", "Position", "Compound", "TyreLife",
                                                 "Stint", "CleanLap", "IsInLap", "IsOutLap", "Neutral"]
                                                ].to_csv(OUT / (name + "_laps.csv"), index=False)
    for label in ("forecast", "insample"):
        part = result[label]
        print("== %s: wear %s, trend %.4f s/lap, free-air laps %s" % (label, part["fit"]["wear_model"], part["fit"]["trend"], part["fit"]["laps"]))
        for compound, t in part["fit"]["tyres"].items():
            print("   %-6s %s" % (compound, t))
        print("   pit in %.2f out %.2f (%s), traffic %s\n   start %s" % (part["pit"]["in"], part["pit"]["out"], part["pit"]["by_year"], part["traffic"], part["start"]))
    print("pace:", result["pace_choice"], "\nretired:", result["retirements"], "did not start:", result["did_not_start"],
          "\nneutral phases:", phases, "laps:", result["neutral_laps"],
          "\nmonte carlo:", result["monte_carlo"])
    gap = pd.DataFrame({"forecast": result["forecast"]["levels"], "real": result["insample"]["levels_with_forecast_tyres"]})
    print("level error (forecast - real): median %+.3f s; pace order error after removing it: MAE %.3f s"
          % ((gap.forecast - gap.real).median(), ((gap.forecast - gap.real) - (gap.forecast - gap.real).median()).abs().mean()))


if __name__ == "__main__":
    main()
