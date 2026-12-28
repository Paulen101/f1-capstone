"""Write a complete race file for a season TUM has no file for (any Python 3.8+, no packages).

    write_new_race_file.py --inputs notes/evidence/race_inputs/Monza_2025_inputs.json

write_fitted_pars.py changes values in a TUM file of the same race. A 2022+ race has none, so drivers, teams, tyres,
strategies and events are written from the measured inputs (data_pipeline/forecast_inputs.py), and only values our
data cannot give are taken from TUM's 2019 file of the same track. Those are listed in the manifest.

Output in integration/parameters/: pars_<Track>_<year>_<variant>.ini with a manifest each, and
pars_mcs_<Track>_<year>.ini (TUM's random-event file has no season after 2019). Variants swap one group of values at a time from the forecast to
the values measured on the race itself, to show which carried-over value costs what (VARIANTS).
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from integration.write_fitted_pars import OUT_DIR, TUM_PARAMETERS, parse_pars  # noqa: E402

GROUPS = ("tyres", "pace", "pit", "traffic", "start")
VARIANTS = {"forecast": (), "own_tyres": ("tyres",), "own_pace": ("pace",), "own_pit": ("pit",),
            "own_traffic": ("traffic", "start"), "insample": GROUPS}
# Pirelli C1-C5 in TUM's names, as in its 2019 files (Monza 2019: C2, C3, C4 = A3, A4, A6).
PIRELLI_TO_TUM = {"C1": "A2", "C2": "A3", "C3": "A4", "C4": "A6", "C5": "A7"}
COMPOUNDS = {"Monza_2025": {"HARD": "C3", "MEDIUM": "C4", "SOFT": "C5"},
             "Catalunya_2025": {"HARD": "C1", "MEDIUM": "C2", "SOFT": "C3"},
             "Singapore_2025": {"HARD": "C3", "MEDIUM": "C4", "SOFT": "C5"},
             "Austin_2025": {"HARD": "C1", "MEDIUM": "C3", "SOFT": "C4"}}      # 2022-2024: C2, C3, C4
# TUM draws the stop time as minimum + random part and rejects draws above 3 times the mean random part. With a small
# mean that would cut off real slow stops, so 4 s (TUM accepts below 5) of the pit-lane time is moved into this part (the sum is unchanged).
STANDSTILL_ADD_S = 4.0
TUM_MAX_STOPS = 3                   # in the base strategy only; the real strategies are kept in full
FUEL_KG = 110.0                     # the race fuel limit, unchanged since 2019
EQUAL_TOP_SPEED = 340.0             # no qualifying speeds in our data: equal, so TUM's top-speed term is zero
FROM_TUM = {"race_pars": ("min_t_dist_sc", "use_drs", "drs_window", "drs_allow_lap", "drs_sc_delay"),
            "track_pars": ("t_pit_tirechange_min", "pits_aft_finishline", "t_gap_overtake_vel", "t_drseffect",
                           "mult_t_lap_sc", "mult_t_lap_fcy")}


def team_key(name: str) -> str:
    return "".join(ch for ch in name if ch.isalnum())


def tyre_block(fit: dict, codes: dict, tum: dict) -> dict:
    quad = fit["wear_model"] == "quad"
    block = {"tire_deg_model": "quad" if quad else "lin",
             **{k: tum[k] for k in ("mult_tiredeg_sc", "mult_tiredeg_fcy", "t_add_coldtires")}}
    for name, code in codes.items():
        tyre = fit["tyres"][name]
        block[code] = {"k_0": round(tyre["k0"], 4) + 0.0, "k_1_lin": round(tyre["k1"], 4)}
        if quad:
            block[code].update(k_1_quad=round(tyre["k1"], 4), k_2_quad=round(tyre.get("k2", 0.0), 6))
    return block


def race_parameters(inputs: dict, tum: dict, own: tuple, codes: dict) -> dict:
    """All sections of the race file. `own` names the groups taken from the race itself."""
    if set(own) - set(GROUPS):
        raise ValueError("Unknown groups: %s" % (set(own) - set(GROUPS)))
    part = {g: inputs["insample" if g in own else "forecast"] for g in GROUPS}
    levels = part["pace"]["levels"]
    if "pace" in own and "tyres" not in own:
        levels = inputs["insample"]["levels_with_forecast_tyres"]      # pace depends on the tyre values it is measured with
    fit, pit, traffic, start = part["tyres"]["fit"], part["pit"]["pit"], part["traffic"]["traffic"], part["start"]["start"]
    entries, laps = inputs["entries"], inputs["total_laps"]
    burn = math.floor(FUEL_KG / laps * 1000) / 1000           # full tank, never dry before the flag
    sensitivity = round(fit["trend"] / burn, 5)
    tum_tyres = next(iter(tum["tireset_pars"].values()))
    kept = {section: {k: tum[section][k] for k in keys} for section, keys in FROM_TUM.items()}
    still = kept["track_pars"]["t_pit_tirechange_min"] + STANDSTILL_ADD_S + tum_tyres["t_add_coldtires"]
    drive = {"": (pit["in"], pit["out"])}
    for name in ("fcy", "sc"):
        drive["_" + name] = (pit["in"] + pit["shift_" + name][0], pit["out"] + pit["shift_" + name][1])
    track = {"name": inputs["track"], "t_q": inputs["pole_s"],
             "t_gap_racepace": round(min(levels.values()) - inputs["pole_s"] - FUEL_KG * sensitivity, 3),
             "t_lap_sens_mass": sensitivity, **kept["track_pars"],
             "t_loss_pergridpos": round(start["t_loss_pergridpos"], 3), "t_loss_firstlap": round(start["t_loss_firstlap"], 3),
             "t_gap_overtake": round(traffic["t_gap_overtake"], 3)}
    for suffix, (inlap, outlap) in drive.items():
        track["t_pitdrive_inlap" + suffix] = round(inlap, 3)
        track["t_pitdrive_outlap" + suffix] = round(outlap - still, 3)
        # green: positive. Neutralised laps are slow anyway, so there a short pit entry may gain time (TUM's own limits).
        if inlap <= (-15.0 if suffix else 0.0) or outlap - still <= (-5.0 if suffix else 0.0):
            raise ValueError("Unreasonable pit drive times: %s" % track)
    best = min(levels.values())
    cars, drivers = {}, {}
    for team in sorted({e["team"] for e in entries.values()}):
        team_best = min(levels[d] for d, e in entries.items() if e["team"] == team)
        cars[team_key(team)] = {
            "drivetype": "combustion", "manufacturer": team_key(team), "t_car": round(team_best - best, 3),
            "m_fuel": FUEL_KG, "b_fuel_perlap": burn, "energy": None, "energy_perlap": None,
            "mult_consumption_sc": 0.25, "mult_consumption_fcy": 0.5, "auto_consumption_adjust": True,
            "t_pit_tirechange_add": STANDSTILL_ADD_S, "t_pit_refuel_perkg": None, "t_pit_charge_perkwh": None,
            "color": "#808080"}
        for driver, entry in entries.items():
            if entry["team"] == team:
                drivers[driver] = {"team": team_key(team), "t_driver": round(levels[driver] - team_best, 3)}
    strategy = {d: [[lap, codes[c], age, 0.0] for lap, c, age in s] for d, s in inputs["strategies"].items()}
    if set(strategy) != set(entries):
        raise ValueError("Strategies and entries differ: %s" % (set(strategy) ^ set(entries)))
    back = max(e["grid"] for e in entries.values())
    grid = {}
    for driver in sorted(entries, key=lambda d: (entries[d]["grid"] == 0, entries[d]["grid"])):
        grid[driver] = entries[driver]["grid"] or back + 1    # 0 is a pit-lane start: behind everybody
        back = max(back, grid[driver])
    if len(set(grid.values())) != len(grid):
        raise ValueError("Two drivers share a grid place")
    driver_pars = {d: {"carno": entries[d]["number"], "name": entries[d]["name"], "initials": d, "team": drivers[d]["team"],
                       "t_driver": drivers[d]["t_driver"], "strategy_info": strategy[d], "p_grid": grid[d],
                       "t_teamorder": 0.0, "vel_max": EQUAL_TOP_SPEED} for d in entries}
    dry = [codes[c] for c in ("HARD", "MEDIUM", "SOFT")]
    if bool(inputs["neutral_laps"]) != bool(inputs["neutral_phases"]):
        raise ValueError("Safety-car laps and phases disagree")
    return {
        "race_pars": {"season": inputs["test_year"], "tot_no_laps": laps, "min_t_dist": round(traffic["min_t_dist"], 3),
                      "t_duel": round(traffic["t_duel"], 3), "t_overtake_loser": round(traffic["t_overtake_loser"], 3),
                      **kept["race_pars"], "participants": list(entries)},
        "track_pars": track, "car_pars": cars,
        "tireset_pars": {d: tyre_block(fit, codes, tum_tyres) for d in entries},
        "driver_pars": driver_pars,
        "monte_carlo_pars": {"min_dist_sc": 1.5, "min_dist_vsc": 1.5, "ref_driver": min(levels, key=levels.get)},
        "event_pars": {"fcy_data": {"phases": [[start, end, kind, None, None] for start, end, kind in inputs["neutral_phases"]],
                                    "domain": "progress"},
                       # retired after completing `laps` laps: half-way round the next one
                       "retire_data": {"retirements": [[d, n + 0.5] for d, n in inputs["retirements"].items()],
                                       "domain": "progress"}},
        # The real strategy also stands in for TUM's free-track base strategy, which we do not compute. Only TUM's
        # networks read it, and TUM rejects a race in which it has more than 3 stops.
        "vse_pars": {"available_compounds": dry + ["I", "W"], "param_dry_compounds": dry,
                     "location_cat": tum["vse_pars"]["location_cat"], "base_strategy": {d: s[:1 + TUM_MAX_STOPS] for d, s in strategy.items()}, "real_strategy": strategy,
                     "vse_type": {d: "realstrategy" for d in entries}}}


def random_event_parameters(inputs: dict, tum_mcs: dict) -> dict:
    """TUM's random-event file for the new season. Stop time, lap and start scatter are measured; accident and failure
    probabilities are TUM's 2019 averages and safety-car probabilities are TUM's, because our data has no usable causes."""
    entries, mc = inputs["entries"], inputs["monte_carlo"]
    mean = lambda values: round(sum(values) / len(values), 3)
    c, loc, scale = mc["stop_time_vs_race_median_fisk"]
    # measured relative to the race median, so its own median (loc + scale) is moved onto STANDSTILL_ADD_S
    fisk = [round(c, 3), round(STANDSTILL_ADD_S - scale, 3), round(scale, 3)]
    teams = sorted({team_key(e["team"]) for e in entries.values()})
    names = [e["name"] for e in entries.values()]
    return {"SEASON_%d" % inputs["test_year"]: {"p_accident": dict.fromkeys(names, mean(tum_mcs["p_accident"].values())),
                                               "p_failure": dict.fromkeys(teams, mean(tum_mcs["p_failure"].values()))},
            "ALL_SEASONS": {"p_fcy_phases": tum_mcs["p_fcy_phases"], "t_pit_var_fisk_pars": dict.fromkeys(teams, fisk),
                            "t_lap_var_sigma": {"unknown": round(mc["lap_noise_s"], 3)},
                            "t_startperf": {"unknown": {"mean": 0.0, "sigma": round(mc["start_noise_s"], 3)}}}}


def read_tum_mcs(text: str, season: int = 2019) -> dict:
    import configparser
    parser = configparser.ConfigParser()
    parser.read_string(text)
    return {**{k: json.loads(v) for k, v in parser.items("ALL_SEASONS")},
            **{k: json.loads(v) for k, v in parser.items("SEASON_%d" % season)}}


def ini(sections: dict) -> str:
    """configparser needs every continued line indented."""
    lines = ["# encoding UTF-8", "# Written by integration/write_new_race_file.py. Do not edit by hand.", ""]
    for section, options in sections.items():
        lines.append("[%s]" % section)
        for key, value in options.items():
            lines += ["%s = %s" % (key, json.dumps(value, indent=1, ensure_ascii=False).replace("\n", "\n    ")), ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=["forecast", "insample"])
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="folder; default integration/parameters")
    args = parser.parse_args()
    inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    race = "%s_%d" % (inputs["track"], inputs["test_year"])
    source = TUM_PARAMETERS / ("pars_%s_2019.ini" % inputs["track"])
    tum = parse_pars(source.read_bytes().decode("utf-8"))
    codes = {name: PIRELLI_TO_TUM[c] for name, c in COMPOUNDS[race].items()}
    args.out.mkdir(parents=True, exist_ok=True)
    mcs_file = args.out / ("pars_mcs_%s.ini" % race)
    mcs = random_event_parameters(inputs, read_tum_mcs((TUM_PARAMETERS / "pars_mcs.ini").read_text(encoding="utf-8")))
    mcs_file.write_bytes(ini(mcs).encode("utf-8"))
    for variant in args.variants:
        pars = race_parameters(inputs, tum, VARIANTS[variant], codes)
        text = ini({key.upper(): {key: value} for key, value in pars.items()})
        if parse_pars(text) != pars:
            raise AssertionError("The file does not read back as written")
        out = args.out / ("pars_%s_%s.ini" % (race, variant))
        out.write_bytes(text.encode("utf-8"))
        sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        out.with_suffix(".manifest.json").write_text(json.dumps({
            "race_file": out.name, "sha256": sha(out), "variant": variant,
            "measured_on_the_race_itself": list(VARIANTS[variant]), "training_years": inputs["train_years"],
            "inputs": args.inputs.as_posix(), "inputs_sha256": sha(args.inputs),
            "random_event_file": mcs_file.name, "compounds": COMPOUNDS[race],
            "kept_from_tum": {"file": source.name, "sha256": sha(source), **{k: list(v) for k, v in FROM_TUM.items()},
                              "tireset_pars": ["mult_tiredeg_sc", "mult_tiredeg_fcy", "t_add_coldtires"],
                              "vse_pars": ["location_cat"], "random_events": ["p_accident", "p_failure", "p_fcy_phases"]},
            "assumed": {"m_fuel": FUEL_KG, "vel_max": "equal for all cars", "t_pit_tirechange_add": STANDSTILL_ADD_S}},
            indent=2) + "\n", encoding="utf-8")
        print("Wrote %s" % out)


if __name__ == "__main__":
    main()
