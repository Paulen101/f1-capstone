"""Checks for the 2022+ race-file writer and its race checks (.venv-tum for the race tests, else they are skipped)."""
import json
from pathlib import Path
import sys
import unittest

from integration.write_new_race_file import (COMPOUNDS, PIRELLI_TO_TUM, STANDSTILL_ADD_S, VARIANTS, ini, race_parameters,
                                             random_event_parameters, read_tum_mcs)
from integration.write_fitted_pars import OUT_DIR, TUM_PARAMETERS, parse_pars

ROOT = Path(__file__).resolve().parents[1]
INPUTS = json.loads((ROOT / "notes/evidence/race_inputs/Monza_2025_inputs.json").read_text(encoding="utf-8"))
TUM = parse_pars((TUM_PARAMETERS / "pars_Monza_2019.ini").read_bytes().decode("utf-8"))
CODES = {name: PIRELLI_TO_TUM[c] for name, c in COMPOUNDS["Monza_2025"].items()}


BARCELONA = json.loads((ROOT / "notes/evidence/race_inputs/Catalunya_2025_inputs.json").read_text(encoding="utf-8"))


def parameters(variant="forecast", inputs=INPUTS, tum=TUM):
    race = "%s_%d" % (inputs["track"], inputs["test_year"])
    codes = {name: PIRELLI_TO_TUM[c] for name, c in COMPOUNDS[race].items()}
    return race_parameters(inputs, tum, VARIANTS[variant], codes)


class WriterTest(unittest.TestCase):
    def test_every_variant_reads_back_as_written(self):
        for variant in VARIANTS:
            pars = parameters(variant)
            self.assertEqual(parse_pars(ini({k.upper(): {k: v} for k, v in pars.items()})), pars)

    def test_all_committed_race_files_match_their_inputs(self):
        for race in COMPOUNDS:
            track = race.split("_")[0]
            inputs = json.loads((ROOT / ("notes/evidence/race_inputs/%s_inputs.json" % race)).read_text(encoding="utf-8"))
            tum = parse_pars((TUM_PARAMETERS / ("pars_%s_2019.ini" % track)).read_bytes().decode("utf-8"))
            for variant in ("forecast", "insample"):
                written = parse_pars((OUT_DIR / ("pars_%s_%s.ini" % (race, variant))).read_bytes().decode("utf-8"))
                self.assertEqual(written, parameters(variant, inputs, tum))
                self.assertGreater(written["track_pars"]["t_pitdrive_inlap"], 0)

    def test_advice_plans_use_the_right_tyres(self):
        from integration.check_strategy_advice import full_plan
        code = {"HARD": "h", "MEDIUM": "m", "SOFT": "s"}
        plan = lambda *laps: [row[:2] for row in full_plan([0, "MEDIUM", 1.0], laps, "MEDIUM", "SOFT", code)]
        self.assertEqual(plan(30), [[0, "m"], [30, "s"]])
        self.assertEqual(plan(20, 40), [[0, "m"], [20, "m"], [40, "s"]])

    def test_lap_time_equals_the_measured_level(self):
        """Lap 1 on a new hard tyre with full fuel must give each driver's measured level."""
        for variant, part in (("forecast", "forecast"), ("insample", "insample")):
            pars = parameters(variant)
            track = pars["track_pars"]
            for driver, own in pars["driver_pars"].items():
                car = pars["car_pars"][own["team"]]
                lap = (track["t_q"] + track["t_gap_racepace"] + car["t_car"] + own["t_driver"]
                       + car["m_fuel"] * track["t_lap_sens_mass"])
                self.assertAlmostEqual(lap, INPUTS[part]["levels"][driver], delta=0.004)

    def test_pit_loss_adds_up_to_the_measured_one(self):
        track = parameters()["track_pars"]
        total = (track["t_pitdrive_inlap"] + track["t_pitdrive_outlap"] + track["t_pit_tirechange_min"] + STANDSTILL_ADD_S
                 + TUM["tireset_pars"]["HAM"]["t_add_coldtires"])
        pit = INPUTS["forecast"]["pit"]
        self.assertAlmostEqual(total, pit["in"] + pit["out"], delta=0.003)

    def test_forecast_uses_nothing_measured_on_the_race(self):
        changed = json.loads(json.dumps(INPUTS))
        changed["insample"] = None
        self.assertEqual(parameters("forecast", changed), parameters("forecast"))

    def test_pit_lane_start_goes_behind_the_grid(self):
        changed = json.loads(json.dumps(INPUTS))
        changed["entries"]["VER"]["grid"] = 0
        drivers = parameters("forecast", changed)["driver_pars"]
        self.assertEqual(max(drivers, key=lambda d: drivers[d]["p_grid"]), "VER")

    def test_safety_car_phases_are_written(self):
        phases = parameters(inputs=BARCELONA)["event_pars"]["fcy_data"]["phases"]
        self.assertEqual(phases, [[54.55, 59.879, "SC", None, None]])
        with self.assertRaises(ValueError):
            parameters(inputs=dict(BARCELONA, neutral_phases=[]))       # laps without a phase

    def test_four_stops_are_kept_in_the_real_strategy_only(self):
        vse = parameters(inputs=BARCELONA)["vse_pars"]
        self.assertEqual(len(vse["real_strategy"]["VER"]), 5)
        self.assertLessEqual(max(map(len, vse["base_strategy"].values())), 4)

    def test_fuel_lasts_the_race(self):
        for car in parameters()["car_pars"].values():
            self.assertGreaterEqual(car["m_fuel"], car["b_fuel_perlap"] * INPUTS["total_laps"])

    def test_random_stop_time_keeps_the_median(self):
        mcs = random_event_parameters(INPUTS, read_tum_mcs((TUM_PARAMETERS / "pars_mcs.ini").read_text(encoding="utf-8")))
        for c, loc, scale in mcs["ALL_SEASONS"]["t_pit_var_fisk_pars"].values():
            self.assertAlmostEqual(loc + scale, STANDSTILL_ADD_S, delta=0.002)


@unittest.skipUnless(sys.version_info[:2] == (3, 8), "needs .venv-tum")
class RaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from integration.check_new_race import simulate
        cls.source = OUT_DIR / "pars_Monza_2025_forecast.ini"
        cls.race = simulate(cls.source)

    def test_cars_drive_the_real_strategies(self):
        for driver in self.race.drivers_list:
            if driver.initials in INPUTS["retirements"]:
                continue
            real = [[lap, CODES[c], age, 0.0] for lap, c, age in INPUTS["strategies"][driver.initials]]
            self.assertEqual([list(row) for row in driver.strategy_info], real)      # tyre ages included

    def test_retired_car_is_last_and_stops_in_the_right_lap(self):
        for i, driver in enumerate(self.race.drivers_list):
            if driver.initials in INPUTS["retirements"]:
                self.assertFalse(self.race.bool_driving[-1, i])
                self.assertEqual(int(self.race.progress[i]), INPUTS["retirements"][driver.initials])

    def test_being_lapped_is_not_a_gain(self):
        from integration.check_new_race import full_distance_time
        order = sorted((i for i, d in enumerate(self.race.drivers_list) if d.initials not in INPUTS["retirements"]),
                       key=lambda i: self.race.positions[-1, i])
        times = [full_distance_time(self.race, i) for i in order]
        self.assertEqual(times, sorted(times))


@unittest.skipUnless(sys.version_info[:2] == (3, 8), "needs .venv-tum")
class SafetyCarTest(unittest.TestCase):
    @staticmethod
    def race(name="Catalunya", **options):
        from integration.check_new_race import simulate
        return simulate(OUT_DIR / ("pars_%s_2025_forecast.ini" % name), **options)

    @staticmethod
    def far_behind(race, lap=60):
        import numpy as np
        times = race.racetimes[lap][race.bool_driving[lap]]
        return int(np.sum(times > times.min() + 40))

    def test_field_closes_up(self):
        self.assertEqual(self.far_behind(self.race()), 0)
        self.assertGreater(self.far_behind(self.race(close_up=False)), 5)      # TUM's own safety car

    def test_nothing_changes_before_the_safety_car(self):
        import numpy as np
        ours, tum = self.race(), self.race(close_up=False)
        np.testing.assert_array_equal(ours.laptimes[:55], tum.laptimes[:55])
        self.assertGreater(np.nanmax(np.abs(ours.laptimes[55:] - tum.laptimes[55:])), 1.0)

    def test_race_without_safety_car_is_identical(self):
        import numpy as np
        ours, tum = self.race("Monza"), self.race("Monza", close_up=False)
        np.testing.assert_array_equal(ours.racetimes, tum.racetimes)

    def test_order_and_times_agree_and_no_lap_is_too_fast(self):
        import numpy as np
        race = self.race()
        fastest_green = np.nanmin(race.laptimes[2:55])
        for lap in range(55, 67):
            running = [i for i in range(race.no_drivers) if race.bool_driving[lap, i] and race.progress[i] >= lap]
            times = [race.racetimes[lap, i] for i in sorted(running, key=lambda i: race.positions[lap, i])]
            self.assertEqual(times, sorted(times))
            self.assertGreaterEqual(min(race.laptimes[lap, i] for i in running), fastest_green - 1.5)

    def test_random_races_with_a_safety_car_are_valid(self):
        for seed in range(1, 6):
            self.assertEqual(self.far_behind(self.race(seed=seed)) <= 1, True)


if __name__ == "__main__":
    unittest.main()
