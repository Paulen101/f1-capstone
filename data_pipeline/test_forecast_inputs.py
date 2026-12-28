"""Checks for the inputs of 2022+ races (.venv-data)."""
import unittest

import numpy as np
import pandas as pd

from data_pipeline.fetch_session_results import seconds
from data_pipeline.forecast_inputs import (complete_tyres, fill_first_lap, limit_change_s, neutral_phases, pace_guess,
                                           qualifying_gap, strategies, tum_drs)


class ForecastInputsTest(unittest.TestCase):
    def test_qualifying_time_in_seconds(self):
        self.assertEqual(seconds("1:18.792"), 78.792)
        self.assertIsNone(seconds(None))

    def test_qualifying_gap_compares_within_the_last_part_reached(self):
        entries = pd.DataFrame({"qualifying_s": [[80.0, 79.0, 78.0], [80.5, 79.5, 78.2], [80.4, None, None]]}, index=list("ABC"))
        gap = qualifying_gap(entries)
        self.assertAlmostEqual(gap.A, 0.0)
        self.assertAlmostEqual(gap.B, 0.2)
        self.assertAlmostEqual(gap.C, 0.4)

    def test_driver_without_earlier_races_gets_the_qualifying_gap(self):
        entries = pd.DataFrame({"qualifying_s": [[80.0, None, None], [81.0, None, None], [82.0, None, None]]}, index=list("ABC"))
        guess = pace_guess(entries, pd.Series({"A": -1.0, "B": 0.0}), 100.0, 0.25)
        self.assertAlmostEqual(guess.C, 1.0)
        self.assertAlmostEqual(guess.A, 0.25 * -1.0 + 0.75 * -1.0)

    def test_first_lap_is_filled_from_the_official_race_time(self):
        rows = [{"Driver": d, "LapNumber": n, "LapTime_s": np.nan if n == 1 else 80.0, "LapStartTime_s": 0.0 if n == 1 else 1.0,
                 "LapEndTime_s": first + 0.2} for d, first in (("A", 90.0), ("B", 91.0), ("C", 92.0)) for n in (1, 2)]
        filled = fill_first_lap(pd.DataFrame(rows), pd.Series({"A": 170.0, "B": 171.0, "C": 177.0}))   # C: 5 s penalty
        self.assertTrue(np.allclose(filled.LapTime_s[filled.LapNumber == 1], [90.0, 91.0, 92.0]))

    def test_strategy_is_in_lap_compound_and_age_of_the_new_tyre(self):
        race = pd.DataFrame({"Driver": "A", "LapNumber": [1, 2, 3, 4], "Stint": [1, 1, 2, 2],
                             "Compound": ["MEDIUM"] * 2 + ["HARD"] * 2, "TyreLife": [3, 4, 1, 2]})
        self.assertEqual(strategies(race), {"A": [[0, "MEDIUM", 2], [2, "HARD", 0]]})

    def test_safety_car_phase_in_laps_of_the_leader(self):
        race = pd.DataFrame([{"Driver": d, "LapNumber": n, "LapStartTime_s": 1000.0 + 100 * (n - 1) + late,
                              "LapEndTime_s": 1000.0 + 100 * n + late} for d, late in (("A", 0), ("B", 30)) for n in range(1, 11)])
        race.loc[race.LapNumber == 1, "LapStartTime_s"] = 1000.0
        status = lambda *rows: pd.DataFrame(rows, columns=["SessionTime_s", "Status"])
        self.assertEqual(neutral_phases(status((0, 1), (1250, 4), (1500, 1), (1720, 6), (1790, 7), (1800, 1)), race),
                         [[2.5, 5.0, "SC"], [7.2, 8.0, "VSC"]])
        self.assertEqual(neutral_phases(status((10, 4), (900, 1), (1100, 2)), race), [])      # before the start; yellow
        self.assertEqual(neutral_phases(status((1950, 4)), race), [[9.5, 10.0, "SC"]])         # until the flag
        with self.assertRaises(ValueError):
            neutral_phases(status((1300, 5)), race)

    def test_pit_lane_speed_limit_change(self):
        self.assertAlmostEqual(limit_change_s("Singapore", 2025), 6.0)       # 400 m: 24 s at 60 km/h, 18 s at 80 km/h
        self.assertEqual(limit_change_s("Monza", 2025), 0.0)

    def test_each_track_is_measured_with_the_drs_value_its_race_file_uses(self):
        values = {t: tum_drs(t)[0]["t_drseffect"] for t in ("Monza", "Catalunya", "Singapore", "Austin")}
        self.assertEqual(values, {"Monza": -0.462, "Catalunya": -0.756, "Singapore": -0.917, "Austin": -0.49})

    def test_missing_compound_takes_the_training_step(self):
        fit = {"tyres": {"HARD": {"k0": 0.0, "k1": 0.01}, "MEDIUM": {"k0": -0.1, "k1": 0.02}}}
        train = {"HARD": {"k0": 0.0, "k1": 0.05}, "MEDIUM": {"k0": -0.3, "k1": 0.06}, "SOFT": {"k0": -0.7, "k1": 0.08}}
        soft = complete_tyres(fit, train)["SOFT"]
        self.assertAlmostEqual(soft["k0"], -0.5)
        self.assertAlmostEqual(soft["k1"], 0.04)


if __name__ == "__main__":
    unittest.main()
