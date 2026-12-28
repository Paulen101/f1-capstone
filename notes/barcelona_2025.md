# Barcelona 2025: second simulator check, with a safety car

Workflow Stage 2, step 5. Same method as `notes/monza_2025.md`: a `forecast` file with values from earlier races only (here
Barcelona 2022 and 2023, 2024 was wet) and an `insample` file with values from the race itself. Every car drives its real
strategy. The safety car ran from lap 54.55 to the end of lap 60 of 66; 14 of the 17 finishers stopped under it.

**Result: safety-car races now run, after correcting how TUM's safety car treats cars far behind. Pit loss carries over
again. Tyre wear is closer than at Monza. The finishing order is still predicted worse than by the starting grid.** One race.

Correction: the first version measured the passing threshold with Monza's DRS value (-0.462 s) while the race file uses
Barcelona's (-0.756 s), which made passing too easy (76 passes simulated instead of 54, 30 real). All numbers below are new.

## TUM's safety car leaves cars a lap behind

TUM puts the safety car at the start line at the moment it is called. Every car that has not crossed the line by then queues a
safety-car lap later and stays up to a lap behind. Here that was everybody more than 44 s behind the leader, lapped or not.

| Cars more than 40 s behind the leader when racing resumed | |
|---|---:|
| Real Barcelona 2025 | 0 of 17 |
| 42 safety-car periods, 2022-2026 | 0.4 % of all cars |
| TUM's simulator, Barcelona 2025 | 11 of 17 (forecast), 13 of 17 (insample) |
| With `integration/safety_car_queue.py` | 0 (forecast), 1 (insample) |

The correction wraps TUM's strategy call and changes no TUM file. Late cars catch the queue at 1.12 times a clean lap, the
lower quartile of 708 such laps in 2022-2026. Races without a safety car are identical to before.

**This also concerned the 2019 results.** All earlier evaluation races used TUM's version. They were re-raced with the correction:
the comparison between policies does not change (`notes/pit_network.md`, round 15).

## Results

| | Order error, 17 finishers | Order error, all 19 |
|---|---:|---:|
| Finish = grid (baseline) | **2.12** | 3.26 |
| forecast, no safety car | 4.00 | 3.58 |
| forecast, TUM's safety car | 3.76 | 3.37 |
| **forecast, corrected safety car** | **3.18** | 2.84 |
| forecast + 2025 pace | 2.35 | 2.11 |
| insample, TUM's safety car | 2.82 | 2.53 |
| **insample, corrected safety car** | 2.47 | 2.21 |

"All 19" includes two retirements that are given to the simulator, so the finishers column is the fair one.

- **Car pace is the main problem here:** with the 2025 pace the error falls from 3.18 to 2.35; with the 2025 tyres to 2.94.
- **Verstappen** finished 10th after a time penalty; the simulator does not know penalties and has him 3rd.
- **Pit loss (green):** 23.1 s simulated, 22.5 s real.
- **Tyre wear per lap:** medium 0.090 from 2022-2023 against 0.058 in 2025 (1.6 times), soft 0.113 against 0.098 (1.2 times).
- **Race time:** 33.0 s too short on average (Monza: 85.7 s too long).
- **Random races:** the real position is inside the simulated 10-90 % range for 53 % of the cars, with both files. 80 % would be
  ideal, so the simulator is much too sure of itself.

## Strategy advice

Best plan without a safety car (nobody can plan for it), one car changed at a time, averaged over 12 random races.
"Cost" is the time lost in the `insample` race by following the `forecast` plan, on new random races.

| Driver | forecast | insample | Real | Cost |
|---|---|---|---|---:|
| PIA | 22-44 | 18-44 | 22-49-55 | -0.7 s |
| LEC | 22-48 | 22-48 | 17-40-55 | 0.0 s |
| RUS | 22-44 | 14-48 | 20-41-55 | -2.6 s |
| HUL | 22-44 | 18-44 | 9-45-56 | 0.2 s |
| SAI | 18-40 | 18-44 | 9-34-55 | 4.0 s |
| BEA | 18-44 | 18-44 | 8-35-54 | 0.0 s |

The real plans contain the extra stop under the safety car. Two stops are best for all six with both files. The first version of
this note said that the forecast wear flips two drivers to three stops at a cost of 16 to 18 s. That came from single simulated
races and the wrong passing threshold, and does not hold.

Stopping under the safety car paid for the 14 drivers who did: 2.6 places on average with 2025 values, 6.3 with forecast values
(each driver alone staying out, all others stopping).

## What this means

1. Tyre wear from earlier years was too high here, but not at every track: see `notes/simulator_check_2025.md`.
2. Use the corrected safety car for all 2022+ runs.

Limits: one race; the last corner was changed between 2022 and 2023, so the 2022 laps come from a slightly different track; sweeps use a
coarse grid (4 laps) for two and three stops; time penalties and team orders are not modelled.

## Reproduce

```sh
.venv-data/Scripts/python data_pipeline/fetch_session_results.py --circuit catalunya --track Catalunya --years 2022 2023 2025
.venv-data/Scripts/python data_pipeline/forecast_inputs.py --track Catalunya --circuit Barcelona --train 2022 2023
.venv-tum/Scripts/python integration/write_new_race_file.py --inputs notes/evidence/race_inputs/Catalunya_2025_inputs.json --variants forecast own_tyres own_pace own_pit own_traffic insample --out integration/output/parameters/Catalunya
.venv-tum/Scripts/python integration/check_new_race.py --race Catalunya_2025 --folder integration/output/parameters/Catalunya --middle MEDIUM --last SOFT --sweep PIA LEC RUS HUL SAI BEA
```
