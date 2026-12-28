# Monza 2025: first simulator check on a 2022+ race

Workflow Stage 2, step 5. Question: does TUM's simulator reproduce a race of the new era when its values come only from
earlier races? Monza 2025 was chosen as the simplest case: no safety car, about one stop per car, three dry earlier races.

**Result: the race runs and pit loss carries over, finishing order is only a little better than the grid, and tyre wear
does not carry over.** This is one race, so differences of a few tenths of a place between rows mean nothing.

## How the file was made

| Value | Source for the `forecast` file |
|---|---|
| Tyre wear, compound offsets, fuel trend | one fit over the free-air laps of Monza 2022-2024 |
| Pit loss | field-relative green stops at Monza 2022-2024 |
| Traffic (duel, passing) and start losses | Monza 2022-2024 |
| Car and driver pace | 25 % the 2025 qualifying gap, 75 % race pace in the 2025 dry races before Monza. The mix was chosen on 2022-2024 |
| Lap-time level | 2025 pole + the mean gap between pole and race level in 2022-2024 |
| Grid, real strategies, retirement | the 2025 race: validation replays what the teams did |
| DRS effect, minimum stop time, cold tyres, SC values | TUM's Monza 2019 file (listed in the manifest) |

The `insample` file has the same values measured on the 2025 race itself. It is not a prediction. It shows how close the
simulator gets with the right numbers.

The 2025 workbook has no grid, no race times and no lap 1 times. Grid, qualifying and results come from the public Jolpica
API; lap 1 is the recorded start and end of the lap, minus a constant 0.219 s that makes the laps add up to the official time.

## Results

All cars drive their real strategy. "Finishers" leaves out Alonso, whose retirement is given to the simulator. Hulkenberg
did not start and is not in the race.

| | Order error, all 19 | Order error, 18 finishers | Race time error | Lap error, average offset removed | Wear error per lap of a stint |
|---|---:|---:|---:|---:|---:|
| Finish = grid (baseline) | 2.63 | 2.11 | | | |
| **forecast** | 1.68 | 1.78 | 85.7 s | 0.55 s | +0.051 s |
| forecast + 2025 tyres | 2.00 | 2.11 | 48.3 s | 0.33 s | +0.008 s |
| forecast + 2025 pace | 1.89 | 2.00 | 15.5 s | 0.59 s | +0.053 s |
| insample | 1.79 | 1.89 | 10.4 s | 0.32 s | +0.010 s |

- **Pit loss is right:** 25.43 s simulated against 25.42 s real, with the same formula on both sides.
- **Order:** the same range as our fitted 2019 races (1.0 to 2.3 places). Even the 2025 values do not improve it, so what is
  left comes from things the file does not know (penalties, slow stops, team orders) and from the simulator itself.
- **Tyre wear is far too high:** 0.053 s per lap from 2022-2024, against 0.013 (hard) and 0.024 (medium) in 2025.
- **The race was much faster than expected:** about 1.7 s per lap. This is the same for all cars, so it matters little for
  strategy, but absolute race times from a forecast file cannot be trusted.
- **Random races** (200, no safety cars): the real position lies in the simulated 10-90 % range for 68 % of the cars with
  forecast values and 79 % with 2025 values. 80 % would be ideal, so the forecast is somewhat too sure of itself.

## Does the tyre error change the strategy advice?

Best plan, one car changed at a time, everybody else on the real strategy, averaged over 12 random races. "Cost" is the time
lost in the `insample` race by following the `forecast` plan, on new random races.

| Driver | forecast | insample | Real | Cost |
|---|---:|---:|---:|---:|
| VER | 26 | 23 | 37 | 0.8 s |
| LEC | 26 | 20 | 33 | 0.6 s |
| RUS | 29 | 26 | 27 | -0.1 s |
| SAI | 29 | 20 | 30 | 2.3 s |
| ALB | 29 | 32 | 41 | 0.5 s |
| BEA | 29 | 17 | 18 | 1.5 s |

One stop beats two for all six drivers with both files. The stop lap moves by up to 12 laps, but the curves are flat, so it costs
0.9 s on average. The first version of this note gave 4 to 6 s for the midfield; that came from single simulated races.

## What this means

1. Do not generate labels from one fixed set of 2022-2024 tyre values. The earlier robust training used ±30 % wear; here the
   wear was 2 to 4 times too high, far outside that range.
2. The same check on Barcelona 2025 (more wear, two to three stops, a safety car) is in `notes/barcelona_2025.md`.

Limits: one race; wear and fuel trend are partly mixed up in a one-stop race, so the net trend within a stint is more certain
than either value alone; soft tyres have little data.

## Reproduce

```sh
.venv-data/Scripts/python data_pipeline/fetch_session_results.py
.venv-data/Scripts/python data_pipeline/forecast_inputs.py
.venv-tum/Scripts/python integration/write_new_race_file.py --inputs notes/evidence/race_inputs/Monza_2025_inputs.json --variants forecast own_tyres own_pace own_pit own_traffic insample --out integration/output/parameters/Monza
.venv-tum/Scripts/python integration/check_new_race.py --folder integration/output/parameters/Monza
```

Needs the outputs of notebooks 1 and 2_4. Evidence: `notes/evidence/race_inputs/` and `notes/evidence/session_results/`.
