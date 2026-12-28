# Simulator check on four 2025 races

Workflow Stage 2, step 5: Monza, Barcelona, Singapore and Austin 2025. `forecast` uses values from earlier races only,
`insample` the values of the race itself (the answer key). Every car drives its real strategy. Details and method:
`notes/monza_2025.md`, `notes/barcelona_2025.md`.

**Result: good enough to compare pit plans, not good enough to predict finishing positions.** The forecast values gave the right
number of stops for 23 of 24 drivers tested, and the forecast plan cost 0.4 s in the median (mean 2.2 s). The finishing order
is predicted better than by the starting grid only at Monza.

## The four races

| | Monza | Barcelona | Singapore | Austin |
|---|---:|---:|---:|---:|
| Earlier races used | 2022-24 | 2022-23 | 2023-24 | 2022-24 |
| Neutralised laps | none | safety car | none | virtual safety car |
| Order error of finishers: grid | 2.11 | 2.12 | 2.30 | 2.32 |
| Order error of finishers: **forecast** | **1.78** | 3.18 | 2.90 | 3.26 |
| ... with 2025 pace | 2.00 | 2.35 | 3.10 | 1.79 |
| ... with 2025 tyres | 2.11 | 2.94 | 2.20 | 3.37 |
| ... insample | 1.89 | 2.47 | 3.20 | 1.68 |
| Pit loss simulated / real | 25.4 / 25.4 s | 23.1 / 22.5 s | 23.8 / 23.7 s | 20.8 / 21.3 s |
| Mean race-time error (+ = too slow) | +85.7 s | -33.0 s | +27.7 s | +13.4 s |
| Real place inside the simulated 10-90 % range (ideal 80 %) | 68 % | 53 % | 45 % | 50 % |

- **Pit loss carries over** at all four tracks. Singapore needed one correction that was known before the race: the pit-lane
  limit rose from 60 to 80 km/h, which saves 6.0 s over 400 m. Without it the forecast would have been about 29.6 s.
- **Car pace** is the main cause of the order error at Barcelona and Austin, not at Monza and Singapore.
- **Singapore stays poor even with the 2025 values** (3.20 places), so there the limit is the simulator, not the inputs.
- **The simulator is too sure of itself** at every track.

## Tyre wear: no single rule

Time lost to wear over a stint, forecast divided by 2025 (1 = right):

| | Hard | Medium | Soft |
|---|---:|---:|---:|
| Monza | 4.1 | 2.2 | not measured |
| Barcelona | not measured | 1.6 | 1.2 |
| Austin | not measured | 1.4 | 1.7 (guessed) |
| Singapore, curved wear as chosen, 15 / 25 / 35 laps | 0.3 / 0.4 / 0.6 | 0.3 / 0.6 / 0.8 | 0.3 / 0.5 / 0.7 |
| Singapore, straight-line wear, 35 laps | 1.1 | 1.1 | 1.0 |

Too high at three tracks, too low at Singapore. There the cause is the curve: quadratic wear won the cross-validation by 0.016 s,
but 2024 alone prefers a straight line, and with a straight line the old values are almost exactly right. So the earlier
conclusion "past wear is too high" does not hold everywhere, and small cross-validation gains should not decide the shape.

Austin's soft tyre was hardly raced in 2022-2024 but was the main second tyre in 2025. Its forecast is the median
medium-to-soft step of 10 races at other tracks. Its hard tyre was C1 in 2025 and C2 before; only three cars used it.

## What does planning with old data cost?

Six drivers per track, one changed at a time, everybody else on the real strategy, no safety car. Both plans are chosen and
compared as averages over 12 random races, with new random races for the comparison (`integration/check_strategy_advice.py`).

| | Mean cost | Largest cost | Places lost | Right number of stops |
|---|---:|---|---:|---:|
| Monza | 0.9 s | SAI 2.3 s | 0.2 | 6 of 6 |
| Barcelona | 0.2 s | SAI 4.0 s | 0.2 | 6 of 6 |
| Austin | 1.8 s | LEC 10.2 s | 0.2 | 5 of 6 |
| Singapore | 5.9 s | NOR 20.1 s | 0.9 | 6 of 6 |

Five of 24 drivers lose 4 s or more. Two are clear (Norris 20.1 +- 2.1 s, Leclerc at Austin 10.2 +- 0.8 s), the others are within
about 1 to 3 standard errors. This replaces the single-race costs of the first Monza and Barcelona versions: moving a stop by
one lap changed the time of a single race by up to 39 s, only because of who the car came out behind.

**What this does not show:** the cost is measured inside the simulator with the 2025 values, so it assumes the simulator is right.
It does not show that the plan would have won time in the real race. One-stop laps were tested in steps of three.

## Corrections made on the way

1. The passing threshold was measured with Monza's DRS value for every track. Barcelona is re-run; Monza did not change.
2. The traffic measurement ignored the quadratic part of wear. Fixed in `data_pipeline/fit_traffic.py`. **This also concerns three
   committed 2019 fits.** Recomputed: Monza and Barcelona 2019 stay within about one standard error; Suzuka's `t_duel` falls from
   0.33 to 0.05 s (SE 0.08). The committed 2019 files are not changed.

## Next

1. Labels for 2022+: vary wear in both directions, roughly 0.3 to 4 times the fitted value at the extremes, and vary the curve shape.
2. ~~Re-check the 2019 results with the corrected safety car and Suzuka values~~ done: conclusions hold (`notes/pit_network.md`, round 15).

## Reproduce (Singapore; Austin: `--circuit americas`, `--train 2022 2023 2024`, `--middle MEDIUM --last SOFT --sweep-laps 10 46`)

```sh
.venv-data/Scripts/python data_pipeline/fetch_session_results.py --circuit marina_bay --track Singapore --years 2023 2024 2025
.venv-data/Scripts/python data_pipeline/forecast_inputs.py --track Singapore --circuit Singapore --train 2023 2024
.venv-tum/Scripts/python integration/write_new_race_file.py --inputs notes/evidence/race_inputs/Singapore_2025_inputs.json --variants forecast own_tyres own_pace own_pit own_traffic insample --out integration/output/parameters/Singapore
.venv-tum/Scripts/python integration/check_new_race.py --race Singapore_2025 --folder integration/output/parameters/Singapore --middle HARD --last HARD --sweep-laps 12 50 --sweep RUS VER NOR LEC ALO SAI
.venv-tum/Scripts/python integration/check_strategy_advice.py --race Singapore_2025 --folder integration/output/parameters/Singapore --middle HARD --last HARD
```

Do not run two tracks at the same time: the simulations then ran out of memory on a 32 GB laptop.

Sources: tyre compounds from formula1.com and press.pirelli.com; pit-lane limit from speedcafe.com and Wikipedia.
