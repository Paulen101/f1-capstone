# Pit-timing network (methodology step 6)

Status: first network trained and raced in the simulator, with TUM's compound choice; round 2 (labels that value waiting) and round 3 (two stops, Austin) and round 4 (one two-stop network for all four tracks) round 5 (lap and compound together) round 6 (v4's timing with a compound head: the best policy so far) and round 7 (safety-car headroom: not worth training) and round 8 (Barcelona as a fifth track: v6 + compound head is now the best policy on five tracks) done, 2026-11-18; round 9 (eight tracks: robust v9 level with TUM's VSE under tyre uncertainty, still no transfer to hidden tracks) and round 10 (reacting rivals: every policy loses about 0.1 places to TUM's VSE, v9 now +0.11 behind) done, 2026-11-19. Builds on the race situations of [situation_sampling.md](situation_sampling.md).

## What it does

At the end of every lap of the first stint the network sees the race situation and answers pit or stay, at the same moment TUM's VSE decides. It predicts the two pit-now advantages of the training rows: pitting now minus pitting at the best later lap, in finishing position and in race time (negative: pitting now is better). The driver pits when pitting now is predicted to be at least as good: position first, and a predicted position difference within ±0.1 places counts as a tie decided by race time (`pit_now` in `integration/pit_network.py`). It stops once, onto the same compound as in the training rows, and on the last possible lap if it has not stopped by then (TUM requires two compounds).

## Inputs

The 22 inputs are the situation features of [situation_sampling.md](situation_sampling.md) plus four tyre features from the race file:

| Input | Notes |
|---|---|
| race progress, laps remaining, tyre age, tyre age / race length | as TUM's network |
| relative compound (hard / medium / soft) | one-hot |
| position, gap ahead, gap behind | gaps capped at 30 s; no car ahead / behind flagged separately |
| car ahead within 1.5 s last lap, car behind pitted last lap | as TUM's network |
| safety car, VSC | one-hot flag state |
| TUM location category, pit loss (s) | track |
| **TyreDelta_s** | current tyres minus fresh stop tyres, one lap |
| **WearRate_s** | how much slower the current tyres get next lap |
| **StopWearRate_s** | mean per-lap wear of the stop compound over the laps left |
| **StayCost_s** | time the current tyres lose over the laps left compared with fresh stop tyres now |

The tyre features come from the driver's degradation model in the fitted race file (`tyre_features`), the same numbers the simulator uses. Without them the only track information would be the pit loss and TUM's location category.

## Training

`data_pipeline/train_pit_network.py` in a third environment, `.venv-train` (Python 3.10, PyTorch 2.5.1 CPU, numpy 2.2.6, pandas 2.3.3):

- 860,472 rows; Monte Carlo runs 0–159 of every driver-race for training (686,046 rows), runs 160–199 held out for validation (174,426 rows).
- Multilayer perceptron, 22 → 64 → 64 → 2, ReLU; mean squared error on both targets (position in places, race time in units of 10 s, clipped to ±60 s); targets that do not exist (retirement, unequal laps) are left out of the loss. Adam, learning rate 0.001, batches of 4,096, early stopping on the validation loss (patience 5).
- Mean squared error is minimized by the conditional mean, so the network learns the expected advantage given the situation, although each row's target is one random future.
- About 30 s on the laptop CPU (28 epochs). `--device auto` (default) trains on the RTX 5060 when the CUDA 12.8 build of PyTorch is installed in `.venv-train`; at this size the GPU is optional.
- The trained weights are saved as plain numpy arrays (`integration/models/pit_network_v1.npz`, 50 KB) and run in the simulator's Python 3.8 environment by a numpy forward pass (`PitNetwork`), so neither PyTorch nor TensorFlow is needed there. The training script checks that the numpy and PyTorch predictions agree (largest difference below 1e-3).

## Checks before racing it

- `integration/test_pit_network.py`: TUM's degradation formula is reproduced; the adapter stops exactly once, on the first lap the network says pit, or on the last possible lap; and **the situation the network sees during the race is identical to the one recorded after the race**, which is how the training rows were made (every input, every lap of a Monte Carlo Spielberg race).
- Validation (runs 160–199, other random futures of the same races):

| | Position MSE | Race-time MSE (s²) | Pit decision agrees with run average |
|---|---:|---:|---:|
| Constant (training mean) | 2.40 | 116.6 | |
| Lookup: training mean of the same race, driver and lap | 1.16 | 39.4 | |
| **Network** | **1.22** | **39.2** | **91.9 %** of 4,580 (race, driver, lap) cells |

  The network matches a lookup table that knows the exact race, driver and lap, using only the situation. Most of the remaining error is the randomness of each row's future, which no model can predict. Per track the decision agreement is 88 % (Spielberg) to 96 % (Austin).

- **A track it has never seen: no.** Trained on three tracks and tested on the fourth (`--holdout-track`, `notes/evidence/pit_network/pit_network_no<Track>.json`), the decision agreement drops to 37 % (Spielberg), 55 % (Monza), 77 % (Singapore) and 55 % (Austin): at Spielberg and Austin it pits on every lap, at Monza on almost none. With three tracks the network cannot learn what a track does; it recognises the four it was trained on. New tracks need more training tracks (Barcelona, the 2022–2025 seasons), not a bigger network.

## Racing it in the simulator

`integration/evaluate_pit_network.py --runs 100 --jobs 28`: every driver of the four races (80 driver-races), 100 new Monte Carlo races each (seeds from 500,000; training used 0–199), the same seeds for every policy, so the comparisons are paired (checked: with the same seed the safety cars, retirements and lap-time noise are identical under every policy until the target driver's decisions differ). Only the target driver's policy changes; everyone else keeps their real strategy, as in the training data. Five policies, 40,000 races, about 6 minutes, none rejected. `data_pipeline/summarise_evaluation.py` compares them ([evidence](evidence/pit_network/)):

| Policy | Mean finishing position | Mean first stop (lap) | Mean stops | Stop under SC/VSC |
|---|---:|---:|---:|---:|
| Real 2019 strategy | 9.52 | 21.3 | 1.36 | 5.4 % |
| TUM's supervised VSE | 8.94 | 27.0 | 1.15 | **11.2 %** |
| Best fixed lap (Monte Carlo label) | 8.90 | 26.1 | 0.95 | 3.9 % |
| Network, training compound | 8.95 | 24.9 | 0.95 | 4.3 % |
| **Network, TUM's compound choice** | **8.94** | 24.9 | 0.95 | 4.4 % |

(Stops below 1: retirements before the stop. 10.4 % of races end in a retirement under every policy. A safety car or VSC comes out in 57 % of races.)

### Compound from TUM's network

The project scope gives compound choice to TUM's network. `integration/tum_compound_choice.py` runs TUM's `nn_supervised_compoundchoice` on its own, with TUM's preprocessor and TUM's rule for walking down the ranking, told that one tyre change remains (our network makes one stop; with one change left TUM never mounts the current compound again). A test checks that its output equals TUM's own `VSE_SUPERVISED` pipeline. When our network asks "pit now?", the tyre features describe the compound TUM would mount on that lap.

It changes almost nothing: −0.005 ± 0.003 places and −0.16 s against the training compound. At Spielberg TUM's network mounts the hard (A3) in 66 % of stops and the medium (A4) in 34 %, never the soft our earlier reading blamed; at Singapore it picks the same compound as the training rows in every race. **Compound choice was not why TUM's VSE wins at Spielberg.**

### Against the other policies

Paired differences, network with TUM's compound choice minus the other policy (negative: the network is better), with standard errors:

| | All | Austin | Monza | Singapore | Spielberg |
|---|---:|---:|---:|---:|---:|
| **vs real**, places | **−0.58 ± 0.02** | +0.06 | −0.97 | −1.15 | −0.24 |
| vs real, race time (s) | **−4.6 ± 0.2** | +0.1 | −7.4 | −10.4 | −1.3 |
| **vs TUM's VSE**, places | **0.00 ± 0.02** | +0.43 | +0.15 | −0.83 | +0.26 |
| vs TUM's VSE, race time (s) | **−0.2 ± 0.2** | +5.0 | +1.4 | −9.1 | +1.8 |
| vs best fixed lap, places | +0.04 ± 0.01 | −0.04 | 0.00 | +0.16 | +0.05 |
| vs best fixed lap, race time (s) | −0.2 ± 0.1 | −0.9 | +0.2 | −0.2 | +0.4 |

Per driver-race (2 standard errors): better than the real strategy in 32 of 80, worse in 10; better than TUM's VSE in 20, worse in 31.

### Where TUM's VSE wins: safety cars

Split by whether the race had a safety car or VSC:

| Network − TUM's VSE, places | All | Austin | Monza | Singapore | Spielberg |
|---|---:|---:|---:|---:|---:|
| Green races only | **−0.31 ± 0.02** | +0.06 | −0.10 | −1.20 | −0.01 |
| Races with SC or VSC | **+0.27 ± 0.03** | +0.75 | +0.35 | −0.52 | +0.49 |

Without neutralisations the network is as good as or better than TUM's VSE at every track. With them, TUM's VSE gains up to three quarters of a place. It makes its stop under a safety car or VSC in 11.2 % of races; the network in 4.4 %, hardly more than the fixed lap (3.9 %).

The network has learned what a safety car is worth: switching the flag of green validation situations to SC moves its predicted advantage by −0.75 places and −5.9 s, close to the data (−0.65 places, −5.1 s for the same race, driver and lap). It does pit when a safety car comes in its window. What it does not do is **wait for one**. The training label compares pitting now with pitting at one fixed later lap (the best on average), so staying out is never credited with the chance of a cheap stop under a later safety car. TUM's VSE, imitating teams, stops later in general (lap 27.0 against 24.9), so in more races a safety car comes out while it is still on its first set.

### What this says

- **It beats the real strategies** by about half a place and 4.6 s per race, most at Singapore and Monza. This is inside our simulator, which also produced the training labels, so it measures how well the network learned the simulator, not that it would have beaten the teams. The real strategies were also made against reacting rivals.
- **It ties TUM's VSE overall**: better in green races (−0.31 places), worse in safety-car races (+0.27). At Austin TUM's VSE also makes **two stops in 64 %** of races, which the network cannot.
- **It is no better than the best fixed lap**, for the same reason: without a label that values waiting, reacting adds little.

## Round 2: a label that values waiting

The first label compares pitting now with pitting on one fixed later lap. Staying out is then never credited with what a good decision later can gain, such as a cheap stop under a later safety car.

**Exact replay.** In every stored Monte Carlo run every candidate pit lap shares the same random race up to its stop (same seed; no race was re-run, which the loader checks). So any policy that decides lap by lap can be scored exactly on the stored runs: it stops on the first lap it says pit, and its outcome is that lap's stored outcome in that run (`data_pipeline/stopping_labels.py`).

**Policy iteration** (`data_pipeline/train_stopping_network.py`): replay the current network on every run; new target = pitting now minus *following the current network from the next lap*, in the same run; train a fresh network (runs 0–159); score it exactly on runs 160–199; repeat. Started from v1, four iterations, about 50 s on the GPU. The best iteration is saved as `integration/models/pit_network_v2.npz` ([report](evidence/pit_network/pit_network_v2.json)).

| Held-out runs, places vs best fixed lap | All | SC or VSC races | Green races |
|---|---:|---:|---:|
| Hindsight: best lap of each run, knowing the future (upper bound) | −0.80 ± 0.02 | −1.04 ± 0.03 | −0.42 ± 0.02 |
| Wait for SC: stop under SC/VSC from 5 laps before the fixed lap, else on it | −0.02 ± 0.01 | −0.04 ± 0.02 | 0.00 |
| Same, but wait 4 laps longer without one | +0.07 ± 0.02 | 0.00 ± 0.03 | +0.19 ± 0.02 |
| Network v1 | 0.00 ± 0.02 | −0.03 ± 0.03 | +0.04 ± 0.02 |
| **Network v2** (4 iterations) | −0.03 ± 0.02 | −0.07 ± 0.03 | +0.04 ± 0.02 |

(`data_pipeline/stopping_headroom.py`, [evidence](evidence/pit_network/stopping_headroom.csv).) Each iteration moved the stops later (mean lap 25.3 → 26.3) and gained a little, but only 0.03 places in total.

**In the simulator** (100 new races per driver-race, same seeds as before, [evidence](evidence/pit_network/comparison_v1_v2_mc100_summary.csv)): v2 with TUM's compound choice stops 1.9 laps later than v1 and is **−0.006 ± 0.010 places** against it, no measurable change. Against TUM's VSE it is still −0.33 places in green races and +0.27 in safety-car races.

**Why waiting cannot pay here.** Even a hand-made "wait for a safety car" rule gains at most 0.04 places on the stored runs: with one stop onto one fixed compound per driver, an early or late stop has nothing to gain from a cheap pit stop. Yet TUM's VSE gains up to half a place in safety-car races. `integration/check_tum_as_fixed.py` re-simulates TUM's races as fixed stops on TUM's lap and compound with the same seed: **30 of 30 Spielberg races are identical** (Austin: 18 of 20; the other two are retirements with the same position). TUM's advantage is therefore entirely *which lap and which compound* it picks in each race, for example a late stop onto softs (Spielberg: lap 41 on A6 in 29 % of races). Our stored runs hold one compound per driver, so no label built from them can learn that combination, however it values waiting.

## Round 3: two-stop decisions (Austin)

At Austin TUM's VSE makes two stops in 64 % of races and beat the one-stop network by 0.43 places. The network can now make an optional second stop.

**Runs** (`integration/two_stop_generator.py --track Austin --runs 50`): for every driver and Monte Carlo run (seeds 0–49, the same as the one-stop runs), every one-stop lap and every two-stop plan with stints of at least 10 laps: first stop from lap 5, second stop at least 10 laps later and at least 10 laps before the end. 582 plans × 50 runs = 29,100 races per driver, about 5 minutes; 20 drivers in 97 minutes, none re-run. The first stop goes onto the one-stop compound, the second onto the driver's real last compound if they really stopped twice, otherwise the last compound most two-stoppers used (the soft at Austin). Situations are recorded in both stints where the history is shared. The one-stop races and first-stint situations are identical to those of the earlier one-stop batch with the same seeds (checked on a 3-run pilot: 162 races and 157 situations).

**Situation features** (`integration/situations.py`) now describe the current stint: compound and tyre age since the last stop, and a new input `StopsMade` (0 on the first set, 1 after a stop). On the first set the network decides the first stop; after it, whether and when to stop again.

**Labels and training** (`data_pipeline/two_stop_labels.py`, `train_two_stop_network.py --tracks Austin`): the exact replay of round 2 over two levels. In the second stint, stopping now is compared with following the network from the next lap, which may mean never stopping again; in the first stint a stop now is worth what following the network's second-stint decisions after it is worth. Started from v1 (no second stop), four iterations of policy iteration, 30 s on the GPU; runs 0–39 for training, 40–49 held out. Saved as `integration/models/pit_network_v3_two_stop.npz` ([report](evidence/pit_network/pit_network_v3_two_stop.json)).

| Held-out runs, places vs best fixed one-stop lap | Places | Two-stop share |
|---|---:|---:|
| Hindsight upper bound | −1.20 | |
| Best fixed one- or two-stop plan (chosen on training runs) | −0.61 ± 0.08 | 94 % |
| Start: v1, one stop | −0.07 ± 0.04 | 0 % |
| **Network v3** (iteration 4) | **−0.56 ± 0.07** | 94 % |

**In the simulator** (100 new races per Austin driver, the same seeds as the other policies, [evidence](evidence/pit_network/austin_two_stop_mc100_summary.csv)):

| Austin | Mean position | First stop | Second stop | Stops |
|---|---:|---:|---:|---:|
| Real 2019 strategy | 9.52 | 17.9 | | 1.60 |
| TUM's supervised VSE | 9.14 | 21.9 | 39.7 | 1.60 |
| Network v1, one stop, TUM's compound | 9.58 | 23.0 | | 0.95 |
| **Network v3, two stops allowed** | **9.04** | 17.5 | 38.8 | 1.88 |

| Network v3 minus | Places | Race time | Green races | SC/VSC races |
|---|---:|---:|---:|---:|
| Real 2019 strategy | **−0.49 ± 0.03** | **−7.1 ± 0.3 s** | −0.38 | −0.57 |
| **TUM's VSE** | **−0.11 ± 0.03** | **−2.1 ± 0.3 s** | −0.34 | +0.09 |
| Network v1 (one stop, TUM's compound) | −0.54 ± 0.03 | −7.4 ± 0.3 s | −0.40 | −0.66 |

It stops twice in 92 % of races (4 % are retirements before the first stop). Per driver (2 standard errors) it is better than the one-stop network for 15 of 20 drivers and worse for none, and better than TUM's VSE for 4 and worse for 6. **At Austin the network now beats TUM's VSE overall**, clearly in green races; with a safety car TUM's VSE is still slightly better (+0.09 ± 0.05), as in round 2.

## Round 4: one two-stop network for all four tracks

**Runs**: the round-3 generator for Singapore (762 plans per driver), Monza (486) and Spielberg (1,197), 50 runs each, 60 driver-races in 7.5 hours, none re-run and none failed. The second stop goes onto the soft (Singapore: A6 or A7; Monza: A4 or A6; Spielberg: A6, the last compound of the two drivers who stopped twice).

**Training** (`train_two_stop_network.py`, all four tracks by default): 233,000 first-stint and 2.94 million second-stint rows, the same policy iteration as round 3, 2 minutes on the GPU. Iteration 3 is best and is saved as `integration/models/pit_network_v4_two_stop.npz` ([report](evidence/pit_network/pit_network_v4_two_stop.json)).

| Held-out runs (40–49), places vs best fixed one-stop lap | Places | Two-stop share |
|---|---:|---:|
| Hindsight upper bound | −0.93 | |
| Best fixed one- or two-stop plan (chosen on training runs) | −0.15 ± 0.02 | 24 % |
| Start: v1, one stop | −0.01 ± 0.03 | 0 % |
| **Network v4** (iteration 3) | **−0.16 ± 0.03** | 28 % |

It matches the best fixed plan per driver. The fixed plans show why the overall gain is smaller than at Austin: a second stop only pays at Austin.

**In the simulator** (100 new races per driver-race, seeds from 500000, the same as every other policy; [evidence](evidence/pit_network/all_tracks_two_stop_mc100_summary.csv)):

| Mean position | Austin | Monza | Singapore | Spielberg | Two-stop share (A / M / S / S) |
|---|---:|---:|---:|---:|---|
| Real 2019 strategy | 9.52 | 9.52 | 9.52 | 9.52 | 60 / 37 / 36 / 9 % |
| TUM's supervised VSE | 9.14 | **8.41** | 9.20 | **9.02** | 64 / 0 / 18 / 0 % |
| Network v1, one stop, TUM's compound | 9.58 | 8.55 | 8.37 | 9.28 | 0 % |
| **Network v4, two stops allowed** | **9.05** | 8.57 | 8.26 | 9.29 | 88 / 3 / 0 / 3 % |

| Network v4 minus | Places | Race time | Green races | SC/VSC races |
|---|---:|---:|---:|---:|
| Real 2019 strategy | **−0.73 ± 0.02** | **−6.3 ± 0.2 s** | −0.74 | −0.72 |
| **TUM's VSE** | **−0.15 ± 0.02** | **−1.7 ± 0.1 s** | −0.43 | +0.08 |
| Network v1 (one stop, TUM's compound) | −0.15 ± 0.01 | −1.5 ± 0.1 s | −0.12 | −0.18 |
| Best fixed one-stop lap | −0.11 ± 0.01 | −1.7 ± 0.1 s | −0.07 | −0.14 |

| Network v4 minus TUM's VSE, by track | Places | Race time | Green | SC/VSC | Drivers better / worse (2 SE) |
|---|---:|---:|---:|---:|---|
| Austin | −0.10 ± 0.03 | −1.5 s | −0.29 | +0.07 | 4 / 8 |
| Monza | +0.16 ± 0.03 | +1.4 s | −0.11 | +0.38 | 0 / 6 |
| Singapore | −0.94 ± 0.05 | −9.3 s | −1.35 | −0.59 | 17 / 0 |
| Spielberg | +0.27 ± 0.03 | +2.2 s | +0.03 | +0.47 | 0 / 12 |

What this shows:

- **One network learns where a second stop pays.** It stops twice in 88 % of Austin races and almost never at the other three tracks. At Austin it equals the Austin-only v3 (v4 minus v3: +0.01 ± 0.02 places, +0.7 s), so training on all tracks costs nothing there.
- **Over all four tracks it now beats TUM's VSE** by 0.15 places and 1.7 s, where v1 tied it. It beats the real strategies for 40 of 80 driver-races and is worse for 2.
- **TUM's VSE still wins at Monza and Spielberg, and only in safety-car races** (+0.38 and +0.47 places; green races −0.11 and +0.03). Neither TUM nor the network two-stops there, so this is the round-2 finding again: TUM picks lap and compound together when a safety car comes out, and our runs hold one compound per driver.
- The network stops earlier than TUM at every track (first stop 16.4 vs 21.9 laps at Austin, 19.7 vs 27.1 at Singapore, 30.5 vs 33.9 at Spielberg).

## Round 5: choosing lap and compound together

Round 4 left TUM's VSE ahead only in safety-car races at Monza and Spielberg, where it picks lap and compound together. Every stored run so far stopped onto one compound per driver.

**Runs** (`integration/compound_runs.py`): a driver has three dry compounds and must use two, so a single stop can go onto one more compound than the stored one (the dry compound that is neither the start compound nor the stored stop compound; for example the soft A6 for most Spielberg drivers). For every driver and run (the same seeds 0–49), a stop on every lap onto that compound: 80 driver-races in 35 minutes, none re-run. Before the stop nothing differs from the stored runs, so the recorded first-stint situations apply to these races too. A check re-simulated 9 stored races with this code and the stored compound: all 9 identical.

**Replay with compound choice** (`data_pipeline/two_stop_labels.py`): the first-stint table gets one row per lap and compound. On each lap a policy predicts both compounds and takes the better one (`choose_compound`: best position advantage; within 0.1 places, best time). It pits if that one says pit. The forced last-lap stop and any second stop stay with the stored compound, because only those runs exist. The simulator adapter does the same (`NetworkVSE(other_compounds=...)`, `best_choice`), and a test checks that both rules agree.

**Training** (`train_two_stop_network.py`, default since this round): starts from v4 as it raced, on the stored compound only. Letting v4 choose between compounds from the start is worse than the fixed one-stop plan (+0.08 places): it was never trained on the other compound, picks it in 43 % of runs and loses its two-stop plans. Four iterations, 3 minutes on the GPU; iteration 3 is best and is saved as `integration/models/pit_network_v5_compound.npz` ([report](evidence/pit_network/pit_network_v5_compound.json)).

| Held-out runs (40–49), places vs best fixed one-stop lap on the stored compound | Places | Other compound |
|---|---:|---:|
| Hindsight upper bound | −1.00 | |
| Best fixed one-stop lap and compound | −0.07 ± 0.01 | 37 % |
| Best fixed plan of all (one or two stops, either compound) | −0.20 ± 0.02 | 35 % |
| Start: v4, stored compound | −0.16 ± 0.03 | 0 % |
| **Network v5** (iteration 3) | **−0.19 ± 0.04** | 35 % |

The offline gain over v4 is small (−0.03 ± 0.03 places), and the iterations swing (−0.06 to −0.19).

**In the simulator** (policy `network_choice`, 100 new races per driver-race, the same seeds as every other policy; [evidence](evidence/pit_network/all_tracks_compound_mc100_summary.csv)):

| Network v5 minus | Places | Race time | Green races | SC/VSC races |
|---|---:|---:|---:|---:|
| Real 2019 strategy | **−0.72 ± 0.02** | **−6.3 ± 0.2 s** | −0.74 | −0.69 |
| TUM's VSE | **−0.14 ± 0.02** | **−1.6 ± 0.2 s** | −0.43 | +0.11 |
| Network v4 (stored compound) | +0.02 ± 0.01 | +0.1 ± 0.1 s | +0.00 | +0.02 |

| By track | v5 − v4 places | v5 − v4 time | v5 − TUM places | v5 − TUM in SC/VSC races (v4) | Other compound: v5 / TUM | Two stops: v5 / v4 |
|---|---:|---:|---:|---:|---|---|
| Austin | +0.17 ± 0.02 | +2.2 s | +0.07 | +0.27 (+0.07) | 10 / 23 % | 73 / 88 % |
| Monza | −0.05 ± 0.02 | −0.6 s | +0.11 | +0.31 (+0.38) | 74 / 26 % | 1 / 3 % |
| Singapore | +0.09 ± 0.03 | +0.1 s | −0.85 | −0.49 (−0.59) | 0 / 12 % | 1 / 0 % |
| Spielberg | **−0.15 ± 0.02** | **−1.3 s** | +0.13 | +0.33 (+0.47) | 56 / 51 % | 1 / 3 % |

What this shows:

- **Choosing the compound helps where TUM's edge was.** At Spielberg the network now takes the other compound in 56 % of races (TUM: 51 %) and gains 0.15 places and 1.3 s on v4. At Monza it gains 0.05 places. In safety-car races TUM's lead shrinks from +0.47 to +0.33 places at Spielberg and from +0.38 to +0.31 at Monza, but it does not close.
- **Retraining costs as much elsewhere.** At Austin v5 makes two stops in 73 % of races instead of 88 %. A first stop onto the other compound (10 %) rules out a second stop, and the retrained timing is a little worse: +0.17 places. At Singapore, where it never changes compound, it is 0.09 places worse.
- **Overall: no change.** v5 is +0.02 ± 0.01 places against v4 and −0.14 against TUM's VSE (v4: −0.15). **v4 stays the best network**; v5 shows the compound gain is real but local.

## Round 6: v4's timing with a compound head

Round 5 retrained the whole network and lost at Austin and Singapore what the compound gained elsewhere. Here v4 stays exactly as it raced: it decides on the stored compound when to stop and whether to stop again. Only when it stops does a small second network, the compound head, choose the tyre.

**Head** (`data_pipeline/train_compound_head.py`, 1 minute on the GPU): the same 64-64 network shape. It sees the situation with the other compound's tyre features. Its label is exact on the stored runs: a stop onto the other compound minus a stop onto the stored compound followed by v4's second-stint decisions, in the same run and on the same lap. It is trained on all 233,000 first-stint laps of runs 0–39, and it switches when pit_now() says the other compound is better. Saved as `integration/models/pit_compound_head_v1.npz` ([report](evidence/pit_network/pit_compound_head_v1.json)). For comparison, a **per-driver rule** always or never switches, whichever was better on v4's stop laps in the training runs. It switches for 15 Monza drivers, 12 Spielberg drivers and 1 Singapore driver.

| Held-out runs (40–49), minus v4 | All | Austin | Monza | Singapore | Spielberg |
|---|---:|---:|---:|---:|---:|
| v4 + compound head | −0.04 ± 0.01 | 0 | −0.07 | 0 | −0.10 |
| v4 + per-driver rule | −0.05 ± 0.01 | 0 | −0.09 | −0.02 | −0.09 |
| v4 + better compound in hindsight (bound) | −0.07 ± 0.01 | 0 | −0.11 | −0.02 | −0.16 |
| v5 (round 5) | −0.03 ± 0.03 | +0.08 | −0.08 | −0.07 | −0.07 |

**In the simulator** (policies `network_head` and `network_rule`, 100 new races per driver-race, the same seeds as every other policy; [evidence](evidence/pit_network/all_tracks_head_mc100_summary.csv)):

| v4 + compound head minus | Places | Race time | Green races | SC/VSC races |
|---|---:|---:|---:|---:|
| Real 2019 strategy | **−0.78 ± 0.02** | **−6.8 ± 0.2 s** | −0.79 | −0.77 |
| **TUM's VSE** | **−0.20 ± 0.02** | **−2.2 ± 0.1 s** | −0.48 | +0.03 ± 0.03 |
| v4 (stored compound) | −0.05 ± 0.004 | −0.5 s | −0.05 | −0.05 |
| v5 (round 5) | −0.07 ± 0.01 | −0.6 s | −0.05 | −0.08 |
| v4 + per-driver rule | +0.007 ± 0.002 | +0.05 s | +0.005 | +0.009 |

| By track | − v4 | − TUM | − TUM, SC/VSC races | Drivers better / worse than TUM (2 SE) |
|---|---:|---:|---:|---|
| Austin | 0 | −0.10 | +0.07 | 4 / 8 |
| Monza | −0.07 ± 0.01 | +0.09 | +0.31 | 0 / 3 |
| Singapore | 0 | −0.94 | −0.59 | 17 / 0 |
| Spielberg | −0.13 ± 0.01 | +0.14 | +0.34 | 0 / 7 |

What this shows:

- **The head keeps every gain and loses nothing.** It changes nothing at Austin and Singapore and gains 0.13 places at Spielberg and 0.07 at Monza. That is 0.05 places and 0.5 s overall, better than v4 for 20 driver-races and worse for 2. **v4 + compound head is now the best policy:** 0.20 places and 2.2 s ahead of TUM's VSE and 0.78 places ahead of the real strategies.
- **A per-driver rule does as well.** It is even 0.007 places better than the head. With one stored compound and one other per driver, choosing the tyre comes down to "this driver should use the other tyre at this track". The head learns that and little more.
- **The compound was not TUM's safety-car edge.** The compound gains as much in green races as in safety-car races (−0.05 each). TUM still leads by +0.31 and +0.34 places in safety-car races at Monza and Spielberg. TUM's VSE makes its first stop under a safety car or VSC in 10–12 % of races; v4 does in 3–5 %. What remains is **when** to stop around a safety car. Round 2's labels could not reward waiting for one, because one compound per driver left nothing to gain. With both compounds now in the runs, that can be retested.

## Round 7: is safety-car timing worth training?

After round 6, TUM's VSE still leads in safety-car races at Monza (+0.31 places) and Spielberg (+0.34). In those races it stops under a safety car or VSC in 22 % and 18 % of races; v4 + compound head does in 6 % and 5 %. In green races TUM stops later (Monza lap 26 vs 24, Spielberg 36 vs 30), which keeps the window open for a safety car. Before training anything, `data_pipeline/safety_car_headroom.py` measures what reacting to safety cars could add, exactly on the stored runs with both compounds, against v4 + compound head on the held-out runs 40–49 (38 % of them have a safety car or VSC before the last lap; [table](evidence/pit_network/safety_car_headroom.csv), [rule grid](evidence/pit_network/safety_car_headroom_grid.json)):

| Minus v4 + compound head (held-out) | All races | SC/VSC races |
|---|---:|---:|
| Hindsight, any plan (bound for any policy) | −0.80 ± 0.04 | −1.17 ± 0.08 |
| Hindsight, changing only what it does on SC/VSC laps | −0.16 ± 0.02 | −0.45 ± 0.05 |
| … stop under an SC before the planned stop | −0.08 | −0.21 |
| … wait past the planned stop for a later SC | −0.06 | −0.17 |
| … second stop under an SC | −0.04 | −0.11 |
| Rule: stop at once under SC/VSC once progress ≥ p (best p = 0.2) | 0.00 | 0.00 |
| Rule: second stop under SC/VSC with ≥ r laps left (best: never) | 0.00 | 0.00 |
| Rule: when v4 says pit, wait up to k laps for an SC (best k = 1) | +0.01 ± 0.03 | −0.05 ± 0.06 |
| Rule: under SC/VSC, pit if v4's predicted advantage < θ (best θ = 0) | +0.02 ± 0.01 | +0.05 ± 0.02 |

Rule settings were chosen on the training runs 0–39.

What this shows:

- **The bound is real but needs hindsight.** Reaching −0.45 places in safety-car races means knowing *which* safety car is worth a stop (how long it lasts, where the car rejoins) or that one is coming. No rule that only knows the present gains anything on held-out runs. Waiting longer, or lowering the bar under a safety car, gets steadily worse (holding 10 laps: +0.57 places).
- **Per track it does not hold up either.** Waiting 1–4 laps looks slightly better at Austin and Spielberg (−0.02 to −0.09 ± 0.05 on held-out runs) and worse at Monza and Singapore. Choosing the wait per track on the training runs gives Austin −0.04, Monza +0.04, Singapore 0 and Spielberg +0.06 on the held-out runs: no gain.
- **v4 already knows about safety cars.** It sees the SC and VSC flags, and policy iteration trained it on exact labels for stopping under them. What these situation features can say about safety cars is already in it. **A separate safety-car round is not worth training.** TUM's remaining lead at Monza and Spielberg is a different trade-off (later stops that pay off when a safety car comes) that our replay does not find better on average. Testing that needs either more runs per driver or features describing the safety car itself (laps since it came out, the field's gaps under it).

## Round 8: Barcelona as a fifth track

Barcelona 2019 had no labels: every top finisher stopped twice. With the two-stop generator it can now be added.

**Race file fix.** The fitted Barcelona file burned 1.667 kg/lap over 66 laps, 110.02 kg from a 110 kg tank, so every Barcelona race without a safety car ran dry on the last lap and the simulator stopped with an error. `write_fitted_pars.py` already lowers the burn in that case (added for Monza in a8afaad), but the Barcelona file was written before that. Rewritten from the same fit: `b_fuel_perlap` 1.666, `t_lap_sens_mass` 0.03479 → 0.03481, `t_gap_racepace` 4.266 → 4.264; nothing else changed.

**Unseen-track test first.** Before any Barcelona training, v4 + compound head raced there (`catalunya_unseen_v4_mc100`, the same seeds as every evaluation): **+0.77 ± 0.04 places and +12.3 s behind TUM's VSE**, +0.88 places behind the real strategies, worse than TUM for 19 of 20 drivers. It stopped twice in 7 % of races (real: 78 %). The compound head made it worse there (+0.16 places against v4 alone). This is the leave-one-track-out finding again, now on a real fifth race.

**Runs**: `two_stop_generator.py --track Catalunya --runs 50` (967 plans per driver: 64 one-stop, 903 two-stop; 48,350 races per driver), 20 drivers in 2 h 55 min, none re-run; then `compound_runs.py --tracks Catalunya` (9 min). The second stop goes onto each driver's real last compound (most of the field stopped twice).

**Training**, as v4: `train_two_stop_network.py` on all five tracks, starting from v1, stored compound, 4 iterations (297,000 first-stint and 3.88 million second-stint rows, 3 minutes on the GPU). Iteration 4 is best; a 6-iteration run gives identical iterations 1–4 and worse 5–6 (−0.118 and −0.072 vs the fixed one-stop), so 4 stays. Saved as `integration/models/pit_network_v6_five_tracks.npz` ([report](evidence/pit_network/pit_network_v6_five_tracks.json)). Then the compound head on v6 (`train_compound_head.py --timing pit_network_v6_five_tracks.npz`, `integration/models/pit_compound_head_v2.npz`, [report](evidence/pit_network/pit_compound_head_v2.json); its log calls the timing network "v4").

| Held-out runs (40–49), places | All five tracks |
|---|---:|
| Best fixed plan minus best fixed one-stop | −0.149 ± 0.022 |
| v6 minus best fixed one-stop | −0.123 ± 0.034 |
| v6 minus best fixed plan | +0.026 ± 0.031 |
| v6 + head minus v6 | −0.016 ± 0.010 (Barcelona +0.038, Spielberg −0.087) |

**In the simulator** (policies `network_two` and `network_head`, 100 new races per driver-race, the same seeds as every other policy; races of real, TUM and v4 + head reused from rounds 6 and the unseen test; [summary](evidence/pit_network/all_five_tracks_mc100_summary.csv), [by driver](evidence/pit_network/all_five_tracks_mc100_by_driver.csv)):

| v6 + head minus | Places | Race time | Green races | SC/VSC races |
|---|---:|---:|---:|---:|
| Real 2019 strategy | **−0.62 ± 0.02** | **−5.1 s** | −0.63 | −0.61 |
| **TUM's VSE** | **−0.18 ± 0.02** | **−1.2 s** | −0.40 | +0.00 ± 0.02 |
| v4 + head (round 6; unseen at Barcelona) | −0.17 ± 0.01 | −1.6 s | −0.17 | −0.18 |
| v6 alone | −0.04 ± 0.003 | −0.4 s | −0.04 | −0.04 |

| By track | − TUM places | − TUM time | − TUM, SC/VSC | − v4 + head | Drivers better / worse than TUM (2 SE) | Two-stop share: v6+head / TUM / real |
|---|---:|---:|---:|---:|---|---|
| **Barcelona** | **−0.23 ± 0.03** | −0.2 ± 0.3 s | −0.30 | **−1.00 ± 0.04** (−12.5 s) | 6 / 5 | 70 / 19 / 78 % |
| Austin | −0.11 | −1.5 s | +0.08 | −0.01 | 4 / 7 | 92 / 64 / 60 % |
| Monza | +0.11 | +0.9 s | +0.31 | +0.02 | 0 / 3 | 1 / 0 / 37 % |
| Singapore | −0.82 | −6.9 s | −0.44 | **+0.12 ± 0.03** | 14 / 0 | 3 / 18 / 36 % |
| Spielberg | +0.16 | +1.6 s | +0.36 | +0.02 | 0 / 5 | 4 / 0 / 9 % |

What this shows:

- **Barcelona goes from the worst track to a win.** Trained on it, the network stops twice in 70 % of races (real 78 %) and is 1.00 places and 12.5 s better than the network that had never seen it, better for 15 of 20 drivers. It now beats TUM's VSE there by 0.23 places, in safety-car races too (−0.30); on race time the two are level (−0.2 ± 0.3 s). TUM stops twice in only 19 % of Barcelona races.
- **The other four tracks barely move.** Austin, Monza and Spielberg are within ±0.02 places of v4 + head. Singapore loses 0.12 places (TUM lead −0.94 → −0.82; 3 drivers worse, none better). On the old four tracks v6 + head is −0.16 ± 0.02 against TUM, v4 + head −0.20: one network for five tracks costs 0.04 places there.
- **Over five tracks it beats TUM's VSE by 0.18 places and 1.2 s** and the real strategies by 0.62 places. The safety-car split is unchanged in kind: clearly ahead in green races (−0.40), level with a safety car, where TUM still leads at Monza (+0.31) and Spielberg (+0.36).
- **The compound head again adds a little** (−0.04 places, at Spielberg and Monza) and costs nothing at Barcelona in the simulator (−0.006), although it was slightly worse there on the held-out runs.
- **A new track still needs its own runs.** Five tracks are not yet evidence that the network transfers; that needs a leave-one-out test on five (or more) tracks (next section).

### Leave one track out, on five tracks

Does the network work on a track it has never raced, and does a fifth training track help? For each of the four old tracks X, two two-stop networks were trained exactly like v4/v6 but without X: on the other three old tracks (`pit_network_v4_noX`) and on those plus Barcelona (`pit_network_v6_noX`). Each starts from the one-stop network trained without X (`pit_network_noX`, round 1), so nothing about X reaches it. For Barcelona, v4 itself never saw it. Each raced its held-out track (policy `network_two`, timing only, no compound head; 100 races per driver, the same seeds as every evaluation). About 25 minutes in total. [Table](evidence/pit_network/leave_one_track_out_five.csv).

| Places minus TUM's VSE (race time) | Seen (v6) | Unseen, trained on 3 tracks | Unseen, trained on 4 tracks (incl. Barcelona) |
|---|---:|---:|---:|
| Austin | −0.11 (−1.5 s) | +0.97 (+11.4 s) | +0.92 (+11.8 s) |
| Monza | +0.15 (+1.6 s) | **+0.53** (+5.4 s) | +0.99 (+7.5 s) |
| Singapore | −0.81 (−6.9 s) | +1.62 (+18.0 s) | **−0.78 (−7.1 s)** |
| Spielberg | +0.30 (+2.7 s) | +1.52 (+12.4 s) | +1.37 (+12.6 s) |
| Barcelona | −0.22 (−0.2 s) | | +0.61 (+9.2 s; v4) |
| **Old four tracks together** | | **+1.16 ± 0.02** | **+0.62 ± 0.02** |

| Unseen: two-stop share / mean first stop (lap) | 3 tracks | 4 tracks | Seen (v6) |
|---|---|---|---|
| Austin | 38 % / 12.4 | 94 % / **5.2** | 92 % / 16.3 |
| Monza | 0 % / 30.8 | 4 % / 15.2 | 5 % / 25.6 |
| Singapore | 94 % / **3.2** | 11 % / 18.3 | 3 % / 17.4 |
| Spielberg | 94 % / **5.5** | 85 % / 13.2 | 7 % / 27.3 |

What this shows:

- **On a track it has never raced the network is still clearly worse than TUM's VSE**, by 0.5 to 1.5 places, in green and safety-car races alike, at every track but one. TUM's VSE was trained on many seasons and tracks; ours on three or four.
- **The fifth track halves the average gap** (+1.16 → +0.62 places over the four old tracks), but almost all of that is Singapore: there the 4-track network is as good as the one trained on Singapore (−0.78 vs −0.81). At Austin and Spielberg it helps by 0.05–0.15 places, and at **Monza it is worse** (+0.53 → +0.99): from Barcelona it learns earlier stops (lap 15 vs 31) that are wrong at Monza.
- **The failures are implausible plans, not small timing errors**: a first stop on lap 3–5 and two stops where nobody needs them (Spielberg 85–94 %). On an unseen track the track inputs (location category, pit loss, tyre features) take values outside what it trained on, and the network extrapolates badly.
- **So a new track still needs its own runs.** Four or five tracks do not teach the network what a track does; whether it ever transfers is a question for many more tracks (2022–2025), not this data set. A cheaper safeguard for unseen tracks would be to keep its decisions within plausible windows (no stop before a minimum stint, two stops only where a fixed plan shows they pay); that has not been tried.

### Plausibility limits on unseen tracks, and the race-file plan

The unseen networks fail with implausible plans. Limits that need nothing but the new track's race file:

- **Race-file plan** (`integration/race_file_plan.py`): for every driver, the cheapest one-stop and two-stop plan by the race file's own degradation model plus the stop cost (pit-lane drive, tyre change, team's extra change time, cold-tyre out-lap). Fuel is the same for every plan and traffic is ignored, so no simulation is needed (milliseconds per track). The compounds and windows are those of the two-stop runs. It gets the stop count right at four of five tracks: two stops faster for 20/20 drivers at Austin (median +7.1 s), for 0/20 at Monza, Singapore and Spielberg (−9 to −17 s); Barcelona is borderline (4/20, median −2.1 s), where the simulator says two stops pay.
- **Limits** (`NetworkVSE(limits=...)`): each stop must fall in a window around the plan's stop, from `early` before to `late` after (fractions of the race); the network cannot stop before the window and is forced to stop at its end. A second stop only for drivers whose race-file plan has two stops.
- **Widths from the other tracks only** (`race_file_plan.py --widths`, [widths](evidence/pit_network/plausibility_widths.json)): the 5th and 95th percentile of the seen network v6's first stop minus the race-file plan's, pooled over the four tracks other than the held-out one. The seen network stops earlier than the plan, rarely later: early 0.20–0.26, late 0.02–0.06 of the race. (v6 trained on the held-out track too; its stops elsewhere are only a second-order leak.)

Each hidden-track network of the leave-one-out test raced again with limits (`network_limited`), and the race-file plan raced alone as fixed stops (`race_file_plan`); same seeds as every evaluation ([table](evidence/pit_network/plausibility_limits.csv)):

| Places minus TUM's VSE | Austin | Monza | Singapore | Spielberg | Barcelona | Old four together |
|---|---:|---:|---:|---:|---:|---:|
| Seen (v6) | −0.11 | +0.15 | −0.81 | +0.30 | −0.22 | −0.12 |
| Unseen, 3 tracks | +0.97 | +0.53 | +1.62 | +1.52 | | +1.16 |
| … with limits | +0.21 | +0.14 | +0.32 | +0.67 | | **+0.33** |
| Unseen, 4 tracks | +0.92 | +0.99 | −0.78 | +1.37 | +0.61 | +0.62 |
| … with limits | +0.88 | +0.88 | −0.85 | +0.72 | +0.50 | **+0.41** |
| **Race-file plan alone** | **−0.17** | +0.14 | −0.75 | +0.21 | **−0.23** | **−0.14** |

| Race-file plan minus | Places | Race time | Green | SC/VSC |
|---|---:|---:|---:|---:|
| **v6 + compound head, five tracks (best trained policy, seen)** | **+0.02 ± 0.01** | **−1.0 s** | +0.04 | +0.00 |
| TUM's VSE | −0.16 ± 0.01 | −2.2 s | −0.36 | +0.00 |
| Real 2019 strategy | −0.60 ± 0.02 | −6.1 s | −0.60 | −0.61 |

What this shows:

- **The limits help, but not enough.** They cut the unseen networks' loss to TUM from +1.16 to +0.33 places (3 tracks) and from +0.62 to +0.41 (4 tracks). The windows are wide on the early side (up to a quarter of the race, because the seen network often stops well before the plan), so at Austin and Monza the 4-track network still stops on lap 5 and 15. The limited networks still lose to TUM's VSE.
- **The race-file plan alone beats every unseen network and TUM's VSE**: −0.14 places over the old four tracks and −0.23 at Barcelona, without the network and without a single Monte Carlo run.
- **It is as good as the best trained network on the tracks the network trained on**: +0.02 ± 0.01 places and 1.0 s *faster* than v6 + compound head over five tracks, level in safety-car races. On these five tracks the network's gain over TUM comes from knowing the race file's tyre model, which the race-file plan uses directly. Its own contribution beyond that (reacting to the race as it unfolds) is about zero in position.
- **Caveat: the race-file plan knows the simulator's tyre model exactly.** The simulator runs on the same fitted degradation model the plan optimises, fitted on laps of the same 2019 race. On a real future race the tyre model would come from practice or an earlier year and be uncertain, and a plan built on it would be worse; TUM's VSE never sees the race file's tyres. The same holds, less directly, for our networks (their tyre inputs come from the race file). So this does not show that a trivial plan beats TUM in reality; it shows that **in this simulator, the network's lead over TUM is the tyre model, not learned race-craft.**

### A wrong tyre model: how much of the lead survives?

The race-file plan and the network's tyre inputs read the same degradation model the simulator races on. A real team only has an estimate. Here the strategy believes a wrong model while the simulator keeps the true one (`integration/tyre_uncertainty.py`, `evaluate_pit_network.py --tyre-error`, `NetworkVSE(believed_tires=...)`):

- per race and compound, shared by the whole field (one estimate, as from practice running): `k_0` + N(0, σ₀) s and every wear term × exp(N(0, σ_w))
- **moderate**: σ₀ = 0.3 s, σ_w = 0.3 (about the fit's own standard errors: k0 0.2–0.7 s, wear terms 20–50 %); **large**: σ₀ = 0.6 s, σ_w = 0.6 (the upper end; wear fitted without late-stint laps was off by far more, [heldout_check.md](heldout_check.md))
- drawn from (track, run, level), so both policies believe the same wrong model in the same race; TUM's VSE, the real strategies and the background drivers do not read the race file's tyres and are unchanged. A check re-raced 100 races with the exact model: positions, race times and stops identical to the earlier runs.

Policies: v6 + compound head and the race-file plan, 100 races per driver-race on all five tracks per level, same seeds ([table](evidence/pit_network/tyre_uncertainty.csv)):

| Minus TUM's VSE | Places | Race time | Green | SC/VSC | Minus real | Austin | Barcelona | Monza | Singapore | Spielberg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v6 + head, exact tyres | **−0.18 ± 0.02** | −1.2 s | −0.40 | +0.00 | −0.62 | −0.11 | −0.23 | +0.11 | −0.82 | +0.16 |
| race-file plan, exact | **−0.16 ± 0.01** | −2.2 s | −0.36 | +0.00 | −0.60 | −0.17 | −0.23 | +0.14 | −0.75 | +0.21 |
| v6 + head, moderate error | +0.27 ± 0.02 | +3.4 s | +0.03 | +0.48 | −0.17 | +0.37 | +0.26 | +0.19 | +0.16 | +0.39 |
| race-file plan, moderate | +0.19 ± 0.02 | +1.5 s | +0.00 | +0.34 | −0.25 | +0.23 | −0.11 | +0.33 | −0.15 | +0.65 |
| v6 + head, large error | +0.78 ± 0.02 | +7.3 s | +0.62 | +0.91 | +0.33 | +1.22 | +0.52 | +0.64 | +0.94 | +0.56 |
| race-file plan, large | +0.74 ± 0.02 | +6.8 s | +0.59 | +0.86 | +0.30 | +0.94 | +0.32 | +1.07 | +0.29 | +1.08 |

| Wrong minus exact tyres (same policy) | Moderate | Large |
|---|---:|---:|
| v6 + head | +0.45 ± 0.02 places, +4.4 s | +0.95 ± 0.02, +8.0 s |
| race-file plan | +0.35 ± 0.01, +3.7 s | +0.90 ± 0.02, +9.0 s |
| race-file plan minus v6 + head | −0.09 ± 0.02, −1.8 s | −0.04 ± 0.02, −0.8 s |

What this shows:

- **The lead over TUM's VSE does not survive a realistic tyre error.** With errors about the size of the fit's own standard errors, both policies lose about 0.4 places and fall behind TUM: the network by 0.27 places, the race-file plan by 0.19. In green races they are level with TUM; with a safety car TUM leads by 0.3–0.5. With large errors both are 0.75 places behind TUM and worse than the real strategies.
- **The network is not more robust than the plan; slightly less.** It loses 0.45 places to the error against the plan's 0.35, and the plan is ahead of it under both error levels (−0.09 and −0.04 places). The network learned to trust its tyre inputs; nothing in its training rewarded doubting them.
- **What the wrong model does**: at Austin the network's two-stop share falls from 92 % to 59 % (moderate) and 37 % (large), at Barcelona from 70 % to 46 % and 36 %; a wear rate believed too low makes long stints look cheap.
- **This completes the picture of rounds 6–8.** Our policies' lead over TUM in this simulator is the exact tyre model they share with it. TUM's VSE never had that model and is unaffected; against it, the honest comparison is the "moderate" row.

### Training for a wrong tyre model (network v7)

The network trusted its tyre inputs completely, because in training they were always exact. Here it trains on wrong ones: every stored run gets its own wrong tyre model at the **moderate** level (the error model above, drawn per track and run with a different key from the evaluation races, so no evaluation race repeats a training error). Only the inputs change; the runs and their outcomes are those of the true model, so the labels stay exact. The policy-iteration replay also decides on the wrong inputs, so it scores exactly what a strategy with a wrong model would get.

- `add_tyre_features(rows, tyre_error)` (`data_pipeline/train_pit_network.py`): the error is a pace offset plus a wear factor per compound, so each tyre input is linear in it. The inputs are split once into pace and wear parts and each run's error is applied with arrays; `data_pipeline/test_tyre_error_features.py` checks this against the simulator-side calculation (`tyre_uncertainty.believed_tires` + `tyre_features`) to 1e-9.
- **v7** (`train_two_stop_network.py --tyre-error moderate`, otherwise as v6: five tracks, start v1, stored compound, 4 iterations; iteration 2 best; [report](evidence/pit_network/pit_network_v7_robust.json)) and **compound head v3** (`train_compound_head.py --tyre-error moderate --timing pit_network_v7_robust.npz`; [report](evidence/pit_network/pit_compound_head_v3_robust.json)). On held-out runs with wrong inputs, v1 loses 0.25 places to the error (+0.26 vs the fixed one-stop instead of +0.01); v7 is 0.31 places better than v1 there.

Raced as v7 + head v3 (`network_head`) at every error level, the same seeds and the same error draws as the previous section ([table](evidence/pit_network/robust_training.csv)):

| Minus TUM's VSE (places) | Exact tyres | Moderate error | Large error |
|---|---:|---:|---:|
| v6 + head (trained on exact tyres) | **−0.18 ± 0.02** | +0.27 ± 0.02 | +0.78 ± 0.02 |
| **v7 + head (trained on moderate errors)** | −0.08 ± 0.02 | **−0.07 ± 0.02** | **−0.02 ± 0.02** |
| race-file plan | −0.16 ± 0.01 | +0.19 ± 0.02 | +0.74 ± 0.02 |
| v7 + head minus v6 + head | +0.10 ± 0.01 | **−0.34 ± 0.02** (−3.7 s) | **−0.80 ± 0.02** (−7.1 s) |
| v7 + head minus race-file plan | +0.08 ± 0.01 | **−0.26 ± 0.01** (−1.9 s) | **−0.76 ± 0.02** (−6.6 s) |

| v7 + head, moderate error, minus TUM | Places | Race time | Green | SC/VSC | Austin | Barcelona | Monza | Singapore | Spielberg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| | −0.07 ± 0.02 | −0.4 s | −0.32 | +0.14 | +0.22 | −0.17 | +0.21 | −0.78 | +0.18 |

What this shows:

- **Training on wrong tyres makes the network almost blind to the error.** From exact tyres to large errors it moves by 0.06 places (v6: 0.96, race-file plan: 0.90). It was trained only at the moderate level and still holds at the large one.
- **With a realistic error it is the only policy ahead of TUM's VSE**: −0.07 ± 0.02 places, 0.34 ahead of v6 and 0.26 ahead of the race-file plan. Ahead in green races (−0.32), behind with a safety car (+0.14), as before.
- **The price is the exact-tyre case**: 0.10 places worse than v6 when the tyres are known exactly. It stops twice less often (Austin is where it loses: +0.22 against TUM, v6 −0.11), because a two-stop plan relies on believing a high wear rate.
- **What it probably learned**: to lean less on the tyre inputs and more on the track inputs (location category, pit loss), which identify the five tracks it trained on. That would make it robust on these tracks but no help on a new one; this has not been tested.
- **Overall**: with tyre knowledge that is as uncertain as our own fit, the robust network keeps a small lead over TUM's VSE (−0.07 places), where every policy trained or planned on exact tyres falls behind. That, not the −0.18 of v6 with exact tyres, is the fair headline against TUM.

### Is the robust network memorising the tracks?

The leave-one-out test again, now with the robust training: for each of the five tracks, a network trained like v7 (moderate tyre errors, 4 iterations) on the other four, starting from the one-stop network without that track (`pit_network_noX`; v1 for Barcelona), saved as `pit_network_v7_noX`. Each raced its hidden track with moderate and with exact tyres; the earlier exact-trained hidden-track networks (`pit_network_v6_noX`, v4 for Barcelona) raced it again with moderate tyres. About 20 minutes ([table](evidence/pit_network/leave_one_track_out_robust.csv)).

| Places minus TUM's VSE, moderate tyre error | Austin | Monza | Singapore | Spielberg | Barcelona | All five |
|---|---:|---:|---:|---:|---:|---:|
| Robust v7, track seen | +0.22 | +0.21 | −0.78 | +0.18 | −0.17 | **−0.07 ± 0.02** |
| Robust, track hidden | +1.04 | +0.75 | +0.45 | +0.84 | +0.29 | **+0.67 ± 0.02** |
| Exact-trained, track hidden | +1.38 | +0.98 | −0.21 | +1.30 | +0.45 | +0.78 ± 0.02 |
| Race-file plan | +0.23 | +0.33 | −0.15 | +0.65 | −0.11 | +0.19 ± 0.02 |

With exact tyres: robust hidden +0.63, exact-trained hidden +0.62, race-file plan −0.16, robust v7 seen −0.08.

What this shows:

- **Yes: the robust network's lead comes from knowing the tracks.** On a hidden track it is 0.67 places behind TUM's VSE, against 0.07 ahead on the tracks it trained on. Robust training made the hidden-track result only slightly less bad (+0.78 → +0.67 with a tyre error) and not at all with exact tyres (+0.63 vs +0.62).
- **It is robust, but robustly wrong.** The hidden-track networks barely react to the tyre error (+0.63 exact, +0.67 moderate), because they learned to lean on the tyre inputs less; without the track inputs it knows, nothing tells them what a track needs. They stop twice where it does not pay (Monza 31 %, Spielberg 45 %) and hardly where it does (Austin 12 %, Barcelona 0 %).
- **On a new track with uncertain tyres the race-file plan is our best option** (+0.19), still behind TUM's VSE. TUM's VSE, trained on many seasons and tracks, is the better strategy for a track neither of our approaches has data for.
- **The fair summary of the project so far**: on tracks with our own Monte Carlo runs, the robust network beats TUM's VSE by 0.07 ± 0.02 places with realistic tyre uncertainty (0.32 in green races; TUM is better with a safety car). It does not transfer to new tracks; more tracks are the only route to that.

## Round 9: eight tracks (Melbourne, Sakhir, Suzuka added)

Three more 2019 races, fitted and checked in [fitted_parameters_study_circuits.md](fitted_parameters_study_circuits.md#more-tracks-melbourne-sakhir-suzuka-2026-11-19): Sakhir (high wear), Melbourne (low wear) and Suzuka (mixed). Their two-stop runs (20 drivers × 50 runs each) and one-stop runs onto the third compound ran overnight, 00:44–05:51, with every driver complete. Then two networks were trained on all eight tracks, like v6 and v7 (start v1, `--compounds stored`, 4 iterations), each with its compound head:

- **v8 + head v4**: exact tyres
- **v9 + head v5**: robust, trained with moderate tyre errors

Each raced 100 races per driver-race on all eight tracks with exact and with moderate tyre error, on the same seeds as before. TUM's VSE and the real strategies for the new tracks were raced once (`new_tracks_baselines_mc100`). The tables come from the new `data_pipeline/compare_policies.py`, which reproduces the round 8 table exactly ([table](evidence/pit_network/eight_tracks.csv)).

| Places minus TUM's VSE | Tyre error | All eight | Green | SC/VSC | Old five | Melbourne | Sakhir | Suzuka | Two-stop |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v8 + head | exact | −0.11 ± 0.01 | −0.32 | +0.07 | −0.15 | +0.19 | +0.02 | −0.29 | 43 % |
| Race-file plan | exact | −0.07 ± 0.01 | −0.23 | +0.07 | −0.16 | +0.59 | −0.02 | −0.30 | 37 % |
| Robust v9 + head | exact | −0.04 ± 0.01 | −0.25 | +0.13 | −0.09 | +0.37 | +0.02 | −0.27 | 39 % |
| v8 + head | moderate | +0.50 ± 0.02 | +0.27 | +0.68 | +0.46 | +0.53 | +0.56 | +0.57 | 35 % |
| Race-file plan | moderate | +0.27 ± 0.01 | +0.12 | +0.40 | +0.19 | +0.70 | +0.57 | −0.05 | 35 % |
| **Robust v9 + head** | **moderate** | **−0.01 ± 0.01** | −0.22 | +0.16 | −0.09 | +0.40 | +0.14 | −0.17 | 38 % |

Paired differences under moderate error: v9 − v8 −0.50 ± 0.01, v9 − plan −0.28 ± 0.01. On the old five tracks, v9 − v7 is −0.02 ± 0.01 at both levels (Austin −0.24, Spielberg +0.18), and v8 − v6 is +0.02 with exact tyres. All against the real strategies: v9 −0.62 (moderate), v8 −0.72 (exact).

What this shows:

- **Adding three tracks did not cost the old five.** The robust network stays level with or slightly better than v7 there.
- **The new tracks repeat the safety-car pattern.** At Melbourne, where every policy loses to TUM, the loss is mostly in SC/VSC races (v9 +0.65 with SC/VSC vs +0.10 green). TUM stops under the safety car and our policies do not. Suzuka, a two-stop track, is won by every policy (−0.17 to −0.30). At Sakhir, v9 stops twice in 92 % of races against TUM's 75 %; it wins green races (−0.09) and loses SC races (+0.32).
- **The headline barely moves.** With realistic tyre uncertainty the robust network is level with TUM's VSE over eight tracks (−0.01 ± 0.01; −0.22 in green races, +0.16 with SC/VSC), against −0.07 over five. It still beats the real strategies by 0.62 places and every policy trained or planned on exact tyres by 0.28 or more.

### Does training on more tracks help on a hidden track?

The robust leave-one-out test from round 8, now with seven training tracks per hidden track. For each of the eight tracks, a network trained like v9 on the other seven (start `pit_network_noX`, or v1 for Barcelona and the new tracks, which v1 never saw), saved as `pit_network_v9_noX`. Each raced only its hidden track. "Hidden, 4–5 tracks" is round 8's `pit_network_v7_noX` (four training tracks) for the old five, and v7 itself (five training tracks, none of them new) for the new three. "Hidden + limits" adds the plausibility limits of round 8, with widths recomputed from v8's runs on the other seven tracks ([widths](evidence/pit_network/plausibility_widths_eight.json), [table](evidence/pit_network/leave_one_track_out_eight.csv)).

| Places minus TUM's VSE, moderate tyre error | Austin | Barcelona | Melbourne | Monza | Sakhir | Singapore | Spielberg | Suzuka | All eight |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Robust v9, track seen | −0.02 | −0.18 | +0.40 | +0.19 | +0.14 | −0.78 | +0.36 | −0.17 | **−0.01 ± 0.01** |
| Hidden, trained on 7 tracks | +1.42 | +0.19 | +0.65 | +0.38 | +1.14 | +6.00 | +0.54 | −0.09 | +1.28 ± 0.02 |
| Hidden, trained on 4–5 tracks | +1.04 | +0.29 | +0.54 | +0.75 | +1.62 | +0.45 | +0.84 | +0.12 | +0.71 ± 0.02 |
| Hidden, 7 tracks + limits | +0.33 | +0.09 | +0.65 | +0.27 | +0.47 | +0.04 | +0.42 | +0.16 | **+0.30 ± 0.01** |
| Race-file plan | +0.23 | −0.11 | +0.70 | +0.33 | +0.57 | −0.15 | +0.65 | −0.05 | +0.27 ± 0.01 |

With exact tyres the hidden networks give the same picture: +1.27 with 7 tracks, +0.69 with 4–5.

What this shows:

- **More tracks helped on six of the eight hidden tracks, but not enough to matter.** Seven training tracks against four or five: Monza −0.37, Sakhir −0.48, Spielberg −0.29, Suzuka −0.21, Barcelona −0.10, but Austin +0.38 and Melbourne +0.11. Without Singapore, the hidden-track loss to TUM falls from +0.74 to +0.60 places on average. It is still far behind TUM's VSE and the race-file plan.
- **Hidden Singapore fails completely (+6.00).** The network trained on the other seven tracks never stops until the forced stop on the second-to-last lap (lap 60 of 61, in three quarters of races). Singapore's pit loss is far above every training track, and the network extrapolates it into "never worth stopping". With four training tracks the same test gave +0.45. More tracks can make extrapolation worse when the new tracks do not cover the hidden one's inputs.
- **With limits, the hidden network becomes the race-file plan.** +0.30 against the plan's +0.27 (paired difference +0.03 ± 0.01). The limits remove the implausible plans (Singapore +6.00 → +0.04), but whatever the network adds inside the window does not pay on a track it has not seen.
- **Conclusion unchanged from round 8.** On a track with its own runs, the robust network is level with TUM's VSE under realistic tyre uncertainty and the best of our policies. On a track without runs, use the race-file plan (+0.27), which is still behind TUM's VSE. Going from five to eight tracks did not produce a network that transfers. That would need many more tracks, or inputs that describe a track by what the strategy depends on (pit loss, wear, overtaking) over a range the training tracks cover.

## Round 10: reacting rivals

Until now every other driver followed their real 2019 strategy: fixed pit laps and compounds, whatever happened in the simulated race. That is how the training runs were made, too. Real rivals react: they cover an undercut and stop under a safety car. `evaluate_pit_network.py --rivals tum` now hands every other driver to TUM's supervised VSE, which decides pit laps and compounds from the race situation, while the evaluated driver follows its policy. The policy wrappers (`check_background` in `integration/fixed_lap_policy.py`) accept supervised rivals; the evaluated driver must still be `realstrategy` inside TUM's VSE, since its decision is replaced. Within the same race, 19 of 20 rivals then stop on different laps than their real strategy.

The policies of round 9 raced again on all eight tracks with reacting rivals, 100 races per driver-race on the same seeds, TUM's VSE and the real strategies included (about 27 minutes; [table](evidence/pit_network/reacting_rivals.csv)). Rivals running TUM's VSE make the simulation about 1.4 times slower.

| Places minus TUM's VSE | Tyre error | Fixed rivals (round 9) | Reacting rivals | Green | SC/VSC | Sakhir | Singapore |
|---|---|---:|---:|---:|---:|---:|---:|
| v8 + head | exact | −0.11 | +0.01 ± 0.01 | −0.24 | +0.22 | +0.15 | −0.70 |
| Race-file plan | exact | −0.07 | +0.00 ± 0.01 | −0.24 | +0.21 | +0.06 | −0.76 |
| Robust v9 + head | exact | −0.04 | +0.08 ± 0.01 | −0.16 | +0.29 | +0.56 | −0.74 |
| Race-file plan | moderate | +0.27 | +0.37 ± 0.02 | +0.17 | +0.54 | +0.67 | −0.11 |
| **Robust v9 + head** | **moderate** | **−0.01** | **+0.11 ± 0.01** | −0.14 | +0.32 | +0.49 | −0.66 |

v9 − plan under moderate error: −0.26 ± 0.01 (round 9: −0.28). Against the real strategies (now raced among reacting rivals as well): v9 −0.63 (moderate), plan −0.37.

What this shows:

- **Reacting rivals cost every policy about 0.1 places against TUM's VSE.** That includes the race-file plan, which does not use the simulator at all, so it is not only our network overfitting fixed rivals. TUM's VSE is now racing a field that decides the way it does, and it gains most in safety-car races: our policies' SC/VSC gap roughly doubles (v9 +0.16 → +0.32). Green races still go our way (v9 −0.14).
- **The robust network keeps its lead over the race-file plan** (−0.26 under moderate error) and over the real strategies (−0.63). Its ranking among our policies is unchanged.
- **Sakhir is where reacting rivals hurt most** (v9 +0.02 → +0.56 with exact tyres). v9 stops twice in 93 % of races, first on lap 13, against TUM's 75 % from lap 18. With fixed rivals that early two-stop paid; reacting rivals respond to it, and the network never saw them do so.
- **The honest headline is now behind TUM's VSE: +0.11 ± 0.01 places with realistic tyre uncertainty and reacting rivals.** The networks were trained only on runs with fixed rivals. Whether runs with reacting rivals win the gap back is the next question.

### Preview: training on runs with reacting rivals (Sakhir and Melbourne)

The batch of training runs with reacting rivals (`--rivals tum`) stopped after Sakhir and Melbourne (20 drivers each) and 7 Spielberg drivers; the other tracks and all compound runs are still to come. As a preview, two robust networks were trained on Sakhir and Melbourne alone, with the same settings as v9 (start v1, stored compounds, 4 iterations, moderate tyre errors, about 70 s each): `pit_network_v10p_rivals_two` on the runs with reacting rivals, and a control `pit_network_v10p_fixed_two` on the old runs with fixed rivals. Both race with v9's compound head v5 (trained on fixed rivals) against reacting rivals, on the seeds of the round-10 table, so v9, TUM's VSE, the real strategies and the race-file plan are paired with them (4 × about 70 s; [table](evidence/pit_network/reacting_rivals_preview.csv)).

| Sakhir + Melbourne, reacting rivals | Tyre error | Places minus TUM's VSE | Time | Green | SC/VSC | Melbourne | Sakhir | vs real |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Robust v9 + head (eight tracks, fixed-rival runs) | exact | +0.48 ± 0.03 | +2.6 s | +0.27 | +0.65 | +0.39 | +0.56 | −0.78 |
| Control: two tracks, fixed-rival runs | exact | +0.53 ± 0.03 | +3.1 s | +0.36 | +0.68 | +0.65 | +0.42 | −0.72 |
| **Two tracks, reacting-rival runs** | exact | **+0.16 ± 0.03** | +3.8 s | −0.15 | +0.42 | −0.02 | +0.34 | −1.10 |
| Race-file plan | exact | +0.32 ± 0.03 | +0.7 s | +0.14 | +0.47 | +0.59 | +0.06 | −0.93 |
| Robust v9 + head | moderate | +0.45 ± 0.03 | +2.7 s | +0.21 | +0.65 | +0.41 | +0.49 | −0.81 |
| Control | moderate | +0.66 ± 0.04 | +4.0 s | +0.49 | +0.80 | +0.81 | +0.50 | −0.60 |
| **Two tracks, reacting-rival runs** | moderate | **+0.22 ± 0.04** | +3.8 s | −0.03 | +0.42 | +0.14 | +0.29 | −1.04 |
| Race-file plan | moderate | +0.75 ± 0.04 | +3.9 s | +0.67 | +0.81 | +0.82 | +0.67 | −0.51 |

Paired differences: reacting-rival runs minus control −0.37 ± 0.03 places (exact) / −0.44 ± 0.03 (moderate); minus v9 −0.32 / −0.23; minus race-file plan −0.17 / −0.53.

- **The runs with reacting rivals are what helps.** The same training on the same two tracks with fixed-rival runs gains nothing over v9, so the 0.4 places come from the new runs and not from specialising on two tracks. The gap to TUM's VSE on these two tracks shrinks by about two thirds (+0.45 → +0.22 with moderate tyre errors), and green races are now level or better.
- **Melbourne is level with TUM's VSE** (−0.02, was +0.39 for v9). The network now makes its first stop on lap 23 (median; v9 lap 30, TUM lap 28): it stops earlier because the rivals react.
- **Sakhir improves (+0.56 → +0.34) but is not fixed.** The network still stops twice in 93 % of races from lap 14 (TUM 75 %, lap 16), and the race-file plan is still better there with exact tyres (+0.06).
- **Places improve, race time does not**: +3.8 s against TUM's VSE, 1.4 s slower than v9. The labels score finishing places, so the network buys track position (the earlier Melbourne stop) at a cost in total time. Report both metrics.
- **SC/VSC races remain the gap** (+0.42, was +0.65).
- Caveats: two tracks only; the compound head is still trained on fixed rivals; no hidden-track test. The full round (all eight tracks, compound runs, new head) needs the rest of the batch, about 27 more hours of simulation.

### Round 11: all eight tracks trained on reacting-rival runs (v10)

The batch finished on 2026-12-01 (160 two-stop and 160 compound runs with `--rivals tum`). Robust network `pit_network_v10_rivals` (start v1, stored compounds, 4 iterations, moderate tyre errors, best iteration 2, 4 min) and compound head `pit_compound_head_v6_rivals` (moderate, 2 min) were trained on them and raced with reacting rivals on the round-10 seeds ([table](evidence/pit_network/reacting_rivals_v10.csv)).

| Reacting rivals, 8 tracks | Tyre error | Places minus TUM's VSE | Time | Green | SC/VSC | Two-stop | vs real |
|---|---|---:|---:|---:|---:|---:|---:|
| Robust v9 + head v5 | moderate | +0.11 ± 0.01 | +0.7 s | −0.14 | +0.32 | 38 % | −0.63 |
| **v10 + head v6 (reacting-rival runs)** | moderate | **+0.10 ± 0.01** | +1.2 s | −0.19 | +0.35 | 24 % | −0.64 |
| Race-file plan | moderate | +0.37 ± 0.02 | +2.5 s | +0.17 | +0.54 | 35 % | −0.37 |
| v9 + head v5 | exact | +0.08 ± 0.01 | +0.3 s | −0.16 | +0.29 | 39 % | −0.66 |
| v10 + head v6 | exact | +0.09 ± 0.01 | +1.1 s | −0.21 | +0.33 | 23 % | −0.65 |

By track, v10 minus v9 (moderate): Melbourne −0.49, Singapore −0.15, Sakhir −0.09, Monza −0.04, Spielberg −0.01, Catalunya 0.00, Suzuka +0.18, Austin +0.45.

- **No overall gain**: −0.01 places vs v9, and 0.5 s slower. The preview's gain on Sakhir and Melbourne holds for Melbourne (now ahead of TUM, −0.08) but is cancelled by Austin and Suzuka.
- **v10 two-stops far less** (24 % vs 38 %): Austin 41 % (TUM 64 %, v9 88 %), Suzuka 30 % (v9 78 %, TUM 19 %). Losing Austin's two-stops costs 0.45 places there. Iterations 3–4 had more two-stops (43–47 %) but lower training score.
- The new compound head adds little (−0.014 vs stored compound on held-out runs; per-driver rule −0.093).
- Still beats the race-file plan by 0.27 under moderate tyre error, and real strategies by 0.64. SC/VSC races remain the gap (+0.35).

**Why Austin dropped: training seed, not the reacting rivals.**
- The data still favours two-stops at Austin: in the reacting-rival runs the best fixed two-stop plan beats the best one-stop by 0.69 places (19 of 20 drivers; fixed rivals 0.61, 20 of 20). Lap-to-lap noise in the runs is about the same as with fixed rivals (Austin sd 0.61 vs 0.56).
- Retraining the same recipe with `--seed 1` and `--seed 2` (best iteration 2 each time) and replaying on the held-out stored runs: Austin minus the fixed best plan is +0.34 (seed 0), +0.06 (seed 1), +0.08 (seed 2), with two-stop shares of 44 %, 76 % and 84 %. Melbourne (+0.12 / +0.44 / +0.22) and Sakhir (+0.22 / +0.67 / +0.34) swing just as much. The overall training score barely moves (−0.215 / −0.218 / −0.257 vs fixed one-stop). So **per-track results from a single training run are not reliable**: the network trades tracks against each other from seed to seed.
- Seed 2 has the best training score, so it was kept by the same rule as the best iteration: `pit_network_v10_rivals_seed2` + `pit_compound_head_v6_rivals_seed2`, raced on the same seeds ([table](evidence/pit_network/reacting_rivals_v10.csv)):

| Reacting rivals, 8 tracks | Tyre error | Places minus TUM's VSE | Time | Green | SC/VSC | Two-stop | vs real |
|---|---|---:|---:|---:|---:|---:|---:|
| **v10 seed 2 + head** | moderate | **+0.06 ± 0.01** | +0.9 s | −0.23 | +0.30 | 27 % | −0.68 |
| v10 seed 2 + head | exact | +0.06 ± 0.02 | +0.7 s | −0.24 | +0.31 | 27 % | −0.69 |

Paired, moderate: v10 seed 2 minus v9 −0.05 ± 0.01 places (+0.3 s), minus v10 seed 0 −0.04 ± 0.01, minus race-file plan −0.31 ± 0.01. By track vs v9: Melbourne −0.43, Singapore −0.23, Austin +0.12 (was +0.45), Suzuka +0.19.

- Training on reacting-rival runs does help, by about 0.05 places when the rivals react, but less than the two-track preview suggested (0.23). It is the best policy so far with reacting rivals: +0.06 behind TUM's VSE, ahead in green races (−0.23), behind under SC/VSC (+0.30).
- Austin and Suzuka stay a little worse than v9 with every seed. Melbourne is better with every seed.
**Seed ensemble (does not help).** `integration/pit_network.py` now has `EnsembleNetwork` / `save_ensemble` (kind "ensemble", the mean of the members' predicted advantages; `load_model` and `train_compound_head.py --timing` accept it; unit test in `test_pit_network.py`). `pit_network_v10_rivals_ens3` averages seeds 0, 1 and 2, with its own head `pit_compound_head_v6_rivals_ens3`:

| Reacting rivals, 8 tracks | Tyre error | Places minus TUM's VSE | Time | Green | SC/VSC | Austin | Melbourne | Suzuka |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v10 seed 2 + head | moderate | +0.06 ± 0.01 | +0.9 s | −0.23 | +0.30 | +0.18 | −0.02 | +0.17 |
| v10 3-seed ensemble + head | moderate | +0.09 ± 0.01 | +0.8 s | −0.22 | +0.35 | +0.36 | +0.01 | +0.18 |

Paired, moderate: ensemble minus seed 2 +0.03 ± 0.01 (Austin +0.18, the rest within ±0.05); ensemble minus v9 −0.02 ± 0.01. On the stored runs the ensemble ties seed 2 overall (+0.12 vs the fixed best plan each) but is worse at Austin (+0.20 vs +0.08).

- Averaging puts every track between the seeds; it does not combine each seed's best tracks. Austin is the track that depends on the seed (fewer two-stops whenever seed 0 has a say).
- What holds for every seed and the ensemble: **Melbourne about 0.4 places better than v9, Suzuka about 0.2 worse**, everything else within ±0.1 apart from Austin.
- **Fair summary of round 11**: training on reacting-rival runs gains 0.02–0.05 places over v9 when the rivals react (ensemble −0.02, seed 2 −0.05, seed 0 −0.01). Seed 2 + head stays the best single policy (+0.06 behind TUM's VSE, moderate tyre error), with the caveat that it was picked from three seeds.
- Report seed spread (or several seeds) in future tables; a single training run can move a track by ±0.3 places.

**Safety-car races with reacting rivals.** In the round-11 races, 57 % of races have an SC/VSC. TUM's VSE makes its first stop under SC/VSC in 19.5 % of them, v10 seed 2 in 8.7 %. Where TUM stops under SC and v10 does not (15 % of SC races), v10 finishes 1.16 places worse; that alone is 0.17 of its 0.26-place SC deficit (exact tyres). Where both stop under SC, v10 is still 0.38 worse.

The round-7 test (`data_pipeline/safety_car_headroom.py`, now with `--rivals`, `--timing`, `--head`, `--suffix`) on the reacting-rival runs, against v10 seed 2 + head, held-out runs 40-49 ([table](evidence/pit_network/safety_car_headroom_rivals_v10s2.csv), [grid](evidence/pit_network/safety_car_headroom_rivals_v10s2_grid.json)):

| Minus v10 seed 2 + head, SC/VSC races | Places | Time |
|---|---:|---:|
| Hindsight, changing only what it does on SC laps | −0.40 ± 0.04 | −3.1 s |
| ... of which: an SC stop before its planned stop | −0.27 ± 0.04 | −1.3 s |
| ... an SC stop after its planned stop (waiting) | −0.10 ± 0.02 | −0.9 s |
| ... a second stop under SC | −0.06 ± 0.02 | −1.0 s |
| Stop under SC once progress ≥ 0.2 (best on training runs) | 0.00 | 0.0 s |
| Second stop under SC (best: ≥ 40 laps left, i.e. never) | 0.00 | 0.0 s |
| Hold up to 1 lap for an SC | +0.05 ± 0.04 | 0.0 s |
| SC lowers the bar to 0.5 places | +0.09 ± 0.03 | +1.2 s |

- Same answer as round 7: **no blanket rule helps**, even with reacting rivals. Stopping under every early SC loses (+0.15 held-out at progress ≥ 0.1); later SCs come after the network has already stopped.
- The headroom is real (−0.40 places in SC races, two thirds of it from taking an SC that comes before the planned stop), but it needs a selective decision: which SC to take. TUM's VSE makes that call per situation.
- Next: a learned SC decision. (1) Upweight SC/VSC rows in training or train a separate SC head on them (no new simulation); (2) clone TUM's VSE's choice on SC laps; (3) SC-specific inputs (laps since the SC came out, rivals pitting this lap), which need new runs.

### Round 12: pit loss at the current flag as an input (v11)

TUM's race files already make a stop cheaper under SC/VSC (`t_pitdrive_*_sc`, `*_fcy`): green 19–26 s, SC 4–22 s, on average about 40 % cheaper (16 % at Singapore, 77 % at Spielberg). The network's `PitLoss_s` input was always the green value, with only a yes/no SC/VSC flag. New input `PitLossNow_s` = green pit loss minus the race file's SC or VSC saving (`neutral_pit_savings` in `integration/pit_network.py`; built from the race file in training, from `race.track` live; unit tests in `test_pit_network.py`, the live-equals-recorded test passes). Old networks ignore it (they keep their own input list).

`pit_network_v11_pitlossnow_seed{0,1,2}` = v10's recipe with the new input, three seeds, each with its own head `pit_compound_head_v7_pitlossnow_seed{0,1,2}`, raced with reacting rivals on the round-10 seeds ([table](evidence/pit_network/reacting_rivals_v11.csv)):

| Reacting rivals, moderate tyre error | Training score | Places vs TUM | Time | Green | SC/VSC | Stop under SC (exact) |
|---|---:|---:|---:|---:|---:|---:|
| v10 seed 0 | −0.248 | +0.10 ± 0.01 | +1.2 s | −0.19 | +0.35 | 8.6 % |
| v10 seed 2 | −0.257 | +0.06 ± 0.01 | +0.9 s | −0.23 | +0.30 | 8.7 % |
| v11 seed 0 | −0.224 | +0.11 ± 0.01 | +1.1 s | −0.18 | +0.35 | 8.9 % |
| **v11 seed 1** | **−0.266** | **+0.01 ± 0.01** | **+0.2 s** | −0.24 | **+0.22** | 9.2 % |
| v11 seed 2 | −0.179 | +0.15 ± 0.01 | +1.4 s | −0.13 | +0.39 | 7.0 % |
| TUM's VSE | | 0 | 0 | 0 | 0 | 19.5 % |

(Training score: held-out stored races, places vs the fixed one-stop, lower is better.) With exact tyres v11 seed 1 is −0.02 ± 0.01 (ahead of TUM). Paired, moderate: v11 seed 1 − v10 seed 2 −0.05 ± 0.01; − v9 −0.10 ± 0.01. Same seed: v11 s0 − v10 s0 +0.01, v11 s2 − v10 s2 +0.09.

- **v11 seed 1 is the first policy level with TUM's VSE when the rivals react** (+0.01 moderate, −0.02 exact), with the smallest SC gap so far (+0.22) and +0.2 s race time.
- **The new input is not the reason.** Averaged over seeds v11 (+0.09) is no better than v10, and the network stops under SC no more often (7–9 % for every seed, TUM 19.5 %). It could already infer the saving from the SC flag and the track's green pit loss. The missing SC stops are a decision problem, not missing information.
- **Seed selection works**: in v10 and in v11 the seed with the best training score raced best. Training several seeds and keeping the best training score is worth about 0.05–0.1 places; report the spread (v11: +0.01 to +0.15).
- v11 seed 1 is kept as the best policy (it also uses the more informative input). Next for SC: a learned SC decision (upweight SC rows / SC head / clone TUM on SC laps), see above.

### Round 13: safety-car laps weighted up in training (v12)

Option 1 from round 11: SC/VSC rows are rare in the training data, so the network might be ignoring them. New option `--sc-weight W` in `train_two_stop_network.py` repeats every SC/VSC training row W times (validation rows are not repeated); otherwise v11's recipe (same inputs, moderate tyre error, reacting-rival runs). `pit_network_v12_scw{5,10}_seed{0,1,2}`; the seed with the best training score (W = 5, seed 1) got its head `pit_compound_head_v8_w5s1` and was raced ([table](evidence/pit_network/reacting_rivals_v12.csv)).

Replay on held-out stored runs (exact tyres, places vs the fixed best plan, lower is better, mean of three seeds):

| Weight | Training score | Stop under SC (replay) | SC races | Green races | All |
|---|---:|---:|---:|---:|---:|
| 1 (v11) | −0.223 | 4.9 % | +0.05 | +0.18 | +0.13 |
| 5 | −0.211 | 14.2 % | +0.11 | +0.16 | +0.14 |
| 10 | −0.213 | 15.4 % | +0.11 | +0.13 | +0.12 |

Raced with reacting rivals (places vs TUM's VSE):

| | Exact | Moderate | Time (moderate) | Green | SC/VSC | Stop under SC (race) | Two-stop |
|---|---:|---:|---:|---:|---:|---:|---:|
| v11 seed 1 | −0.02 ± 0.01 | +0.01 ± 0.01 | +0.2 s | −0.24 | +0.22 | 8.8–9.2 % | 39 % |
| v12 W5 seed 1 | −0.03 ± 0.01 | +0.00 ± 0.01 | +0.5 s | −0.28 | +0.24 | 9.0–9.6 % | 35 % |

Paired v12 − v11: −0.01 ± 0.01 places with both tyre settings, +0.2 s.

- **Weighting changes the replay behaviour but not the race result.** On the stored runs the network stops under SC about three times as often, yet SC races get worse (+0.05 → +0.11): the early SC stops push it into a second stop that costs the saving back. In full races the SC stop rate does not move at all (9 %).
- **v12 W5 seed 1 is level with v11 seed 1** (the gains are in green races, within seed noise). Neither weight beats v11 on average.
- **Conclusion for SC:** the gap to TUM is not the network ignoring rare SC rows. Pitting under every SC is not right either; the network cannot tell which SC stops pay off. Remaining options: learn from TUM's decisions on SC laps (needs recorded TUM decisions, a few hours of simulation), or new SC inputs (laps since the SC came out, rivals that just pitted; needs a new ~28 h batch).

### Round 14: the live safety-car flag (bug fix)

Found while building a "TUM decides on SC laps" hybrid for option 3 (learn from TUM). The simulator writes the flag of lap L (`race.flagstates[L]`) only after the strategy decisions of lap L (`Race.__handle_vse` runs before the FCY handling sets it). The training rows are recorded after the race (`integration/situations.py`), so their SC/VSC laps carry the real flag; but `NetworkVSE` read `flagstates[L]` while deciding and **always saw "G"**. Every race evaluation of rounds 1–13 had a network that was never told a safety car was out (the flag one-hot and, since round 12, `PitLossNow_s`). The existing live-equals-recorded test used a race without an SC on the decision laps.

Fix: `NetworkVSE.decide_pitstop` takes the flag from the driver's active FCY phase (`fcy_types`, what TUM's VSE uses) while deciding; after the race `situation()` still reads `flagstates`. New test `test_live_flag_under_safety_car_equals_the_recorded_one` (seed 5, SC on laps 45–51) fails on the old code and passes now. No network was retrained.

Also new: race policy `network_head_tumsc` (`evaluate_pit_network.py`; `NetworkVSE(tum_when_neutral=True)`): the driver is "supervised" in TUM's VSE and on SC/VSC laps (fewer than two stops, before the last lap) does what TUM decides; the network decides every other lap.

Reacting rivals, same seeds as round 10 ([table](evidence/pit_network/reacting_rivals_flagfix.csv)); places vs TUM's VSE, lower is better:

| | Exact | Moderate | Time (moderate) | Green | SC/VSC (moderate) | Stop under SC (exact) | Two-stop | vs real (moderate) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v11 seed 1, before fix | −0.02 | +0.01 | +0.2 s | −0.24 | +0.22 | 9.2 % | 39 % | −0.74 |
| **v11 seed 1, flag fix** | **−0.28** | **−0.24** | **−1.6 s** | −0.24 | **−0.25** | 20.4 % | 44 % | −0.99 |
| v12 SC ×5 seed 1, before fix | −0.03 | +0.00 | +0.5 s | −0.28 | +0.24 | 9.0 % | 35 % | −0.74 |
| **v12 SC ×5 seed 1, flag fix** | **−0.29** | **−0.26** | **−1.4 s** | −0.28 | **−0.23** | 22.6 % | 41 % | −1.00 |
| hybrid (v12 + TUM on SC laps) | −0.19 | −0.16 | −0.7 s | −0.28 | −0.06 | 16.7 % | 37 % | −0.90 |
| TUM's VSE | 0 | 0 | 0 | 0 | 0 | 19.5 % | 24 % | |

All ± 0.01. Paired: fix − before −0.26 ± 0.01 (v11 and v12, both tyre settings), entirely in SC/VSC races (−0.47; green ±0.00), every track better (−0.11 to −0.42). v12 − v11 (both fixed) −0.01 ± 0.01. Hybrid − v12 fixed +0.10 ± 0.01 (SC races +0.18).

- **The SC gap of rounds 1–13 was this bug, not a learning problem.** With the flag the network stops under SC/VSC as often as TUM (20–23 % vs 19.5 %) and wins the SC races by about 0.25 places.
- **Best result so far: about 0.25 places ahead of TUM's VSE with reacting rivals and realistic tyre errors**, 1.4–1.6 s faster per race, about 1.0 place ahead of the real 2019 strategies; ahead on seven tracks, level at Monza.
- **Round 13's weighting adds nothing** (v12 = v11 once both see the flag); its replay gain came from the recorded flags.
- **Copying TUM's SC calls would make it worse** (hybrid +0.18 in SC races), so option 3 is dropped.
- **Earlier race tables (rounds 1–13) understate every network** in SC races; the training labels are unaffected (replays use the recorded flags). The tables the write-up uses are re-raced below.
- **Own phase, not the leader's.** The leader's FCY phase equals the recorded flag on every lap (measured on 40 seeds each at Spielberg, Monza and Melbourne, every lap of the races with an SC/VSC: 100 % vs 98 % for the driver's own phase, which differs for lapped cars), but raced it is 0.07 ± 0.00 worse (v12, exact: −0.22 vs −0.29; SC races +0.13): the simulator charges the cheap SC/VSC pit stop by the driver's own phase (`Race` pit-loss code, `idxs_act_phase[idx]`). The adapter keeps the driver's own phase. The hybrid also gates on the driver's own phase.
- The races are deterministic: v11 seed 1 raced twice with the same code gives byte-identical `runs.csv`.
- Also fixed: the race and data scripts started 28 workers by default, about 1 GB each; with other programs open Windows then failed to load TensorFlow in some workers ("paging file too small") and the run died. `--jobs` now defaults to 0 = as many as fit in free memory (`integration/workers.py`).

#### Round 14 tables: every write-up table re-raced with the fix

Same networks, heads, tracks, policies and seeds as the original folders (`integration/output/refix_races.sh`, folders named `…fix…`); TUM, the race-file plan and the real strategies are unchanged. Places vs TUM's VSE, lower is better, all ± 0.01 (hidden tracks ± 0.02).

Fixed rivals, eight tracks ([table](evidence/pit_network/eight_tracks_fix.csv); before: [eight_tracks.csv](evidence/pit_network/eight_tracks.csv)):

| | Exact, before → fixed | Moderate, before → fixed | SC/VSC (moderate, fixed) | vs real (moderate, fixed) |
|---|---:|---:|---:|---:|
| v8 (exact tyres) | −0.11 → −0.31 | +0.50 → +0.31 | +0.34 | −0.30 |
| **v9 (robust)** | −0.04 → **−0.24** | −0.01 → **−0.20** | −0.19 | −0.82 |
| race-file plan | −0.07 | +0.27 | +0.40 | −0.34 |

v9 − plan (moderate) −0.47 ± 0.01 (before −0.28); v9 − v8 (moderate) −0.51.

Reacting rivals ([table](evidence/pit_network/reacting_rivals_fix.csv)):

| | Exact, before → fixed | Moderate, before → fixed | Time (moderate, fixed) | Green | SC/VSC | Stop under SC (exact, fixed) | vs real |
|---|---:|---:|---:|---:|---:|---:|---:|
| v9 | +0.08 → −0.15 | +0.11 → −0.12 | −1.1 s | −0.14 | −0.10 | 16.8 % | −0.87 |
| v10 seed 2 | +0.06 → −0.26 | +0.06 → −0.24 | −1.2 s | −0.23 | −0.25 | 19.6 % | −0.99 |
| v11 seed 1 | −0.02 → −0.28 | +0.01 → −0.24 | −1.6 s | −0.24 | −0.25 | 20.4 % | −0.99 |
| **v12 SC ×5 seed 1** | −0.03 → **−0.29** | +0.00 → **−0.26** | −1.4 s | −0.28 | −0.23 | 22.6 % | −1.00 |
| race-file plan | +0.00 | +0.37 | +2.5 s | +0.17 | +0.54 | | −0.37 |

v12 − v9 −0.13 ± 0.01 (moderate): training on reacting-rival runs is worth about 0.12 places. v12 − v11 −0.01 ± 0.01. v12 − plan −0.63 ± 0.01.

Hidden tracks, fixed rivals ([table](evidence/pit_network/leave_one_track_out_eight_fix.csv); before: [leave_one_track_out_eight.csv](evidence/pit_network/leave_one_track_out_eight.csv)):

| Moderate tyre error | Before | Fixed |
|---|---:|---:|
| seen v9 | −0.01 | −0.20 |
| hidden of 8 | +1.28 | +0.84 (Singapore +4.75; other seven about +0.28, before about +0.60) |
| hidden of 8 + limits | +0.30 | **+0.18** |
| hidden of 5 | +0.71 | +0.45 |
| race-file plan | +0.27 | +0.27 |

Hidden of 8 + limits − plan −0.09 ± 0.01 (before +0.03): with the fix the limited hidden-track network is slightly better than the race-file plan, but still behind TUM. Hidden of 8 − hidden of 5 is −0.23 without Singapore (before −0.14): seven training tracks beat four or five on six of eight hidden tracks, not at Austin (+0.17) or Singapore (+4.72).

What the fix is worth, paired race by race on the same seeds ([fixed rivals](evidence/pit_network/flagfix_effect_fixed_rivals.csv), [reacting rivals](evidence/pit_network/flagfix_effect_reacting_rivals.csv)):

| Fixed − before, places | Rivals | Exact | Moderate | Green | SC/VSC (moderate) | Time (moderate) |
|---|---|---:|---:|---:|---:|---:|
| v8 | fixed | −0.20 | −0.19 | +0.00 | −0.35 | −1.4 s |
| v9 | fixed | −0.19 | −0.20 | +0.00 | −0.36 | −1.6 s |
| v9 | reacting | −0.23 | −0.23 | +0.00 | −0.42 | −1.6 s |
| v10 seed 2 | reacting | −0.32 | −0.30 | +0.00 | −0.55 | −2.0 s |

All ± 0.01; every track better for every network. Green races are identical race by race, so the fix changes nothing outside SC/VSC laps. Rebuilding the old leave-one-out table from the old folders with the same `compare_policies.py` command reproduces it exactly. The round 8 five-track tables (v4–v7 seen, wrong tyre model) were not re-raced.

#### Step-9 model comparison re-raced with the fix (2026-12-02)

`notebooks/4_9_model_comparison.ipynb`, Part B was raced on 2026-11-20, before the fix. Same exported models (`integration/models/compare_*.npz`), head v4, seeds and fixed rivals; now with exact and moderate tyre error (`integration/output/compare_fix_races.sh`, folders `compare_*fix_{exact,moderate}_mc100`, 45 min). Part A (replay) is unaffected. Places vs TUM's VSE:

| Model | Before fix (exact) | Fix, exact | Fix, SC/VSC races | Fix, moderate |
|---|---:|---:|---:|---:|
| Gradient boosting | −0.02 | **−0.25** | −0.25 | +0.37 |
| MLP (retrained in the notebook) | −0.02 | −0.22 | −0.21 | +0.45 |
| Random forest | −0.07 | −0.21 | −0.16 | +0.48 |
| Decision tree | +0.03 | −0.11 | −0.06 | +0.41 |
| Logistic regression | +0.52 | +0.18 | +0.09 | +0.84 |
| v9 robust (reference) | | −0.23 | −0.22 | −0.20 |

All ± 0.02–0.04. Fix − before: green exactly 0.00, SC/VSC −0.23 to −0.60. Gradient boosting − MLP −0.03 (p 0.02) exact, −0.08 (p 0.009) moderate; random forest = MLP. Every step-9 model is exact-trained and loses to TUM with moderate tyre error, while v9 (moderate-trained MLP) stays at −0.20: the training on tyre error matters more than the model family. Tables: `notebooks/output/model_comparison/simulator_vs_tum_fix.csv`, `flagfix_effect_model_comparison.csv`.

Robust step-9 models (notebook Part C, 2026-12-02): gradient boosting and the MLP retrained with moderate tyre errors (tyre inputs from a wrong tyre model per run, as v9; same 3-round protocol), head v5 robust, models `compare_{gradient_boosting,mlp}_moderate.npz`, runs `compare_*_moderatefix_{exact,moderate}_mc100`. Vs TUM, exact / moderate: gradient boosting −0.24 / −0.18, MLP −0.23 / −0.21, v9 −0.23 / −0.20 (all ± 0.02). Gradient boosting − MLP +0.03 (p 0.06) moderate, −0.01 exact; both level with v9; robust − exact-trained −0.55 (GB) and −0.66 (MLP) under moderate error, ±0.01 with exact tyres. So with robust training the model family makes no difference; the MLP stays the choice. Tables `simulator_vs_tum_robust.csv`, `head_to_head_robust.csv`.


### Round 15: the field closes up behind the safety car (re-check)

Building Barcelona 2025 showed that TUM's safety car leaves every car that has not yet crossed the line up to a lap behind. All
rounds before this one raced with it. Cars more than 40 s behind the leader when the safety car goes in, 2019:

| Real races (10 periods, races without a red flag) | TUM's simulator (per track) | With `integration/safety_car_queue.py` |
|---:|---:|---:|
| 2.3 % | 27–43 % | 2–13 % |

A second correction concerns Suzuka: `fit_traffic.py` ignored the quadratic part of the tyre wear, so the time a car loses while
it is attacked (`t_duel`) was measured as 0.33 s instead of 0.05 s (also `t_gap_overtake` 1.42 → 1.63). Monza and Barcelona 2019
move by about one standard error and were left alone.

Same networks, heads, seeds and tracks as round 14, nothing retrained, 20 × 100 races per track. `evaluate_pit_network.py --safety-car closed_up`;
the 54 % of races without a safety car are identical and copied with `--reuse`. Places vs TUM's VSE, lower is better, ± 0.01–0.02:

| Moderate tyre error | Round 14 | + safety car | + Suzuka | SC/VSC races, round 14 → both | Time vs TUM (both) | vs real (both) |
|---|---:|---:|---:|---:|---:|---:|
| **Reacting rivals** | | | | | | |
| **v12 SC ×5 seed 1** | −0.26 | −0.26 | **−0.26** | −0.23 → −0.23 | −1.4 s | −1.01 |
| v9 | −0.12 | −0.13 | −0.12 | −0.10 → −0.10 | −1.0 s | −0.87 |
| race-file plan | +0.37 | +0.43 | +0.43 | +0.54 → +0.65 | +2.5 s | −0.32 |
| **Fixed rivals** | | | | | | |
| **v9** | −0.20 | −0.23 | **−0.22** | −0.19 → −0.24 | −2.2 s | −0.82 |
| v8 (exact-trained) | +0.31 | +0.30 | +0.30 | +0.34 → +0.33 | +3.5 s | −0.29 |
| race-file plan | +0.27 | +0.28 | +0.29 | +0.40 → +0.43 | +1.5 s | −0.31 |

With exact tyres: v12 −0.29 → −0.29, v9 −0.15 → −0.15 (reacting) and −0.24 → −0.25 (fixed), v8 −0.31 → −0.34, plan +0.00 → +0.03 and −0.07 → −0.09.
Suzuka, v12 moderate: −0.31 → −0.34 (safety car) → −0.30 (both).

- **The conclusions of round 14 hold.** No network moves by more than 0.03 places over all tracks. The lead over TUM's VSE is not an artefact of the
  safety car. Every policy raced under the same wrong safety car, so the error largely cancelled in the comparison.
- The single races do change (in a quarter of the safety-car races the driver finishes in another place, v12 changes its plan in 12 %), only the average difference does not.
- The largest track change for a network is 0.13 places (v9 at Barcelona with fixed rivals −0.47 → −0.60, v12 at Sakhir −0.15 → −0.06), so quote the
  per-track numbers from the new tables.
- The simple race-file plan gets worse in safety-car races, so the networks' lead over it grows (v12 −0.63 → −0.69).

Not re-raced: v10, v11, the hidden-track tables and the step-9 model comparison. The networks were trained on runs with TUM's safety car; retraining
was not tested. Tables: [reacting](evidence/pit_network/reacting_rivals_closed_up_suzuka.csv), [fixed](evidence/pit_network/eight_tracks_closed_up_suzuka.csv);
safety car only: [reacting](evidence/pit_network/reacting_rivals_closed_up.csv), [fixed](evidence/pit_network/eight_tracks_closed_up.csv).
The committed Suzuka race file is unchanged; the corrected one is made with the two commands below.

```sh
.venv-data/Scripts/python data_pipeline/fit_traffic.py --year 2019 --round 17 --out integration/output/parameters/suzuka_fixed_traffic/Suzuka_2019_traffic.json
.venv-tum/Scripts/python integration/write_fitted_pars.py --fit notes/evidence/fitted_parameters/Suzuka_2019_fit.json --traffic integration/output/parameters/suzuka_fixed_traffic/Suzuka_2019_traffic.json --out integration/output/parameters/suzuka_fixed_traffic/pars_Suzuka_2019_fitted.ini
# then evaluate_pit_network.py as in round 14 plus --safety-car closed_up --reuse <round 14 folder>; Suzuka again with --race-files integration/output/parameters/suzuka_fixed_traffic
```


## Next

1. ~~Training runs with reacting rivals~~ done (rounds 10–11). ~~SC/VSC races~~ explained and fixed (round 14: the live flag). Keep a race-file-plan baseline and the tyre-error rows in every table.
2. If a track has to be raced without runs: the hidden-track network with plausibility limits (round 14: +0.18 vs TUM, 0.09 ahead of the race-file plan; before the fix it only matched the plan). Both stay behind TUM's VSE.
3. More tracks only if they widen the input range (a high-pit-loss track like Singapore, a low-wear one like Melbourne). Round 9 shows three more tracks of similar character do not produce transfer.
4. Seminar write-up (after round 14): with realistic tyre uncertainty the robust network is about 0.20 places ahead of TUM's VSE on eight tracks with fixed rivals, and about 0.25 ahead (v11/v12, 1.4–1.6 s faster per race) when the rivals react through TUM's VSE; it wins the SC/VSC races too and beats the real 2019 strategies by 0.8–1.0 places and the race-file plan by about 0.5–0.6. It does not reach TUM on tracks without their own runs (hidden of 8 + limits +0.18, slightly ahead of the race-file plan). Every earlier table (rounds 1–13) was raced with the green-flag bug.

## Reproduce

```sh
.venv-train/Scripts/python.exe data_pipeline/train_pit_network.py                  # GPU if the CUDA build is installed
.venv-train/Scripts/python.exe data_pipeline/train_pit_network.py --holdout-track Monza --name pit_network_noMonza
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --runs 100 --jobs 28
.venv-data/Scripts/python.exe data_pipeline/summarise_evaluation.py integration/output/evaluation/pit_network_v1_mc100 --base network_tum
# round 2
.venv-train/Scripts/python.exe data_pipeline/train_stopping_network.py --iterations 4
.venv-train/Scripts/python.exe data_pipeline/stopping_headroom.py
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v2.npz --policies network network_tum --out integration/output/evaluation/pit_network_v2_mc100
.venv-tum/Scripts/python.exe integration/check_tum_as_fixed.py --track Spielberg --races 30
# round 3 (two stops, Austin)
.venv-tum/Scripts/python.exe integration/two_stop_generator.py --track Austin --runs 50 --jobs 28
.venv-train/Scripts/python.exe data_pipeline/train_two_stop_network.py --tracks Austin --start integration/models/pit_network_v1.npz --compounds stored --name pit_network_v3_two_stop --iterations 4
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v3_two_stop.npz --tracks Austin --policies network_two --out integration/output/evaluation/pit_network_v3_austin_mc100
# round 4 (two stops, all tracks); then append its runs.csv to pit_network_v1_mc100/runs.csv as all_tracks_two_stop_mc100/runs.csv
.venv-tum/Scripts/python.exe integration/two_stop_generator.py --track Singapore --runs 50 --jobs 28        # and Monza, Spielberg
.venv-train/Scripts/python.exe data_pipeline/train_two_stop_network.py --start integration/models/pit_network_v1.npz --compounds stored --name pit_network_v4_two_stop --iterations 4
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v4_two_stop.npz --policies network_two --out integration/output/evaluation/pit_network_v4_mc100
.venv-data/Scripts/python.exe data_pipeline/summarise_evaluation.py integration/output/evaluation/all_tracks_two_stop_mc100 --base network_two
# round 5 (compound choice); then append its runs.csv to those of v1 and v4 as all_tracks_compound_mc100/runs.csv
.venv-tum/Scripts/python.exe integration/compound_runs.py --runs 50 --jobs 28
.venv-train/Scripts/python.exe data_pipeline/train_two_stop_network.py --iterations 4
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v5_compound.npz --policies network_choice --out integration/output/evaluation/pit_network_v5_mc100
.venv-data/Scripts/python.exe data_pipeline/summarise_evaluation.py integration/output/evaluation/all_tracks_compound_mc100 --base network_choice
# round 6 (compound head on v4); then append its runs.csv as all_tracks_head_mc100/runs.csv
.venv-train/Scripts/python.exe data_pipeline/train_compound_head.py
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v4_two_stop.npz --policies network_head network_rule --out integration/output/evaluation/pit_compound_head_v1_mc100
.venv-data/Scripts/python.exe data_pipeline/summarise_evaluation.py integration/output/evaluation/all_tracks_head_mc100 --base network_head
# round 7 (safety-car headroom)
.venv-train/Scripts/python.exe data_pipeline/safety_car_headroom.py
# round 8 (Barcelona); all_five_tracks_mc100/runs.csv = real, tum, network_head (renamed v4_head) of
# all_tracks_head_mc100 and catalunya_unseen_v4_mc100, plus pit_network_v6_mc100 (network_two -> v6, network_head -> v6_head)
.venv-tum/Scripts/python.exe integration/write_fitted_pars.py --fit notes/evidence/fitted_parameters/Catalunya_2019_fit.json
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v4_two_stop.npz --tracks Catalunya --policies real tum network_two network_head --out integration/output/evaluation/catalunya_unseen_v4_mc100
.venv-tum/Scripts/python.exe integration/two_stop_generator.py --track Catalunya --runs 50 --jobs 28
.venv-tum/Scripts/python.exe integration/compound_runs.py --tracks Catalunya --runs 50 --jobs 28
.venv-train/Scripts/python.exe data_pipeline/train_two_stop_network.py --tracks Austin Monza Singapore Spielberg Catalunya --start integration/models/pit_network_v1.npz --compounds stored --name pit_network_v6_five_tracks --iterations 4
.venv-train/Scripts/python.exe data_pipeline/train_compound_head.py --tracks Austin Monza Singapore Spielberg Catalunya --timing integration/models/pit_network_v6_five_tracks.npz --name pit_compound_head_v2
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v6_five_tracks.npz --tracks Spielberg Monza Singapore Austin Catalunya --policies network_two network_head --compound-head integration/models/pit_compound_head_v2.npz --out integration/output/evaluation/pit_network_v6_mc100
.venv-data/Scripts/python.exe data_pipeline/summarise_evaluation.py integration/output/evaluation/all_five_tracks_mc100 --base v6_head
# round 8, leave one track out: for X in Austin Monza Singapore Spielberg, SET v4 (other old tracks) and v6 (plus Catalunya)
.venv-train/Scripts/python.exe data_pipeline/train_two_stop_network.py --tracks <other tracks> --start integration/models/pit_network_noX.npz --compounds stored --name pit_network_SET_noX --iterations 4
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_SET_noX.npz --tracks X --policies network_two --out integration/output/evaluation/loo_SET_noX_mc100
# round 8, plausibility limits and the race-file plan (Catalunya: --model pit_network_v4_two_stop.npz)
.venv-tum/Scripts/python.exe integration/race_file_plan.py
.venv-tum/Scripts/python.exe integration/race_file_plan.py --widths integration/output/evaluation/all_five_tracks_mc100/runs.csv --policy v6
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v6_noX.npz --tracks X --policies network_limited race_file_plan --out integration/output/evaluation/limits_v6_noX_mc100
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v4_noX.npz --tracks X --policies network_limited --out integration/output/evaluation/limits_v4_noX_mc100
# round 8, robust network v7 (trained on moderate tyre errors), raced at LEVEL exact, moderate and large
.venv-train/Scripts/python.exe data_pipeline/train_two_stop_network.py --tracks Austin Monza Singapore Spielberg Catalunya --start integration/models/pit_network_v1.npz --compounds stored --name pit_network_v7_robust --iterations 4 --tyre-error moderate
.venv-train/Scripts/python.exe data_pipeline/train_compound_head.py --tracks Austin Monza Singapore Spielberg Catalunya --timing integration/models/pit_network_v7_robust.npz --name pit_compound_head_v3_robust --tyre-error moderate
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v7_robust.npz --tracks Spielberg Monza Singapore Austin Catalunya --policies network_head --compound-head integration/models/pit_compound_head_v3_robust.npz --tyre-error LEVEL --out integration/output/evaluation/robust_v7_LEVEL_mc100
# round 8, robust leave one track out: for X in all five (start pit_network_noX, v1 for Catalunya)
.venv-train/Scripts/python.exe data_pipeline/train_two_stop_network.py --tracks <other four> --start integration/models/pit_network_noX.npz --compounds stored --name pit_network_v7_noX --iterations 4 --tyre-error moderate
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v7_noX.npz --tracks X --policies network_two --tyre-error LEVEL --out integration/output/evaluation/loo_robust_noX_LEVEL_mc100
# round 8, wrong tyre model (LEVEL moderate and large)
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v6_five_tracks.npz --tracks Spielberg Monza Singapore Austin Catalunya --policies network_head race_file_plan --compound-head integration/models/pit_compound_head_v2.npz --tyre-error LEVEL --out integration/output/evaluation/tyre_error_LEVEL_mc100
# round 9 (eight tracks); T = Austin Monza Singapore Spielberg Catalunya Sakhir Melbourne Suzuka
.venv-tum/Scripts/python.exe integration/two_stop_generator.py --track Sakhir --runs 50 --jobs 28             # and Melbourne, Suzuka
.venv-tum/Scripts/python.exe integration/compound_runs.py --tracks Sakhir Melbourne Suzuka --runs 50 --jobs 28
.venv-train/Scripts/python.exe data_pipeline/train_two_stop_network.py --tracks $T --start integration/models/pit_network_v1.npz --compounds stored --name pit_network_v8_eight_tracks --iterations 4
.venv-train/Scripts/python.exe data_pipeline/train_compound_head.py --tracks $T --timing integration/models/pit_network_v8_eight_tracks.npz --name pit_compound_head_v4
.venv-train/Scripts/python.exe data_pipeline/train_two_stop_network.py --tracks $T --start integration/models/pit_network_v1.npz --compounds stored --name pit_network_v9_robust_eight --iterations 4 --tyre-error moderate
.venv-train/Scripts/python.exe data_pipeline/train_compound_head.py --tracks $T --timing integration/models/pit_network_v9_robust_eight.npz --name pit_compound_head_v5_robust --tyre-error moderate
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --tracks Sakhir Melbourne Suzuka --policies real tum race_file_plan --out integration/output/evaluation/new_tracks_baselines_mc100
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v8_eight_tracks.npz --compound-head integration/models/pit_compound_head_v4.npz --tracks $T --policies network_head race_file_plan --tyre-error LEVEL --out integration/output/evaluation/eight_v8_LEVEL_mc100
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v9_robust_eight.npz --compound-head integration/models/pit_compound_head_v5_robust.npz --tracks $T --policies network_head --tyre-error LEVEL --out integration/output/evaluation/eight_v9_LEVEL_mc100
.venv-data/Scripts/python.exe data_pipeline/compare_policies.py --base all_five_tracks_mc100:tum new_tracks_baselines_mc100:tum --real all_five_tracks_mc100:real new_tracks_baselines_mc100:real --policy v8=eight_v8_exact_mc100:network_head eight_v8_moderate_mc100:network_head --policy v9=eight_v9_exact_mc100:network_head eight_v9_moderate_mc100:network_head --policy plan=eight_v8_exact_mc100:race_file_plan eight_v8_moderate_mc100:race_file_plan --diff v9-v8 v9-plan --out notes/evidence/pit_network/eight_tracks.csv
# round 9, leave one track out: for X in all eight, OTHERS = the other seven, START = pit_network_noX (v1 for Catalunya and the new tracks)
.venv-train/Scripts/python.exe data_pipeline/train_two_stop_network.py --tracks $OTHERS --start $START --compounds stored --name pit_network_v9_noX --iterations 4 --tyre-error moderate
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v9_noX.npz --tracks X --policies network_two --tyre-error LEVEL --out integration/output/evaluation/loo8_robust_noX_LEVEL_mc100
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v7_robust.npz --tracks Sakhir Melbourne Suzuka --policies network_two --tyre-error LEVEL --out integration/output/evaluation/new_tracks_unseen_v7_LEVEL_mc100
.venv-tum/Scripts/python.exe integration/race_file_plan.py --tracks $T --widths integration/output/evaluation/eight_v8_exact_mc100/runs.csv --policy network_head --out notes/evidence/pit_network/plausibility_widths_eight.json
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v9_noX.npz --tracks X --policies network_limited --tyre-error moderate --widths notes/evidence/pit_network/plausibility_widths_eight.json --out integration/output/evaluation/loo8_limited_noX_moderate_mc100
# leave-one-out table: compare_policies.py with --policy seen_v9=..., hidden_of_8=<loo8_robust folders>, hidden_of_8_limited=<loo8_limited folders>,
# hidden_of_5=<loo_robust folders + new_tracks_unseen_v7 folders>, plan=... --out notes/evidence/pit_network/leave_one_track_out_eight.csv
# round 10 (reacting rivals)
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v9_robust_eight.npz --compound-head integration/models/pit_compound_head_v5_robust.npz --tracks $T --policies real tum network_head race_file_plan --rivals tum --out integration/output/evaluation/rivals_v9_exact_mc100
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v9_robust_eight.npz --compound-head integration/models/pit_compound_head_v5_robust.npz --tracks $T --policies network_head race_file_plan --rivals tum --tyre-error moderate --out integration/output/evaluation/rivals_v9_moderate_mc100
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v8_eight_tracks.npz --compound-head integration/models/pit_compound_head_v4.npz --tracks $T --policies network_head --rivals tum --out integration/output/evaluation/rivals_v8_exact_mc100
.venv-data/Scripts/python.exe data_pipeline/compare_policies.py --base rivals_v9_exact_mc100:tum --real rivals_v9_exact_mc100:real --policy v8=rivals_v8_exact_mc100:network_head --policy v9=rivals_v9_exact_mc100:network_head rivals_v9_moderate_mc100:network_head --policy plan=rivals_v9_exact_mc100:race_file_plan rivals_v9_moderate_mc100:race_file_plan --diff v9-plan v9-v8 --out notes/evidence/pit_network/reacting_rivals.csv
# round 10 preview (Sakhir + Melbourne); R = rivals (two_stop_rivals_tum) or fixed (two_stop), E = exact, moderate
bash integration/output/rivals_runs.sh                                                # the batch; resumes, skips finished drivers
.venv-train/Scripts/python.exe data_pipeline/train_two_stop_network.py --tracks Sakhir Melbourne --start integration/models/pit_network_v1.npz --compounds stored --iterations 4 --tyre-error moderate --rivals tum --name pit_network_v10p_rivals_two   # --rivals real --name pit_network_v10p_fixed_two
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v10p_R_two.npz --compound-head integration/models/pit_compound_head_v5_robust.npz --tracks Sakhir Melbourne --policies network_head --rivals tum --tyre-error E --out integration/output/evaluation/preview_R_E_mc100
.venv-data/Scripts/python.exe data_pipeline/compare_policies.py --tracks Sakhir Melbourne --base rivals_v9_exact_mc100:tum --real rivals_v9_exact_mc100:real --policy v9=rivals_v9_exact_mc100:network_head rivals_v9_moderate_mc100:network_head --policy fixed2=preview_fixed_exact_mc100:network_head preview_fixed_moderate_mc100:network_head --policy rivals2=preview_rivals_exact_mc100:network_head preview_rivals_moderate_mc100:network_head --policy plan=rivals_v9_exact_mc100:race_file_plan rivals_v9_moderate_mc100:race_file_plan --diff rivals2-fixed2 rivals2-v9 rivals2-plan --out notes/evidence/pit_network/reacting_rivals_preview.csv
# round 13 (SC weighting); W = 5, 10; S = 0, 1, 2 (batch: bash integration/output/sc_weight_train.sh; race: bash integration/output/v12_race.sh w5s1 pit_network_v12_scw5_seed1)
.venv-train/Scripts/python.exe data_pipeline/train_two_stop_network.py --tracks $T --start integration/models/pit_network_v1.npz --compounds stored --tyre-error moderate --rivals tum --seed S --sc-weight W --name pit_network_v12_scwW_seedS
.venv-data/Scripts/python.exe data_pipeline/compare_policies.py --base rivals_v9_exact_mc100:tum --real rivals_v9_exact_mc100:real --policy v11s1=rivals_v11s1_exact_mc100:network_head rivals_v11s1_moderate_mc100:network_head --policy v12w5s1=rivals_v12w5s1_exact_mc100:network_head rivals_v12w5s1_moderate_mc100:network_head --diff v12w5s1-v11s1 --out notes/evidence/pit_network/reacting_rivals_v12.csv
# round 14 (flag fix): bash integration/output/flagfix_races.sh (races v11 s1, v12 w5 s1 and the hybrid, exact and moderate, 14 workers)
.venv-tum/Scripts/python.exe integration/evaluate_pit_network.py --model integration/models/pit_network_v12_scw5_seed1.npz --compound-head integration/models/pit_compound_head_v8_w5s1.npz --tracks $T --policies network_head_tumsc --runs 100 --jobs 14 --tyre-error LEVEL --rivals tum --out integration/output/evaluation/rivals_v12w5s1tumsc_LEVEL_mc100
# round 14 tables (live flag fix): bash integration/output/refix_races.sh (resumes; builds every …fix… folder), then compare_policies.py as above with the fix folders
# for the network rows (baselines stay the original folders):
#   eight_tracks_fix.csv: v8=eight_v8fix_*, v9=eight_v9fix_*, plan; --diff v9-v8 v9-plan
#   reacting_rivals_fix.csv: v9, v10s2, v11s1, v12w5s1 = rivals_*fix_*, plan; --diff v12w5s1-v9 v12w5s1-v11s1 v12w5s1-plan
#   leave_one_track_out_eight_fix.csv: seen_v9=eight_v9fix_*, hidden_of_8=loo8fix_robust_*, hidden_of_8_limited=loo8fix_limited_*,
#     hidden_of_5=loofix_robust_* + new_tracks_unseen_v7fix_*, plan; --diff hidden_of_8-hidden_of_5 hidden_of_8_limited-plan
#   flagfix_effect_fixed_rivals.csv / flagfix_effect_reacting_rivals.csv: X_before = old folder, X_fix = fix folder; --diff X_fix-X_before
```
