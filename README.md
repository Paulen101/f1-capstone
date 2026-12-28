# F1 Pit-Stop Timing

Senior seminar capstone, Fort Hays State University (Seminar for Software Engineering), 2026-2027.
Author: Paulen Chhun.

## Goal

Learn which lap a Formula 1 car should pit on, and test that decision inside a race simulator.

The project builds on TUM's open-source race simulation and its Virtual Strategy Engineer (VSE)
([TUMFTM/race-simulation](https://github.com/TUMFTM/race-simulation)). TUM's supervised VSE was
trained on what teams actually did, so it imitates teams. This project trains the pit-timing
decision on simulator-optimal labels instead: for sampled race situations, every candidate pit
lap is simulated in Monte Carlo races, and each lap gets a score (finishing position first, race
time on a tie) rather than one best lap being picked.

Scope: dry races of the 2019 season, the season TUM ships race files for, with our own fitted
tyre, pace, pit-loss and traffic parameters. Up to two stops; the network times the stops and
a compound head of our own picks the tyre (the first round used TUM's compound-choice network).
Workbooks for 2022-2026 are downloaded, but fitting those regulation eras is future work.
Reinforcement learning is out of scope.

Tracks: eight 2019 races. The four study circuits were Barcelona (high tyre wear), Monza (low
wear), Singapore (frequent safety cars, high pit loss) and Austin (in between); Spielberg,
Melbourne, Sakhir and Suzuka were added later.

## Status (November 2026)

| Work | Status |
|---|---|
| TUM simulator running locally, original source unchanged | Done |
| VSE decision point located and documented (`notes/vse_interface.md`) | Done |
| Fixed-lap policy plugged in for one driver | Done |
| Simulator vs real result, Austria 2019 (`notes/sim_vs_real_2019.md`) | Done |
| Pit-lap sweep, Austria 2019, 207 runs (`notes/pit_lap_sweep.md`) | Done |
| FastF1 workbooks for 2019 and 2022-2026 with a full data dictionary | Done |
| Own fitted parameters written into TUM parameter files (`notes/fitted_parameters.md`, `notes/fitted_parameters_study_circuits.md`) | Done for 2019: Austria and the four study circuits |
| Held-out check and quadratic wear where it predicts better (`notes/heldout_check.md`) | Done |
| Label generator: Monte Carlo per-lap scores for 14 one-stop drivers (`notes/label_generator.md`) | Done |
| Race situation sampling, methodology step 4: 860,000 situations from 80 driver-races (`notes/situation_sampling.md`) | Done for the four one-stop 2019 races |
| Pit-timing network trained on the situations (`notes/pit_network.md`) | Done: v1, one stop, four 2019 races |
| Evaluation against the original VSE and real strategies | First round done, with TUM's compound choice: beats real strategies by 0.58 places, ties TUM's VSE (better in green races, worse with safety cars) |
| Labels that value waiting (policy iteration on exact replays) | Done: no gain; TUM's edge is choosing lap and compound together, which needs runs with every compound |
| Two-stop decisions (`notes/pit_network.md`, round 3) | Done for Austin: beats TUM's VSE by 0.11 places and the real strategies by 0.49 |
| One two-stop network for all four tracks (`notes/pit_network.md`, round 4) | Done: beats TUM's VSE by 0.15 places and 1.7 s, and the real strategies by 0.73 places; TUM still wins safety-car races at Monza and Spielberg |
| Lap and compound chosen together (`notes/pit_network.md`, round 5) | Done: helps at Spielberg (0.15 places) and Monza, costs as much at Austin and Singapore; no overall change, v4 stays best |
| v4's timing with a compound head (`notes/pit_network.md`, round 6) | Done: best policy so far, beats TUM's VSE by 0.20 places and 2.2 s and the real strategies by 0.78 places; TUM still leads in safety-car races at Monza and Spielberg |
| Safety-car headroom (`notes/pit_network.md`, round 7) | Done: hindsight bound −0.45 places in safety-car races, but no rule that only knows the present gains on held-out runs; not worth a training round |
| Barcelona as a fifth track, and leave-one-track-out (`notes/pit_network.md`, round 8) | Done: five-track network beats TUM's VSE by 0.18 places; no transfer, unseen tracks lose 0.5-1.5 places to TUM |
| Race-file plan (no learning) and a wrong tyre model as extra baselines (round 8) | Done: the plan alone matches the network with exact tyres, so the lead over TUM came from knowing the tyre model |
| Robust training on a wrong tyre model (round 8) | Done: lead holds under realistic tyre error, beats the race-file plan by 0.26 places |
| Eight tracks: Melbourne, Sakhir, Suzuka added (round 9) | Done: robust network level with TUM's VSE (-0.01 places) under realistic tyre error, 0.62 places ahead of the real strategies; still no transfer to unseen tracks |
| Rivals that react through TUM's VSE (round 10) | Done: every policy loses about 0.1 places; robust network 0.11 behind TUM's VSE, still ahead of the plan and the real strategies |
| Training runs with reacting rivals, all eight tracks (round 10) | In progress: 47 of 160 drivers; a two-track preview (Sakhir, Melbourne) cuts the gap to TUM's VSE from +0.45 to +0.22 places |
| Re-check of the 2019 results with a corrected safety car and Suzuka traffic (`notes/pit_network.md`, round 15) | Done: conclusions hold, best network 0.26 places ahead of TUM's VSE with reacting rivals |
| Simulator check on 2022+ races: Monza, Barcelona, Singapore, Austin 2025 (`notes/simulator_check_2025.md`) | Done: pit loss carries over; plans made with old data cost 0.4 s in the median; finishing order beats the grid only at Monza; tyre wear is off in both directions |

## Layout

```
f1_to_excel.py          FastF1 -> one Excel workbook per season (dry races only)
download_data.command   macOS double-click wrapper: F1TV login check + download
data_pipeline/          results export and the 2019 simulator-vs-real comparison
integration/            our code that plugs into TUM (policies, experiment runner, sweep)
race-simulation/        TUM's simulator, unmodified snapshot (LGPL-3.0)
notes/                  findings, parameter mapping, environment setup, evidence logs
f1_data/                generated workbooks (not in git); ../f1-race-data/ is also searched
fastf1_cache/           FastF1 download cache (not in git)
```

## Setup

Two separate Python environments are required (a third, `.venv-train`, only for training the network), because FastF1 needs Python 3.10+ and TUM's
pinned dependencies need Python 3.8. They exchange data only through files.

| Environment | Python | Used for |
|---|---|---|
| `.venv-data` | 3.10+ | FastF1, Excel export, analysis, parameter fitting |
| `.venv-tum` | 3.8 | everything in `race-simulation/` and `integration/` |
| `.venv-train` | 3.10 | training the pit-timing network (PyTorch; `notes/pit_network.md`) |

```sh
python3.10 -m venv .venv-data
.venv-data/bin/pip install fastf1 openpyxl pandas numpy matplotlib pyjwt

# TUM: see notes/environment.md for the exact Python 3.8 build used on macOS
.venv-tum/bin/pip install -r race-simulation/requirements.txt

# network training; on an NVIDIA RTX 50-series GPU use the CUDA 12.8 build, otherwise the CPU one
python3.10 -m venv .venv-train
.venv-train/bin/pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128   # or .../whl/cpu
.venv-train/bin/pip install numpy==2.2.6 pandas==2.3.3
```

Exact package versions are in `notes/requirements-data.lock.txt` and
`notes/requirements-tum.lock.txt`. On Apple Silicon, TUM's TensorFlow 2.2 cannot run under
Rosetta (no AVX); see `notes/environment.md` for the workaround and its limits.

On 64-bit Windows, build `.venv-tum` with the setup script below. Then use
`.venv-tum/Scripts/python.exe` in place of `.venv-tum/bin/python` in the commands in this file.

```sh
powershell -ExecutionPolicy Bypass -File integration/setup_windows.ps1
```

## Data

```sh
# one season, quick test on three races
.venv-data/bin/python f1_to_excel.py --years 2024 --rounds 1 2 3

# full dataset
.venv-data/bin/python f1_to_excel.py --years 2019 2022 2023 2024 2025 2026

# refresh only the legends of existing workbooks (no download)
.venv-data/bin/python f1_to_excel.py --relabel f1_data/F1_2025_dry_races.xlsx
```

- Output: `f1_data/F1_<year>_dry_races.xlsx`. Every column header has a hover note with its
  meaning, unit and use; the DataDictionary and Legend sheets explain every column and code.
- A race is excluded as WET/MIXED if any lap used intermediate or wet tyres, or if any rain was
  recorded during the race. Excluded races stay listed in the Races sheet with the reason.
- Every season except 2021 and 2022 needs an F1TV subscription token, 2019 included:
  `python -m fastf1 auth f1tv --authenticate`. Tokens expire after a few days.
- Rate limits: if races show FAILED, re-run the same command. Cached races load quickly.

## Simulator experiments

```sh
.venv-tum/bin/python integration/run_experiment.py baseline
.venv-tum/bin/python integration/run_experiment.py fixed --driver VER --pit-lap 25 --compound A3
.venv-tum/bin/python integration/run_experiment.py realstrategy
integration/run_sweep.sh

# label generator: every candidate pit lap, one driver (see notes/label_generator.md)
.venv-tum/bin/python integration/label_generator.py --driver VER --compound A3 --deterministic
.venv-tum/bin/python integration/label_generator.py --driver VER --compound A3 --runs 10
# Monte Carlo labels on the fitted files, then the per-lap score table
integration/run_mc_labels.sh 500 28
.venv-data/bin/python data_pipeline/summarise_labels.py --runs 500
# race situations for every driver, then the per-situation rows (see notes/situation_sampling.md)
.venv-tum/bin/python integration/run_situations.py --runs 200 --jobs 28
.venv-data/bin/python data_pipeline/build_situations.py integration/output/situations/*_2019_fitted_*_mc200

# our fitted parameters: fit from the workbook, write the fitted race file, then pass its path
# with --race (see notes/fitted_parameters.md)
.venv-data/bin/python data_pipeline/fit_parameters.py --year 2019 --round 9
.venv-data/bin/python data_pipeline/fit_traffic.py --year 2019 --round 9
.venv-tum/bin/python integration/write_fitted_pars.py --fit notes/evidence/fitted_parameters/Spielberg_2019_fit.json
.venv-tum/bin/python integration/run_experiment.py realstrategy --race integration/parameters/pars_Spielberg_2019_fitted.ini
.venv-tum/bin/python integration/label_generator.py --race integration/parameters/pars_Spielberg_2019_fitted.ini --driver VER --compound A3 --deterministic
.venv-data/bin/python data_pipeline/compare_fitted.py
.venv-tum/bin/python integration/tune_traffic.py --loser 0.3 0.8 1.33
# all five 2019 races (see notes/fitted_parameters_study_circuits.md)
.venv-data/bin/python data_pipeline/check_lap_model.py
.venv-tum/bin/python integration/check_races.py
# held-out check (see notes/heldout_check.md)
.venv-data/bin/python data_pipeline/heldout_tyres.py
.venv-tum/bin/python integration/heldout_traffic.py

# needs real TensorFlow, so not on Apple Silicon: TUM's stock simulator and neural-network VSEs
.venv-tum/bin/python -X utf8 race-simulation/main_racesim.py
.venv-tum/bin/python integration/demo_vse.py

.venv-tum/bin/python -m unittest integration.test_policy integration.test_label_generator integration.test_write_fitted_pars integration.test_heldout_traffic integration.test_pit_network -v
.venv-data/bin/python -m unittest data_pipeline.test_comparison data_pipeline.test_fit_parameters data_pipeline.test_fit_traffic data_pipeline.test_heldout_tyres data_pipeline.test_build_situations data_pipeline.test_summarise_evaluation data_pipeline.test_stopping_labels data_pipeline.test_two_stop_labels -v
```

Any change to TUM's files is logged in `notes/tum_changes.md`.

## Credits and license

The race simulation in `race-simulation/` is by the Institute of Automotive Technology,
Technical University of Munich, released under LGPL-3.0. F1 timing data is accessed through
[FastF1](https://github.com/theOehrly/Fast-F1) and is not redistributed in this repository.
