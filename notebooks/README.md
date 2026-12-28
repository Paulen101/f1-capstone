# Notebooks

Open a notebook in Jupyter (or VS Code), pick the kernel named below and use **Run All**. Every notebook reads stored results by default and finishes in seconds to a few minutes; the long simulations and training runs sit behind a switch at the top (`RERUN_... = False`).

| Notebook | Stage / step | Kernel | What it shows | Run All |
|---|---|---|---|---|
| `1_data_preparation.ipynb` | Stage 1, steps 1–3 | Python (f1 .venv-data) | FastF1 2022–2026 workbooks: usable races, cleaning, features, train/test split | ~1 min |
| `2_4_era_calibration.ipynb` | Stage 2, step 4 | Python (f1 .venv-data) | tyre wear, fuel effect and pit loss for 2022–2026, pre-2026 vs 2026 | ~1 min |
| `3_simulation_runs.ipynb` | Stages 2–3 (2019) | Python (f1 .venv-data) | TUM's race simulator: the eight 2019 race files, calibration, validation against the real races, and the stored training runs (fixed and reacting rivals) | seconds |
| `4_training.ipynb` | Stages 3–4 (2019) | Python (f1 .venv-train) | labels, every pit network from v3 to v10, policy iteration, compound head, seed spread | ~3 min first time, then seconds |
| `4_9_model_comparison.ipynb` | Stage 4, step 9 | Python (f1 .venv-train) | logistic regression, decision tree, random forest, gradient boosting and MLP against TUM's VSE (with the round-14 live flag fix, exact and moderate tyre error) | ~13 min (replays the stored models) |
| `5_evaluation.ipynb` | Stage 5 (2019) | Python (f1 .venv-data) | racing every policy against TUM's VSE (all with the round-14 live flag fix): fixed and reacting rivals, tyre-model errors, the safety-car flag bug, unseen tracks, results before the fix | ~1 min |

The notebooks call the project's Python modules instead of copying them, because TUM's simulator (Python 3.8) and its parallel workers import those modules directly. Which modules each notebook uses is listed in its first cell. Long-running steps are run from the notebook through `run(...)`, which starts the script in the right environment (`.venv-tum` for the simulator, `.venv-train` for GPU training).

Outputs and caches go to `notebooks/output/` (not in git). The written history of every experiment is in `notes/pit_network.md`.
