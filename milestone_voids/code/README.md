# milestone_voids/code

Toy bond-void dataset and first networks (thin silicon bonded to diamond, voids in the bond).
All void parameters are assumptions; see the constants at the top of `voidlib.py`.

Run from this directory with the environment built during the assessment:

    PY="${PY:-python}"
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

| step | command | time on this machine |
|---|---|---|
| dataset (hypre through hypredrive) | `$PY make_void_data.py 0 800` (and `800 1600`, `1600 2400`), then `$PY make_void_data.py merge` | 3 min per part |
| non-learned baselines | `$PY baselines.py` | 3 min |
| grid refinement of the reference | `$PY convergence_check.py 20 256` and `$PY convergence_check.py 6 512` | 2 min each |
| limits of the 2-D shortcut | `$PY sheet_model_limits.py` | 1 min |
| networks | `./run_batch1.sh`, `./run_batch2.sh` (or `$PY train_void.py <plain|residual> <n_train> <seed>`) | 18 min per run, one core each |
| tables and figures | `$PY summarize.py` | 10 s |

Files: `voidlib.py` (physics, sample generator, solvers), `metrics.py` (split and error metrics),
outputs in `../data`, `../results`, `../figures`, logs in `../logs`.
Split: samples 0-1799 train, 1800-2099 validation, 2100-2399 test.

## Follow-up checks (Nov 13)

| step | command | time on this machine |
|---|---|---|
| 2-D shortcut against 3-D on finer grids | `$PY followup_shortcut_fine_grids.py 20 256` and `$PY followup_shortcut_fine_grids.py 6 512` | 2 and 4 min |
| grid error for other void resistances | `$PY followup_refinement_vs_void_resistance.py 20` | 7 min |
| solvers for the 2-D system up to 1 million unknowns | `$PY followup_sheet_solver_scaling.py` | 1 min |
| inverse problem, classical baselines | `$PY inverse_classical.py` | 5 min |
| inverse problem, U-Nets | `./run_inverse_check.sh` (or `$PY train_inverse.py mixed <seed>`, `$PY train_inverse.py <noise_K> <factor> <seed>`) | 18 min per run, one core each |
| tables and figure | `$PY followup_summarize.py` | 2 s |

Outputs: `../results/followup/` (tables in `followup_tables.md`), `../figures/fig_followup_inverse.*`, logs in `../logs/followup/`.
The measurement model of the inverse check (noise level, camera pixel) is assumed; see `inverse_common.py`.

## Robustness of the inverse check (Nov 13, midday)

| step | command | time on this machine |
|---|---|---|
| three more seeds of the all-conditions network | `./run_inverse_seeds.sh` | 18 min, three cores |
| test sets with unseen void types | `$PY inverse_robustness_data.py` | 4 min |
| regularised model-based inversion baseline | `./run_inverse_regularized.sh` (or `$PY inverse_regularized.py <noise_K> <factor>`) | 5 min per condition |
| training data over a range of void resistances | `$PY make_void_data_varres.py 0 700` (and `700 1400`, `1400 2100`), then `merge` | 2 min per part |
| networks trained on that range | `./run_inverse_varres.sh` (or `$PY train_inverse.py varres <seed>`) | 18 min, three cores |
| tables | `$PY inverse_robustness_eval.py` | 7 min |

Outputs: `../results/followup/inverse_robustness_tables.md` and `inverse_robustness.json`, `../data/voids_robustness.npz`, `../data/voids_varres.npz`.
