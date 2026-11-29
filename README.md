# Bond-void code

Python for a 3.2 mm periodic silicon-on-diamond tile with bond voids, plus the earlier 12.8 mm nonlinear stack (no voids). Datasets (`*.npz`) and network weights (`*.pt`) are not in this repository.

## Layout

| path | contents |
|---|---|
| `milestone_voids/code/` | void dataset, sheet / FFT-PCG / hypre solvers, forward and inverse U-Nets, classical and regularized inversion |
| `final_report/code/` | void-impact scores, wafer pixel sizes, sparse sensors, seed-0 wafer retrain |
| `final_report/session/` | ablation scripts: wafer seeds 1 and 2, operating point, wrong power map, input channels, mixed shapes, impact-weighted loss |
| `final_report/poster/` | poster source (`poster.tex`) and the PDF figures it includes |
| `final_report/reference_doc/` | technical reference (`reference.tex`, `listings.tex`) |
| `final_report/figures/void_impact.pdf` | figure included by the reference |
| `assessment/rerun_original/thermal.py` | FFT transfer solution of the 12.8 mm stack |
| `assessment/rerun_original/fv.py` | cell-centred finite volume; hypredrive or SciPy CG |
| `assessment/rerun_original/fv_nonlinear.py` | Picard loop on `k(T)` |
| `assessment/scripts/02_physics_baselines.py` | Kirchhoff baselines on the 12.8 mm stack |
| `assessment/scripts/03_solver_checks.py` | finite-volume checks, including a 1-D `k(T)` Kirchhoff check |

`milestone_voids/code/README.md` lists the same milestone commands with the wall times recorded on the machine that ran them.

## Environment

Python 3.10. Package versions that were imported for these runs are in `requirements.txt`.

`hypredrive` 0.4.0 (https://github.com/hypre-space/hypredrive) is imported by `voidlib.hypre_solve` and by the hypre backend in `fv.py`. `03_solver_checks.py` uses the SciPy CG backend and does not import it. The torch build used here was the CPU wheel (`2.14.1+cpu`).

From `milestone_voids/code`:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${PY:-python}"
mkdir -p ../data ../results ../results/followup ../figures ../logs ../logs/followup
```

## Regenerate the void dataset

Working directory: `milestone_voids/code`. `make_void_data.py` calls hypredrive.

```bash
$PY make_void_data.py 0 800
$PY make_void_data.py 800 1600
$PY make_void_data.py 1600 2400
$PY make_void_data.py merge
```

Writes `milestone_voids/data/voids_<start>_<stop>.npz` and, after `merge`, `milestone_voids/data/voids.npz`. Split used by `metrics.py`: samples 0–1799 train, 1800–2099 validation, 2100–2399 test.

Variable void resistance (separate file):

```bash
$PY make_void_data_varres.py 0 700
$PY make_void_data_varres.py 700 1400
$PY make_void_data_varres.py 1400 2100
$PY make_void_data_varres.py merge
```

Writes `milestone_voids/data/voids_varres.npz`.

Unseen void shapes on the test indices:

```bash
$PY inverse_robustness_data.py
```

Writes `milestone_voids/data/voids_robustness.npz`.

## Train

Working directory: `milestone_voids/code`. Weights are gitignored.

```bash
$PY train_void.py plain 1800 0
$PY train_void.py residual 1800 0
$PY train_void.py residual 200 0
```

Each run writes `milestone_voids/results/model_<mode>_<n>_seed<seed>.pt` and `train_<mode>_<n>_seed<seed>.json` (for example `model_plain_1800_seed0.pt`). The shell wrappers `run_batch1.sh` and `run_batch2.sh` launch the same commands. They use `PY` if it is set, otherwise `python`.

Inverse U-Net (mixed measurement conditions, one seed):

```bash
$PY train_inverse.py mixed 0
```

Writes `milestone_voids/results/followup/model_inverse_mixed_seed0.pt` and `inverse_unet_mixed_seed0.json`. `run_inverse_check.sh`, `run_inverse_seeds.sh`, and `run_inverse_varres.sh` launch the other seeds and the varres tag (`train_inverse.py varres <seed>`, file `model_inverse_varres_seed<seed>.pt`).

One inverse U-Net with the coarse wafer pitches added (seed 0). Working directory: `final_report/code`. Needs `voids.npz`.

```bash
mkdir -p ../results
python train_wafer_unet.py
```

Writes `final_report/results/model_inverse_wafer_seed0.pt` and `train_wafer_unet_seed0.json`.

## Reproduce tables and figures

Working directory: `milestone_voids/code`, unless noted. These commands read the json and npz files produced above.

| command | writes |
|---|---|
| `baselines.py` | `../results/baselines.json`, `../results/pred_test_baselines.npz` |
| `convergence_check.py 20 256` and `convergence_check.py 6 512` | `../results/convergence_256.json`, `../results/convergence_512.json` |
| `sheet_model_limits.py` | `../results/sheet_model_limits.json` |
| `summarize.py` | `../results/summary_tables.md`, `../results/summary.json`, `../figures/fig_void_examples.pdf`, `fig_void_results.pdf`, `fig_void_dataset.pdf` (and the png copies) |
| `followup_shortcut_fine_grids.py 20 256` and `followup_shortcut_fine_grids.py 6 512` | `../results/followup/shortcut_fine_grids_256.json`, `shortcut_fine_grids_512.json` |
| `followup_refinement_vs_void_resistance.py 20` | `../results/followup/refinement_vs_void_resistance.json` |
| `followup_sheet_solver_scaling.py` | `../results/followup/sheet_solver_scaling.json` |
| `inverse_classical.py` | `../results/followup/inverse_classical.json` |
| `inverse_regularized.py <noise_K> <factor>` | `../results/followup/inverse_regularized_<key>.json` and a mask npz |
| `followup_summarize.py` | `../results/followup/followup_tables.md`, `../figures/fig_followup_inverse.pdf` |
| `inverse_robustness_eval.py` | `../results/followup/inverse_robustness.json`, `inverse_robustness_tables.md` |
| `fig_inverse_milestone.py` | `../figures/fig_inverse_milestone.pdf`, `fig_inverse_milestone_2rows.pdf` |

Void impact, from `final_report/code` (needs `voids.npz`, `inverse_classical.json`, and the mixed-seed weights):

```bash
python void_impact.py check
python void_impact.py label
python void_impact.py sweep
python void_impact.py summary
python fig_void_impact.py
```

`check` writes `final_report/results/uniform_claim.json`. `label` writes `void_labels.npz`. `sweep` writes `void_impact.npz` and `sheet_vs_hypre_spot.json`. `summary` writes `void_impact_summary.json` and `void_impact_summary.txt`. `fig_void_impact.py` writes `final_report/figures/void_impact.pdf` and `void_impact.png`.

Wafer screen and the rescore of the seed-0 retrain, from `final_report/code`:

```bash
python wafer_screen.py
python rescore_wafer_unet.py
```

`wafer_screen.py` writes `final_report/results/wafer_screen.json`. `rescore_wafer_unet.py` writes `wafer_retrain_seed0.json`. The rescore reads `void_impact.npz`, `wafer_screen.json`, and the mixed-seed weights. It does not retune the classical thresholds.

### Session ablations

Working directory: `final_report/session`. These scripts read `milestone_voids/data/voids.npz` and the mixed-seed weights under `milestone_voids/results/followup/`. `score_mixed.py` also reads `voids_robustness.npz` and `inverse_robustness.json`. `op_point.py` and `wrong_power.py` read `inverse_classical.json`. The wafer rescore also reads `final_report/results/model_inverse_wafer_seed0.pt`, `void_impact.npz`, `void_labels.npz`, and `wafer_screen.json`. None of those files are in this repository. Set `OMP_NUM_THREADS=1`. Outputs are json in the same directory, or a weights file, or `voids_mixed_0_2100.npz`. Weights and npz files are gitignored.

```bash
export OMP_NUM_THREADS=1
python train_wafer_seed.py 1
python train_wafer_seed.py 2
python op_point.py
python wrong_power.py
python train_input_ablation.py T 0
python train_input_ablation.py T 1
python train_input_ablation.py TP 0
python train_input_ablation.py resid 0
python train_input_ablation.py resid 1
python score_inputs.py
python make_mixed_shapes.py 0 2100
python train_mixed_shapes.py 0
python train_mixed_shapes.py 1
python score_mixed.py
python rescore_wafer_three.py
python train_weighted.py 0.1 0 475
python train_weighted.py 0.3 0 475
python train_weighted.py 1 0 475
python train_weighted.py 0.1 0 1425
python train_weighted.py 0.1 1 1425
python score_weighted.py
python score_weighted_fa.py
python score_tv100.py
```

`train_wafer_seed.py` writes `model_inverse_wafer_seed<seed>.pt` and does not touch seed 0. `train_input_ablation.py` takes a mode (`T`, `TP`, or `resid`) and a seed. Temperature plus power was run for seed 0 only. `train_weighted.py` takes alpha, seed, and step count. The 475-step runs pick alpha on validation; the 1425-step runs are the full training at alpha 0.1. `make_mixed_shapes.py` refuses a stop index above 2100, so the test set is not in the training file. `score_tv100.py` rescores the four mixed seeds on the first 100 test maps.

Sparse sensors, from `final_report/code`:

```bash
python sparse_sensors.py
```

Writes `final_report/results/sparse_sensors.json`.

### Poster

`final_report/poster/poster.tex` is a tikzposter document, 30 in by 20 in. The PDF figures under `final_report/poster/figures/` are already in the tree, so:

```bash
cd final_report/poster
pdflatex poster.tex
```

`make_figures.py` redraws `iou_vs_noise.pdf`, `wafer_208.pdf`, and `hypre_scaling.pdf` from numbers written in that file. `example_maps.pdf` also needs `milestone_voids/data/voids.npz` and `milestone_voids/results/followup/model_inverse_mixed_seed0.pt`. The void-impact panel is the PDF from `fig_void_impact.py`; copy it to `final_report/poster/figures/void_impact.pdf` after regenerating it.

### Reference

```bash
cd final_report/reference_doc
pdflatex reference.tex
pdflatex reference.tex
```

`listings.tex` reads the Python sources with paths relative to `reference_doc/`. The one figure is `../figures/void_impact.pdf`.

### 12.8 mm stack (FFT, finite volume, Kirchhoff)

Working directory: `assessment/rerun_original`. These scripts load `data_coarse.npz`, `fv_si_0_1200.npz`, and `fv_si_1200_2400.npz` from that directory. Those files are not in this repository.

```bash
mkdir -p ../results
PYTHONPATH=. python ../scripts/02_physics_baselines.py
PYTHONPATH=. python ../scripts/03_solver_checks.py
```

Writes `assessment/results/02_physics_baselines.json` and `03_solver_checks.json`.
