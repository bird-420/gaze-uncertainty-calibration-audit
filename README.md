# Marginal by Construction — code and results

Code and aggregated results for

> **Marginal by Construction: Diagnosing and Fixing Conditional Miscalibration in Appearance-Based Gaze Estimation** (CVPR 2026 submission)

The camera-ready PDF and its LaTeX source are part of the submission package; this repository holds the code, the figure script and every number that appears in the paper. No number is hand-edited: the tables are direct copies of the CSV files in `results/`, and the figures are regenerated from the per-sample test predictions.

## What is here

| Path | Content |
| --- | --- |
| `code/lowparam.py` | the proposed 4-parameter-per-axis conditional recalibration layer (cross-fitted, ridge-shrunk toward the global warp) |
| `scripts/make_paper_figs.py` | regenerates Fig. 1–3; also contains self-contained implementations of the uncalibrated interval rule and of the baseline isotonic PIT warp |
| `results/lowparam_summary.csv` | the paper's small-budget table (20 subject-folds × 50 draws) |
| `results/ours_vs_paper_summary.csv` | the same runs with min/max envelopes, plus the high-capacity variants discussed in the paper |
| `figs/` | created on first run of the figure script |

Dataset builders, the training loop and the full stability driver are thin wrappers around the public implementation of the audited paper (see *Attribution*); the parts that this paper contributes or changes are all here.

## Two claims you can check without a GPU

**1. The isotonic PIT warp is a global rescaling.** For a shared monotone map R,

```
q_p(x) = mu(x) + sigma(x) * Phi^{-1}(R(p))    =>    sigma_tilde(x) = c * sigma(x),  c > 0
```

so the uncertainty ranking cannot change and the interval geometry is fixed up to one scalar. `GlobalMap` in `scripts/make_paper_figs.py` implements the baseline in about ten lines; the reliability script reports Spearman(sigma, sigma_tilde) = 1.000000 in every subject-axis pair, an unchanged error-uncertainty correlation (EUC), and pixel-identical intervals scaled by c in [1.21, 2.09].

**2. The calibration-error metric is blind to conditioning.** CPE depends only on the multiset of PIT values, not on which input produced each value. Replacing sigma(x) by a per-subject **constant** therefore passes the metric, and improves it in 8 of 16 subject-axis pairs — the degenerate model that a proper score is supposed to reject.

## The main table

Reproduce the middle column with `scripts/make_paper_figs.py` (it prints the CPE values) or read `results/lowparam_summary.csv`:

| Budget | Method | CPE ↓ | worst-group CPE ↓ | MAE° ↓ | pinball ↓ | width₉₀ | ang. fail ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| — | uncalibrated | 0.2493 | 0.3010 | 5.408 | 0.02195 | 0.122 | — |
| 50 | global warp (baseline) | **0.0587** | 0.1263 | 4.140 | 0.01601 | **0.177** | 11.0% |
| 50 | ours, 4+4 params | 0.0761 | 0.1329 | 4.204 | 0.01519 | 0.198 | 13.1% |
| 100 | global warp (baseline) | **0.0454** | 0.1157 | 4.114 | 0.01512 | **0.174** | 9.1% |
| 100 | ours, 4+4 params | 0.0549 | **0.1108** | **4.041** | **0.01456** | 0.182 | **7.9%** |
| 200 | global warp (baseline) | **0.0352** | 0.1082 | 4.096 | 0.01506 | **0.174** | 8.2% |
| 200 | ours, 4+4 params | 0.0407 | **0.0983** | **3.980** | **0.01438** | 0.174 | **5.7%** |

The losing column is kept on purpose: at 50 frames per subject the conditional layer is **not** competitive, and that is one of the paper's quantitative statements about sample complexity.

## Method in one equation

```
q_p(x) = mu(x) + sigma(x) * [ c(u) + s(u) * Phi^{-1}(R(p)) ]
s(u) = exp(a + b u),    c(u) = c0 + d u,    u = std(log sigma)
```

Four parameters per axis, fitted by a cross-fitted Gaussian NLL with a ridge penalty toward a=b=c0=d=0, which recovers the global warp **exactly**. Cross-fitting is not optional: if the isotonic map and the parameters are fitted on the same rows, the map absorbs the signal and the parameters collapse to zero.

## Quickstart

```bash
pip install -r requirements.txt

# figures (needs the per-sample Test_result.csv of each fold, see below)
python scripts/make_paper_figs.py

# paths are configurable
 RUNS_TPL="runs/MPII_R18_aleatoric_Fold_{f}/Test_result.csv" FIG_OUT=figs python scripts/make_paper_figs.py
```

The per-sample prediction files are what the inference pass of the training pipeline writes: one row per test sample with `Pred_1/2`, `Var_1/2`, `True_1/2`, `Head_1/2`, `Sharp_L/R` and `Subject`. Given those files, the script rebuilds the reliability curves and the budget figure exactly as printed in the paper.

## Reproducibility notes

* Calibration is **per subject and out-of-sample**: calibration frames come from one half of the target subject, evaluation from the other half, which is never touched during fitting.
* The stability harness fixes the evaluation half and resamples only the calibration subset, so the reported standard deviations are calibration noise, not evaluation noise.
* Every checkpoint is selected by validation loss, with the same rule for all methods; the paper also reports how sensitive the result is to this choice (2.4× on CPE).
* Two protocol artefacts are quantified in the paper and are worth remembering when comparing with published numbers: an 11-point coverage grid deflates CPE by sqrt(9/11) = 0.905 relative to the nine interior levels, and the published MPIIGaze folds differ in training-set size by a factor of 15.

## Attribution and licence

MIT for this repository. The heteroscedastic regressor, the fold definitions and the baseline isotonic recalibration follow the public implementation of the audited paper (CVPR 2026); that upstream code is not redistributed here, and every difference is documented in Sections 3–4 of the paper.

## Citation

```bibtex
@inproceedings{marginal2026,
  title={Marginal by Construction: Diagnosing and Fixing Conditional Miscalibration in Appearance-Based Gaze Estimation},
  author={Anonymous},
  booktitle={CVPR},
  year={2026}
}
```
