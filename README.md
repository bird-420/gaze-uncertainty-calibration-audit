# Marginal by Construction — code, results and paper

Code and results for

> **Marginal by Construction: A Reproducible Audit of Post-hoc Calibration for Gaze Estimation**  
> 石海燕 · CVPR 2026 submission

`Marginal_by_Construction_CVPR2026.pdf` is the current paper. The repository contains the original calibration harness and aggregated results (`code/`, `scripts/`, `results/`) and the additional experiments added in the revision (`revision_experiments.zip`).

## What is here

| Path | Content |
| --- | --- |
| `Marginal_by_Construction_CVPR2026.pdf` | final paper PDF |
| `author-kit-CVPR2026-v1-latex-.zip` | LaTeX source for the final paper |
| `revision_experiments.zip` | code, per-sample CSV results, figures and report for the revision experiments |
| `code/lowparam.py` | original 4-parameter-per-axis conditional recalibration layer (cross-fitted, ridge-shrunk toward the global warp) |
| `scripts/make_paper_figs.py` | regenerates the original reliability/budget figures; contains self-contained implementations of the interval rule and baseline isotonic PIT warp |
| `results/` | aggregated CSV results for the original harness |
| `requirements.txt` | Python dependencies |

## Summary of the audit

A shared monotone PIT warp applies one map to every subject: for fixed nominal levels, every interval width is the original predicted standard deviation multiplied by a level-specific factor shared across inputs. It therefore cannot reorder samples by uncertainty or repair miscalibration inside a subgroup. Moreover, CPE depends only on the multiset of PIT values and is blind to whether the predicted spread carries information about the error.

The revision evaluates the original 4+4 affine layer and simpler alternatives on the official MPIIGaze three-fold test subjects (11 fold-subject clusters, with repeated calibration draws clustered by subject-fold and pitch/yaw macro-averaged). The main findings are:

- a simple conditional-bias baseline is overall better than the original 4+4 affine layer;
- retraining with the correct Gaussian NLL removes systematic scale error but leaves the same ordering;
- a high-capacity quantile-regression corrector improves MAE and pinball at 500 calibration frames, but it under-covers (90% coverage about 0.83) and has worse CPE;
- split conformal and CQR attain nominal 95% coverage by widening intervals; local (scale-grouped) variants do not significantly improve worst-group coverage.

## Method in one equation

```
q_p(x) = mu(x) + sigma(x) * [ c(u) + s(u) * Phi^{-1}(R(p)) ]
s(u) = exp(a + b u),    c(u) = c0 + d u,    u = std(log sigma)
```

Four parameters per axis, fitted by a cross-fitted Gaussian NLL with a ridge penalty toward a=b=c0=d=0, which recovers the global warp exactly. Cross-fitting is not optional: if the isotonic map and the parameters are fitted on the same rows, the map absorbs the signal and the parameters collapse to zero.

## Tests that do not require a GPU

- **The isotonic PIT warp is a global rescaling.** For a shared monotone map R, `q_p(x) = mu(x) + sigma(x) * Phi^{-1}(R(p))`, so every fixed nominal interval width is proportional to `sigma(x)`. `GlobalMap` in `scripts/make_paper_figs.py` implements the baseline; the reliability script reports Spearman(sigma, sigma_tilde) = 1.000000 in every subject-axis pair.
- **CPE is blind to conditioning.** Replacing `sigma(x)` by a per-subject constant and refitting the same isotonic map can still improve CPE; the paper reports this diagnostic explicitly.

## Quickstart

```bash
pip install -r requirements.txt

# original figures (needs the per-sample Test_result.csv of each fold)
python scripts/make_paper_figs.py

# paths are configurable
RUNS_TPL="runs/MPII_R18_aleatoric_Fold_{f}/Test_result.csv" FIG_OUT=figs python scripts/make_paper_figs.py
```

The revision experiments are in `revision_experiments.zip`; see `README.md` and `REVISION_REPORT.md` inside the archive for commands and full results.

## Reproducibility notes

- Calibration is per subject and out-of-sample: calibration frames come from one half of the target subject, evaluation from the other half.
- The stability harness fixes the evaluation half and resamples only the calibration subset; repeated draws are clustered by subject-fold and are not treated as independent subjects.
- Every checkpoint is selected by validation loss with the same rule for all methods; the paper reports sensitivity to this choice.
- Two protocol artefacts are quantified in the paper: an 11-point coverage grid deflates CPE by sqrt(9/11), and the published MPIIGaze folds differ in training-set size by a factor of 15.

## Attribution and licence

MIT for this repository. The heteroscedastic regressor, the fold definitions and the baseline isotonic recalibration follow the public implementation of the audited paper (CVPR 2026); that upstream code is not redistributed here.

## Citation

```bibtex
@inproceedings{marginal2026,
  title={Marginal by Construction: A Reproducible Audit of Post-hoc Calibration for Gaze Estimation},
  author={Shihaiyan},
  booktitle={CVPR},
  year={2026}
}
```
