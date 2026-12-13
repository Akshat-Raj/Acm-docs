# Experiment history

The experiments are grouped by repository milestone and listed in the order of investigation within each phase. Relative L2, interval score, and AURC are better when lower. Interval coverage targets 90%.

| Phase | Experiment | Main finding | Results |
|---|---|---|---|
| 1 | Forward baselines and spatial networks | On the random holdout, mean relative L2 fell from 0.518 for persistence to 0.156 for cubic Fourier regression, 0.052 for the spatial BiLSTM and 0.027 for the circular CNN. Low-viscosity extrapolation was harder. | [Report](BENCHMARK.md) · [Measurements](benchmark_results.csv) |
| 1 | Initial equation discovery | Independent fits to three noisy recordings identified consistent advection, diffusion and damping coefficients. | [Recording coefficients](discovery_results.csv) |
| 2 | FNO and starter PCA–MLP | On the clean random holdout, the FNO scored 0.0254 and the MLP scored 0.1727. | [Measurements](experiments/forward.csv) |
| 2 | Initialization sensitivity | Across three seeds, the FNO averaged 0.0259 versus 0.0286 for the CNN on the random split. Their low-viscosity scores overlapped. | [Report](EXTENDED.md) · [Additional seeds](experiments/seeds.csv) |
| 2 | Constant and local intervals | Local scaling reached 90.3% coverage on the random split and 71.0% at low viscosity. | [Measurements](experiments/intervals.csv) |
| 2 | Equation selection | Leave-one-recording-out comparisons favored adding damping. Thresholded regression selected the same three terms across all folds and nonzero thresholds. | [Candidate equations](experiments/equation.csv) · [Sparse fits](experiments/sparse.csv) |
| 2 | Inverse recovery | Eight synthetic cases yielded 0.0498 mean absolute log viscosity error. Estimates on three held-out recordings ranged from 0.04423 to 0.04664 against 0.0449. | [Sensor fits](experiments/inverse.csv) · [Held-out recordings](experiments/inverse_recordings.csv) |
| 2 | Distribution shift | Combined AUROC was 1.00 for two explicit support violations and 0.579 for the subtler in-band spectral shift. | [Proxy results](experiments/ood.csv) |
| 2 | Attribution | Full maps retained correlations above 0.93 after weight randomization. Removing the direct residual connection isolated a weight-sensitive correction. | [Measurements](experiments/attribution.csv) · [Maps](experiments/attributions.svg) |
| 3 | Four-way interval feature comparison | Disagreement improved low-viscosity coverage to 77.6%. Both additions gave the lowest interval score on both splits. | [Script](interval_ablation.py) · [Measurements](experiments/interval_ablation.csv) |
| 4 | Viscosity bands and two worked fields | Coverage falls from 82.17% in the nearest held-out band to 72.92% in the farthest. A steep descent exposes the largest miss in the high-error example. | [Plots and interpretation](VISCOSITY.md) |
| 5 | Viscosity-aware interval calibration | Guarded quartiles reached 91.88% low-viscosity coverage with 54% wider intervals. | [Trade-offs and measurements](CALIBRATION.md) |
| 6 | Frozen guard across splits and seeds | Low-viscosity interval score improved in six of six runs. Coverage averaged 88.71% and met 90% twice. | [Validation plot and paired metrics](GUARD_VALIDATION.md) |

## Four-way interval feature comparison

Start from the local interval model in [the extended benchmarks](EXTENDED.md#interval-calibration). Picture three adjacent predicted values, 0.30, 0.40, and 0.30. Their second difference is 0.30 − 2 × 0.40 + 0.30 = −0.20, giving a curvature magnitude of 0.20 before the log transform. At the middle position, a CNN prediction of 0.34 would give a disagreement magnitude of |0.40 − 0.34| = 0.06. Both quantities are available before the true field arrives. The width model learns from separate labeled cases whether large values of either quantity usually accompany large FNO errors.

The FNO provides the same point prediction in all four arms. Existing features are log local slope magnitude, log viscosity and absolute predicted field. Curvature adds the log absolute periodic second difference of the FNO prediction in grid units. Disagreement adds the log absolute pointwise difference between the FNO and CNN. Both new logs use the existing slope offset of 0.005. The fourth arm includes both additions.

Each split uses 600 whole cases to train the FNO and CNN, 100 separate cases to fit ridge regression on log absolute FNO residuals, 100 to calibrate the 90th percentile scale multiplier, and 200 to evaluate. Each model sees the same noisy realization of each field. The low-viscosity evaluation uses the lowest 200 viscosities. Calibration remains inside the higher-viscosity population. All runs use the earlier split, training, and noise seeds. Coverage is pooled over grid points. AURC ranks cases by mean interval width and uses casewise relative L2 for risk.

### Measured results

![Constant and four local width methods compared on coverage, interval score, and AURC. Low-viscosity coverage remains below 90% throughout.](experiments/figures/intervals.png)

**How to read the three panels.** Follow one method across the panels, comparing circles (random holdout) with squares (low viscosity). In the coverage panel, look for proximity to the dashed 90% target. In the interval-score panel, farther left means a better balance of width and penalties for misses. In the AURC panel, farther left means cases ranked as more confident tend to have smaller field errors. Each panel has its own horizontal scale. Constant width gives every case equal confidence, so its AURC depends on tie ordering. [Constant-width measurements](experiments/intervals.csv) · [Feature comparison measurements](experiments/interval_ablation.csv)

**Why the metrics favor different choices.** On low viscosity, disagreement alone moves coverage from 71.0% to 77.6%. It uses a signal available at prediction time: how far two independently trained architectures differ at the same point. Adding curvature yields the lowest interval score even though coverage slips to 74.8%. Coverage counts each miss once. Interval score also measures the distance of each miss beyond its bound and charges for width at every point. The aggregate scores establish the trade-off; they do not identify which individual fields caused it.

| Holdout | Features | Coverage | Interval score | AURC | Mean width |
|---|---|---:|---:|---:|---:|
| random | existing | 90.33% | 0.05505 | 0.02672 | 0.03518 |
| random | curvature | 90.46% | 0.05335 | 0.02578 | 0.03539 |
| random | disagreement | 90.00% | 0.05026 | 0.02249 | 0.03323 |
| random | both | 89.84% | 0.04881 | 0.02257 | 0.03288 |
| low_nu | existing | 70.99% | 0.15250 | 0.06961 | 0.04081 |
| low_nu | curvature | 70.01% | 0.14584 | 0.06629 | 0.04233 |
| low_nu | disagreement | 77.60% | 0.12426 | 0.05855 | 0.04871 |
| low_nu | both | 74.81% | 0.12300 | 0.05898 | 0.04939 |

The existing-feature rows exactly reproduce all four recorded metrics from phase 2. Disagreement alone gave the lowest AURC on both splits and raised low-viscosity coverage by 6.61 percentage points while increasing mean width from 0.04081 to 0.04871. Adding curvature to disagreement lowered the low-viscosity interval score another 0.00126, but coverage fell by 2.79 points. The combined model had slightly wider intervals on average there, indicating that how width was distributed across points also mattered.

For a coverage-focused choice, retain disagreement alone. Both features are preferable if interval score is the selection criterion. Even the best low-viscosity coverage fell 12.40 percentage points short of the 90% target. These are single-seed results on two fixed validation splits. The small differences between the leading methods have not been tested on independent splits.

### Reproduction

With the environment from [the extended benchmark](EXTENDED.md) and the original data/train.npz, run:

```sh
OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 .venv/bin/python interval_ablation.py
```

**Interpretation.** Compare the two low-viscosity rows that use disagreement. Which gives the lowest interval score, and which covers more points? The different answers illustrate why the choice depends on the evaluation goal. Review the [metric definitions](GLOSSARY.md#accuracy-uncertainty-and-novelty) or return to the [team overview](README.md#choose-a-starting-point).
