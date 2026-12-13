# Can viscosity-aware calibration recover low-viscosity coverage?

The [band analysis](VISCOSITY.md) found that disagreement-based intervals widened as viscosity decreased, yet covered progressively fewer true values. This follow-up keeps the FNO predictions and the learned local error scale fixed. It changes only the multiplier that converts that scale into a 90% pointwise interval.

## What changed

Each field has one known viscosity, ν. Each grid point has its own predicted error scale. On the 100 calibration fields, divide each absolute FNO error by its local scale to obtain a normalized residual. Compare three ways to set the multiplier:

| Method | How a new field gets its multiplier |
|---|---|
| **Pooled disagreement baseline** | Use the 90th percentile of all normalized calibration residuals. This is the published disagreement model. |
| **Quartiles** | Divide calibration fields into four equal-count groups by viscosity. Use the 90th percentile of normalized residuals from the matching group. Values outside the calibration range use the nearest end group. |
| **Guarded quartiles** | Start with the quartile multiplier. When viscosity is below the minimum used to train the point predictors, multiply the half-width again by the ratio of that minimum to the field's viscosity. |

For example, with a fit minimum of 0.016 and a field at 0.012, the guard multiplies its quartile half-width by about 1.33. The same correction applies at all positions in that field, preserving the within-field shape of the width estimates. The inverse-viscosity rule is an experimental extrapolation assumption. Its exponent was fixed at one before this run; the 100 calibration fields determine the quartile multipliers. Calibration fields in the low-viscosity experiment cannot establish how error scales below training support.

## Read the comparison

![Paired comparison of three calibration rules on coverage, mean width, interval score and AURC for the random holdout and four viscosity bands.](experiments/figures/viscosity_calibration.png)

Read **within one group** first. Circles are the baseline, triangles isolate the effect of quartiles, and squares add the extrapolation guard. In the first panel, proximity to the 90% dashed line is the goal. The width panel shows the cost in field units. Interval score charges both width and missed distance; lower is better. AURC measures whether the width ranking puts more accurate fields first; lower is better. Its ranking is recomputed within each group.

“All low” contains the same 200 low-viscosity cases as bands 1–4 combined. Band 1 is farthest below training support and band 4 is nearest. Each band contains 50 cases. The random group is a separate fit and evaluation split. The calibration quartiles and the four evaluation bands serve different purposes: the former choose multipliers within calibration support, while the latter diagnose extrapolation. All four low-viscosity bands use the lowest calibration quartile; the guard can still distinguish their distances below support.

## Results for the team

Entries show the pooled baseline → guarded quartiles. Full precision for all three methods is in the [measurements](experiments/viscosity_calibration.csv).

| Evaluation | Coverage | Mean width | Interval score | AURC |
|---|---:|---:|---:|---:|
| Random | 90.00% → 90.34% | 0.03323 → 0.03374 | 0.05026 → 0.05000 | 0.02249 → 0.02237 |
| All low | 77.60% → 91.88% | 0.04871 → 0.07494 | 0.12426 → 0.11181 | 0.05855 → 0.05791 |
| Band 1 | 72.92% → 94.48% | 0.05249 → 0.09590 | 0.14450 → 0.12711 | 0.07138 → 0.07134 |
| Band 2 | 75.86% → 91.88% | 0.05109 → 0.08093 | 0.13547 → 0.11917 | 0.06697 → 0.06796 |
| Band 3 | 79.45% → 91.06% | 0.04579 → 0.06464 | 0.11275 → 0.10271 | 0.06098 → 0.06047 |
| Band 4 | 82.17% → 90.11% | 0.04548 → 0.05828 | 0.10434 → 0.09826 | 0.04373 → 0.04378 |

**What drove the gain?** Quartiles alone moved pooled low-viscosity coverage from 77.60% to 84.95%. Their lowest calibration group had a multiplier of 4.354. That one multiplier widens every low-holdout field proportionally, preserving the baseline width ranking and hence its AURC. Adding the guard brought coverage to 91.88%, increased width by 54% over baseline, and lowered interval score by 10%. Misses became sufficiently smaller or less frequent to offset the width penalty. Overall AURC improved slightly, although bands 2 and 4 showed small increases. [Fitted multipliers](experiments/viscosity_calibration_factors.csv)

**Where is the trade-off strongest?** In band 1 the guarded intervals covered 94.48% and were about 83% wider than baseline. The guard overshoots the nominal target most where extrapolation is greatest. In band 4 it reached 90.11%. On the random split all evaluation viscosities lie within the lower fit boundary, so the guarded and quartile rows coincide; the small random-split differences from baseline come entirely from quartile calibration.

**Decision.** Guarded quartiles merit a repeat on fresh splits when the team prioritizes 90% coverage below training support. The known undercoverage on this holdout motivated the experiment. It is a development result from one split and training seed, with 25 calibration fields per quartile. It does not establish coverage for still lower viscosities or unfamiliar field shapes. For extremely small positive viscosity the inverse-ratio factor grows without bound; widths outside the evaluated range are unvalidated.

## Reproduce

Use the [benchmark environment](README.md#set-up-a-local-benchmark-environment), Matplotlib, and the original team training archive. From the repository root:

```sh
.venv/bin/python -m pip install "matplotlib>=3.8"
OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 .venv/bin/python viscosity_calibration.py
```

The script reuses the 600/100/100/200 field splits, noisy inputs, FNO, CNN, and disagreement scale from the [original interval experiment](EXPERIMENTS.md#four-way-interval-feature-comparison). For each split, 600 cases fit the predictors, 100 fit the local scale, 100 calibrate, and 200 evaluate. It checks historical pooled metrics before writing the CSVs and plot. [Experiment code](viscosity_calibration.py)

The [repeated-split and training-seed validation](GUARD_VALIDATION.md) tests this frozen rule against the same baseline on fresh training and calibration assignments.
