# Does viscosity-aware calibration survive a change of split and seed?

The [development run](CALIBRATION.md) raised low-viscosity coverage to 91.88% using one model initialization and one calibration sample. This validation asks whether the same choice is dependable when different fields set the quartile multipliers and independently initialized neural networks supply the predictions. Every comparison pairs the guarded method with its disagreement baseline on the very same predictions and fields.

## What was frozen

The baseline takes a single 90th percentile of normalized absolute errors on 100 calibration fields. The guarded method uses four equal-count calibration quartiles and computes that percentile separately within each. At prediction time it multiplies the local half-width by the appropriate quartile factor and by `max(1, minimum fit viscosity / input viscosity)`. The exponent remains one. Both methods share the same local error-scale regression and FNO point predictions. No guard parameters are selected from validation scores.

## What counts as fresh here

- **Three random holdouts.** We draw three mutually disjoint sets of 200 from the 800 cases outside the original seed-0 random holdout. For each, we reshuffle the remaining 800 into 600 predictor-fit, 100 scale-fit, and 100 calibration cases. There are 600 distinct random evaluation cases.
- **Three low-viscosity holdouts.** To preserve the original four physical bands and strict extrapolation, we partition the 50 fields of each band into disjoint folds of 17, 17, and 16. Each fold evaluates 68, 68, or 64 fields. We independently reshuffle the higher-viscosity 800 cases into the same 600/100/100 roles. Each of the original 200 low-viscosity fields appears in one validation fold. This is a new training and calibration assignment on a previously examined low-viscosity population; the archive offers no additional fields in those exact bands.
- **Two training seeds crossed with every fold.** Seeds 11 and 29 independently initialize and train the FNO and CNN. Both seeds see identical case assignments and noisy inputs within each fold. Noise is regenerated per fold. Each evaluation population therefore has six paired fold–seed measurements, from 12 separately trained FNO/CNN pairs overall.
- **Unit of comparison.** Coverage counts grid points, width measures the mean full interval, and interval score charges both width and missed distance. AURC sorts fields by confidence within each evaluation group. A band contains only 16 or 17 fields per fold, so a few reordered cases can move its AURC.

## Read the validation plot

![Coverage, width, interval score and AURC for pooled disagreement and guarded quartiles across random and low-viscosity folds.](experiments/figures/guard_validation.png)

Circles show the pooled disagreement baseline and squares show guarded quartiles. Each marker is the arithmetic mean of six run metrics. Vertical lines span the observed minimum and maximum, including both split and model-seed variation. They are descriptive ranges. Folds share training cases and each seed reuses its fold's evaluation fields, so six runs do not represent six independent populations.

Read each pair horizontally by group. “All low” includes the fields in the four adjacent bands. Band 1 is farthest below the fit range; band 4 is nearest. In the coverage panel, compare each range with the dashed 90% target. Then read mean width and interval score together: widening helps only when it reduces missed-distance penalties enough to pay for the extra width. Lower AURC indicates a more useful confidence ranking.

## Paired results

Each cell shows the six-run mean, pooled baseline → guarded quartiles. Target hits count guarded runs with coverage at least 90%.

| Evaluation | Coverage | Width | Interval score | AURC | Target hits |
|---|---:|---:|---:|---:|---:|
| Random | 90.62% → 90.30% | 0.03302 → 0.03320 | 0.04888 → 0.04837 | 0.02241 → 0.02200 | 4/6 |
| All low | 78.35% → 88.71% | 0.04602 → 0.06648 | 0.12157 → 0.11221 | 0.05528 → 0.05509 | 2/6 |
| Band 1 | 76.62% → 91.79% | 0.04885 → 0.08393 | 0.13614 → 0.12478 | 0.06475 → 0.06433 | 4/6 |
| Band 2 | 77.00% → 88.82% | 0.04834 → 0.07206 | 0.13281 → 0.12052 | 0.06231 → 0.06379 | 2/6 |
| Band 3 | 78.44% → 87.32% | 0.04313 → 0.05719 | 0.11447 → 0.10589 | 0.05669 → 0.05727 | 3/6 |
| Band 4 | 81.34% → 86.89% | 0.04377 → 0.05274 | 0.10287 → 0.09764 | 0.04366 → 0.04352 | 0/6 |

**What replicated.** Low-viscosity interval score improved in every paired run, both overall and within each of the four bands. Across the full low holdout, coverage gained 10.36 percentage points at the cost of roughly 44% wider intervals. The mean interval score fell about 7.7%. Random-holdout mean coverage stayed close to nominal. The confidence ranking changed little overall; the higher AURC in bands 2 and 3 shows that wider intervals do not automatically improve the ranking within a band.

**What changed our decision.** The original 91.88% aggregate coverage was optimistic. In validation, aggregate guarded coverage ranged from 86.25% to 91.44%, meeting 90% in only two of six runs. Band 4, closest to training, missed the target six times. This is where the inverse-viscosity guard is weakest. Band 1 received the largest adjustment and had the highest mean coverage. Retain the guarded rule when choosing between these two candidates on interval score, but treat 90% low-viscosity coverage as an unmet reliability target. The run ranges describe these assignments only. Future tuning would require a separate evaluation to support a new coverage claim.

## Reproduce

Use the [benchmark environment](README.md#set-up-a-local-benchmark-environment), Matplotlib, and the original team training archive. From the repository root:

```sh
OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 .venv/bin/python validate_guard.py
```

This trains both architectures for each split and seed and regenerates the 72 measurement rows and plot. Each CSV row identifies the fold, seed, evaluation population, method, and number of cases. [Raw paired measurements](experiments/guard_validation.csv) · [Validation code](validate_guard.py) · [Experiment history](EXPERIMENTS.md)
