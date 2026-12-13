# Extended surrogate benchmarks

## Ask six questions of one physical system

Build on the [forward baselines](BENCHMARK.md). First predict the shape and check whether the ranking survives a different initial set of weights. Then ask how wide each prediction interval should be. With time recordings you can also discover a candidate law; with a law and partial sensor observations you can work backward to viscosity. Finally, check whether unfamiliar inputs trigger a warning and whether the model's explanation changes when its learned weights change. Use the [metric definitions](GLOSSARY.md#accuracy-uncertainty-and-novelty) alongside the tables.

## Reproduction

Use the original team archives at data/{train,discovery,inverse,test_inputs}.npz and Python 3.11.9. From the repository root:

```sh
.venv/bin/python -m pip install -r benchmark-requirements.txt
export OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
.venv/bin/python extended_forward.py
.venv/bin/python seed_check.py
.venv/bin/python extended_physics.py
.venv/bin/python sparse_check.py
.venv/bin/python extended_trust.py
```

Each script overwrites its own outputs in experiments/. The original comparison and CPU environment are documented in [the baseline report](BENCHMARK.md). Timings are single observations and depend on machine load. Codex assisted with implementation and analysis.

## Forward accuracy

Mean casewise relative L2 for seed 0. Each pair of clean and noisy scores comes from one trained model. The low-viscosity split requires a separate fit. Noise, case indices and targets match the original benchmark.

| Model | Random | Random + noise | Low viscosity | Low viscosity + noise |
|---|---:|---:|---:|---:|
| PCA + MLP | 0.1727 | 0.1728 | 0.2159 | 0.2160 |
| Cubic regression | 0.1556 | 0.1556 | 0.2084 | 0.2085 |
| Spatial BiLSTM | 0.0522 | 0.0530 | 0.1023 | 0.1026 |
| Circular CNN | 0.0273 | 0.0305 | 0.0627 | 0.0639 |
| FNO | 0.0254 | 0.0284 | 0.0638 | 0.0649 |

The PCA/MLP uses the starter's standardized inputs, 20 PCA output components, two 256-unit hidden layers and early stopping. The FNO has three width-16 spectral blocks, each with 16 Fourier modes, a pointwise path and GELU. Its residual output, viscosity normalization, optimizer, loss, batches and epoch schedule match the CNN. On the random split the FNO took 12.6 s to train and 33 ms to predict 200 fields. The MLP took 0.98 s and 1.3 ms. See [forward results](experiments/forward.csv) and [additional initializations](experiments/seeds.csv).

## Sensitivity to initialization

![CNN and FNO errors for three matched training seeds, with separate panels for the two holdouts.](experiments/figures/seeds.png)

**How to read the seed plot.** Each dot or square is one trained model scored on 200 clean fields. Compare the two markers at the same seed within one panel. Lower means more accurate. Both panels use the same vertical scale so you can also see how large the shift to low viscosity is. On the random split the FNO wins three times. At low viscosity the markers nearly coincide for seed 1, and the ordering depends on the seed. Since the held-out fields stay fixed, the spread measures sensitivity to training randomness. Estimating variability across new populations would require new splits. [Seed-0 spatial results](benchmark_results.csv) · [Seed-0 FNO results](experiments/forward.csv) · [Additional seeds](experiments/seeds.csv)

Clean held-out relative L2 across seeds 0, 1 and 2, with fixed cases and optimization budget.

| Split | Model | Three-seed mean | Range |
|---|---|---:|---:|
| random | CNN | 0.0286 | 0.0273–0.0302 |
| random | FNO | 0.0259 | 0.0254–0.0264 |
| low_nu | CNN | 0.0641 | 0.0626–0.0672 |
| low_nu | FNO | 0.0634 | 0.0623–0.0639 |

The FNO wins the random split for all three seeds. Low-viscosity scores are close and the winner changes with initialization. These repeats measure initialization and minibatch-order sensitivity on the same fields.

## Interval calibration

Imagine the FNO predicts 0.40 at one position and the width model assigns a half-width of 0.05. The reported interval is [0.35, 0.45]. A true value of 0.43 is covered, giving an interval score of 0.10, the width alone. A true value of 0.47 misses by 0.02, giving a score of 0.10 + 20 × 0.02 = 0.50. This is why the table reports both coverage and interval score.

Each split assigns 600 whole cases to FNO training, 100 to fitting a local residual scale, 100 to calibration and 200 to scoring. Low-viscosity calibration uses only the upper 800 viscosities. Add 1% noise to inputs after splitting. Constant intervals use the pooled 90th percentile absolute calibration residual. Local intervals use ridge regression for log absolute error against predicted slope, predicted magnitude and log viscosity, then scale their half-width by the 90th percentile normalized calibration residual. These are pointwise empirical intervals; spatial positions within a case are correlated.

| Evaluation | Width method | Coverage | Interval score ↓ | AURC ↓ |
|---|---|---:|---:|---:|
| Random | Constant | 89.0% | 0.0659 | 0.0318 |
| Random | Local | 90.3% | 0.0551 | 0.0267 |
| Low viscosity | Constant | 65.4% | 0.1790 | 0.0811 |
| Low viscosity | Local | 71.0% | 0.1525 | 0.0696 |

Local scaling improves both scored measures on both splits. The 19-point shortfall from nominal coverage at low viscosity limits deployment under shift. All constant-width cases tie in confidence, so their AURC depends on tie ordering. [Interval results](experiments/intervals.csv)

See the [interval benchmark plot](EXPERIMENTS.md#measured-results) to compare constant widths with all four local width models on the same axes.

## Equation selection and inverse recovery

Fit two candidate libraries by integrated least squares on two discovery recordings and score integrated relative residual on the third. Repeat all three folds at spatial cutoffs 12, 16, 20 and integration windows 5, 10, 15. These settings measure sensitivity on the same three recordings. The mean residual across all 27 evaluations fell from 0.4134 for advection and diffusion to 0.3927 after adding linear damping. At cutoff 16 and window 10 the means were 0.3663 and 0.3446. The three-term fold-average equation there was approximately

```
u_t = -0.989 u u_x + 0.0445 u_xx - 0.0759 u
```

Read the equation from left to right. The left side is how quickly a value changes over time. On the right, the first term moves structure around the ring at a rate that depends on the field itself. The second term smooths bends in the field. The third term reduces its amplitude. Removing that last effect forces the remaining terms to account for some of the change it explains. [Physics vocabulary](GLOSSARY.md#physics-and-explanations)

Starting from all nine allowed terms, sequential thresholded least squares selected exactly the same three terms in all three folds at effect thresholds 0.01, 0.03 and 0.05. Each threshold is a fraction of the fit response norm after normalizing each design column to unit norm. The sparse and full models had nearly identical held-out residuals. [Sparse-selection results](experiments/sparse.csv)

The disclosed discovery viscosity is 0.0449. These are candidate-library comparisons on noisy increments. Only the organizer can score the hidden equation. [Fold results](experiments/equation.csv)

For inverse fitting, fix the advection and damping coefficients from discovery, and estimate each viscosity from observations after time zero. The periodic pseudospectral solver retains modes 0–42 and integrates in time using DOP853. Search ten log-spaced viscosities from 0.002 to 0.18, then refine around the lowest sensor MSE. Simulations are confined to inverse estimation and its validation.

- On eight geometrically spaced known viscosities with synthetic sensor noise (2% of the clean observation standard deviation), mean absolute log error was 0.0498. The same forward solver generated and fitted these cases, so this primarily measures sensitivity to observation noise.
- On each held-out discovery trajectory, use the other two to fit advection and damping. Downsample the held-out recording to 11 times and the 16 supplied sensor indices, and smooth its noisy initial field through mode 16. Recovered viscosities were 0.04423, 0.04508 and 0.04664 against 0.0449. This tests real supplied trajectories at one viscosity.
- On the 20 supplied inverse cases the estimates span 0.01038–0.09481. Median fitted sensor RMSE was 0.02024. True parameter error is unknown. [Inverse estimates](experiments/inverse.csv) · [Held-recording checks](experiments/inverse_recordings.csv)

## Distribution shift

Fit a Ledoit–Wolf covariance model to six log band-power fractions of noisy reference fields. Score spectral novelty by squared Mahalanobis distance divided by six. Add ten times the positive log distance below the fit viscosity minimum. The weights are fixed before proxy evaluation. Each proxy pairs 200 noisy random-holdout inputs with altered versions. The detector achieved:

| Proxy | Spectral AUROC | Viscosity AUROC | Combined AUROC |
|---|---:|---:|---:|
| Add mode 12 at 15% of the field standard deviation | 1.000 | 0.500 | 1.000 |
| Set viscosity to half the fitted minimum | 0.500 | 1.000 | 1.000 |
| Amplify existing modes 5–8 by 50% | 0.579 | 0.500 | 0.579 |

The first two proxies directly violate support assumptions built into the score. The in-band proxy exposes limited sensitivity to a more subtle change in field shape. Hidden-test AUROC remains unknown. [OOD results](experiments/ood.csv)

## Attribution under weight randomization

Use the random-split FNO from the interval experiment. Hold viscosity fixed, integrate gradients from a zero field to the observed input with 128 midpoint steps, and explain output point 64. The two test examples are selected by the frozen detector's lowest and highest scores. Their true OOD labels are unavailable. No test answers or test-derived calibration parameters enter the benchmark.

For test indices 332 and 153 respectively, signed map correlations after randomization were 0.945 and 0.932. The residual architecture copies input point 64 directly to output point 64. This produces a shared peak even under random weights. Subtracting that analytically known skip contribution isolates the learned correction, whose signed correlations were −0.394 and −0.319. The full maps therefore give weak evidence of sensitivity to learned weights; the correction maps change substantially. Two selected examples cannot establish population-level explanation quality. The absolute completeness discrepancies for the trained maps were below 0.000002. [Attribution measurements](experiments/attribution.csv) · [Full signed maps](experiments/attributions.svg)

**Interpretation.** The local interval model covers 90.3% of random-holdout points but only 71.0% at low viscosity. Which observable quantity could signal that the FNO is making a larger error? [the interval feature comparison](EXPERIMENTS.md#four-way-interval-feature-comparison) tests field curvature and disagreement with another trained model.
