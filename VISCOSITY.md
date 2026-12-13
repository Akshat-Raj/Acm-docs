# Where do the prediction intervals miss?

Our FNO predicts a final value at each of 128 positions on a ring. A separate model sets an interval around each prediction using the FNO field's slope and magnitude, the known viscosity, and the absolute difference between the FNO and circular CNN predictions. This analysis asks two questions left open by the [interval feature comparison](EXPERIMENTS.md#measured-results). How does performance change *within* the low-viscosity holdout? When a field misses, where on the ring does the width model underestimate the error?

## Follow one split from fitting to diagnosis

Both point predictors learn from the same 600 cases. Another 100 cases teach the width model how local features relate to error. A separate 100 set the common multiplier for nominal 90% coverage. We evaluate once on the remaining 200 cases with the same 1% input-noise draws as the original comparison. Each split gets its own fit. For low viscosity, all 200 evaluation cases lie below the fitting population. We group those 200 by viscosity only after prediction. Every band uses the original calibration multiplier.

The script checks pooled coverage, interval score, mean width and AURC on both splits against their published disagreement rows before writing the new tables. All results here concern labeled validation fields. The competition test set plays no role.

## Reading the viscosity bands

![Four panels showing held-out field error, pointwise coverage, mean interval width and interval score against viscosity.](experiments/figures/viscosity_bands.png)

Read from left (lowest viscosity, farthest outside fitting support) to right (nearest to fitting support). Every horizontal blue segment spans the observed viscosities of 50 cases. Its dot marks their median viscosity, and its height is the aggregate metric. Segment length represents viscosity spread. The orange dotted vertical line marks the smallest viscosity among the 600 actual model-fit cases. The dashed horizontal line in the coverage panel marks 90%.

Read the two left panels together to compare error magnitude and interval width, keeping their different units in mind. Relative L2 normalizes field error by the true field magnitude, while width is measured in absolute field units. The upper-right panel counts every covered point equally. The lower-right interval score also charges for width and the distance of each miss outside the interval. Each band contains 6,400 positions nested in 50 fields.

| Viscosity band (rounded) | Mean relative L2 ↓ | Coverage (target 90%) | Mean width | Interval score ↓ |
|---|---:|---:|---:|---:|
| 0.01001–0.01130 | 0.0888 | 72.92% | 0.0525 | 0.1445 |
| 0.01133–0.01288 | 0.0844 | 75.86% | 0.0511 | 0.1355 |
| 0.01288–0.01441 | 0.0738 | 79.45% | 0.0458 | 0.1127 |
| 0.01441–0.01606 | 0.0602 | 82.17% | 0.0455 | 0.1043 |

**Team interpretation.** Coverage falls in every successive band as we move away from the fit minimum of 0.016076. The width model already responds: intervals in the farthest band are about 15% wider on average than in the nearest band. Even so, each band's misses exceed the nominal 10%. Higher interval scores farther from training show that the extra width and remaining misses together cost more. This describes one fixed holdout; each band contains different fields as well as different viscosities. It cannot isolate the causal effect of changing viscosity on a fixed initial field. [Band measurements](experiments/viscosity_bands.csv)

## Two predictions on the ring

We selected each field by relative L2 alone, using the case closest to the specified empirical error percentile. The random example is nearest its split's median. The low-viscosity example is nearest its split's 90th percentile. These examples illustrate a typical random-split error and a difficult low-viscosity case. The band table above is the basis for population comparisons.

### Random holdout · case 276

![Random holdout field and local errors. Four positions miss the interval, with the largest excess at grid index 53.](experiments/figures/worked_random.png)

In the upper panel, follow the dotted gray initial field to see the starting shape. Compare the dashed blue FNO output to the black final truth. Orange points mark truth outside the shaded interval. Read left to right around the ring; index 127 neighbors index 0. In the lower panel, a miss occurs wherever the orange absolute-error curve rises above the solid blue half-width. The dotted purple curve measures disagreement, one of the inputs used to set that width.

At ν = 0.07634 the field error is 0.0253 and **124 of 128 positions are covered (96.88%)**. The most severe miss is near the broad trough at index 53. The FNO predicts −0.2202 and the truth is −0.2052. The error of 0.0150 exceeds the half-width of 0.0102 by 0.0048. Near the right-hand edge, the half-width grows enough to cover a visible rise in error. A median-error field need not have median coverage; the two metrics measure different aspects of performance.

### Low-viscosity holdout · case 444

![Low-viscosity field with clusters of misses near steep transitions; the largest excess is on the descent into the trough at grid index 21.](experiments/figures/worked_low_nu.png)

Read the same two panels using their labeled vertical axes; their scales differ from the random example. Start at the steep fall into the first deep trough. At index 21 the FNO predicts −0.3375 while the true field has already fallen to −0.5321. The absolute error reaches 0.1946. The models disagree by 0.0345 there, above their median disagreement of 0.0254 across this field. The interval also widens to a half-width of 0.0678, above its field median of 0.0386. That response still leaves the truth **0.1268 below the lower bound**.

At ν = 0.01047, relative L2 is 0.1249 and **79 of 128 positions are covered (61.72%)**. The upper panel shows clusters of misses on the initial descent, along the trough, and near the later crest and descent. Across the ring, 24 points exceed the upper bound and 25 fall below the lower bound. A single offset in one direction would therefore leave substantial errors. The lower panel shows why model disagreement is an imperfect warning: two models can make nearby predictions while the true field is farther from both. [Worked-case measurements](experiments/worked_cases.csv)

## Reproduce the analysis

From the repository root, use the [benchmark environment](README.md#set-up-a-local-benchmark-environment), Matplotlib, and the original team data/train.npz. Run:

```sh
.venv/bin/python -m pip install "matplotlib>=3.8"
OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 .venv/bin/python viscosity_analysis.py
```

This regenerates both CSVs and three PNGs. Case IDs are zero-based indices into the training archive. The largest miss is the position with the greatest absolute error minus half-width. No hidden test labels or simulated forward targets are used. [Analysis script](viscosity_analysis.py) · [Shared split and calibration code](interval_ablation.py) · [Experiment history](EXPERIMENTS.md)

The [viscosity-aware calibration experiment](CALIBRATION.md) tests whether the observed undercoverage can be corrected and measures the width cost across all four bands.
