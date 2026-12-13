# Spatial surrogate benchmark

The experiment asks whether a bidirectional LSTM scanning the 128 spatial locations can predict the terminal field as accurately as a circular CNN. Each model receives the initial field and viscosity. Supervision consists of the supplied final fields at time 1. All fitting and evaluation use train.npz.

## Follow the comparison

Start with the 0.5179 persistence score you calculated in [the dataset walkthrough](TUTORIAL.md). To improve on it, the model must learn how the shape changes. The cubic model describes the starting shape as a sum of waves and learns which combinations predict the answer. The CNN learns local filters that can be applied anywhere on the ring. The BiLSTM reads the ring from both directions, carrying a memory of earlier positions in each pass. All three receive viscosity as an input.

Read the table one column at a time. Within a column the models answer the same 200 cases. Moving from Random to Random + noise keeps the cases and trained weights fixed while disturbing the input measurements. Moving to Low viscosity changes the fit cases and requires fresh training. This distinction matters when interpreting a larger error. [Model vocabulary](GLOSSARY.md#representing-and-learning-a-field)

## Comparing all forward predictors

![Six forward models compared on clean and noisy random and low-viscosity holdouts. The CNN and FNO have the smallest errors.](experiments/figures/forward.png)

**How to read the heatmap.** Each cell is the mean relative L2 error on 200 held-out cases for seed 0. Lighter cells and smaller numbers indicate smaller errors. Read down one column to compare architectures on identical cases. Read across the first two cells of a row to isolate the effect of noise on the same trained model. The low-viscosity columns come from a separate fit that excludes the lowest 200 viscosities.

**What determined our choice.** The CNN beats the BiLSTM under all four conditions. Its circular filters can apply the same pattern detector across the ring boundary, a useful fit to this geometry. The experiment compares whole architectures, so it cannot isolate how much of that advantage comes from padding. The FNO narrows the random clean error to 0.0254, while the CNN edges it on the seed-0 low-viscosity holdout. That reversal motivated the [training-seed comparison](EXTENDED.md#sensitivity-to-initialization). [Spatial model data](benchmark_results.csv) · [FNO and MLP data](experiments/forward.csv)

## Results

Mean per-case relative L2 across 200 validation cases (lower is better).

| Model | Random | Random + noise | Low viscosity | Low viscosity + noise |
|---|---:|---:|---:|---:|
| No change | 0.5179 | 0.5181 | 0.5051 | 0.5052 |
| Cubic Fourier features | 0.1556 | 0.1556 | 0.2084 | 0.2085 |
| Spatial BiLSTM | 0.0522 | 0.0530 | 0.1023 | 0.1026 |
| Circular CNN | **0.0273** | **0.0305** | **0.0627** | **0.0639** |

The circular CNN achieved 48% lower mean error than the BiLSTM on the clean random holdout and 39% lower error on low viscosity. Both networks improved on cubic regression. The change in viscosity was harder for both networks than the synthetic measurement noise. The CNN took 17.3 seconds to fit on the random split and 46 ms for one CPU batch of 200 clean fields. The corresponding BiLSTM times were 26.6 seconds and 48 ms. The measured advantage is in accuracy; the single-call inference timings are close. The CNN provided the reference for the subsequent [FNO and initialization experiments](EXTENDED.md#sensitivity-to-initialization).

The low-viscosity evaluation ends at nu = 0.016064 and its fit split starts at 0.016076. Errors on viscosities below the original training minimum or on unfamiliar field families remain unknown.

## Reproduce

From the repository root, place the original team archive at data/train.npz. Its SHA-256 digest and the recorded runtime versions are in benchmark_environment.json. With Python 3.11, run

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r benchmark-requirements.txt
.venv/bin/python benchmark.py
```

The script writes benchmark_results.csv and benchmark_environment.json. Timing includes a single prediction call on 200 fields and varies with hardware and warm-up. Both networks use CPU with two PyTorch threads. The project README and TASK.txt retain the organizers' setup and submission instructions.

## Experimental design

- **Random holdout.** The starter's seed-0 permutation assigns 800 entire cases to fitting and the remaining 200 to evaluation.
- **Low-viscosity holdout.** An independent training run uses the 800 largest viscosities and evaluates the 200 smallest. This measures extrapolation relative to that training split, within the original labeled dataset.
- **Noisy inputs.** Each validation field also receives fixed seed-1 independent Gaussian noise with standard deviation equal to 1% of its spatial standard deviation. Its target remains the clean terminal field. This is a sensitivity test. The competition's exact noise law is unknown.
- **Metric.** Compute the spatial L2 error divided by the target spatial L2 norm per case. Report the arithmetic mean and median across cases. Each model sees identical held-out inputs within a condition.
- **No change.** Copy the input to the output.
- **Cubic.** Expand the real and imaginary components of modes 1–8 and log viscosity through total degree three, with an intercept. Fit a shared ridge predictor with penalty 1e-5 on eight equally spaced locations per training field. Evaluate all 128 output locations.
- **CNN.** Six width-3 circular convolutions with dilations 1 through 32 in powers of two, 16 channels and GELU activations. A pointwise readout predicts a correction to the input.
- **BiLSTM.** One bidirectional spatial layer with 20 hidden units per direction and a pointwise linear readout. Prepend and append 16 wrapped positions, then crop to the original grid. This gives the model information across the seam. Both networks receive log viscosity standardized on the fit split and predict a residual.
- **Training budget.** Both networks use 30 epochs, batch size 32, seed 0, Adam, and mean squared relative L2 loss. Learning rate is 0.003 for 22 epochs and 0.001 for eight. The final epoch supplies the evaluated weights. Equal update counts permit different CPU costs.

## Scope

One initialization per architecture and one split of each kind support a comparison of these implementations. Model rankings may change with tuning, additional seeds, different sequence context, or other shifts. The study covers forward prediction. The hidden test set, inverse cases, and discovery recordings play no role in model selection or scoring here. This repository contains no competition submission generated by the benchmark.

## Separate equation-discovery check

Run `.venv/bin/python discovery_check.py` with data/discovery.npz present to reproduce discovery_results.csv. The script retains spatial modes 0–16, forms all nine allowed terms, integrates them over overlapping ten-step windows, and fits each recording separately by least squares. The three fits put the coefficient of nonlinear advection between −0.994 and −0.975, diffusion between 0.043 and 0.045, and linear damping between −0.081 and −0.075. The disclosed discovery viscosity is 0.0449. Agreement across recordings supports these three candidate terms. Full-library fits and overlapping windows do not provide independent confidence intervals or validate a final sparse equation.

**Interpretation.** The CNN error increases from 0.0273 to 0.0305 with noisy random inputs, and to 0.0627 on the clean low-viscosity holdout. Which change is harder for this fitted approach? The low-viscosity gap motivates evaluating uncertainty separately on each population in [the extended benchmarks](EXTENDED.md#interval-calibration).
