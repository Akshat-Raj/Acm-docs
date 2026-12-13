# Explore one field

Start with the [setup guide](README.md#set-up-a-local-benchmark-environment). This exercise loads one labeled example, inspects the axes of the arrays, and measures the error of the simplest prediction you could make.

## Read the axes before choosing a model

A **field** assigns a value to every location. Here those locations are 128 equally spaced points on a ring of circumference 2π. The field could represent a quantity being transported and smoothed. Index 127 sits beside index 0 because the domain is periodic. A **trajectory** records one field as it evolves over time.

| Archive | What is one case? | What can you learn from it? |
|---|---|---|
| `train.npz` | One initial field `u0` of length 128, one viscosity `nu`, and one final field `uT` of length 128 | Learn the mapping from the initial conditions to the field at time 1 using 1,000 solved cases. |
| `test_inputs.npz` | One noisy initial field and one known viscosity | Generate predictions for 400 cases. Their terminal fields and unusual-case labels are hidden. |
| `discovery.npz` | One of three recordings, each containing 101 snapshots of all 128 positions | Measure change over time and estimate which terms belong in the governing equation. |
| `inverse.npz` | One initial field plus readings at 16 sensors and 11 times | Estimate one unknown viscosity for each of 20 cases. |

For a forward training example, the two axes of `u0` mean **case, position**. For a discovery recording, the three axes of `u` mean **case, time, position**. In the inverse archive, `obs[i, j, k]` is the reading for case `i` at time `t[j]` and grid position `sensor_idx[k]`. Python counts indices from zero. These distinctions explain why the LSTM in [the spatial model comparison](BENCHMARK.md) scans space and why equation discovery in [the extended benchmarks](EXTENDED.md#equation-selection-and-inverse-recovery) requires recordings through time.

## Make your first prediction

From the repository root, launch the interpreter with `.venv/bin/python`. Paste the following Python statements. An NPZ file is a bundle of named arrays. Use its keys like labels on drawers.

```python
import numpy as np

with np.load("data/train.npz") as data:
    print(data.files)
    u0, nu, uT = data["u0"], data["nu"], data["uT"]

print(u0.shape, nu.shape, uT.shape)
print("First case viscosity:", nu[0])
print("Initial values at the first five positions:", u0[0, :5])
```

The shapes should be `(1000, 128) (1000,) (1000, 128)`. Choose the **persistence baseline**: predict that the whole field stays as it was. Use the same random holdout as the published forward benchmark:

```python
order = np.random.default_rng(0).permutation(len(nu))
held = order[800:]
prediction = u0[held]
truth = uT[held]
error_size = np.linalg.norm(prediction - truth, axis=1)
field_size = np.linalg.norm(truth, axis=1)
print(round((error_size / field_size).mean(), 4))
```

Expected result for team07: **0.5179**. The first 800 shuffled case indices are available for training. The remaining 200 are held out for evaluation. Persistence has no parameters to fit. The split lets you compare it fairly with models that learn parameters. Type `exit()` to return to your shell.

## Interpret the number

The L2 norm of a vector is the square root of the sum of its squared entries. As a miniature example, suppose the true field at two locations is `[3, 4]` and the prediction is `[3, 3]`. The error has magnitude 1, the true field has magnitude 5, and relative L2 is 1/5 = 0.2. The code performs that calculation separately on all 128 positions of each case, then averages the 200 ratios. A score of 0.5179 describes error magnitude relative to field magnitude. It does not count the fraction of correctly predicted positions.

**Interpretation.** Why keep an entire field in a single split? Neighboring positions belong to the same physical case. Scoring a trained model on unseen cases asks whether it can handle a new initial condition. Mixing points from one case across training and evaluation would answer a different question.

Continue to [Spatial surrogate benchmark](BENCHMARK.md) to see which learned models beat 0.5179. The [glossary](GLOSSARY.md) explains each family of models, and the [experiment history](EXPERIMENTS.md) links their measurements.
