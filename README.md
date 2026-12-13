# TrustSurrogate · Team07 technical handover

Imagine taking a photograph of a wave around a ring. You know its shape now and how viscous the material is. Can you predict the shape one second later? Can you mark the places where your prediction is least reliable? Team **team07** investigated both questions using a **surrogate**, a trained model that approximates an expensive physics simulation.

## Selected approach

**Team07 uses a Fourier neural operator (FNO) to predict the final field and viscosity-aware intervals to express uncertainty at each of its 128 positions.** Here is how a new case moves through the selected approach.

1. **Predict the field.** Give the FNO the starting field and its viscosity. It learns how wave patterns around the ring change by time 1. We chose it because it had the lowest error on the clean random holdout for all three training seeds. Its mean relative L2 error was **0.0259**, compared with **0.0286** for the circular convolutional neural network (CNN). Their low-viscosity errors were close. [Model comparison across seeds](EXTENDED.md#sensitivity-to-initialization)
2. **Estimate the local error.** Run the circular CNN on the same input. At each position, use the absolute FNO–CNN disagreement, the predicted field’s slope and magnitude, and the known viscosity to estimate an interval half-width. The FNO prediction stays at the center. Disagreement helped identify harder cases and raised low-viscosity coverage in the feature comparison. [Interval feature results](EXPERIMENTS.md#measured-results)
3. **Calibrate the width for viscosity.** Use held-out calibration fields to learn a multiplier for each of four viscosity ranges. Below the minimum viscosity seen during model fitting, widen the interval further by the ratio of that minimum to the new viscosity. For example, a fit minimum of 0.016 and a new viscosity of 0.012 give an extra width factor of about 1.33. [Calibration method](CALIBRATION.md)

**Why we kept the guard.** Across six paired validation runs, guarded intervals were about **44% wider** at low viscosity, but the reduction in missed values and their distance outside the bounds improved mean interval score by **7.7%**. Mean pointwise coverage rose from **78.35% to 88.71%**. Only **two of six runs** reached 90%, so reliable 90% low-viscosity coverage remains an open target. [Paired validation results](GUARD_VALIDATION.md#paired-results)

## Choose a starting point

| If you want to… | Start here |
|---|---|
| Understand what a single example looks like and calculate a baseline error yourself | [Explore one field](TUTORIAL.md) |
| Learn why a convolutional network and an LSTM behave differently on the ring | [Predict the terminal field](BENCHMARK.md) |
| Compare the Fourier neural operator, discover the equation, infer viscosity, and interpret confidence | [Test what the model has learned](EXTENDED.md) |
| Follow every experiment in order and see which features improved prediction intervals | [Experiment history and interval comparison](EXPERIMENTS.md) |
| Look up an abbreviation, formula, or training term as you read | [Glossary by topic](GLOSSARY.md) |

You can read the team notes and inspect the saved measurements directly on GitHub. To run code, use an authorized copy of the original team archives. The organizers supply different data to each team and ask teams to keep their data, code, and results within the team. Team07's discovery recordings use viscosity **0.0449**. The official task describes the six deliverables, scoring weights, simulator-use rules, and Day 9 deadline of 23:59 IST. [Official problem statement](TASK.txt)

## Figures for a team walkthrough

1. Compare field errors across architectures, then check whether the ranking holds across training seeds. [Forward-error heatmap](BENCHMARK.md#comparing-all-forward-predictors) · [Seed comparison](EXTENDED.md#sensitivity-to-initialization)
2. Compare interval features, then inspect two fields to see where the true value falls outside the predicted range. [Interval comparison](EXPERIMENTS.md#measured-results) · [Viscosity bands and worked predictions](VISCOSITY.md)
3. See how the guard widens intervals when viscosity falls below the training range. [Calibration experiment](CALIBRATION.md)
4. Finish with **“All low”** in the validation plot. Compare coverage with the dashed 90% line, then read width and interval score together to see what the guard gained and what it cost. [Guard validation plot](GUARD_VALIDATION.md#read-the-validation-plot)

## Set up a local benchmark environment

1. Clone the repository and enter its directory. Run subsequent commands from the directory containing this README.
2. Install Python 3.11 and create a virtual environment. This gives the project its own interpreter and package directory. The measurements here used Python 3.11.9.
3. Install the pinned benchmark dependencies. NumPy handles numerical arrays, PyTorch trains neural networks, SciPy integrates the fitted equation, and scikit-learn fits statistical models.
4. Place the supplied archives inside a directory named `data` at the repository root. The forward experiments need only `train.npz`. The full study also uses `test_inputs.npz`, `inverse.npz`, and `discovery.npz`.

On macOS or Linux:

```sh
git clone https://github.com/Akshat-Raj/Acm-docs.git
cd Acm-docs
python3.11 -m venv .venv
.venv/bin/python -m pip install -r benchmark-requirements.txt
.venv/bin/python -c "import numpy, torch, scipy, sklearn; print(torch.__version__)"
```

On Windows PowerShell, create the environment with `py -3.11 -m venv .venv` and use `.\.venv\Scripts\python.exe` wherever a command uses `.venv/bin/python`. Shell commands beginning with `export` set thread counts on Unix. In PowerShell, the equivalent is `$env:OPENBLAS_NUM_THREADS="2"` and `$env:VECLIB_MAXIMUM_THREADS="2"`.

A missing archive error usually means the working directory or archive name differs from the layout above. A missing Python module usually means the script is running with a different interpreter from the one used for installation. The benchmark scripts regenerate tracked result files. CPU timings vary between runs. [Pinned packages](benchmark-requirements.txt) · [Recorded environment and training archive checksum](benchmark_environment.json)

## Benchmarks and the organizer’s starter

For the first hands-on exercise, open [the dataset walkthrough](TUTORIAL.md). For the organizer's separate starter workflow, install the [full requirements](requirements.txt), run `.venv/bin/python starter.py`, then run `.venv/bin/python check_submission.py submissions/team07`. The starter writes example submission files with placeholders. The checker verifies file structure and shapes. The team benchmarks instead evaluate labeled holdout cases and save measurements as CSV tables. [Starter implementation](starter.py) · [Submission checker](check_submission.py) · [Scoring formulas](metrics.py)

To regenerate the forward-error, seed, and interval-feature comparison plots from committed CSVs, install Matplotlib with `.venv/bin/python -m pip install "matplotlib>=3.8"` and run `.venv/bin/python plot_benchmarks.py`. [Figure generation script](plot_benchmarks.py)
