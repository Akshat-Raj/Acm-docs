# TrustSurrogate · Team07 technical handover

Imagine taking a photograph of a wave around a ring. You know its shape now and how viscous the material is. Can you predict the shape one second later? Can you mark the places where your prediction is least reliable? Team **team07** investigated both questions using a **surrogate**, a trained model that approximates an expensive physics simulation.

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

Start with the [forward-error heatmap](BENCHMARK.md#comparing-all-forward-predictors) to choose an architecture, then use the [seed comparison](EXTENDED.md#sensitivity-to-initialization) to judge how stable that choice is. Finish with the [interval comparison](EXPERIMENTS.md#measured-results) to see where a good point prediction still needs a better uncertainty estimate. Each figure is paired with its interpretation and numerical results.

For a field-level diagnosis, follow the [viscosity bands and two worked predictions](VISCOSITY.md). Each example locates the largest interval miss on the ring and compares model disagreement with the observed error.

To regenerate the three comparison figures from the committed CSVs, run `.venv/bin/python -m pip install "matplotlib>=3.8"` and `.venv/bin/python plot_benchmarks.py` after setting up the environment below. Plotting uses the recorded measurements and needs no private archives or model retraining. [Figure generation script](plot_benchmarks.py)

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

The [viscosity-aware calibration experiment](CALIBRATION.md) tests whether the observed undercoverage can be corrected and measures the width cost across all four bands.

The [guard validation report](GUARD_VALIDATION.md) compares interval coverage, width, score, and confidence ranking over repeated splits and training seeds.
