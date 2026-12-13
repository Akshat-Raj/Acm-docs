# TrustSurrogate: team team07

**Your team name:** `team07`
**Nu used in your discovery recordings (data/discovery.npz):** `0.0449`

This folder is for team team07 only. Your data was made just for your team:
please do not share it, or your code or results, with other teams.

**Read `TASK.txt` first.** It explains the task, what to hand in, how you are
scored and the rules.

## Start in 3 steps
```
pip install -r requirements.txt
python starter.py
python check_submission.py submissions/team07
```

## What is in this folder
| File or folder | What it is |
|---|---|
| `TASK.txt` | The whole task, scoring and rules |
| `data/` | Your four data files |
| `starter.py` | A simple first model that writes a valid submission |
| `metrics.py` | The scoring formulas, to test your own work |
| `check_submission.py` | Checks your files have the right names and shapes |
| `submissions/` | Where your submission files go |
| `requirements.txt` | Python packages to install |

**Deadline:** Day 9, 11:59 pm IST. There is no scoreboard during the week; use
`metrics.py` on a validation set that you keep aside from the training data.

## Team experiments

See [the spatial CNN and BiLSTM benchmark](BENCHMARK.md) for the experimental design, results, limitations, and reproduction commands. The private team data is excluded from Git.

The [extended benchmark](EXTENDED.md) compares the FNO and starter MLP, checks training-seed sensitivity, and evaluates uncertainty, shift detection, equation selection, inverse recovery, and attribution.

[Experiment history and four-way interval benchmark](EXPERIMENTS.md) lists the studies in order, with measurements and reproduction instructions.
