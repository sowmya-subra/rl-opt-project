# RL Group Project 3: Reinforcement Learning on Atari

MSBA Optimization 2. We train RL agents to play Pong and Breakout, then write a report for a (pretend) boss deciding whether to hire an RL expert.

## What's in the repo

| Path | What it is |
| --- | --- |
| `rl_shared.ipynb` | Shared setup every part starts from: environments, seeds, preprocessing, training log, weight download, 200-game evaluation. Copy it and rename the copy for your part. |
| `pong_combined.ipynb` (+ `.html`) | **Pong submission notebook**: shared setup, Part 1, Part 2, and the results charts in one file that runs as-is for the grader |
| `pong_full.ipynb` | Part 1 working notebook: Pong DQN trained until it wins |
| `pong_5k.ipynb` | Part 2 working notebook (Colab run; superseded by `pong_combined.ipynb`, which does not run off Colab) |
| `models/<agent>.weights.h5` | Final trained weights for each agent |
| `results/<agent>_*.csv`, `_meta.json` | Training log, 200-game evaluation scores, hyperparameters and training time |
| `notes/<agent>_writeup.md` | What each part tried, what worked, and the code chunks for the report |
| `requirements.txt` | Package versions tested together (Python 3.12) |

## Status

| Part | Agent | Notebook | Result |
| --- | --- | --- | --- |
| 1. Pong, train until it wins | `pong_full` | `pong_full.ipynb` | **+21.00** average over 200 games (won all 200, 21–0) after 205 training games, 45 min on a laptop CPU |
| 2. Pong, 5,000-game cap | `pong_5k` | `pong_combined.ipynb` | **+21.00** average over 200 games, using the checkpoint saved after 300 training games (390 played), 9.1 h on a Colab CPU |
| 3. Breakout | `breakout` | — | not started |
| 4. Report | — | — | not started |

## Running a notebook

```bash
pip install -r requirements.txt
```

Each agent notebook has a `TRAIN` flag near the top (`TRAIN_FULL` / `TRAIN_5K` in `pong_combined.ipynb`):

- `TRAIN = False` (what the grader runs): downloads the trained weights from this repo if they aren't on disk, then plays the 200 evaluation games.
- `TRAIN = True`: trains from scratch, or resumes from the latest checkpoint in `models/checkpoints/` (git-ignored).

## Conventions

- Leave the shared cells unchanged in your copy. If something shared has to change, change `rl_shared.ipynb` here and tell the group.
- Deliver the five files listed in `rl_shared.ipynb` for your agent: training log, 200-game evaluation, meta JSON, weights, write-up.
- `fetch_weights()` downloads from a **pinned commit** (`WEIGHTS_COMMIT` in the Constants cell), so the grader gets exactly the weights behind our reported scores. After committing new final weights, update `WEIGHTS_COMMIT` to that commit's hash, in `rl_shared.ipynb` and in every notebook copied from it.
