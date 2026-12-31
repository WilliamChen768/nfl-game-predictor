# NFL Game Predictor

Predicts the point margin of every NFL game, then measures those predictions
against the Vegas closing line, the toughest benchmark there is.

Every week's picks are committed to this repo before kickoff.

## Results

Walk-forward backtest over 2,900+ games (2015–2025): each season is predicted
using only games from earlier seasons.

| Model | MAE (points) | Gap to Vegas | Brier score |
|---|---|---|---|
| Home-field baseline | 10.97 | 1.16 | 0.247 |
| Elo (margin of victory, rest) | 10.16 | 0.35 | 0.221 |
| Ridge (EPA + Elo + QB) | 10.07 | 0.27 | 0.219 |
| Ridge + Massey ratings | 10.04 | 0.24 | 0.218 |
| **Hybrid: Elo weeks 1–3, ridge after (current)** | **10.02** | **0.21** | **0.218** |
| *Vegas closing line* | *9.81* | — | *0.212* |

- **MAE:** average number of points a prediction misses the final margin by.
- **Brier score:** accuracy of the win probabilities (0.25 = always guessing 50%).

The current model closes about **82% of the gap** between a naive baseline
and the betting market.

**Holdout check:** before 2024–2025 were folded into the backtest, they were
held out and used once. Ridge's gap to Vegas there was 0.30 (Elo: 0.44), so
its gains held up on unseen seasons.

## Live 2026 record

Picks are committed to [`predictions/`](predictions/) before kickoff, then
graded after the games. Week-by-week notes: [`reports/live_log.md`](reports/live_log.md).

<!-- LIVE_START -->
| Week | Games | MAE | Vegas MAE | Gap | ATS | Winners (model / Vegas) |
|---|---|---|---|---|---|---|
| 6 | 14 | 7.64 | 6.61 | 1.04 | 5-9 | 7 / 9 |
| 7 | 14 | 10.61 | 10.54 | 0.08 | 5-8-1 | 10 / 9 |
| 8 | 14 | 10.11 | 10.96 | -0.85 | 9-5 | 11 / 10 |
| 9 | 15 | 8.52 | 8.43 | 0.09 | 7-8 | 14 / 14 |
| 10 | 14 | 10.84 | 10.57 | 0.27 | 6-6 | 9 / 9 |
| 11 | 13 | 8.45 | 7.88 | 0.56 | 5-8 | 9 / 9 |
| 12 | 16 | 8.63 | 7.94 | 0.69 | 6-8-2 | 11 / 12 |
| 13 | 6 | 11.33 | 10.08 | 1.25 | 3-3 | 3 / 3 |
| 14 | 15 | 9.93 | 10.53 | -0.60 | 8-6 | 10 / 10 |
| 15 | 16 | 8.34 | 8.62 | -0.28 | 8-8 | 10 / 8 |
| 16 | 16 | 8.67 | 7.81 | 0.86 | 6-9-1 | 11 / 14 |
| **Total** | **153** | **9.24** | **9.01** | **0.23** | **68-78-4** | **105 / 107** |
<!-- LIVE_END -->

## Calibration

<p align="center">
  <img src="reports/calibration.png" alt="Calibration chart" width="450">
</p>

When the model gives a team a 65% chance, that team wins about 65% of the
time: every probability bin lands within a few points of perfect, about as
well as the Vegas line. The win-probability spread (13.0 points) was measured
from the model's backtest errors rather than assumed.

## Market check

The model's side against the closing spread was right 51.8% of the time over
3,028 games, below the 52.4% break-even. No disagreement threshold beats the
market reliably; the largest disagreements (5+ points) were the least accurate.
See [`notebooks/market_efficiency.ipynb`](notebooks/market_efficiency.ipynb).

## How it works

1. **Ingest:** downloads schedules, results, Vegas lines, and play-by-play
   for 2006–present from [nflverse](https://github.com/nflverse).
2. **Features**, all computed only from games before kickoff:
   - Offensive and defensive EPA per play over each team's previous 9 games
   - Elo and Massey rating differences
   - QB familiarity: starts in the team's last 15 games
   - Rest days and home field
3. **Model:** ridge regression on those features, except in weeks 1–3,
   when the features are mostly last season's data and Elo is more accurate.
4. **Backtest:** walk-forward by season, so the model never sees the future.
5. **Predict:** each week, retrains on all completed games and saves
   timestamped picks. Projected starting QBs are checked against the injury
   report and depth charts; likely changes are flagged for review and fixed
   with manual overrides.
6. **Grade:** scores live picks against results, Vegas, and the spread.

## What didn't help

- **Pass-only EPA:** redundant with overall EPA.
- **Early-season EPA adjustments:** narrowed ridge's week 1–3 gap but didn't
  close it, so the pipeline uses Elo for those weeks instead.
- **Gradient boosting (LightGBM):** worse than ridge on the same features
  (10.11 vs 10.07), and blending the two added nothing.
- **Weighting recent seasons more:** no gain; the relationships the model
  learns are stable across eras.
- **QB-specific team EPA:** improved ridge in weeks 1–3 but not enough to
  beat Elo there, and was neutral from week 4 on, where the hybrid uses ridge.
- **Opponent-adjusted EPA:** slightly worse (10.03 vs 10.02); Massey and Elo
  ratings already account for strength of schedule.

## Usage

```bash
pip install -r requirements.txt
pip install -e .
python -m nflmodel.data.ingest          # download / refresh data
python -m nflmodel.evaluation.backtest  # historical evaluation
python -m nflmodel.predict              # next week's picks
python -m nflmodel.evaluation.grade     # live record so far
```

## Project structure

```
src/nflmodel/
├── config.py          # shared paths and settings
├── data/              # download and clean data
├── features/          # EPA, QB, and the per-game feature table
├── models/            # baseline, Elo, Massey, ridge, hybrid, LightGBM
├── evaluation/        # metrics, backtest, calibration, live grading
└── predict.py         # weekly predictions
notebooks/             # exploration and analysis
reports/               # charts
predictions/           # committed weekly picks (the public record)
```

*For educational purposes only. Not betting advice.*