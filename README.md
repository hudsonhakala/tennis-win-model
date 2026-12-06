# Tennis win model: player motion + Kalshi prices

Tracks both players' movement in full-match tennis videos, lines the points up with
Kalshi's in-play win prices, and tests whether motion features (distance run, speed,
court position, fatigue) predict the winner better than the market price alone.

## Pipeline

| Step | Script | Output |
|---|---|---|
| Download Kalshi prices | `download_tennis_prices.py` | `odds_data/` |
| Download more full-match videos that pass those checks | `download_new_matches.py` (list: `new_matches.csv`) | `~/Desktop/Tennis Matches/` |
| Pick videos worth tracking (charted, full match, liquid market) | `worth_tracking.py` | `worth_tracking.csv` |
| Track players in every video | `track_all.py run --usable-only` (runs `tennis_tracker.py`) | `motion_data/` |
| Points, servers and ends from the tracks | `match_points.py` | (used by the next step) |
| Name players and line points up with the [Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject) | `charting.py` | `charting_data.nosync/` |
| Line the video up with Kalshi prices | `kalshi_prices.py` | (used by the next step) |
| One row per game: market price + motion features | `build_dataset.py` | `model_data/checkpoints.csv` |
| Fit and evaluate the model | `train_model.py` | `model_data/model.json`, `report.txt` |
| Paper trade a live match (never places orders) | `live_trade.py` | `live_data/` |

Data folders are not in the repo; the scripts above recreate them. Videos are listed in
`tennis_kalshi_matches.csv` and `match_segments.csv`.

## Setup

```
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Retrain after tracking more videos:

```
python build_dataset.py && python train_model.py
```

See `guides/TENNIS_TRACKER_GUIDE.md` for the tracker's options and court calibration.

## Paper trading results (2026-12-06, 43 matches)

Rule: buy one contract at the Kalshi ask whenever the model's win probability is 5c or
more above it, pay the taker fee, hold to the end of the match. No real orders.

| | Backtest | As-if-live replay |
|---|---|---|
| How it's run | `train_model.py`: leave-one-match-out cross-validation; weight decay picked without the held-out match | `live_trade.py replay NNN`: model refitted without the match; tracking revealed point by point; who-is-who from tracking, not the chart |
| Trades | 359 in 39 matches | 202 in 34 matches |
| Won | 213 | 143 |
| Profit at 1 contract per trade | +30.89 $ (90% range −10.30 to +74.05) | +32.09 $ |
| Matches up / down | 19 / 20 | 19 / 15 |

Per match: [`results/paper_trading_by_match.csv`](results/paper_trading_by_match.csv).
Every replay trade: [`results/replay_trades.csv`](results/replay_trades.csv).

What this does and doesn't show:

- **No evidence of an edge yet.** Within a match the model backs the same player game after
  game, so its trades in that match nearly all win or all lose (170 in the backtest: 29 of
  29 won, +10.98 $; 018: 0 of 28, −12.49 $). Each total is really about 39 independent bets,
  and the backtest came out 19 matches up, 20 down. Two matches (170 and 007) make up about
  20 $ of the backtest's 30.89 $.
- **The totals are unstable.** Going from 19 to 43 matches moved the backtest from +12.58 $
  to +30.89 $; before that, adding three matches had moved it from −18.69 $ to +12.58 $.
- **The replay is a little optimistic.** It reuses the saved model's weight-decay setting
  (0.1), which was chosen with all 43 matches included. The backtest picks it without the
  held-out match, so it's the cleaner number.
- **Prediction quality:** market price + motion features now predicts the winner slightly
  better than the market price alone: −0.011 log loss per match (90% range −0.045 to
  +0.026). But it does better in only 19 of the 43 matches, and without the best three it
  does worse. Where the model disagrees with the market, the price moves a little its way
  over the next 3 games (correlation +0.09, 90% range +0.001 to +0.18): the first positive
  reading, though barely above zero.
- **Who-is-who live mostly works:** in the replays, tracking alone named the players
  correctly on all points at the games it traded in most matches (median 100%), but failed
  on two videos with set breaks cut (194: 14%, 222: 0%), which made 5 trades between them.
- **Timing caveat:** 19 of the 43 videos have changeovers or set breaks edited out, so their
  video-to-price timing is less certain (marked in the CSV, measured from the gaps between
  games). Another 53 charted matches were skipped because edited videos couldn't be lined
  up with the prices at all.

## Data sources

- Kalshi public market data (no API key needed).
- Match Charting Project by Jeff Sackmann, CC BY-NC-SA 4.0; downloaded on first use, not redistributed here.
