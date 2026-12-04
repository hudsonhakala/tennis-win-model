# Tennis win model: player motion + Kalshi prices

Tracks both players' movement in full-match tennis videos, lines the points up with
Kalshi's in-play win prices, and tests whether motion features (distance run, speed,
court position, fatigue) predict the winner better than the market price alone.

## Pipeline

| Step | Script | Output |
|---|---|---|
| Download Kalshi prices | `download_tennis_prices.py` | `odds_data/` |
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

## Paper trading results (2026-12-03, 19 matches)

Rule: buy one contract at the Kalshi ask whenever the model's win probability is 5c or
more above it, pay the taker fee, hold to the end of the match. No real orders.

| | Backtest | As-if-live replay |
|---|---|---|
| How it's run | `train_model.py`: leave-one-match-out cross-validation; weight decay picked without the held-out match | `live_trade.py replay NNN`: model refitted without the match; tracking revealed point by point; who-is-who from tracking, not the chart |
| Trades | 229 in 17 matches | 252 in 16 matches |
| Won | 131 | 186 |
| Profit at 1 contract per trade | +12.58 $ (90% range −23.86 to +50.55) | +51.60 $ |
| Matches up / down | 9 / 8 | 9 / 7 |

Per match: [`results/paper_trading_by_match.csv`](results/paper_trading_by_match.csv).
Every replay trade: [`results/replay_trades.csv`](results/replay_trades.csv).

What this does and doesn't show:

- **No evidence of an edge yet.** Within a match the model backs the same player game after
  game, so its trades in that match nearly all win or all lose (024 in the replay: 50 of 50
  won, +30.60 $; 018: 0 of 25). Each total is really about 17 independent bets, and the
  backtest came out 9 matches up, 8 down.
- **The totals are unstable.** Adding three matches (170, 178, 180) moved the backtest from
  −18.69 $ to +12.58 $.
- **The replay is optimistic.** It reuses the saved model's weight-decay setting (now 0.01,
  the weakest on offer), which was chosen with all 19 matches included. The backtest is the
  cleaner number.
- **Prediction quality:** market price + motion features still predicts the winner a little
  worse than the market price alone: +0.036 log loss per match (90% range −0.030 to
  +0.107). Where the model disagrees with the market, the price doesn't move its way
  over the next 3 games (correlation −0.04, 90% range −0.12 to +0.05).
- **Who-is-who live works:** in the replays, tracking alone named the players correctly on
  94–100% of points at the games it traded.
- **Timing caveat:** 7 of the 19 videos have changeovers or set breaks edited out, so their
  video-to-price timing is less certain (marked in the CSV). Another 34 charted matches were
  skipped because edited videos couldn't be lined up with the prices at all.

## Data sources

- Kalshi public market data (no API key needed).
- Match Charting Project by Jeff Sackmann, CC BY-NC-SA 4.0; downloaded on first use, not redistributed here.
