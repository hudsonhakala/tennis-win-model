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

## Data sources

- Kalshi public market data (no API key needed).
- Match Charting Project by Jeff Sackmann, CC BY-NC-SA 4.0; downloaded on first use, not redistributed here.
