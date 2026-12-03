#!/usr/bin/env python3
"""
worth_tracking.py - which videos build_dataset.py could use, decided before tracking them.

Everything build_dataset.py needs apart from the tracking itself can be checked from
the Kalshi prices and the Match Charting Project files:
  - Kalshi lists a market for the match, its prices load, the winner is one of its
    players, and the winner's price settles at 99c
  - the video is the full match, not condensed highlights
  - the market was trading while the match was on (the price moved)
  - the Match Charting Project charted the match (needed to name the players)
  - the market was liquid: a median bid-ask spread of at most 2.5c during the match.
    On wider markets the price lags the play and the video can't be lined up with
    it: all 8 charted matches that lined up had 1-2c spreads, while 4 of the 5 that
    didn't had 3-5c.

The match window is estimated as the match length (match_segments.csv) up to the
moment the price settles, so this needs no tracking.

  python worth_tracking.py                 # summary, and writes worth_tracking.csv
  python track_all.py run --usable-only    # track only the videos worth tracking
"""

import csv
import sys
import warnings
from pathlib import Path

import numpy as np

import charting
import kalshi_prices as kp

HERE = Path(__file__).parent
OUT = HERE / "worth_tracking.csv"
MAX_SPREAD = 0.025   # median bid-ask spread (in $) while the match was on
BEFORE, AFTER = 300, 120   # s of slack around the estimated match window


def median_spread(prices, lo, hi):
    a, b = np.searchsorted(prices.t, [lo, hi])
    spreads = np.vstack([prices.ask[k][a:b] - prices.bid[k][a:b] for k in prices.names])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tightest = np.nanmin(spreads, axis=0)
        return float(np.nanmedian(tightest)) if np.isfinite(tightest).any() else np.nan


def assess(n, i):
    """dict(n, worth (0/1), reason, players, match_min, spread, chart) for one video."""
    rec = dict(n=n, worth=0, reason="", players=i["players"] if i else "", match_min="", spread="", chart="")
    if i is None:
        rec["reason"] = "no Kalshi market listed for this video"
        return rec
    rec["match_min"] = i.get("match_min") or ""
    if "highlights" in (i["note"] + i.get("segment_note", "")).lower():
        rec["reason"] = "video is condensed highlights, not the full match"
        return rec
    try:
        prices = kp.Prices(i["event"])
    except (OSError, ValueError) as e:
        rec["reason"] = f"prices: {e}"
        return rec
    a_won = kp.a_won(i, prices)
    if a_won is None:
        rec["reason"] = "winner not found among the Kalshi players"
        return rec
    settle = prices.settle_time(a_won)
    if settle is None:
        rec["reason"] = "winner's price never settles at 99c"
        return rec
    if not i.get("match_min"):
        rec["reason"] = "match length unknown (match_segments.csv)"
        return rec
    lo, hi = settle - i["match_min"] * 60 - BEFORE, settle + AFTER
    ok, why = prices.traded_during(lo, hi)
    if not ok:
        rec["reason"] = why
        return rec
    spread = median_spread(prices, lo, hi)
    rec["spread"] = round(spread, 3) if np.isfinite(spread) else ""
    chart = charting.chart_for(i)
    rec["chart"] = chart["id"] if chart else ""
    if chart is None or not charting.chart_points(chart):
        rec["reason"] = "not charted by the Match Charting Project"
    elif not np.isfinite(spread) or spread > MAX_SPREAD:
        rec["reason"] = f"thin market (median spread {spread * 100:.1f}c): price lags the play"
    else:
        rec["worth"] = 1
    return rec


def assess_all(numbers=None):
    """Assessment of every video number in match_segments.csv (or just `numbers`)."""
    info = kp.match_info()
    with open(kp.SEGMENTS) as f:
        all_numbers = [r["n"] for r in csv.DictReader(f)]
    return [assess(n, info.get(n)) for n in all_numbers if numbers is None or n in numbers]


def worth_numbers():
    """Set of video numbers ('034') worth tracking."""
    return {r["n"] for r in assess_all() if r["worth"]}


def main():
    recs = assess_all()
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    tracked = {p.name[:3] for p in (HERE / "motion_data").glob("*_tracks.csv")}
    reasons = {}
    for r in recs:
        key = "worth tracking" if r["worth"] else r["reason"].split(" (")[0].split(":")[0]
        reasons.setdefault(key, []).append(r)
    print(f"{len(recs)} videos with a match segment:\n")
    for key, rs in sorted(reasons.items(), key=lambda kv: -len(kv[1])):
        todo = [r for r in rs if r["n"] not in tracked]
        hours = sum(float(r["match_min"] or 0) for r in todo) / 60
        print(f"  {len(rs):4d}  {key:45s} ({len(todo)} not yet tracked, {hours:.0f} h of match)")
    todo = sorted(r["n"] for r in recs if r["worth"] and r["n"] not in tracked)
    print(f"\nWorth tracking and not yet tracked ({len(todo)}): {' '.join(todo)}")
    print(f"Details: {OUT}")
    print("Track only these:  python track_all.py run --usable-only")


if __name__ == "__main__":
    main()
