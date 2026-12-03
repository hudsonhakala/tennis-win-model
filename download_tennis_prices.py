#!/usr/bin/env python3
"""
Download minute-by-minute Kalshi prices for every match in tennis_kalshi_matches.csv.

Writes one CSV per match to odds_data/<kalshi_event>.csv (where kalshi_prices.py
reads them): one row per minute, and for each player <Surname>_win_prob,
_last, _bid, _ask and _volume.

Match markets are saved for the whole time they were open. Finals that Kalshi
priced through a tournament-winner market only keep the final's window: its day
±36 h when Kalshi gives the date, otherwise the last 48 h before the market closed.

Matches that already have a file are skipped, so it's safe to re-run.

  python download_tennis_prices.py            # download everything that's missing
  python download_tennis_prices.py --refresh  # download again even if a file exists
"""

import argparse
import csv
import re
import time
import unicodedata
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import requests

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"
HERE = Path(__file__).parent
MATCHES = HERE / "tennis_kalshi_matches.csv"
OUTPUT_DIR = HERE / "odds_data"
CHUNK_MINUTES = 4000            # candles per request stay under Kalshi's limit
FINAL_MARGIN = 36 * 3600        # seconds either side of a final's date

session = requests.Session()


def get(path, **params):
    """GET a public endpoint, waiting and retrying when Kalshi rate-limits us (HTTP 429)."""
    for attempt in range(8):
        r = session.get(BASE_URL + path, params=params, timeout=30)
        if r.status_code == 429:
            time.sleep(min(60, 2 ** attempt))
            continue
        r.raise_for_status()
        time.sleep(0.1)
        return r.json()
    raise RuntimeError(f"Still rate-limited after retries: {path}")


def parse_time(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def price_window(match):
    """Unix start/end of the candles to download for one match."""
    start = parse_time(match["market_open_utc"]).timestamp()
    end = parse_time(match["market_close_utc"]).timestamp() + 60
    if match["kalshi_market_type"] != "match market":
        if match["final_date"]:
            day = datetime.fromisoformat(match["final_date"]).replace(tzinfo=timezone.utc).timestamp()
            start, end = max(start, day - FINAL_MARGIN), min(end, day + FINAL_MARGIN)
        else:
            start = max(start, end - 48 * 3600)
    return int(start), int(end)


def get_candles(ticker, event_ticker, archived, start, end):
    series = event_ticker.split("-")[0]
    path = (f"/historical/markets/{ticker}/candlesticks" if archived
            else f"/series/{series}/markets/{ticker}/candlesticks")
    candles = []
    while start < end:
        chunk_end = min(end, start + CHUNK_MINUTES * 60)
        candles += get(path, start_ts=start, end_ts=chunk_end, period_interval=1).get("candlesticks") or []
        start = chunk_end
    return candles


def to_decimal(block, name):
    """Archived candles name fields 'close'; current ones use 'close_dollars'."""
    value = block.get(f"{name}_dollars", block.get(name))
    return Decimal(value) if value not in (None, "") else None


def win_probability(last, bid, ask):
    """Mid of bid/ask when there's a real two-sided market, else the last trade price."""
    if bid is not None and ask is not None and bid > 0 and ask < 1:
        return (bid + ask) / 2
    return last


def column_names(markets):
    """Surname per market ticker (e.g. 'Sinner'), or the ticker code if two players share a surname."""
    names = {}
    for ticker, player in markets:
        ascii_name = unicodedata.normalize("NFKD", player).encode("ascii", "ignore").decode()
        names[ticker] = re.sub(r"[^A-Za-z]", "", ascii_name.split()[-1]) or ticker.rsplit("-", 1)[-1]
    if len(set(names.values())) < len(names):
        names = {t: t.rsplit("-", 1)[-1] for t in names}
    return names


def build_rows(candles_by_player):
    by_minute = {}
    for name, candles in candles_by_player.items():
        for c in candles:
            ts = datetime.fromtimestamp(c["end_period_ts"], timezone.utc)
            last = to_decimal(c["price"], "close")
            bid = to_decimal(c["yes_bid"], "close")
            ask = to_decimal(c["yes_ask"], "close")
            prob = win_probability(last, bid, ask)
            by_minute.setdefault(ts, {}).update({
                f"{name}_win_prob": f"{prob:.4f}" if prob is not None else "",
                f"{name}_last": last if last is not None else "",
                f"{name}_bid": bid if bid is not None else "",
                f"{name}_ask": ask if ask is not None else "",
                f"{name}_volume": c.get("volume_fp", c.get("volume", "")),
            })
    return [{"timestamp_utc": ts.isoformat(), **by_minute[ts]} for ts in sorted(by_minute)]


def download(match):
    markets = [tuple(m.split("=", 1)) for m in match["kalshi_markets"].split("; ")]
    names = column_names(markets)
    start, end = price_window(match)
    archived = match["kalshi_api"] == "historical"
    candles = {names[t]: get_candles(t, match["kalshi_event"], archived, start, end) for t, _ in markets}
    rows = build_rows(candles)
    columns = ["timestamp_utc"] + [f"{n}_{f}" for n in candles for f in ("win_prob", "last", "bid", "ask", "volume")]
    path = OUTPUT_DIR / f"{match['kalshi_event']}.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description="Download minute-by-minute Kalshi prices for the matched tennis matches")
    parser.add_argument("--refresh", action="store_true", help="download again even if a file already exists")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    matches = list(csv.DictReader(open(MATCHES)))
    events = {m["kalshi_event"]: m for m in matches}  # a few matches have two videos; download each event once
    done = skipped = failed = 0
    minutes = 0
    for i, (event, match) in enumerate(events.items(), 1):
        if (OUTPUT_DIR / f"{event}.csv").exists() and not args.refresh:
            skipped += 1
            continue
        try:
            n = download(match)
            minutes += n
            done += 1
            print(f"[{i}/{len(events)}] {match['year']} {match['tournament']} {match['round']}: "
                  f"{match['players']} -> {n} minutes", flush=True)
        except Exception as e:
            failed += 1
            print(f"[{i}/{len(events)}] FAILED {event}: {e}", flush=True)

    print(f"\nDownloaded {done} matches ({minutes:,} minutes of prices), skipped {skipped} already saved, "
          f"{failed} failed. Files are in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
