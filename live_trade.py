#!/usr/bin/env python3
"""
live_trade.py - paper trade the win model on a tennis match while it is being played.

Paper only: this reads Kalshi's public prices (no API key, no account) and writes
down the trades it would have made. It has no code that can place an order.

What happens
  1. Kalshi: the match's two markets (one per player) are polled every 5 s.
  2. Video: tennis_tracker.py tracks the players live - a broadcast playing on
     your screen, a stream URL or a camera - and logs their positions to a CSV.
  3. After every game: match_points.py splits the tracking so far into points
     and works out who was at which end; build_dataset.py's features describe
     how the two players have moved; the model (model_data/model.json) turns the
     market price plus the features into P(A wins).
  4. If the model rates a player 5c or more above their ask, it "buys" one
     contract at the ask and pays Kalshi's taker fee - the same rule as the
     backtest in train_model.py - and holds it to the end of the match.
  5. When Kalshi settles the market, the trades are scored.

Who is who
  Live there is no Match Charting Project record, so:
    - you say who is at the near end (bottom of the screen) for the first point,
      and the ends model follows the changes of ends from there;
    - price moves after each player's service games confirm it set by set;
    - if it gets mixed up, type "near <name>" while the match is on.
  A game is only traded once who-is-who in its set is at least 90% sure and the
  ends model is at least 85% sure about the game. Replaying the 8 charted
  matches this way, the players were named wrong at 2 of 208 priced games.

Steps
  1. Find the match on Kalshi:
       python live_trade.py find sinner
  2. Put the broadcast on screen (not full screen, so the tracker's window fits
     beside it), then start:
       python live_trade.py run KXATPMATCH-26JAN18SINALC --near Sinner
     Drag a box around the video and click the 4 court corners in the windows
     that open. Type "start" + Enter when the first point begins (the warm-up
     must not count) - or add --started if it's about to begin.
  3. Typed commands while it runs: start, near <name>, status, quit.
     It stops by itself when Kalshi settles the market.
  4. All live paper trades so far:
       python live_trade.py ledger
     A session quit before the market settled can be scored later:
       python live_trade.py settle live_data/<session folder>

Rehearse on a match that is already tracked (uses its old Kalshi prices, a
model fitted without that match, and checks who-is-who against the chart):
  python live_trade.py replay 028

Notes
  - The tracker must keep up with real time: pause track_all.py while trading live.
  - The model was trained on a handful of matches; treat its trades as a test of
    the pipeline, not as advice, until it has ~100+ matches behind it.

Files: live_data/<date>_<event>/ (tracks.csv, prices.csv, checkpoints.csv,
trades.csv, summary.txt, tracker.log) and every scored live trade in
live_data/paper_trades.csv.
"""

import argparse
import csv
import json
import math
import queue
import signal
import subprocess
import sys
import threading
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

import build_dataset as bd
import kalshi_prices as kp
import match_points as mp
import train_model as tm

HERE = Path(__file__).parent
LIVE_DIR = HERE / "live_data"
LEDGER = LIVE_DIR / "paper_trades.csv"
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"   # public market data only
SERIES = ("KXATPMATCH", "KXWTAMATCH", "KXATPCHALLENGERMATCH", "KXWTACHALLENGERMATCH")

POLL_S = 5          # s between Kalshi price polls
RECOMPUTE_S = 10    # s between re-reading the match from the tracking
STATUS_S = 60       # s between status lines
ANCHOR_LLR = 8.0    # weight of a "near <name>" you typed, against the price evidence of a set
ENDS_SURE = 0.85    # skip a game unless the ends model is this sure who was where in it. Replaying the 8
                    # charted matches, this cut wrong who-is-who at priced games from 3% to 1% (0 of 162
                    # without --near), keeping ~85% of the games
REPLAY_REVEAL = 5   # replay: a new point is looked at this many seconds after it starts
TRAINING_FPS = 10   # the tracking the model was trained on (track_all.py: tennis_tracker --track-fps 10)


def utc_text(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def clock(ts):
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def cents(p):
    return f"{p * 100:.0f}c" if p is not None and np.isfinite(p) else "--"


def taker_fee(price, contracts=1):
    """Kalshi's taker fee: 7% of contracts x P x (1 - P), rounded up to the cent."""
    return math.ceil(round(0.07 * contracts * price * (1 - price) * 100, 6)) / 100


def ascii_lower(text):
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


# ---------------------------------------------------------------- Kalshi (public data)

_session = requests.Session()


def kalshi_get(path, **params):
    """GET a public Kalshi endpoint, retrying on rate limits and network trouble."""
    err = None
    for attempt in range(6):
        try:
            r = _session.get(KALSHI + path, params=params, timeout=15)
        except requests.RequestException as e:
            err = e
        else:
            if r.status_code != 429 and r.status_code < 500:
                r.raise_for_status()
                return r.json()
            err = f"HTTP {r.status_code}"
        time.sleep(min(20, 2 ** attempt))
    raise RuntimeError(f"Kalshi didn't answer {path}: {err}")


def dollars(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def open_tennis_events(query=""):
    """Open Kalshi tennis match events whose title or players contain every word of the query."""
    words = ascii_lower(query).split()
    out = []
    for series in SERIES:
        cursor = None
        for _ in range(5):
            params = dict(series_ticker=series, status="open", with_nested_markets="true", limit=200)
            if cursor:
                params["cursor"] = cursor
            try:
                data = kalshi_get("/events", **params)
            except (requests.HTTPError, RuntimeError):
                break
            for e in data.get("events", []):
                text = ascii_lower(e.get("title", "") + " " +
                                   " ".join(m.get("yes_sub_title", "") for m in e.get("markets", [])))
                if all(w in text for w in words):
                    out.append(e)
            cursor = data.get("cursor")
            if not cursor:
                break
    return out


class LiveMarket:
    """The two players' Kalshi markets, polled as the match goes. Same interface as
    kalshi_prices.Prices (names, at, quote), so the trading code can't tell them apart."""

    def __init__(self, event):
        data = kalshi_get(f"/events/{event}", with_nested_markets="true")
        ev = data.get("event", data)
        markets = ev.get("markets") or data.get("markets") or []
        if len(markets) != 2:
            sys.exit(f"{event}: expected one market per player, found {len(markets)}")
        self.event, self.title = event, ev.get("title", event)
        self.tickers = [m["ticker"] for m in markets]
        self.players = [m.get("yes_sub_title") or m["ticker"] for m in markets]
        self.names = [kp.surname(p).title() for p in self.players]
        self.t, self.p = [], []
        self.bid, self.ask = ([], []), ([], [])
        self.result = None     # True if A won, once Kalshi has settled
        self.log = None

    def letter(self, name):
        """'A' or 'B' for a typed player name (any part of it)."""
        hits = [k for k, full in enumerate(self.players) if ascii_lower(name) in ascii_lower(full)]
        if len(hits) != 1:
            raise ValueError(f"'{name}' doesn't pick out one of: {', '.join(self.players)}")
        return "AB"[hits[0]]

    def open_log(self, path):
        new = not path.exists()
        self.log = open(path, "a", newline="")
        self._log = csv.writer(self.log)
        if new:
            self._log.writerow(["time_utc", "unix", "p_A", f"{self.names[0]}_bid", f"{self.names[0]}_ask",
                                f"{self.names[1]}_bid", f"{self.names[1]}_ask"])

    def poll(self):
        markets = {m["ticker"]: m for m in kalshi_get("/markets", event_ticker=self.event).get("markets", [])}
        now = time.time()
        est = []
        for k, ticker in enumerate(self.tickers):
            m = markets.get(ticker, {})
            bid, ask = dollars(m.get("yes_bid_dollars")), dollars(m.get("yes_ask_dollars"))
            self.bid[k].append(bid)
            self.ask[k].append(ask)
            mid = (bid + ask) / 2 if ask - bid <= kp.MAX_SPREAD and ask > 0 else np.nan
            est.append(mid if k == 0 else 1 - mid)
            if m.get("result") in ("yes", "no"):
                self.result = (m["result"] == "yes") == (k == 0)
        ok = [e for e in est if np.isfinite(e)]
        p = sum(ok) / len(ok) if ok else (self.p[-1] if self.p else np.nan)   # as in kalshi_prices.Prices
        self.t.append(now)
        self.p.append(p)
        if self.log:
            self._log.writerow([utc_text(now), f"{now:.1f}", f"{p:.4f}" if np.isfinite(p) else "",
                                self.bid[0][-1], self.ask[0][-1], self.bid[1][-1], self.ask[1][-1]])
            self.log.flush()
        return p

    def at(self, ts):
        """A's price at UTC time(s) ts: the last poll at or before."""
        ts = np.asarray(ts, float)
        if not self.t:
            return np.full(ts.shape, np.nan) if ts.ndim else np.nan
        i = np.searchsorted(self.t, ts, side="right") - 1
        p = np.asarray(self.p)[np.clip(i, 0, None)]
        out = np.where(i >= 0, p, np.nan)
        return out if ts.ndim else float(out)

    def quote(self, ts, player):
        i = int(np.searchsorted(self.t, ts, side="right")) - 1
        if i < 0:
            return np.nan, np.nan
        return self.bid[player][i], self.ask[player][i]


# ---------------------------------------------------------------- the tracker's CSV as it grows

class TrackReader:
    """Reads the live tracker's CSV incrementally (only the new lines each time)."""

    def __init__(self, path):
        self.path, self.f, self.buf, self.header = Path(path), None, "", None
        self.cols = {k: [] for k in ("t", "side", "x", "y", "speed", "stamp")}

    def read(self):
        """Read new lines; returns how many usable rows were added."""
        if self.f is None:
            if not self.path.exists():
                return 0
            self.f = open(self.path, newline="")
        chunk = self.f.read()
        if not chunk:
            return 0
        lines = (self.buf + chunk).split("\n")
        self.buf = lines.pop()          # an unfinished last line waits for the next read
        added = 0
        for line in lines:
            line = line.rstrip("\r")
            if not line:
                continue
            vals = next(csv.reader([line]))
            if self.header is None:
                self.header = {k: i for i, k in enumerate(vals)}
                continue
            r = {k: vals[i] if i < len(vals) else "" for k, i in self.header.items()}
            if not r.get("court_x_m"):
                continue
            c = self.cols
            c["t"].append(float(r["time_s"]))
            c["side"].append(mp.NEAR if r["player"] == "near" else mp.FAR)
            c["x"].append(float(r["court_x_m"]))
            c["y"].append(float(r["court_y_m"]))
            c["speed"].append(float(r["speed_kmh"]) / 3.6 if r["speed_kmh"] else np.nan)
            c["stamp"].append(float(r["timestamp"]))
            added += 1
        return added

    def clock_offset(self):
        """Wall-clock time minus the tracker's time_s (None before any rows)."""
        if not self.cols["t"]:
            return None
        return float(np.median(np.array(self.cols["stamp"][-200:]) - np.array(self.cols["t"][-200:])))

    def tracks(self, since_stamp=None):
        """match_points.load_tracks-style arrays, optionally only rows logged after a wall-clock time.
        Thinned to one row per player per 0.1 s: the model was trained on tracking at ~10 frames a
        second, and live tracking runs faster, which would make the step-by-step distances longer."""
        arr = {k: np.asarray(v) for k, v in self.cols.items()}
        keep = arr["stamp"] >= since_stamp if since_stamp is not None else np.ones(len(arr["t"]), bool)
        slot = np.floor(arr["t"] * TRAINING_FPS).astype(np.int64) * 2 + (arr["side"] == mp.FAR)
        first = np.zeros(len(slot), bool)
        first[np.unique(slot, return_index=True)[1]] = True
        keep &= first
        return {k: arr[k][keep] for k in ("t", "side", "x", "y", "speed")}


# ---------------------------------------------------------------- deciding after every game

class PaperTrader:
    """Follows the match as tracking comes in and paper trades at the end of each game.

    market: LiveMarket or kalshi_prices.Prices. offset: seconds to add to tracker time to get
    UTC. min_lag: the price used for a game is taken at least this long after it ended
    (0 live, where quotes are real time; replay uses 1-minute history, like the training data).
    """

    def __init__(self, model, market, offset=0.0, min_lag=0.0):
        self.model, self.market, self.offset, self.min_lag = model, market, offset, min_lag
        self.anchors = []            # (tracker time, "A"/"B" at the near end); -inf = first point
        self.last_game = 0
        self.rows, self.post, self.checkpoints, self.trades = [], {}, [], []
        self.last_named = []

    def say_near(self, t, letter):
        self.anchors.append((t, letter))

    def _set_evidence(self, rows, games, sets, now_utc):
        llr = np.zeros(len(sets))
        for k, s in enumerate(sets):
            seen = [g for g in games if g["set"] == s and not g["tiebreak"]
                    and g["end"] + self.offset + kp.PRICE_LAG <= now_utc]
            if len(seen) >= 2:
                llr[k] += kp.game_evidence(seen, self.market, self.offset).sum()
        said = {}                    # per set, the latest thing you said (a correction replaces it)
        for t, letter in sorted(self.anchors):
            at = [r for r in rows if r["start_s"] <= t] or rows[:1]
            r = at[-1]
            said[r["set"]] = (r["near"] == "X") == (letter == "A")
        for s, x_is_a in said.items():
            llr[sets.index(s)] += ANCHOR_LLR if x_is_a else -ANCHOR_LLR
        return llr

    def update(self, tracks, now_s, now_utc):
        """Re-read the match so far. Returns the checkpoint dict if a game has just finished."""
        rows, _ = mp.point_table(tracks, min_points=4)
        if not rows:
            return None
        self.rows = rows
        sets = sorted({r["set"] for r in rows})
        games = bd.group_games(rows)
        for g in games:
            g["set_index"] = sets.index(g["set"])
        post = kp.chain_sets(self._set_evidence(rows, games, sets, now_utc))
        self.post = dict(zip(sets, post))
        complete = [g for g in games if g["game"] < rows[-1]["game"]]
        if not complete or complete[-1]["game"] <= self.last_game:
            return None
        g = complete[-1]
        self.last_game = g["game"]
        cp = self._checkpoint(g, games, post, now_s, now_utc)
        self.checkpoints.append(cp)
        return cp

    def _checkpoint(self, g, games, post, now_s, now_utc):
        k = g["set_index"]
        p_x = post[k]
        t = max(now_utc, g["end"] + self.offset + self.min_lag)
        p = float(self.market.at(t))
        a_bid, a_ask = self.market.quote(t, 0)
        b_bid, b_ask = self.market.quote(t, 1)
        # how sure the ends model is about who was where in this game, given the first point
        ends_sure = float(np.mean([max(r["p_near_is_X"], 1 - r["p_near_is_X"]) for r in g["rows"]]))
        cp = dict(time_utc=utc_text(t), unix=round(t, 1), tracker_s=round(now_s, 1), set=g["set"],
                  game_in_set=g["rows"][-1]["game_in_set"], game=g["game"], x_is_a=round(float(p_x), 3),
                  ends_sure=round(ends_sure, 3),
                  p_market=round(p, 4) if np.isfinite(p) else "", a_bid=a_bid, a_ask=a_ask,
                  b_bid=b_bid, b_ask=b_ask, points=len(self.rows), model_p="", action="")
        if not (p_x >= bd.SURE or p_x <= 1 - bd.SURE):
            cp["action"] = "skip: not sure who is who in this set yet"
            return cp
        if ends_sure < ENDS_SURE:
            cp["action"] = "skip: the ends model is unsure who was where in this game"
            return cp
        if not np.isfinite(p) or p < bd.DECIDED or p > 1 - bd.DECIDED:
            cp["action"] = "skip: market already decided (or no price)"
            return cp
        named = bd.name_points(games, post, [self.offset] * len(post), self.market)
        self.last_named = [r for r in named if r["game"] == g["game"]]
        usable = [r for r in named if r["named"] and bd.is_real_point(r)]
        feats, n_pts = bd.features(usable, g["game"])
        cp.update({f: round(v, 4) if np.isfinite(v) else "" for f, v in feats.items()})
        if n_pts < bd.MIN_POINTS:
            cp["action"] = f"skip: only {n_pts} usable points so far"
            return cp
        F = np.array([[feats[f] for f in bd.FEATURES]], float)
        prob = float(self.model.predict(np.array([p]), F)[0])
        cp["model_p"] = round(prob, 4)
        bought = []
        for side, ask, p_side in (("A", a_ask, prob), ("B", b_ask, 1 - prob)):
            if np.isfinite(ask) and 0 < ask < 1 and p_side - ask >= tm.EDGE:
                fee = taker_fee(ask)
                self.trades.append(dict(time_utc=cp["time_utc"], set=g["set"], game_in_set=cp["game_in_set"],
                                        side=side, player=self.market.names["AB".index(side)],
                                        price=ask, fee=fee, model_p=round(p_side, 4),
                                        market_p=round(p if side == "A" else 1 - p, 4),
                                        edge=round(p_side - ask, 4), won="", pnl=""))
                bought.append(f"BUY {self.market.names['AB'.index(side)]} @ {cents(ask)} "
                              f"(model {p_side:.0%}, fee {cents(fee)})")
        cp["action"] = "; ".join(bought) or "no trade (edge under 5c)"
        return cp

    def settle(self, a_won):
        for tr in self.trades:
            tr["won"] = int((tr["side"] == "A") == a_won)
            tr["pnl"] = round(tr["won"] - tr["price"] - tr["fee"], 4)

    def describe(self, cp):
        names = self.market.names
        x_name = names[0] if cp["x_is_a"] >= 0.5 else names[1]
        model = f"model {names[0]} {float(cp['model_p']):.0%}" if cp["model_p"] != "" else "model --"
        return (f"set {cp['set']} game {cp['game_in_set']:>2} done | {names[0]} {cents(dollars(cp['p_market']))} "
                f"(bid {cents(cp['a_bid'])} / ask {cents(cp['a_ask'])}), {names[1]} ask {cents(cp['b_ask'])} | "
                f"{model} | X={x_name} {max(cp['x_is_a'], 1 - cp['x_is_a']):.0%} | {cp['action']}")


def write_rows(path, rows):
    if not rows:
        return
    cols = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def summarize(trader, a_won, names):
    lines = []
    cps = trader.checkpoints
    lines.append(f"{len(cps)} games looked at, {sum(c['model_p'] != '' for c in cps)} with a model price, "
                 f"{len(trader.trades)} paper trades")
    if a_won is None:
        lines.append("Market not settled yet: trades not scored.")
    else:
        lines.append(f"Winner: {names[0] if a_won else names[1]}")
        if trader.trades:
            pnl = sum(t["pnl"] for t in trader.trades)
            won = sum(t["won"] for t in trader.trades)
            lines.append(f"P&L at 1 contract per trade: {pnl:+.2f} $ ({won} of {len(trader.trades)} won, "
                         f"{pnl / len(trader.trades) * 100:+.1f}c per contract after fees)")
    return "\n".join(lines)


# ---------------------------------------------------------------- live

def start_commands():
    q = queue.Queue()

    def reader():
        for line in sys.stdin:
            q.put(line.strip())
        q.put("quit")
    threading.Thread(target=reader, daemon=True).start()
    return q


def batch_tracking_running():
    try:
        return subprocess.run(["pgrep", "-f", "track_all.py"], capture_output=True).returncode == 0
    except OSError:
        return False


def resolve_event(text):
    if "-" in text and text.upper() == text:
        return text
    hits = open_tennis_events(text)
    if len(hits) != 1:
        listing = "\n".join(f"  {e['event_ticker']}  {e.get('title', '')}" for e in hits[:20])
        sys.exit(f"'{text}' matches {len(hits)} open Kalshi tennis matches" + (f":\n{listing}" if hits else "")
                 + "\nPass the event ticker (python live_trade.py find <name> lists them).")
    return hits[0]["event_ticker"]


def run_live(args):
    model, info = tm.load_model()
    event = resolve_event(args.event)
    market = LiveMarket(event)
    try:
        near = market.letter(args.near) if args.near else None
    except ValueError as e:
        sys.exit(str(e))
    market.poll()

    out = LIVE_DIR / f"{datetime.now():%Y%m%d-%H%M}_{event}"
    out.mkdir(parents=True, exist_ok=True)
    market.open_log(out / "prices.csv")
    (out / "session.json").write_text(json.dumps(dict(event=event, players=market.players, names=market.names,
                                                      started=utc_text(time.time()), source=args.source,
                                                      delay=args.delay, scored=False), indent=1))
    print(f"{market.title}: A = {market.players[0]}, B = {market.players[1]}")
    print(f"Kalshi now: {market.names[0]} {cents(market.p[-1])}, bid/ask {cents(market.bid[0][-1])}/"
          f"{cents(market.ask[0][-1])}; {market.names[1]} {cents(market.bid[1][-1])}/{cents(market.ask[1][-1])}")
    print(f"Model: trained {info.get('trained', '?')} on {info.get('matches', '?')} matches. Paper trades only.")
    if batch_tracking_running():
        print("Note: track_all.py is running too. Live tracking has to keep up with real time - pause it if "
              "the tracker's status shows a low fps.")

    tracks_path = Path(args.tracks) if args.tracks else out / "tracks.csv"
    tracker = None
    if not args.tracks:
        cmd = [sys.executable, str(HERE / "tennis_tracker.py"), args.source, "--csv", str(tracks_path)]
        cmd += ["--court", args.court] if args.court else ["--calibrate"]
        if args.region:
            cmd += ["--region", args.region]
        log = open(out / "tracker.log", "w")
        tracker = subprocess.Popen(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        print("\nTracker starting: " + ("drag a box around the video, then " if args.source == "screen" and not args.region else "")
              + ("click the 4 court corners and press Enter" if not args.court else "using the given court")
              + f" in the window(s) that open. Its log: {out / 'tracker.log'}")

    reader = TrackReader(tracks_path)
    trader = PaperTrader(model, market)
    start_stamp = time.time() if args.started else None
    pending_near = [(None, near)] if near else []     # (wall time or None = first point, letter)
    if start_stamp is None:
        print('\nType "start" + Enter when the first point begins.')
    print('Commands: start, near <name>, status, quit\n')

    commands = start_commands()
    next_poll = next_recompute = time.time()
    next_status = time.time() + STATUS_S
    tracker_reported = False
    try:
        while True:
            now = time.time()
            if now >= next_poll:
                try:
                    market.poll()
                except (RuntimeError, requests.RequestException) as e:
                    print(f"[{clock(now)}] Kalshi: {e}")
                next_poll = now + POLL_S

            while not commands.empty():
                cmd = commands.get()
                word, _, rest = cmd.partition(" ")
                if word == "quit" or word == "q":
                    raise KeyboardInterrupt
                if word == "start":
                    start_stamp = time.time()
                    print(f"[{clock(start_stamp)}] Match started - tracking from now on counts.")
                elif word == "near":
                    try:
                        letter = market.letter(rest)
                        pending_near.append((time.time(), letter))
                        print(f"[{clock(now)}] Noted: {market.names['AB'.index(letter)]} at the near end now.")
                    except ValueError as e:
                        print(e)
                elif word == "status":
                    next_status = now
                elif cmd:
                    print("Commands: start, near <name>, status, quit")

            if tracker and tracker.poll() is not None and not tracker_reported:
                print(f"[{clock(now)}] The tracker stopped (exit code {tracker.returncode}); see tracker.log. "
                      "Type quit to finish (open trades are kept and can be scored with 'settle').")
                tracker_reported = True

            if now >= next_recompute:
                next_recompute = now + RECOMPUTE_S
                if reader.read() and start_stamp is not None:
                    shift = reader.clock_offset()
                    trader.offset = shift - args.delay
                    for wall, letter in pending_near:
                        trader.say_near(-np.inf if wall is None else wall - shift, letter)
                    pending_near = []
                    cp = trader.update(reader.tracks(start_stamp), now - shift, now)
                    if cp:
                        print(f"[{clock(now)}] {trader.describe(cp)}", flush=True)
                        write_rows(out / "checkpoints.csv", trader.checkpoints)
                        write_rows(out / "trades.csv", trader.trades)

            if now >= next_status:
                next_status = now + STATUS_S
                print(f"[{clock(now)}] {live_status(trader, market, reader, start_stamp)}", flush=True)

            if market.result is not None:
                print(f"[{clock(now)}] Kalshi has settled: {market.names[0] if market.result else market.names[1]} won.")
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        if tracker and tracker.poll() is None:
            tracker.send_signal(signal.SIGINT)      # lets the tracker close its CSV cleanly
            try:
                tracker.wait(10)
            except subprocess.TimeoutExpired:
                tracker.terminate()

    finish(out, trader, market.result, market.names, market.players, event, live=True)


def live_status(trader, market, reader, start_stamp):
    if start_stamp is None:
        return f'waiting for "start" ({len(reader.cols["t"])} tracking rows so far)'
    if not trader.rows:
        return f"tracking: {len(reader.cols['t'])} rows, not enough points yet"
    r = trader.rows[-1]
    sure = trader.post.get(r["set"], 0.5)
    near = market.names[0] if (r["near"] == "X") == (sure >= 0.5) else market.names[1]
    return (f"{len(trader.rows)} points; ends model says set {r['set']} game {r['game_in_set']}; "
            f"near end: {near} ({max(sure, 1 - sure):.0%} sure); "
            f"Kalshi {market.names[0]} {cents(market.p[-1] if market.p else np.nan)}; "
            f"{len(trader.trades)} paper trades")


def finish(out, trader, a_won, names, players, event, live):
    if a_won is not None:
        trader.settle(a_won)
    write_rows(out / "checkpoints.csv", trader.checkpoints)
    write_rows(out / "trades.csv", trader.trades)
    text = summarize(trader, a_won, names)
    (out / "summary.txt").write_text(text + "\n")
    print("\n" + text)
    if live and a_won is not None and trader.trades:
        add_to_ledger(trader.trades, event, players)
        meta = out / "session.json"
        if meta.exists():
            m = json.loads(meta.read_text())
            m["scored"] = True
            meta.write_text(json.dumps(m, indent=1))
    elif live and trader.trades:
        print(f"Score them once Kalshi settles:  python live_trade.py settle {out.relative_to(HERE)}")
    print(f"Files: {out}")


def add_to_ledger(trades, event, players):
    LIVE_DIR.mkdir(exist_ok=True)
    new = not LEDGER.exists()
    with open(LEDGER, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time_utc", "event", "match", "player", "price", "fee", "model_p", "market_p",
                        "edge", "won", "pnl"])
        for t in trades:
            w.writerow([t["time_utc"], event, " vs ".join(players), t["player"], t["price"], t["fee"],
                        t["model_p"], t["market_p"], t["edge"], t["won"], t["pnl"]])


def run_settle(args):
    out = Path(args.session)
    meta = json.loads((out / "session.json").read_text())
    if meta.get("scored"):
        sys.exit("Already scored and in the ledger.")
    market = LiveMarket(meta["event"])
    market.poll()
    if market.result is None:
        sys.exit("Kalshi hasn't settled this market yet.")
    trades = list(csv.DictReader(open(out / "trades.csv"))) if (out / "trades.csv").exists() else []
    for t in trades:
        t["price"], t["fee"] = float(t["price"]), float(t["fee"])
        t["won"] = int((t["side"] == "A") == market.result)
        t["pnl"] = round(t["won"] - t["price"] - t["fee"], 4)
    write_rows(out / "trades.csv", trades)
    if trades:
        add_to_ledger(trades, meta["event"], meta["players"])
    meta["scored"] = True
    (out / "session.json").write_text(json.dumps(meta, indent=1))
    pnl = sum(t["pnl"] for t in trades)
    print(f"{market.names[0] if market.result else market.names[1]} won. {len(trades)} trades, {pnl:+.2f} $.")


def run_ledger(_args):
    if not LEDGER.exists():
        sys.exit("No scored live paper trades yet.")
    rows = list(csv.DictReader(open(LEDGER)))
    pnl = np.array([float(r["pnl"]) for r in rows])
    print(f"{len(rows)} paper trades in {len({r['event'] for r in rows})} matches: {pnl.sum():+.2f} $ "
          f"({pnl.mean() * 100:+.1f}c per contract after fees, {np.mean([r['won'] == '1' for r in rows]):.0%} won)")
    by = {}
    for r in rows:
        by.setdefault(r["match"], []).append(float(r["pnl"]))
    for match, v in by.items():
        print(f"  {match:45s} {len(v):3d} trades {sum(v):+7.2f} $")


def run_find(args):
    hits = open_tennis_events(" ".join(args.query))
    if not hits:
        sys.exit("No open Kalshi tennis match markets found for that.")
    for e in hits:
        prices = []
        for m in e.get("markets", []):
            prices.append(f"{m.get('yes_sub_title', m['ticker'])} {cents(dollars(m.get('yes_bid_dollars')))}"
                          f"/{cents(dollars(m.get('yes_ask_dollars')))}")
        when = e.get("markets", [{}])[0].get("occurrence_datetime", "") if e.get("markets") else ""
        print(f"{e['event_ticker']:40s} {e.get('sub_title') or e.get('title', ''):45s} {when[:16]}  "
              + "  ".join(prices))


# ---------------------------------------------------------------- replay (rehearsal)

def holdout_model(match):
    """The saved model's settings, refitted on every training match except this one."""
    _, info = tm.load_model()
    d = tm.load(bd.OUT / "checkpoints.csv")
    keep = d["match"] != match
    if keep.sum() < 20:
        sys.exit("Too few other matches to fit a model without this one.")
    m = tm.WinModel(len(bd.FEATURES), hidden=info["hidden"], decay=info["decay"])
    return m.fit(d["p"][keep], d["F"][keep], d["y"][keep], d["w"][keep]), int(len(set(d["match"][keep])))


def run_replay(args):
    n = args.match
    truth_path = bd.OUT / "points" / f"{n}.csv"
    if not truth_path.exists():
        sys.exit(f"Replay needs a match build_dataset.py used ({truth_path} is missing): it takes the "
                 "video-to-price timing and the true who-is-who from there.")
    info = kp.match_info()[n]
    prices = kp.Prices(info["event"])
    a_won = kp.a_won(info, prices)
    truth = list(csv.DictReader(open(truth_path)))
    stamp = lambda r: datetime.strptime(r["utc_end"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    offset = float(np.median([stamp(r) - float(r["end_s"]) for r in truth]))
    true_a_near = {int(r["point"]): r["A_near"] == "1" for r in truth}

    if args.in_sample:
        model, info_m = tm.load_model()
        print(f"Model: the saved one (it was trained on this match too: optimistic).")
    else:
        model, others = holdout_model(n)
        print(f"Model: refitted on the {others} other matches (this one held out).")

    tracks = mp.load_tracks(mp.find_csv(n))
    points = mp.find_points(tracks["t"])
    trader = PaperTrader(model, prices, offset, min_lag=kp.PRICE_LAG)
    first = min(truth, key=lambda r: int(r["point"]))
    if not args.no_near:     # what you'd type at the start: who is at the near end
        trader.say_near(float(first["start_s"]), "A" if first["A_near"] == "1" else "B")
    names = prices.names
    print(f"Replaying {n} {info['players']} ({len(points)} points), A = {names[0]}, B = {names[1]}\n")

    checks = []
    for p in points:
        now_s = p[0] + REPLAY_REVEAL
        cut = int(np.searchsorted(tracks["t"], now_s, side="right"))
        cp = trader.update({k: v[:cut] for k, v in tracks.items()}, now_s, now_s + offset)
        if cp is None:
            continue
        right = [(r["A_near"] == 1) == true_a_near[r["point"]] for r in trader.last_named
                 if r["named"] and r["point"] in true_a_near]
        if cp["model_p"] != "" and right:
            checks.append(np.mean(right))
        print(f"  {trader.describe(cp)}")

    out = LIVE_DIR / f"replay_{n}"
    out.mkdir(parents=True, exist_ok=True)
    finish(out, trader, a_won, names, [info["players"]], info["event"], live=False)
    if checks:
        print(f"Who-is-who at the games it priced: right on {np.mean(checks):.0%} of their points "
              f"(checked against the Match Charting Project)")


# ---------------------------------------------------------------- command line

def main():
    ap = argparse.ArgumentParser(description="Paper trade the win model on live tennis (no real orders).",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("find", help="list open Kalshi tennis matches")
    f.add_argument("query", nargs="*", default=[], help="player name(s) to look for")

    r = sub.add_parser("run", help="paper trade a match as it is played")
    r.add_argument("event", help="Kalshi event ticker (from 'find'), or a player name if only one match fits")
    r.add_argument("--near", help="the player at the near end (bottom of the picture) for the first point")
    r.add_argument("--source", default="screen", help="'screen', a stream URL, or a camera index")
    r.add_argument("--region", help="screen region 'x,y,width,height' (default: drag to select)")
    r.add_argument("--court", help='court corners "x1,y1 x2,y2 x3,y3 x4,y4" (default: click them)')
    r.add_argument("--tracks", help="use a tracker you started yourself: the CSV it writes (--csv)")
    r.add_argument("--started", action="store_true", help="the match is starting now (don't wait for 'start')")
    r.add_argument("--delay", type=float, default=0.0,
                   help="seconds your picture runs behind real life (TV/stream delay)")

    s = sub.add_parser("settle", help="score a live session's trades after Kalshi settled")
    s.add_argument("session", help="the session folder in live_data/")

    sub.add_parser("ledger", help="all scored live paper trades")

    p = sub.add_parser("replay", help="rehearse on a match that is already tracked")
    p.add_argument("match", help="video number, e.g. 028 (one build_dataset.py used)")
    p.add_argument("--no-near", action="store_true", help="don't say who starts at the near end (prices only)")
    p.add_argument("--in-sample", action="store_true", help="use the saved model even though it saw this match")

    args = ap.parse_args()
    {"find": run_find, "run": run_live, "settle": run_settle, "ledger": run_ledger,
     "replay": run_replay}[args.cmd](args)


if __name__ == "__main__":
    main()
