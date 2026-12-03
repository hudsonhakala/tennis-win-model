#!/usr/bin/env python3
"""
kalshi_prices.py - one match's Kalshi prices, cleaned and lined up with the video.

Prices
  odds_data/<event>.csv has one row per minute with each player's bid, ask and
  last trade. A player's win probability is the middle of their bid and ask
  when the spread is 10c or less; the two players' markets are combined (A's
  price and 1 - B's price) and minutes without a usable quote keep the last
  known value. Player A is the first player in the file.

Lining up with the video
  The full-match uploads are continuous broadcasts (their length matches the
  official match duration), so one offset turns video seconds into UTC. The
  anchor is the end of the match: the last point in the video is placed at the
  first minute the winner's price reaches 99c and stays high.

Which tracked player is which
  match_points.py names the players X and Y. Prices settle who is who: a
  service game the server wins nudges the server's price up a little, and a
  break knocks it down a lot. So if X is A, A's price should mostly creep up
  in the games X serves and drop sharply now and then, and the other way
  round in Y's games. Each game's price change is scored under both answers
  (hold/break mixture likelihood) and summed per set. Each set is settled
  separately because the end-change count can slip by one at a set break;
  sets are chained with a prior that the labels usually carry over.

  Long broadcasts sometimes lose a few minutes, so each set may sit up to a
  few minutes earlier than the end anchor says, moving at most a minute from
  one set to the next. (The shift can't be much freer than that: moving a set
  by one game swaps every server and turns the evidence around.)
"""

import csv
import math
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ODDS_DIR = HERE / "odds_data"
SEGMENTS = HERE / "match_segments.csv"
MATCHES = HERE / "tennis_kalshi_matches.csv"

MAX_SPREAD = 0.10       # wider quotes are ignored
SETTLED = 0.99          # the winner's price at the end of the match


def surname(name):
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z]", "", ascii_name.split()[-1]).lower()


def match_info():
    """Per video number ('010'): file, event, players, winner, kalshi market names."""
    events = {}
    with open(MATCHES) as f:
        for r in csv.DictReader(f):
            events.setdefault(r["kalshi_event"], r)
    out = {}
    with open(SEGMENTS) as f:
        for r in csv.DictReader(f):
            ev = events.get(r["kalshi_event"])
            if ev is None:
                continue
            markets = [m.split("=", 1) for m in ev["kalshi_markets"].split("; ")]
            out[r["n"]] = dict(file=r["file"], event=r["kalshi_event"], players=r["players"],
                               winner=ev["winner"], markets=markets, tournament=r["tournament"],
                               year=r["year"], round=r["round"], note=ev.get("video_note", ""),
                               segment_note=r.get("notes", ""), match_min=_num(r.get("match_min")),
                               market_open=_utc(ev.get("market_open_utc")),
                               market_close=_utc(ev.get("market_close_utc")))
    return out


def _num(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _utc(text):
    """'2025-02-13T15:00:00Z' -> naive UTC datetime (None if missing)."""
    try:
        return datetime.fromisoformat(text.replace("Z", "")).replace(tzinfo=None)
    except (AttributeError, ValueError):
        return None


def _f(row, key):
    v = row.get(key, "")
    return float(v) if v not in ("", None) else np.nan


class Prices:
    """Minute-by-minute prices for one event. p[i] is A's win probability at minute t[i] (UTC s)."""

    def __init__(self, event):
        path = ODDS_DIR / f"{event}.csv"
        with open(path) as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"{path.name} is empty")
        self.names = [c[: -len("_win_prob")] for c in rows[0] if c.endswith("_win_prob")]
        if len(self.names) != 2:
            raise ValueError(f"{path.name}: expected 2 players, found {self.names}")
        a, b = self.names
        stamps = np.array([datetime.fromisoformat(r["timestamp_utc"]).timestamp() for r in rows])
        t0 = stamps[0]
        self.t = np.arange(t0, stamps[-1] + 1, 60.0)
        idx = np.round((stamps - t0) / 60).astype(int)
        n = len(self.t)
        self.bid = {k: np.full(n, np.nan) for k in (a, b)}
        self.ask = {k: np.full(n, np.nan) for k in (a, b)}
        for i, r in zip(idx, rows):
            for k in (a, b):
                self.bid[k][i], self.ask[k][i] = _f(r, f"{k}_bid"), _f(r, f"{k}_ask")
        for k in (a, b):       # quotes stand until they change
            self.bid[k], self.ask[k] = _ffill(self.bid[k]), _ffill(self.ask[k])

        est = []
        for k, flip in ((a, False), (b, True)):
            bid, ask = self.bid[k], self.ask[k]
            with np.errstate(invalid="ignore"):
                mid = np.where((ask - bid <= MAX_SPREAD) & (ask > 0), (bid + ask) / 2, np.nan)
            est.append(1 - mid if flip else mid)
        est = np.vstack(est)
        n_ok = np.isfinite(est).sum(axis=0)
        mean = np.where(n_ok > 0, np.nansum(est, axis=0) / np.maximum(n_ok, 1), np.nan)
        self.p = _ffill(mean)

    def traded_during(self, start, end):
        """(True, '') if the price moved like a live in-play market between two UTC times."""
        a, b = np.searchsorted(self.t, [start, end])
        p = self.p[a:b]
        p = p[np.isfinite(p)]
        if len(p) < 10:
            return False, "no prices while the match was on"
        moves = np.abs(np.diff(p))
        if (moves >= 0.005).sum() < 15 or moves.sum() < 0.5:
            return False, "price hardly moved while the match was on (no in-play trading)"
        return True, ""

    def at(self, ts):
        """A's probability from the last minute that ended at or before ts (UTC s)."""
        i = np.floor((np.asarray(ts, float) - self.t[0]) / 60).astype(int)
        i = np.clip(i, 0, len(self.t) - 1)
        return self.p[i]

    def quote(self, ts, player):
        """(bid, ask) for player index 0 (A) or 1 (B) at ts."""
        i = int(np.clip(np.floor((ts - self.t[0]) / 60), 0, len(self.t) - 1))
        k = self.names[player]
        return self.bid[k][i], self.ask[k][i]

    def settle_time(self, a_won):
        """UTC s of the first minute the winner reaches 99c and stays above 90c."""
        w = self.p if a_won else 1 - self.p
        ok = np.isfinite(w)
        high = np.where(ok, w >= SETTLED, False)
        stays = np.where(ok, w >= 0.90, True)
        tail_ok = np.flip(np.cumprod(np.flip(stays)))  # stays high from here to the end
        hits = np.flatnonzero(high & tail_ok.astype(bool))
        return float(self.t[hits[0]]) if len(hits) else None


def _ffill(x):
    x = x.copy()
    good = np.isfinite(x)
    if not good.any():
        return x
    idx = np.where(good, np.arange(len(x)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = x[idx]
    out[: np.argmax(good)] = np.nan
    return out


def logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def column_of(info, prices, name):
    """0 if `name` is player A (the first price column), 1 if B, None if it can't be matched."""
    w = surname(name)
    cols = [re.sub(r"[^a-z]", "", n.lower()) for n in prices.names]
    if w in cols:
        return cols.index(w)
    for ticker, full in info["markets"]:   # columns named by ticker code when surnames clash
        code = ticker.rsplit("-", 1)[-1].lower()
        if surname(full) == w and code in cols:
            return cols.index(code)
    ends = [k for k, c in enumerate(cols) if c.endswith(w) or w.endswith(c)]   # "augeraliassime"
    return ends[0] if len(ends) == 1 else None


def a_won(info, prices):
    """True if player A (the first price column) won, None if the winner can't be matched."""
    col = column_of(info, prices, info["winner"])
    return None if col is None else col == 0


# How the server's price moves over one service game, in units of 2*sqrt(p(1-p)) (1 at p=0.5):
# usually a hold (a small rise), sometimes a break (a big fall), now and then noise.
HOLD, BREAK, NOISE = (0.70, 0.02, 0.04), (0.25, -0.12, 0.07), (0.05, 0.0, 0.25)


def _mix_pdf(s):
    out = 0.0
    for w, mu, sd in (HOLD, BREAK, NOISE):
        out = out + w * np.exp(-0.5 * ((s - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
    return out


def game_evidence(games, prices, offset):
    """Log-likelihood ratio, per game, that X is A (rather than B).

    games: dicts with end (video s of the game's last point) and server ('X'/'Y'). The price
    change credited to a game runs from the previous game's reaction to this one's.
    """
    react = np.array([g["end"] for g in games]) + offset + PRICE_LAG
    p = prices.at(react)
    p_before = np.r_[prices.at(games[0]["start"] + offset - 30), p[:-1]]
    scale = 2 * np.sqrt(np.clip(p_before * (1 - p_before), 0.01, 0.25))
    d = (p - p_before) / scale
    s = np.where(np.array([g["server"] for g in games]) == "X", d, -d)  # server's move if X is A
    llr = np.log(_mix_pdf(s) + 1e-12) - np.log(_mix_pdf(-s) + 1e-12)
    return np.where(np.isfinite(llr), llr, 0.0)


PRICE_LAG = 150        # s from a point ending on court to Kalshi's 1-minute prices having reacted
REACT_FROM = 90        # s; a point's price reaction lands in the first 1-minute candle ending after this
SHIFTS = np.arange(-480, 301, 15)  # s around the end anchor tried when lining up
SET_TO_SET = 60        # s the shift may change from one set to the next (lost broadcast time)
KEEP_SIDES = 0.95      # chance the X/Y labels carry over correctly from one set to the next
MIN_PEAK = 0.12        # alignment must correlate at least this well ...
MIN_MARGIN = 0.03      # ... and beat any alignment 1.5+ minutes away by this much


def _activity(point_ends, prices, lo, hi, shift):
    """Per 1-minute candle in [lo, hi): (points whose reaction lands in it, |price change|)."""
    a, b = np.searchsorted(prices.t, [lo, hi])
    a = max(a, 1)
    t = prices.t[a:b]
    if len(t) < 5:
        return np.zeros(0), np.zeros(0)
    dp = np.abs(np.diff(prices.p[a - 1:b]))
    dp = np.where(np.isfinite(dp), dp, 0.0)
    counts = np.histogram(point_ends + shift + REACT_FROM, bins=np.r_[t - 60, t[-1]])[0]
    return counts.astype(float), dp


def alignment_scores(sets, prices, anchor):
    """Per set and shift: covariance between point endings and price movement (doesn't depend on
    who is who). Plus the whole-match correlation per shift, to judge how clear the peak is."""
    ends = [np.array([r["end_s"] for g in games for r in g["rows"]]) + anchor for games in sets]
    allends = np.concatenate(ends)
    lo, hi = allends.min() - 600, allends.max() + 600
    cov = np.zeros((len(sets), len(SHIFTS)))
    corr = np.zeros(len(SHIFTS))
    for j, d in enumerate(SHIFTS):
        c, dp = _activity(allends, prices, lo, hi, d)
        corr[j] = np.corrcoef(c, dp)[0, 1] if len(c) > 5 and c.std() and dp.std() else 0.0
        for k, e in enumerate(ends):
            c, dp = _activity(e, prices, e.min() - 300, e.max() + 300, d)
            cov[k, j] = ((c - c.mean()) * (dp - dp.mean())).sum() if len(c) else 0.0
    return cov, corr


def _smooth_path(cov, shifts=SHIFTS):
    """Shift index per set maximising the summed scores, moving at most SET_TO_SET between sets."""
    n = len(cov)
    best = [cov[-1].copy()]
    choice = np.zeros((n, len(shifts)), int)
    for k in range(n - 2, -1, -1):
        nxt = best[-1]
        cand = np.empty(len(shifts))
        for j, s in enumerate(shifts):
            ok = np.flatnonzero(np.abs(shifts - s) <= SET_TO_SET)
            m = ok[np.argmax(nxt[ok])]
            cand[j], choice[k, j] = cov[k, j] + nxt[m], m
        best.append(cand)
    path = [int(np.argmax(best[-1]))]
    for k in range(n - 1):
        path.append(choice[k, path[-1]])
    return np.array(path)


def identify(sets, prices, anchor):
    """Who is X, set by set, and the video-to-UTC offset for each set.

    sets: per set, its games (dicts with start, end, server, tiebreak, rows). Moving a set by
    one game (~3.5 min) swaps every server and turns the X-vs-A evidence around, so the
    alignment is chosen from something that doesn't depend on who is who: prices move in the
    minutes just after points end and sit still during changeovers. Each set's shift maximises
    that, moving at most a minute from one set to the next. The per-set evidence at those
    shifts is chained (labels usually carry over between sets) and solved with forward-backward.
    Returns (P(X is A) per set, offset per set, evidence per set, alignment dict).
    """
    n = len(sets)
    cov, corr = alignment_scores(sets, prices, anchor)
    peak = int(np.argmax(corr))
    away = np.abs(SHIFTS - SHIFTS[peak]) > 90
    align = dict(peak_corr=float(corr[peak]), peak_shift=float(SHIFTS[peak]),
                 margin=float(corr[peak] - corr[away].max()) if away.any() else 0.0)
    align["clear"] = align["peak_corr"] >= MIN_PEAK and align["margin"] >= MIN_MARGIN

    offsets = anchor + SHIFTS[_smooth_path(cov)]
    llr = np.array([game_evidence([g for g in games if not g["tiebreak"]], prices, off).sum()
                    if sum(not g["tiebreak"] for g in games) >= 2 else 0.0
                    for games, off in zip(sets, offsets)])

    return chain_sets(llr), offsets, llr, align


def chain_sets(llr):
    """P(X is A) per set from each set's log-likelihood ratio, given that the X/Y labels usually
    carry over from one set to the next (forward-backward over sets)."""
    llr = np.asarray(llr, float)
    n = len(llr)
    like = np.column_stack([1 / (1 + np.exp(-np.clip(llr, -30, 30))),
                            1 / (1 + np.exp(np.clip(llr, -30, 30)))])
    T = np.array([[KEEP_SIDES, 1 - KEEP_SIDES], [1 - KEEP_SIDES, KEEP_SIDES]])
    fwd = np.zeros((n, 2))
    f = np.array([0.5, 0.5]) * like[0]
    fwd[0] = f / f.sum()
    for k in range(1, n):
        f = (fwd[k - 1] @ T) * like[k]
        fwd[k] = f / f.sum()
    post, b = np.zeros(n), np.ones(2)
    for k in range(n - 1, -1, -1):
        g = fwd[k] * b
        post[k] = g[0] / g.sum()
        b = T @ (like[k] * b)
        b /= b.sum()
    return post


# ---------------------------------------------------------------- when we know who won each point

KNOWN_SHIFTS = np.arange(-900, 901, 15)  # s; wider, since a wrong peak no longer flips who is who
MIN_SIGNED_PEAK = 0.25   # lining up by point winners must correlate at least this well ...
MIN_SIGNED_MARGIN = 0.08  # ... and beat any alignment 1.5+ minutes away by this much


def _signed_activity(ends, signs, prices, lo, hi, shift):
    """Per 1-minute candle: (points A won minus points B won whose reaction lands in it,
    A's price change in units of 2*sqrt(p(1-p)))."""
    a, b = np.searchsorted(prices.t, [lo, hi])
    a = max(a, 1)
    t = prices.t[a:b]
    if len(t) < 5:
        return np.zeros(0), np.zeros(0)
    before = prices.p[a - 1:b - 1]
    dp = np.diff(prices.p[a - 1:b]) / (2 * np.sqrt(np.clip(before * (1 - before), 0.01, 0.25)))
    dp = np.where(np.isfinite(dp), dp, 0.0)
    won = np.histogram(ends + shift + REACT_FROM, bins=np.r_[t - 60, t[-1]], weights=signs)[0]
    return won, dp


def align_known(sets, prices, anchor):
    """Video-to-UTC offset per set when the chart says who won every point.

    sets: per set, (point end times in video seconds, +1 where A won the point and -1 where B
    did). A's price ticks up in the minutes after A wins a point, so each set's shift is the one
    where price moves best follow the point winners (moving at most a minute between sets).
    Unlike identify(), shifting by a game doesn't fit just as well: the points' winners don't
    repeat game to game. Returns (offset per set, alignment dict with peak_corr, margin, clear).
    """
    ends = [np.asarray(e, float) + anchor for e, _ in sets]
    signs = [np.asarray(s, float) for _, s in sets]
    alle, alls = np.concatenate(ends), np.concatenate(signs)
    lo, hi = alle.min() - 600, alle.max() + 600
    lo, hi = lo - KNOWN_SHIFTS.max(), hi - KNOWN_SHIFTS.min()
    cov = np.zeros((len(sets), len(KNOWN_SHIFTS)))
    corr = np.zeros(len(KNOWN_SHIFTS))
    for j, d in enumerate(KNOWN_SHIFTS):
        w, dp = _signed_activity(alle, alls, prices, lo, hi, d)
        corr[j] = np.corrcoef(w, dp)[0, 1] if len(w) > 5 and w.std() and dp.std() else 0.0
        for k, (e, sg) in enumerate(zip(ends, signs)):
            if len(e):
                w, dp = _signed_activity(e, sg, prices, e.min() - 300, e.max() + 300, d)
                cov[k, j] = (w * dp).sum()
    peak = int(np.argmax(corr))
    away = np.abs(KNOWN_SHIFTS - KNOWN_SHIFTS[peak]) > 90
    align = dict(peak_corr=float(corr[peak]), peak_shift=float(KNOWN_SHIFTS[peak]),
                 margin=float(corr[peak] - corr[away].max()) if away.any() else 0.0)
    align["clear"] = align["peak_corr"] >= MIN_SIGNED_PEAK and align["margin"] >= MIN_SIGNED_MARGIN
    return anchor + KNOWN_SHIFTS[_smooth_path(cov, KNOWN_SHIFTS)], align
