#!/usr/bin/env python3
"""
match_points.py - turn one tracking CSV into a table with one row per point.

The tracker labels the players by court end ("near"/"far"), but players change
ends during a match, so "near" is a different person every few games. This
works out who is where on every point, then measures each point.

  1. Points. The tracker only writes rows while the court view is on screen, so
     a CSV falls into stretches separated by gaps (replays, close-ups,
     changeovers). Stretches less than 15 s apart belong to the same point
     (a fault and the second serve, or a short cut-away).
  2. Server. Just before the serve the server stands within ~2 m of the centre
     mark and the receiver 2.3 m or more out to the side, diagonally opposite.
     That says which end served each point.
  3. Ends. Tennis rules fix the rest: the server changes every game, and the
     players change ends after the 1st, 3rd, 5th... game of each set (and
     every 6 points of a tie-break). The gap before each point shows what
     happened in between: ~25 s between points, ~35 s between games, ~55 s
     at the change of ends after the first game of a set (no rest), ~2 min at
     a rest changeover or a set break. A hidden Markov model combines the gaps
     and the serving end to find the most likely sequence of games and sets,
     and from it which player was at the near end on every point.

The players come out as "X" (whoever was at the near end on the first point)
and "Y". Which real player X is gets settled from the Kalshi prices in
build_dataset.py.

Per point and per player it measures: distance run during the rally, top
speed, how far behind their own baseline they stood on average, whether they
came forward inside the service line, and how much ground they covered side
to side.

  python match_points.py 010          # print the games and sets it found for one match
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
MOTION_DIR = HERE / "motion_data"

COURT_LENGTH = 23.77
DOUBLES_WIDTH = 10.97
CENTRE_X = DOUBLES_WIDTH / 2
SERVICE_LINE_FROM_NET = 6.40
FORWARD_DEPTH = -(COURT_LENGTH / 2 - SERVICE_LINE_FROM_NET)  # inside the service line
MAX_SPEED = 11.0  # m/s; faster steps are tracking jumps

STRETCH_GAP = 1.0      # s with nobody in view ends a stretch of court view
SAME_POINT_GAP = 15.0  # stretches closer together than this are one point
SERVE_LOOK = 1.5       # s at the start of a point used to spot the server

NEAR, FAR = 0, 1
MEASURES = ("dist", "top_speed", "depth", "forward", "lateral")


# ---------------------------------------------------------------- loading

def find_csv(match):
    """Tracking CSV for a match number ('010') or a path."""
    p = Path(match)
    if p.exists():
        return p
    hits = sorted(MOTION_DIR.glob(f"{match}_*_tracks.csv"))
    if not hits:
        sys.exit(f"No tracking CSV for {match} in {MOTION_DIR}")
    return hits[0]


def load_tracks(path):
    """Arrays sorted by time: t (s), side (NEAR/FAR), x, y (court metres), speed (m/s)."""
    t, side, x, y, v = [], [], [], [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            if not r.get("court_x_m"):
                continue
            t.append(float(r["time_s"]))
            side.append(NEAR if r["player"] == "near" else FAR)
            x.append(float(r["court_x_m"]))
            y.append(float(r["court_y_m"]))
            v.append(float(r["speed_kmh"]) / 3.6 if r["speed_kmh"] else np.nan)
    order = np.argsort(t, kind="stable")
    cols = [np.asarray(c)[order] for c in (t, side, x, y, v)]
    return dict(zip(("t", "side", "x", "y", "speed"), cols))


# ---------------------------------------------------------------- points

def find_points(t):
    """[(start, rally_start, rally_end, end)] per point. The rally is the point's longest stretch."""
    ts = np.unique(t)
    if len(ts) == 0:
        return []
    cut = np.flatnonzero(np.diff(ts) > STRETCH_GAP)
    starts, ends = ts[np.r_[0, cut + 1]], ts[np.r_[cut, len(ts) - 1]]
    points = []
    for s, e in zip(starts, ends):
        if points and s - points[-1][3] < SAME_POINT_GAP:
            p = points[-1]
            if e - s > p[2] - p[1]:
                p[1], p[2] = s, e
            p[3] = e
        else:
            points.append([s, s, e, e])
    return [tuple(p) for p in points]


def behind_baseline(side, y):
    """Metres behind the player's own baseline (negative = inside the court)."""
    return y - COURT_LENGTH if side == NEAR else -y


def serving_end(tracks, start):
    """NEAR or FAR if the positions just after `start` look like a serve, else None."""
    t = tracks["t"]
    a, b = np.searchsorted(t, [start, start + SERVE_LOOK])
    pos = {}
    for s in (NEAR, FAR):
        m = tracks["side"][a:b] == s
        if m.sum() < 2:
            return None
        pos[s] = (np.median(tracks["x"][a:b][m]) - CENTRE_X,
                  behind_baseline(s, np.median(tracks["y"][a:b][m])))
    (dxn, bn), (dxf, bf) = pos[NEAR], pos[FAR]
    if np.sign(dxn) == np.sign(dxf):     # serve and return are diagonal
        return None
    server_like = lambda dx, back: abs(dx) < 2.3 and -1.0 < back < 2.0
    receiver_like = lambda dx, back: 2.3 <= abs(dx) < 7.0 and -2.5 < back < 8.0
    if server_like(dxn, bn) and receiver_like(dxf, bf):
        return NEAR
    if server_like(dxf, bf) and receiver_like(dxn, bn):
        return FAR
    return None


def rally_measures(tracks, side, a_t, b_t):
    """One player's movement during the rally [a_t, b_t]. NaN when they weren't tracked."""
    t = tracks["t"]
    a, b = np.searchsorted(t, [a_t, b_t + 1e-6])
    m = tracks["side"][a:b] == side
    out = dict.fromkeys(MEASURES, np.nan)
    out["seen"] = 0.0
    if m.sum() < 3:
        return out
    tt, x, y, v = t[a:b][m], tracks["x"][a:b][m], tracks["y"][a:b][m], tracks["speed"][a:b][m]
    dt = np.diff(tt)
    step = np.hypot(np.diff(x), np.diff(y))
    ok = (dt > 0) & (dt < 0.35) & (step <= MAX_SPEED * np.maximum(dt, 1e-3))
    back = behind_baseline(side, y)
    out.update(
        dist=float(step[ok].sum()),
        top_speed=float(np.nanpercentile(v, 90)) if np.isfinite(v).any() else np.nan,
        depth=float(np.mean(back)),
        forward=float(np.min(back) < FORWARD_DEPTH),
        lateral=float(np.ptp(x)),
        seen=float(min(1.0, (tt[-1] - tt[0]) / max(b_t - a_t, 0.1))),
    )
    return out


# ---------------------------------------------------------------- ends model

# Gap (s) between the end of one point and the start of the next: median, spread (log units).
GAP_KINDS = {
    "point": (24, 0.35),       # same game
    "game": (35, 0.40),        # new game, players stay at their ends
    "walk": (55, 0.40),        # change of ends after the first game of a set (no rest)
    "tb_change": (32, 0.35),   # change of ends inside a tie-break
    "rest": (115, 0.25),       # changeover with a 90 s rest
    "set": (150, 0.35),        # set break
}
OUTLIER = 0.05      # share of gaps that fit no pattern (challenges, medical breaks, missed points)
SERVE_ERROR = 0.08  # chance the serving end was read wrong
KINDS = list(GAP_KINDS)


def gap_loglik(gap):
    """Log-likelihood of one gap under each kind of transition."""
    lg = np.log(max(gap, 1.0))
    uniform = 1.0 / np.log(600.0)
    out = {}
    for k, (med, sd) in GAP_KINDS.items():
        dens = np.exp(-0.5 * ((lg - np.log(med)) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        out[k] = np.log((1 - OUTLIER) * dens + OUTLIER * uniform)
    return out


def _states():
    """(near_is_Y, server_is_Y, game, k): k = points so far in the game (capped at 4), or the
    tie-break point index (0-23, wrapping 24 -> 12) when game == 13."""
    out = []
    for near in (0, 1):
        for server in (0, 1):
            for game in range(1, 13):
                for k in range(5):
                    out.append((near, server, game, k))
            for k in range(24):
                out.append((near, server, 13, k))
    return out


STATES = _states()
INDEX = {s: i for i, s in enumerate(STATES)}


def _successors(state):
    """[(next_state, kind, prior)] for the point after `state`."""
    near, server, game, k = state
    out = []
    if game < 13:
        end = 0.35 if k >= 3 else 0.02           # a game has at least 4 points
        out.append(((near, server, game, min(k + 1, 4)), "point", 1 - end))
        set_end = {6: .3, 7: .3, 8: .3, 9: .3, 10: .3, 12: .5}.get(game, 0.0)
        near2 = 1 - near if game % 2 else near   # ends change after odd games
        kind = "walk" if game == 1 else ("rest" if game % 2 else "game")
        if game < 12 or set_end < 1:
            nxt = (near2, 1 - server, game + 1, 0)
            out.append((nxt, kind, end * (1 - set_end)))
        if set_end:
            out.append(((near2, 1 - server, 1, 0), "set", end * set_end))
    else:
        i = k
        end = 0.3 if i >= 6 else 0.02            # a tie-break has at least 7 points
        j = i + 1 if i < 23 else 12
        server2 = 1 - server if j % 2 else server
        near2 = 1 - near if j % 6 == 0 else near
        out.append(((near2, server2, 13, j), "tb_change" if near2 != near else "point", 1 - end))
        first_server = server ^ (((i + 1) // 2) % 2)
        out.append(((1 - near, 1 - first_server, 1, 0), "set", end))
    return out


def _transition_mats():
    n = len(STATES)
    mats = {kind: np.zeros((n, n)) for kind in KINDS}
    for s in STATES:
        for nxt, kind, prior in _successors(s):
            mats[kind][INDEX[s], INDEX[nxt]] += prior
    return mats


TRANS = _transition_mats()
PREDICTS_NEAR_SERVES = np.array([s[0] == s[1] for s in STATES])
NEAR_IS_Y = np.array([s[0] for s in STATES], bool)


def _initial():
    p = np.zeros(len(STATES))
    for server in (0, 1):
        p[INDEX[(0, server, 1, 0)]] = 1.0
        for game in range(2, 13):  # a few videos start after the first game
            p[INDEX[(0, server, game, 0)]] = 0.01
    return p / p.sum()


def _obs_lik(obs):
    if obs is None:
        return np.ones(len(STATES))
    match = PREDICTS_NEAR_SERVES if obs == NEAR else ~PREDICTS_NEAR_SERVES
    return np.where(match, 1 - SERVE_ERROR, SERVE_ERROR)


def _step_matrix(gap):
    ll = gap_loglik(gap)
    return sum(np.exp(ll[k]) * TRANS[k] for k in KINDS)


def infer_ends(gaps, serves):
    """gaps[i]: seconds before point i (ignored for i = 0); serves[i]: NEAR/FAR/None.

    Returns (p_near_is_Y per point, viterbi path of states, agreement) where agreement is the
    share of read serves that the path explains."""
    n = len(serves)
    obs = [_obs_lik(o) for o in serves]
    steps = [None] + [_step_matrix(g) for g in gaps[1:]]

    # forward-backward (scaled)
    alpha = np.zeros((n, len(STATES)))
    a = _initial() * obs[0]
    alpha[0] = a / a.sum()
    for i in range(1, n):
        a = (alpha[i - 1] @ steps[i]) * obs[i]
        alpha[i] = a / a.sum()
    beta = np.ones(len(STATES))
    post = np.zeros(n)
    for i in range(n - 1, -1, -1):
        g = alpha[i] * beta
        post[i] = g[NEAR_IS_Y].sum() / g.sum()
        if i:
            beta = steps[i] @ (obs[i] * beta)
            beta /= beta.sum()

    # Viterbi
    with np.errstate(divide="ignore"):
        logs = [None] + [np.log(s) for s in steps[1:]]
        delta = np.log(_initial()) + np.log(obs[0])
        back = np.zeros((n, len(STATES)), int)
        for i in range(1, n):
            cand = delta[:, None] + logs[i]
            back[i] = np.argmax(cand, axis=0)
            delta = cand[back[i], np.arange(len(STATES))] + np.log(obs[i])
    path = [int(np.argmax(delta))]
    for i in range(n - 1, 0, -1):
        path.append(back[i][path[-1]])
    path = [STATES[j] for j in reversed(path)]

    read = [(o, s) for o, s in zip(serves, path) if o is not None]
    agree = np.mean([(o == NEAR) == (s[0] == s[1]) for o, s in read]) if read else np.nan
    return post, path, agree


# ---------------------------------------------------------------- the table

def point_table(source, min_points=20):
    """Rows (dicts), one per point, plus a summary dict for the match.
    source: a tracking CSV, or tracks already loaded (load_tracks' dict, e.g. a live match so far)."""
    tracks = source if isinstance(source, dict) else load_tracks(source)
    points = find_points(tracks["t"])
    if len(points) < min_points:
        return [], dict(points=len(points), usable=False, reason=f"fewer than {min_points} points")

    serves = [serving_end(tracks, p[0]) for p in points]
    gaps = [np.nan] + [points[i][0] - points[i - 1][3] for i in range(1, len(points))]
    post, states, agree = infer_ends(gaps, serves)

    rows, set_no, game_no = [], 1, 1
    for i, (p, serve, q, st) in enumerate(zip(points, serves, post, states)):
        near_is_y, server_is_y, game, k = st
        if i and k == 0:          # k == 0: first point of a game
            game_no += 1
            set_no += game == 1
        row = dict(point=i, start_s=round(p[0], 2), rally_start_s=round(p[1], 2),
                   rally_end_s=round(p[2], 2), end_s=round(p[3], 2),
                   gap_s=round(gaps[i], 1) if i else "",
                   serve_end={NEAR: "near", FAR: "far", None: ""}[serve],
                   p_near_is_X=round(1 - q, 3), server="Y" if server_is_y else "X",
                   set=set_no, game=game_no, game_in_set=game, tiebreak=int(game == 13),
                   rally_s=round(p[2] - p[1], 2))
        near_player = "Y" if near_is_y else "X"   # same path as the server labels
        row["near"] = near_player
        for side, who in ((NEAR, near_player), (FAR, "X" if near_player == "Y" else "Y")):
            for name, val in rally_measures(tracks, side, p[1], p[2]).items():
                row[f"{who}_{name}"] = round(val, 3) if np.isfinite(val) else ""
        rows.append(row)

    # sides_sure: share of points where the ends are certain relative to the first point. Low values
    # usually mean one doubtful change of ends at a set break; build_dataset.py settles each set
    # separately from the prices, so it is reported but doesn't make a match unusable.
    sure = np.mean(np.maximum(post, 1 - post) > 0.9)
    read = np.mean([s is not None for s in serves])
    summary = dict(points=len(points), serves_read=round(float(read), 3),
                   serve_agreement=round(float(agree), 3), sides_sure=round(float(sure), 3),
                   sets=set_no, games=game_no)
    reasons = []
    if read < 0.4:
        reasons.append(f"serving end read on only {read:.0%} of points")
    if agree < 0.85:
        reasons.append(f"serves fit the game sequence only {agree:.0%}")
    summary["usable"] = not reasons
    summary["reason"] = "; ".join(reasons)
    return rows, summary


def describe(rows):
    """Games per set as text, e.g. '13 7' (13 = tie-break set)."""
    sets = {}
    for r in rows:
        sets.setdefault(r["set"], set()).add(r["game"])
    return " ".join(str(len(g)) for _, g in sorted(sets.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("match", help="match number (e.g. 010) or path to a tracking CSV")
    ap.add_argument("--points", action="store_true", help="print every point")
    args = ap.parse_args()
    path = find_csv(args.match)
    rows, summary = point_table(path)
    print(path.name)
    print(summary)
    if rows:
        print("games per set:", describe(rows))
    if args.points:
        for r in rows:
            print(f"{r['start_s']:8.0f}  gap {r['gap_s']!s:>6}  serve {r['serve_end']:4s}  "
                  f"set {r['set']} game {r['game_in_set']:2d}{' TB' if r['tiebreak'] else '   '}  "
                  f"server {r['server']}  near=X {r['p_near_is_X']:.2f}")


if __name__ == "__main__":
    main()
