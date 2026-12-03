#!/usr/bin/env python3
"""
charting.py - Match Charting Project data for our videos, and who is where on each point.

The Match Charting Project (github.com/JeffSackmann/tennis_MatchChartingProject,
CC BY-NC-SA 4.0) has volunteers' point-by-point records of thousands of pro
matches: for every point, who served, who won, the score and the shots.

For a charted video this settles which tracked player is which, without
guessing from prices:
  1. The chart gives the server of every point, and tennis rules give when
     the players changed ends - so once we know where Player 1 started, we know
     which end every point was served from.
  2. match_points.py reads which end served each point in the video.
  3. The two point sequences are aligned (the video misses some points and has
     some stray stretches), scoring how well serving ends, rally lengths and
     the gaps between points agree. This is done twice - Player 1 starting at
     the near end, and at the far end - and the better fit wins.
  4. Every video point matched to a charted point gets the real names of the
     near and far players.

Files are downloaded once to charting_data.nosync/ (kept out of iCloud).

  python charting.py 028          # show the alignment for one match
"""

import argparse
import csv
import re
import sys
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CACHE = HERE / "charting_data.nosync"
BASE = "https://raw.githubusercontent.com/JeffSackmann/tennis_MatchChartingProject/master/"
FILES = {"m": ("charting-m-matches.csv", "charting-m-points-2020s.csv"),
         "w": ("charting-w-matches.csv", "charting-w-points-2020s.csv")}
WINDOW_DAYS = 16     # charted date may be the match day or the tournament's first day


def surname(name):
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    parts = ascii_name.split()
    return re.sub(r"[^a-z]", "", parts[-1].lower()) if parts else ""


def fetch(name, refresh=False):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / name
    if refresh or not path.exists():
        import requests   # carries its own certificates (python.org builds may not have any)
        print(f"Downloading {name} ...", file=sys.stderr, flush=True)
        tmp = path.with_suffix(".part")
        with requests.get(BASE + name, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        tmp.rename(path)
    return path


# ---------------------------------------------------------------- finding the charted match

_matches = None


def charted_matches(refresh=False):
    """All charted matches from 2020 on: dicts with id, date, tournament, p1, p2 (names), tour."""
    global _matches
    if _matches is None or refresh:
        _matches = []
        for tour, (mfile, _) in FILES.items():
            with open(fetch(mfile, refresh), encoding="utf-8", errors="replace") as f:
                for r in csv.DictReader(f):
                    try:
                        date = datetime.strptime(r["Date"][:8], "%Y%m%d")
                    except ValueError:
                        continue
                    if date.year >= 2020:
                        _matches.append(dict(id=r["match_id"], date=date, tournament=r["Tournament"],
                                             round=r["Round"], p1=r["Player 1"], p2=r["Player 2"], tour=tour))
    return _matches


def _norm(text):
    return re.sub(r"[^a-z]", "", text.lower())


def find_chart(players, tournament, market_open, market_close):
    """The charted match for a video, or None. players: 'Name vs Name'; dates: datetimes (UTC)."""
    want = {surname(p) for p in players.split(" vs ")}
    lo, hi = market_open - timedelta(days=WINDOW_DAYS), market_close + timedelta(days=1)
    hits = [m for m in charted_matches()
            if {surname(m["p1"]), surname(m["p2"])} == want and lo <= m["date"] <= hi]
    if len(hits) > 1:   # prefer the same tournament name, then the latest date before the market closed
        same = [m for m in hits if _norm(tournament) in _norm(m["tournament"]) or _norm(m["tournament"]) in _norm(tournament)]
        hits = same or hits
        hits.sort(key=lambda m: m["date"])
    return hits[-1] if hits else None


def chart_for(info):
    """The charted match for a kalshi_prices.match_info() entry, or None."""
    if info.get("market_open") is None or info.get("market_close") is None:
        return None
    return find_chart(info["players"], info["tournament"], info["market_open"], info["market_close"])


# ---------------------------------------------------------------- the charted points

_points = {}
SHOT = set("fbrsvzopuylmhijktq")   # stroke letters in the charting notation


def _shots(code):
    """Shots in a point (serve included), from the charting code string."""
    code = re.sub(r"[+\-=;^]", "", code or "")
    return 1 + sum(ch in SHOT for ch in code)


def chart_points(chart):
    """Points of one charted match in order: dicts with server (1/2), winner (1/2), game (match
    game number), set_game (game number in the set), set, tiebreak, tb_point, shots."""
    tour = chart["tour"]
    if tour not in _points:
        rows = {}
        with open(fetch(FILES[tour][1]), encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                rows.setdefault(r["match_id"], []).append(r)
        _points[tour] = rows
    rows = sorted(_points[tour].get(chart["id"], []), key=lambda r: int(r["Pt"]))
    out = []
    for r in rows:
        try:
            game = int(r["Gm#"].split()[0])
            sets = int(r["Set1"]) + int(r["Set2"])
            set_game = int(r["Gm1"]) + int(r["Gm2"]) + 1
            server, winner = int(r["Svr"]), int(r["PtWinner"])
        except (ValueError, KeyError, IndexError):
            continue
        code = r["2nd"] if r["2nd"] else r["1st"]
        out.append(dict(server=server, winner=winner, game=game, set=sets + 1, set_game=set_game,
                        tiebreak=set_game == 13, shots=_shots(code)))
    # tie-break point index (0-based) within each tie-break
    k, prev = 0, None
    for p in out:
        if p["tiebreak"]:
            k = k + 1 if prev is not None and prev["tiebreak"] and prev["game"] == p["game"] else 0
            p["tb_point"] = k
        prev = p
    return out


def player1_near(points, p1_starts_near):
    """For each charted point, whether Player 1 is at the near end, given where they started.
    Ends change after odd games of a set (and every 6 tie-break points)."""
    near, out = p1_starts_near, []
    for i, p in enumerate(points):
        if i:
            q = points[i - 1]
            if p["game"] != q["game"]:              # q was the last point of its game
                if q["set_game"] % 2 == 1:          # odd game of its set (tie-break = game 13)
                    near = not near
            elif p["tiebreak"] and p.get("tb_point", 0) % 6 == 0 and p.get("tb_point", 0) > 0:
                near = not near
        out.append(near)
    return out


def transition_kinds(points):
    """What happened before each charted point, in match_points.GAP_KINDS terms."""
    kinds = ["point"]
    for q, p in zip(points, points[1:]):
        if p["game"] == q["game"]:
            tb_change = p["tiebreak"] and p.get("tb_point", 0) % 6 == 0 and p.get("tb_point", 0) > 0
            kinds.append("tb_change" if tb_change else "point")
        elif p["set"] != q["set"]:
            kinds.append("set")
        elif q["set_game"] % 2 == 0:
            kinds.append("game")
        else:
            kinds.append("walk" if q["set_game"] == 1 else "rest")
    return kinds


# ---------------------------------------------------------------- lining up video and chart

SERVE_AGREE = 2.0    # score for a serving end that matches the chart (minus that if it doesn't)
SKIP_CHART = 0.8     # a charted point the video doesn't show
SKIP_VIDEO = 1.5     # a video "point" with a readable serve that matches nothing
SKIP_JUNK = 0.3      # a video stretch without a readable serve (often not a point at all)
MIN_MARGIN = 10.0    # the winning start must beat the other by this much ...
MIN_AGREE = 0.80     # ... and explain this share of the serving ends read from the video


def _z(x):
    x = np.log(np.maximum(np.asarray(x, float), 0.5))
    return (x - x.mean()) / (x.std() + 1e-9)


def _align(video, chart, kinds, p1_near):
    """Best alignment score and pairs [(video index, chart index)] for one starting end."""
    from match_points import gap_loglik, KINDS
    n, m = len(video), len(chart)
    serve = np.array([{"near": 0, "far": 1}.get(v["serve_end"], -1) for v in video])
    pred = np.array([0 if (c["server"] == 1) == near else 1 for c, near in zip(chart, p1_near)])
    M = np.where(serve[:, None] < 0, 0.0, np.where(serve[:, None] == pred[None, :], SERVE_AGREE, -SERVE_AGREE))
    M += np.clip(1 - np.abs(_z([v["rally_s"] for v in video])[:, None]
                            - _z([c["shots"] for c in chart])[None, :]), -1, 1)
    kind_idx = np.array([KINDS.index(k) for k in kinds])
    gap = np.zeros((n, len(KINDS)))
    for i, v in enumerate(video):
        if v["gap_s"] != "":
            ll = np.array([gap_loglik(float(v["gap_s"]))[k] for k in KINDS])
            gap[i] = np.clip(ll - np.log(np.mean(np.exp(ll))), -2, 2)
    M += 0.5 * gap[:, kind_idx]
    skip_v = np.where(serve >= 0, SKIP_VIDEO, SKIP_JUNK)

    S = np.full((n + 1, m + 1), -np.inf)
    S[0, :] = 0.0                                   # the video may start after the first point
    S[1:, 0] = -np.cumsum(skip_v)
    steps = np.arange(m + 1) * SKIP_CHART
    for i in range(1, n + 1):
        a = np.full(m + 1, -np.inf)
        a[0] = S[i, 0]
        a[1:] = np.maximum(S[i - 1, :-1] + M[i - 1], S[i - 1, 1:] - skip_v[i - 1])
        S[i] = np.maximum.accumulate(a + steps) - steps   # chart points skipped along the row
    j = int(np.argmax(S[n]))                         # ... or after the last
    best = S[n, j]
    pairs, i = [], n
    while i > 0 and j > 0:
        if np.isclose(S[i, j], S[i - 1, j - 1] + M[i - 1, j - 1]):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif np.isclose(S[i, j], S[i - 1, j] - skip_v[i - 1]):
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    readable = int((serve >= 0).sum())
    explained = sum(serve[a] == pred[b] for a, b in pairs if serve[a] >= 0)
    return best, pairs, explained / readable if readable else 0.0


def align(video, chart_pts):
    """Line up video points (match_points rows) with charted points.

    Returns a dict: ok, p1_starts_near, margin, agreement, and per video point a dict
    (chart index or None, p1_near, server, winner, game, set, set_game, tiebreak) under 'points'.
    """
    kinds = transition_kinds(chart_pts)
    results = {}
    for start in (True, False):
        p1_near = player1_near(chart_pts, start)
        results[start] = (*_align(video, chart_pts, kinds, p1_near), p1_near)
    start = max(results, key=lambda s: results[s][0])
    score, pairs, agree, p1_near = results[start]
    margin = score - results[not start][0]

    matched = dict(pairs)
    per_point, last = [], None
    for i in range(len(video)):
        j = matched.get(i)
        if j is not None:
            last = j
        k = j if j is not None else last            # unmatched: carry the previous match forward
        if k is None:
            per_point.append(None)
            continue
        c = chart_pts[k]
        per_point.append(dict(chart_index=j, p1_near=p1_near[k], server=c["server"],
                              winner=c["winner"] if j is not None else None, game=c["game"],
                              set=c["set"], set_game=c["set_game"], tiebreak=c["tiebreak"]))
    return dict(ok=margin >= MIN_MARGIN and agree >= MIN_AGREE, p1_starts_near=start,
                margin=float(margin), agreement=agree, matched=len(pairs),
                chart_points=len(chart_pts), video_points=len(video), points=per_point)


# ---------------------------------------------------------------- command line

def main():
    import kalshi_prices as kp
    import match_points as mp
    ap = argparse.ArgumentParser(description="Line up one video with its Match Charting Project record")
    ap.add_argument("match", help="video number, e.g. 028")
    ap.add_argument("--refresh", action="store_true", help="download the charting files again")
    args = ap.parse_args()
    if args.refresh:
        charted_matches(refresh=True)
    info = kp.match_info().get(args.match)
    if info is None:
        sys.exit("No Kalshi listing for that video")
    chart = chart_for(info)
    if chart is None:
        sys.exit(f"{info['players']}: not charted")
    pts = chart_points(chart)
    rows, _ = mp.point_table(mp.find_csv(args.match))
    res = align(rows, pts)
    print(f"{info['players']}  <->  chart {chart['id']}")
    print(f"  Player 1 = {chart['p1']}, Player 2 = {chart['p2']}")
    print(f"  {res['matched']} of {res['video_points']} video points matched to {res['chart_points']} charted points")
    print(f"  Player 1 started at the {'near' if res['p1_starts_near'] else 'far'} end; "
          f"margin {res['margin']:.1f}, chart explains {res['agreement']:.0%} of the serves read -> "
          f"{'confident' if res['ok'] else 'NOT confident'}")
    # how often the ends model (X/Y) agrees with the chart, per set
    by_set = {}
    for r, p in zip(rows, res["points"]):
        if p and p["chart_index"] is not None:
            p1_is_x = (r["near"] == "X") == p["p1_near"]
            by_set.setdefault(p["set"], []).append(p1_is_x)
    print("  ends model vs chart, per set (share of points where X = Player 1):",
          " ".join(f"{np.mean(v):.2f}" for _, v in sorted(by_set.items())))


if __name__ == "__main__":
    main()
