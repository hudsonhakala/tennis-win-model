#!/usr/bin/env python3
"""
build_dataset.py - turn the tracking CSVs and Kalshi prices into the model's training table.

For every match in motion_data/ that has Kalshi prices:
  1. match_points.py splits the tracking into points and works out which
     tracked player (X or Y) was at which end on every point.
  2. Who is who:
     - If the Match Charting Project charted the match (charting.py), the video's
       points are lined up with the charted ones. That names the player at each
       end on every point, and gives the score, the server and the point winner.
       The video is then lined up with the price history using the point winners
       (A's price ticks up after the points A wins).
     - Otherwise (only with --price-identity) kalshi_prices.py lines the video up
       with the price history and settles, set by set, which of X and Y is
       Kalshi's player A from how the price moved during each player's service
       games. Checked against the charted matches, this lined 2 of 5 videos up
       minutes off and named the players backwards in one, so it is opt-in.
  3. One checkpoint per game: the market's price just after the game, and
     features describing how the two players have moved up to that moment.
     Every feature is "player A minus player B", so swapping the two players
     just flips its sign.

Matches are skipped (with the reason in matches.csv) when the video is
condensed highlights, there is no chart (or it can't be lined up with the
video), the Kalshi market wasn't trading during the match, or the video can't
be lined up with the prices.

Writes
  model_data/checkpoints.csv    the training table, one row per game
  model_data/matches.csv        one row per match: used or not, and why
  model_data/points/NNN.csv     every point with the players named, for checking

  python build_dataset.py                    # all matches in motion_data/
  python build_dataset.py 010 028            # just these
  python build_dataset.py --price-identity   # also use uncharted matches (less reliable)
"""

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import charting
import kalshi_prices as kp
import match_points as mp

HERE = Path(__file__).parent
OUT = HERE / "model_data"

SURE = 0.9            # a set's players are named only when P(X is A) is at least this (or at most 1 - this)
RECENT_GAMES = 3      # "recent" features cover the last 3 games
EARLY_POINTS = 24     # fatigue features compare against the first 24 usable points
MIN_POINTS = 12       # no checkpoint before this many usable points
LOOKAHEAD_GAMES = 3   # p_next = market price this many games later
DECIDED = 0.03        # skip checkpoints where the market is already within 3c of 0 or 1

FEATURES = {
    "run_recent": "metres run per point, last 3 games",
    "run_match": "metres run per point, match so far",
    "speed_recent": "top speed per point (m/s), last 3 games",
    "depth_recent": "metres behind own baseline, last 3 games",
    "depth_match": "metres behind own baseline, match so far",
    "forward_recent": "share of points coming inside the service line, last 3 games",
    "lateral_recent": "side-to-side range per point (m), last 3 games",
    "speed_drop": "fall in top speed from the first 24 points to the last 3 games",
    "pace_drop": "fall in metres run per second of rally, first 24 points to last 3 games",
    "serve_rally": "average rally length (s) on own serve, match so far",
}
POINT_COLS = ("dist", "top_speed", "depth", "forward", "lateral", "seen")


def num(v):
    return float(v) if v not in ("", None) else np.nan


def nanmean(values):
    x = np.asarray(list(values), float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan


def utc_text(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------- games and naming

def group_games(rows):
    """Games in order: dict(game, set, tiebreak, start, end, server, rows). Trailing scraps
    (fewer than 3 points after the last real game, e.g. celebrations in court view) are dropped."""
    games = {}
    for r in rows:
        g = games.setdefault(r["game"], dict(game=r["game"], set=r["set"], tiebreak=r["tiebreak"],
                                             start=r["start_s"], server=r["server"], rows=[]))
        g["end"] = r["end_s"]
        g["rows"].append(r)
    games = list(games.values())
    while games and len(games[-1]["rows"]) < 3:
        games.pop()
    return games


def name_points(games, p_x_is_a, offsets, prices):
    """Point rows with the players named A/B (None for sets that couldn't be settled)."""
    out = []
    for g in games:
        k = g["set_index"]
        if p_x_is_a[k] >= SURE:
            names = {"X": "A", "Y": "B"}
        elif p_x_is_a[k] <= 1 - SURE:
            names = {"X": "B", "Y": "A"}
        else:
            names = None
        for r in g["rows"]:
            row = dict(point=r["point"], set=r["set"], game=r["game"], game_in_set=r["game_in_set"],
                       tiebreak=r["tiebreak"], start_s=r["start_s"], end_s=r["end_s"],
                       rally_s=r["rally_s"], serve_end=r["serve_end"],
                       utc_end=utc_text(r["end_s"] + offsets[k]),
                       p_after=round(float(prices.at(r["end_s"] + offsets[k] + kp.PRICE_LAG)), 4),
                       named=int(names is not None),
                       server=names[r["server"]] if names else "",
                       A_near=int(names[r["near"]] == "A") if names else "")
            for who in ("X", "Y"):
                tag = names[who] if names else who
                for c in POINT_COLS:
                    row[f"{tag}_{c}"] = num(r[f"{who}_{c}"])
            out.append(row)
    return out


def is_real_point(r):
    """A served point, or a rally where both players were tracked most of the time."""
    if r["serve_end"]:
        return True
    return r["rally_s"] >= 2.5 and r["A_seen"] >= 0.6 and r["B_seen"] >= 0.6


def chart_games(rows, res, chart_pts, p1_is_a):
    """Games from the chart: the video points matched to a charted point, players named A/B by
    the chart. complete = the game's last charted point is in the video (so its end is known)."""
    name = lambda is_p1: "A" if is_p1 == p1_is_a else "B"
    other = {"A": "B", "B": "A", "X": "Y", "Y": "X"}
    last_of_game = {c["game"]: j for j, c in enumerate(chart_pts)}
    matched = {c["chart_index"] for c in res["points"] if c and c["chart_index"] is not None}
    games = {}
    for r, c in zip(rows, res["points"]):
        if c is None or c["chart_index"] is None:
            continue
        near = name(c["p1_near"])
        names = {r["near"]: near, other[r["near"]]: other[near]}
        row = dict(point=r["point"], set=c["set"], game=c["game"], game_in_set=c["set_game"],
                   tiebreak=int(c["tiebreak"]), start_s=r["start_s"], end_s=r["end_s"],
                   rally_s=r["rally_s"], serve_end=r["serve_end"], utc_end="", p_after="", named=1,
                   server=name(c["server"] == 1), winner=name(c["winner"] == 1),
                   A_near=int(near == "A"), chart_point=c["chart_index"] + 1)
        for who in ("X", "Y"):
            for col in POINT_COLS:
                row[f"{names[who]}_{col}"] = num(r[f"{who}_{col}"])
        g = games.setdefault(c["game"], dict(game=c["game"], set=c["set"], tiebreak=c["tiebreak"],
                                             start=r["start_s"], rows=[],
                                             complete=last_of_game[c["game"]] in matched))
        g["end"] = r["end_s"]
        g["rows"].append(row)
    return [games[k] for k in sorted(games)]


def stamp(games, prices):
    """Fill in each point's UTC end time and the price after it, from its game's offset."""
    for g in games:
        for r in g["rows"]:
            r["utc_end"] = utc_text(r["end_s"] + g["offset"])
            r["p_after"] = round(float(prices.at(r["end_s"] + g["offset"] + kp.PRICE_LAG)), 4)


def price_names(rows, games, p_x_is_a):
    """Per video point number: 'A'/'B' for the tracked player X under the prices' naming (or None)."""
    out = {}
    for g in games:
        k = g["set_index"]
        x = "A" if p_x_is_a[k] >= SURE else "B" if p_x_is_a[k] <= 1 - SURE else None
        for r in g["rows"]:
            out[r["point"]] = x
    return out


# ---------------------------------------------------------------- features

def side_values(pts, recent, early, who):
    v = lambda rows, k: nanmean(r[f"{who}_{k}"] for r in rows)
    pace = lambda rows: nanmean(r[f"{who}_dist"] / r["rally_s"] for r in rows if r["rally_s"] >= 1.5)
    enough = len(pts) >= EARLY_POINTS + 10
    return {
        "run_recent": v(recent, "dist"),
        "run_match": v(pts, "dist"),
        "speed_recent": v(recent, "top_speed"),
        "depth_recent": v(recent, "depth"),
        "depth_match": v(pts, "depth"),
        "forward_recent": v(recent, "forward"),
        "lateral_recent": v(recent, "lateral"),
        "speed_drop": v(early, "top_speed") - v(recent, "top_speed") if enough else np.nan,
        "pace_drop": pace(early) - pace(recent) if enough else np.nan,
        "serve_rally": nanmean(r["rally_s"] for r in pts if r["server"] == who),
    }


def features(pts, game_no):
    """A-minus-B features from the usable points up to and including game `game_no`."""
    upto = [r for r in pts if r["game"] <= game_no]
    recent = [r for r in upto if r["game"] > game_no - RECENT_GAMES]
    early = upto[:EARLY_POINTS]
    a = side_values(upto, recent, early, "A")
    b = side_values(upto, recent, early, "B")
    return {k: a[k] - b[k] for k in FEATURES}, len(upto)


# ---------------------------------------------------------------- one match

def build_match(n, csv_path, info, price_identity=False):
    rec = dict(n=n, file=csv_path.name, used=0, reason="", checkpoints=0, identity="")

    def skip(why):
        rec["reason"] = why
        return rec, [], []

    if n not in info:
        return skip("no Kalshi market listed for this video")
    i = info[n]
    rec.update(players=i["players"], winner=i["winner"], event=i["event"])
    if "highlights" in i["note"].lower():
        return skip("video is condensed highlights, not the full match")

    rows, summ = mp.point_table(csv_path)
    rec.update({k: summ.get(k, "") for k in ("points", "serves_read", "serve_agreement",
                                              "sides_sure", "sets", "games")})

    # the Match Charting Project's record of this match, lined up with the video
    chart = charting.chart_for(i)
    chart_pts = charting.chart_points(chart) if chart else []
    res = charting.align(rows, chart_pts) if chart_pts and rows else None
    if res:
        rec.update(chart=chart["id"], chart_ok=int(res["ok"]), chart_margin=round(res["margin"], 1),
                   chart_matched=f"{res['matched']}/{res['chart_points']}",
                   chart_explains=round(res["agreement"], 3))
    use_chart = bool(res and res["ok"])
    if not use_chart and not price_identity:
        return skip("not charted by the Match Charting Project" if not chart_pts else
                    f"chart doesn't line up with the video (margin {res['margin']:.0f}, "
                    f"explains {res['agreement']:.0%} of the serves read)" if res else "no points in the video")
    if not use_chart and not summ.get("usable"):
        return skip(summ.get("reason") or "tracking unusable")

    try:
        prices = kp.Prices(i["event"])
    except (OSError, ValueError) as e:
        return skip(f"prices: {e}")
    a_won = kp.a_won(i, prices)
    rec.update(A=prices.names[0], B=prices.names[1])
    if a_won is None:
        return skip("winner not found among the Kalshi players")
    y = int(a_won)

    p1_is_a = None
    if use_chart:
        c1, c2 = kp.column_of(i, prices, chart["p1"]), kp.column_of(i, prices, chart["p2"])
        if c1 is not None and c1 != c2:
            p1_is_a = c1 == 0
        elif c2 is not None:
            p1_is_a = c2 == 1
        last = chart_pts[-1]
        if p1_is_a is not None and ((last["winner"] == 1) == p1_is_a) != bool(a_won):
            rec["chart_note"] = "chart's last point went to the loser (match unfinished in the chart?)"
        if p1_is_a is None:
            rec["chart_note"] = "chart names don't match the Kalshi players"
            use_chart = False
            if not price_identity:
                return skip("chart names don't match the Kalshi players")
            if not summ.get("usable"):
                return skip(summ.get("reason") or "tracking unusable")

    games = chart_games(rows, res, chart_pts, p1_is_a) if use_chart else group_games(rows)
    if len(games) < 6:
        return skip("fewer than 6 games found")
    settle = prices.settle_time(a_won)
    if settle is None:
        return skip("winner's price never settles at 99c")
    anchor = settle - games[-1]["end"]
    ok, why = prices.traded_during(games[0]["start"] + anchor, games[-1]["end"] + anchor)
    if not ok:
        return skip(why)
    rec["settle_utc"] = utc_text(settle)

    set_numbers = sorted({g["set"] for g in games})
    index = {s: k for k, s in enumerate(set_numbers)}
    for g in games:
        g["set_index"] = index[g["set"]]
    sets = [[g for g in games if g["set"] == s] for s in set_numbers]

    if use_chart:
        rec["identity"] = "chart"
        by_set = [([r["end_s"] for g in gs for r in g["rows"]],
                   [1 if r["winner"] == "A" else -1 for g in gs for r in g["rows"]]) for gs in sets]
        offsets, align = kp.align_known(by_set, prices, anchor)
        rec.update(align_corr=round(align["peak_corr"], 3), align_margin=round(align["margin"], 3),
                   set_shift_min=" ".join(f"{(o - anchor) / 60:+.2f}" for o in offsets))
        if not align["clear"]:
            return skip(f"can't line the video up with the prices clearly using the chart's point "
                        f"winners (correlation {align['peak_corr']:.2f}, margin {align['margin']:.2f})")
        for g in games:
            g["offset"], g["known"] = offsets[g["set_index"]], True
        stamp(games, prices)
        named = [r for g in games for r in g["rows"]]
        usable = named                      # every point matched to the chart is a real point
        rec["prices_agree"] = check_against_prices(rows, games, prices, anchor, summ)
    else:
        rec["identity"] = "prices"
        p_x_is_a, offsets, llr, align = kp.identify(sets, prices, anchor)
        rec.update(align_corr=round(align["peak_corr"], 3), align_margin=round(align["margin"], 3),
                   set_p_x_is_a=" ".join(f"{p:.2f}" for p in p_x_is_a),
                   set_evidence=" ".join(f"{x:+.1f}" for x in llr),
                   set_shift_min=" ".join(f"{(o - anchor) / 60:+.2f}" for o in offsets))
        if not align["clear"]:
            return skip(f"can't line the video up with the prices clearly "
                        f"(correlation {align['peak_corr']:.2f}, margin {align['margin']:.2f})")
        if not any(p >= SURE or p <= 1 - SURE for p in p_x_is_a):
            return skip("prices can't tell the players apart (no clear breaks of serve)")
        for g in games:
            k = g["set_index"]
            g["offset"], g["known"] = offsets[k], bool(p_x_is_a[k] >= SURE or p_x_is_a[k] <= 1 - SURE)
        named = name_points(games, p_x_is_a, offsets, prices)
        usable = [r for r in named if r["named"] and is_real_point(r)]

    checkpoints = []
    for j, g in enumerate(games[:-1]):
        if not g["known"] or not g.get("complete", True):
            continue
        t_utc = g["end"] + g["offset"] + kp.PRICE_LAG
        p = float(prices.at(t_utc))
        if not np.isfinite(p) or p < DECIDED or p > 1 - DECIDED:
            continue
        feats, n_pts = features(usable, g["game"])
        if n_pts < MIN_POINTS:
            continue
        later = games[j + LOOKAHEAD_GAMES] if j + LOOKAHEAD_GAMES < len(games) else None
        p_next = float(prices.at(later["end"] + later["offset"] + kp.PRICE_LAG)) if later else float(y)
        a_bid, a_ask = prices.quote(t_utc, 0)
        b_bid, b_ask = prices.quote(t_utc, 1)
        checkpoints.append(dict(
            match=n, set=g["set"], game=g["game"], video_s=round(g["end"], 1),
            utc=utc_text(t_utc), minutes=round((g["end"] - games[0]["start"]) / 60, 1),
            p_market=round(p, 4), p_next=round(p_next, 4),
            a_bid=a_bid, a_ask=a_ask, b_bid=b_bid, b_ask=b_ask,
            points=n_pts, y=y, **{f: round(v, 4) if np.isfinite(v) else "" for f, v in feats.items()}))

    rec.update(used=int(bool(checkpoints)), checkpoints=len(checkpoints),
               named_points=sum(r["named"] for r in named))
    if not checkpoints:
        rec["reason"] = "no checkpoints (market decided early or too few usable points)"
    return rec, checkpoints, named


def check_against_prices(rows, chart_games_, prices, anchor, summ):
    """For a charted match: share of points where the prices-only method names the players the
    same way as the chart ('' when the prices-only method can't name any set)."""
    if not summ.get("usable"):
        return ""
    games = group_games(rows)
    if len(games) < 6:
        return ""
    set_numbers = sorted({g["set"] for g in games})
    for g in games:
        g["set_index"] = set_numbers.index(g["set"])
    sets = [[g for g in games if g["set"] == s] for s in set_numbers]
    p_x_is_a, _, _, align = kp.identify(sets, prices, anchor)
    if not align["clear"]:
        return ""
    by_prices = price_names(rows, games, p_x_is_a)
    chart_x = {}
    near_of = {r["point"]: r["near"] for r in rows}
    for g in chart_games_:
        for r in g["rows"]:
            near = "A" if r["A_near"] else "B"
            chart_x[r["point"]] = near if near_of[r["point"]] == "X" else ("B" if near == "A" else "A")
    both = [(by_prices[p], x) for p, x in chart_x.items() if by_prices.get(p)]
    return round(float(np.mean([a == b for a, b in both])), 3) if both else ""


# ---------------------------------------------------------------- all matches

def write_csv(path, rows, first=None):
    if not rows:
        return
    cols = list(first or [])
    for r in rows:
        cols += [c for c in r if c not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser(description="Build the model's training table from motion_data/ and odds_data/")
    ap.add_argument("only", nargs="*", help="match numbers (default: every tracked match)")
    ap.add_argument("--price-identity", action="store_true",
                    help="for matches without a usable chart, name the players from the prices alone")
    args = ap.parse_args()

    info = kp.match_info()
    csvs = sorted(mp.MOTION_DIR.glob("*_tracks.csv"))
    if args.only:
        csvs = [p for p in csvs if p.name[:3] in args.only]
    if not csvs:
        sys.exit(f"No tracking CSVs in {mp.MOTION_DIR}")
    (OUT / "points").mkdir(parents=True, exist_ok=True)

    matches, checkpoints = [], []
    for path in csvs:
        n = path.name[:3]
        try:
            rec, cps, named = build_match(n, path, info, args.price_identity)
        except Exception as e:  # one bad file shouldn't stop the rest
            rec, cps, named = dict(n=n, file=path.name, used=0, reason=f"error: {e}"), [], []
        matches.append(rec)
        checkpoints += cps
        points_file = OUT / "points" / f"{n}.csv"
        if rec["used"]:
            write_csv(points_file, named)
        elif points_file.exists():      # names from a skipped match can't be trusted
            points_file.unlink()
        status = (f"{rec['checkpoints']:3d} checkpoints ({rec['identity']})" if rec["used"]
                  else f"skipped: {rec['reason']}")
        print(f"{n} {rec.get('players', path.name)[:40]:40s} {status}", flush=True)

    write_csv(OUT / "matches.csv", matches, first=["n", "used", "reason", "checkpoints", "identity"])
    write_csv(OUT / "checkpoints.csv", checkpoints)
    used = sum(m["used"] for m in matches)
    print(f"\n{used} of {len(matches)} matches used, {len(checkpoints)} checkpoints -> {OUT / 'checkpoints.csv'}")
    print(f"Per-match details (and reasons for skipped matches): {OUT / 'matches.csv'}")


if __name__ == "__main__":
    main()
