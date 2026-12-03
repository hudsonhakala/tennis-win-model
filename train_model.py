#!/usr/bin/env python3
"""
train_model.py - predict who wins from the Kalshi price plus the players' movement.

Input: model_data/checkpoints.csv from build_dataset.py (one row per game).

The model
  P(A wins) = sigmoid( logit(market price) + w . features )

  - The market price goes in as its logit with a fixed weight of 1, so with
    w = 0 the model is exactly the market, and w is what the movement adds.
    (Letting the market weight float lets a small sample "unlearn" the market:
    the videos lean toward dramatic comebacks, and a free weight learns to fade
    whoever leads. --fit-market allows it anyway; the report shows the slope.)
  - Every feature is "A minus B" and there is no intercept, so swapping the two
    players gives exactly 1 - P: nothing depends on who is listed first.
  - That is a single sigmoid neuron (logistic regression). --hidden N adds N
    tanh units, kept symmetric the same way: h(f) - h(-f).
  - Weight decay on the motion weights stops the model leaning on noise; the
    decay is picked by cross-validation inside the training matches.

Evaluation
  Every prediction comes from a model that never saw that match (matches are
  held out whole). Each match counts equally, so a five-setter doesn't
  outweigh a straight-sets win. The model is compared with the market alone on:
    - log loss / Brier score of P(A wins), lower is better
    - whether its disagreement with the market predicts where the price goes
      over the next 3 games
    - paper trading: buy whichever player it thinks is underpriced by 5c or
      more, at the ask, pay Kalshi's taker fee, hold to the end of the match
  The ranges are 90% bootstrap intervals over matches.

  python train_model.py               # evaluate, then fit on everything -> model_data/model.json
  python train_model.py --hidden 4    # small neural network instead of one neuron
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from build_dataset import FEATURES, OUT

DECAYS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
EDGE = 0.05            # paper trading: buy when the model is this far above the ask
BOOT = 2000
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- data

def load(path):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        sys.exit(f"{path} is empty - run build_dataset.py first")
    num = lambda r, k: float(r[k]) if r.get(k, "") != "" else np.nan
    d = dict(
        match=np.array([r["match"] for r in rows]),
        p=np.array([num(r, "p_market") for r in rows]),
        p_next=np.array([num(r, "p_next") for r in rows]),
        y=np.array([int(r["y"]) for r in rows], float),
        a_ask=np.array([num(r, "a_ask") for r in rows]),
        b_ask=np.array([num(r, "b_ask") for r in rows]),
        F=np.array([[num(r, f) for f in FEATURES] for r in rows]),
    )
    counts = {m: (d["match"] == m).sum() for m in np.unique(d["match"])}
    d["w"] = np.array([1.0 / counts[m] for m in d["match"]])   # each match weighs 1
    return d


def logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


# ---------------------------------------------------------------- the model

class WinModel:
    """sigmoid(a * market_logit + w . f + sum_h v_h [tanh(W_h f + b_h) - tanh(-W_h f + b_h)]), a = 1 unless fit_market"""

    def __init__(self, n_features, hidden=0, decay=0.1, seed=0, fit_market=False):
        r = np.random.default_rng(seed)
        self.hidden, self.decay, self.fit_market = hidden, decay, fit_market
        self.a = 1.0
        self.w = np.zeros(n_features)
        self.W = r.normal(0, 0.3, (hidden, n_features))
        self.b = r.normal(0, 0.3, hidden)
        self.v = r.normal(0, 0.1, hidden)
        self.scale = np.ones(n_features)

    # features: scaled by their spread (not centred, which keeps the A/B symmetry); missing -> 0
    def _prep(self, F):
        return np.nan_to_num(F / self.scale, nan=0.0)

    def _forward(self, m, X):
        z = self.a * m + X @ self.w
        if self.hidden:
            t1, t2 = np.tanh(X @ self.W.T + self.b), np.tanh(-X @ self.W.T + self.b)
            z = z + (t1 - t2) @ self.v
            return z, t1, t2
        return z, None, None

    def fit(self, p, F, y, weight, steps=1500, lr=0.03):
        rms = np.sqrt(np.nanmean(F ** 2, axis=0))
        self.scale = np.where(np.isfinite(rms) & (rms > 0), rms, 1.0)
        m, X = logit(p), self._prep(F)
        wt = weight / weight.sum()
        params = (["a"] if self.fit_market else []) + ["w"] + (["W", "b", "v"] if self.hidden else [])
        mom = {k: np.zeros_like(np.asarray(getattr(self, k), float)) for k in params}
        vel = {k: np.zeros_like(mom[k]) for k in params}
        for step in range(1, steps + 1):
            z, t1, t2 = self._forward(m, X)
            g = wt * (sigmoid(z) - y)                    # d loss / d z
            grads = dict(a=g @ m, w=X.T @ g + 2 * self.decay * self.w)
            if self.hidden:
                s1, s2 = 1 - t1 ** 2, 1 - t2 ** 2
                gv = (t1 - t2).T @ g + 2 * self.decay * self.v
                gh = g[:, None] * self.v[None, :]        # n x H
                grads["W"] = (gh * (s1 + s2)).T @ X + 2 * self.decay * self.W
                grads["b"] = (gh * (s1 - s2)).sum(0)
                grads["v"] = gv
            for k in params:                             # Adam
                mom[k] = 0.9 * mom[k] + 0.1 * grads[k]
                vel[k] = 0.999 * vel[k] + 0.001 * grads[k] ** 2
                step_k = lr * (mom[k] / (1 - 0.9 ** step)) / (np.sqrt(vel[k] / (1 - 0.999 ** step)) + 1e-8)
                setattr(self, k, getattr(self, k) - step_k)
        return self

    def predict(self, p, F):
        return sigmoid(self._forward(logit(p), self._prep(F))[0])

    def to_dict(self):
        return dict(features=list(FEATURES), scale=self.scale.tolist(), market_weight=float(self.a),
                    weights=self.w.tolist(), hidden=self.hidden, W=self.W.tolist(),
                    b=self.b.tolist(), v=self.v.tolist(), decay=self.decay)

    @classmethod
    def from_dict(cls, d):
        if list(d["features"]) != list(FEATURES):
            raise ValueError("the saved model uses different features - rerun train_model.py")
        m = cls(len(FEATURES), hidden=d["hidden"], decay=d["decay"])
        m.a, m.scale, m.w = d["market_weight"], np.array(d["scale"]), np.array(d["weights"])
        if d["hidden"]:
            m.W, m.b, m.v = np.array(d["W"]), np.array(d["b"]), np.array(d["v"])
        return m


def load_model(path=OUT / "model.json"):
    """The model train_model.py saved, and its JSON (training date, matches, ...)."""
    if not Path(path).exists():
        sys.exit(f"No model at {path} - run build_dataset.py and train_model.py first")
    d = json.loads(Path(path).read_text())
    return WinModel.from_dict(d), d


class MarketSlope(WinModel):
    """The market recalibrated on these matches: sigmoid(a * market_logit). A slope below 1 means
    leaders won less often than their price said (comebacks over-represented in the videos)."""

    def __init__(self, *_, **__):
        super().__init__(len(FEATURES), hidden=0, decay=0.0, fit_market=True)

    def fit(self, p, F, y, weight, **kw):
        return super().fit(p, np.zeros_like(F), y, weight, **kw)

    def predict(self, p, F):
        return sigmoid(self.a * logit(p))


# ---------------------------------------------------------------- evaluation

def folds(matches, k):
    """Split match ids into k groups (each match whole in one group)."""
    ids = np.array(sorted(set(matches)))
    rng.shuffle(ids)
    return [ids[i::k] for i in range(min(k, len(ids)))]


def weighted_logloss(p, y, w):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(np.sum(w * -(y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w))


def pick_decay(d, idx, hidden, fit_market):
    """Weight decay with the best inner cross-validated log loss on the training matches."""
    inner = folds(d["match"][idx], 4)
    if len(inner) < 3:
        return 0.1
    scores = []
    for decay in DECAYS:
        pred = np.full(len(idx), np.nan)
        for hold in inner:
            te = np.isin(d["match"][idx], hold)
            tr = idx[~te]
            mdl = WinModel(d["F"].shape[1], hidden, decay, fit_market=fit_market)
            mdl.fit(d["p"][tr], d["F"][tr], d["y"][tr], d["w"][tr])
            pred[te] = mdl.predict(d["p"][idx][te], d["F"][idx][te])
        scores.append(weighted_logloss(pred, d["y"][idx], d["w"][idx]))
    return DECAYS[int(np.argmin(scores))]


def cross_validate(d, hidden, fit_market):
    """Out-of-match predictions: market recalibrated (diagnostic) and market + motion."""
    n_matches = len(set(d["match"]))
    outer = folds(d["match"], n_matches if n_matches <= 20 else 10)
    pm, pf, decays = np.full(len(d["y"]), np.nan), np.full(len(d["y"]), np.nan), []
    for hold in outer:
        te = np.isin(d["match"], hold)
        tr = np.flatnonzero(~te)
        decay = pick_decay(d, tr, hidden, fit_market)
        decays.append(decay)
        args = (d["p"][tr], d["F"][tr], d["y"][tr], d["w"][tr])
        pm[te] = MarketSlope().fit(*args).predict(d["p"][te], d["F"][te])
        mdl = WinModel(d["F"].shape[1], hidden, decay, fit_market=fit_market).fit(*args)
        pf[te] = mdl.predict(d["p"][te], d["F"][te])
    return pm, pf, decays


def per_match(values, d):
    """Match-weighted mean of per-row values, per match."""
    ids = np.array(sorted(set(d["match"])))
    return ids, np.array([np.average(values[d["match"] == m], weights=d["w"][d["match"] == m]) for m in ids])


def boot_ci(per_match_values, stat=np.mean):
    x = np.asarray(per_match_values)
    reps = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(BOOT)]
    return np.percentile(reps, [5, 95])


def kalshi_fee(price):
    return 0.07 * price * (1 - price)


def paper_trades(prob, d):
    """One contract per checkpoint when the model sees EDGE or more over the ask."""
    pnl, matches = [], []
    for i in range(len(prob)):
        for side, ask, win in (("A", d["a_ask"][i], d["y"][i]), ("B", d["b_ask"][i], 1 - d["y"][i])):
            p_side = prob[i] if side == "A" else 1 - prob[i]
            if np.isfinite(ask) and 0 < ask < 1 and p_side - ask >= EDGE:
                pnl.append(win - ask - kalshi_fee(ask))
                matches.append(d["match"][i])
    return np.array(pnl), np.array(matches)


def report(d, pm, pf, decays, hidden, fit_market):
    lines = []
    say = lines.append
    n_matches = len(set(d["match"]))
    say(f"Training data: {n_matches} matches, {len(d['y'])} checkpoints (one per game)")
    say(f"Model: {'one sigmoid neuron (logistic regression)' if not hidden else f'{hidden} hidden tanh units'}"
        f" on top of the market price; weight decay chosen per fold: "
        f"{', '.join(str(x) for x in sorted(set(decays)))}")
    if n_matches < 40:
        say(f"Caution: {n_matches} matches is very few - each match is one win/loss outcome, so these numbers "
            "are noisy. They firm up as more matches are tracked.")
    say("")

    raw = d["p"]
    base = pm if fit_market else raw
    slope = MarketSlope().fit(d["p"], d["F"], d["y"], d["w"]).a
    say(f"How well the market itself did on these matches: recalibration slope {slope:.2f} "
        f"(1 = prices were right on average; below 1 = leaders lost more often than priced)")
    say("")
    say("Who wins (lower is better; every match weighted equally)")
    say(f"  {'':30s} {'log loss':>9s} {'Brier':>7s}")
    rows = [("market price", raw), ("market recalibrated here", pm), ("market + motion", pf)]
    for name, p in rows:
        say(f"  {name:30s} {weighted_logloss(p, d['y'], d['w']):9.4f} "
            f"{np.sum(d['w'] * (p - d['y']) ** 2) / np.sum(d['w']):7.4f}")
    ll = lambda p: -(d["y"] * np.log(np.clip(p, 1e-4, 1)) + (1 - d["y"]) * np.log(np.clip(1 - p, 1e-4, 1)))
    ids, diff = per_match(ll(pf) - ll(base), d)
    lo, hi = boot_ci(diff)
    better = (diff < 0).sum()
    say(f"  motion vs {'recalibrated ' if fit_market else ''}market: {np.mean(diff):+.4f} log loss per match "
        f"(90% range {lo:+.4f} to {hi:+.4f}; negative = motion helps); better in {better} of {len(ids)} matches")
    say("")

    edge, move = pf - raw, d["p_next"] - raw
    ok = np.isfinite(edge) & np.isfinite(move)
    say("Does the model see price moves coming? (its disagreement with the market vs the price 3 games later)")
    if ok.sum() > 10:
        c = np.corrcoef(edge[ok], move[ok])[0, 1]
        idsm = np.array(sorted(set(d["match"][ok])))
        reps = []
        for _ in range(BOOT):
            pick = idsm[rng.integers(0, len(idsm), len(idsm))]
            sel = np.concatenate([np.flatnonzero(ok & (d["match"] == m)) for m in pick])
            if np.std(edge[sel]) > 0 and np.std(move[sel]) > 0:
                reps.append(np.corrcoef(edge[sel], move[sel])[0, 1])
        lo, hi = np.percentile(reps, [5, 95])
        say(f"  correlation {c:+.3f} (90% range {lo:+.3f} to {hi:+.3f}); positive = it anticipates the market")
    say("")

    pnl, tm = paper_trades(pf, d)
    say(f"Paper trading (buy at the ask when the model is {EDGE * 100:.0f}c+ above it, Kalshi fee, hold to the end)")
    if len(pnl):
        mids = np.array(sorted(set(tm)))
        per = np.array([pnl[tm == m].sum() for m in mids])
        lo, hi = boot_ci(per, np.sum)
        say(f"  {len(pnl)} trades in {len(mids)} matches; average {pnl.mean() * 100:+.1f}c per contract; "
            f"total {pnl.sum():+.2f} $ at 1 contract per trade (90% range {lo:+.2f} to {hi:+.2f})")
    else:
        say("  no trades (the model never disagreed with the market by that much)")
    return lines


def describe_weights(model):
    lines = ["Fitted on all matches - effect on the log-odds of A winning, per typical-size "
             "difference in each feature (A minus B):",
             f"  {'market logit':16s} x {model.a:.3f}{'' if model.fit_market else ' (fixed)'}"]
    for name, w in sorted(zip(FEATURES, model.w), key=lambda t: -abs(t[1])):
        lines.append(f"  {name:16s} {w:+.3f}   ({FEATURES[name]})")
    if model.hidden:
        lines.append(f"  (+ {model.hidden} hidden units; their weights are in model.json)")
    return lines


def main():
    ap = argparse.ArgumentParser(description="Train and evaluate the win model on model_data/checkpoints.csv")
    ap.add_argument("--hidden", type=int, default=0, help="hidden tanh units (default 0: one sigmoid neuron)")
    ap.add_argument("--fit-market", action="store_true",
                    help="learn the market's weight too instead of fixing it at 1")
    ap.add_argument("--data", type=Path, default=OUT / "checkpoints.csv")
    args = ap.parse_args()

    d = load(args.data)
    if len(set(d["match"])) < 4:
        sys.exit("Need at least 4 usable matches to cross-validate; track more matches first.")
    pm, pf, decays = cross_validate(d, args.hidden, args.fit_market)
    lines = report(d, pm, pf, decays, args.hidden, args.fit_market)

    decay = pick_decay(d, np.arange(len(d["y"])), args.hidden, args.fit_market)
    model = WinModel(d["F"].shape[1], args.hidden, decay, fit_market=args.fit_market)
    model.fit(d["p"], d["F"], d["y"], d["w"])
    lines += [""] + describe_weights(model)
    text = "\n".join(lines)
    print(text)

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    (OUT / "report.txt").write_text(f"train_model.py, {stamp}\n\n{text}\n")
    json.dump(dict(model.to_dict(), trained=stamp, matches=len(set(d["match"])), checkpoints=len(d["y"])),
              open(OUT / "model.json", "w"), indent=1)
    print(f"\nSaved {OUT / 'model.json'} and {OUT / 'report.txt'}")


if __name__ == "__main__":
    main()
