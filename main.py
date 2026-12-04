#!/usr/bin/env python3
"""Undervisited Radar: rank the eligible Roblox games most likely to pass
100,000 visits within 30 days of the snapshot.

A real breakout grows smoothly and exponentially in its daily visits, while
a one-day spike or a step jump to a plateau fades. So fit a log-linear trend
on the NONZERO days only, shrink the slope by the fit quality, project 30
days of decaying growth from the recent level, calibrate to a breakout
probability, answer [] when the platform drifts down hard (a no-breakout
week), and pick the count that maximises the expected checker score.
See DESIGN.md for the formulas and the practice calibration.
"""
import json
import math
import os
import random
import sys

W = [1.0 / math.log2(i + 2) for i in range(10)]
D = [0.0]
for w in W:
    D.append(D[-1] + w)


def nz_fit(d):
    """Log-linear fit of log(y+1) over the nonzero days, plus recent level,
    recent trend and the share of rising consecutive nonzero days."""
    idx = [i for i, y in enumerate(d) if y > 0]
    val = [d[i] for i in idx]
    k = len(idx)
    if k == 0:
        return 0.0, 1.0, 0, 0.0, 0.0, 0.5
    ys = [math.log(y + 1) for y in val]
    xm = sum(idx) / k
    ym = sum(ys) / k
    num = sum((x - xm) * (y - ym) for x, y in zip(idx, ys))
    den = sum((x - xm) ** 2 for x in idx)
    b = num / den if den > 0 else 0.0
    s = 0.0
    if k > 2:
        s = math.sqrt(sum((y - (ym + b * (x - xm))) ** 2 for x, y in zip(idx, ys)) / k)
    m = min(3, k)
    L = sum(val[k - m:]) / m
    rt = ((math.log(val[-1] + 1) - math.log(val[-3] + 1))
          / max(1, idx[-1] - idx[-3])) if k >= 3 else b
    ups = sum(1 for i in range(1, k) if val[i] > val[i - 1])
    upf = ups / (k - 1) if k > 1 else 0.5
    return b, s, k, L, rt, upf


def phys_score(g):
    """Projected log(tot30 / need): smooth-growth projection, see DESIGN.md."""
    b, s, k, L, rt, upf = nz_fit(g["daily_visits"])
    b = b * max(0.0, 1.0 - s)
    if k < 4:
        b *= 0.3
    b = max(-0.02, min(0.22, b))
    S = 0.0
    cur = 1.0
    for t in range(1, 31):
        cur *= math.exp(b * 0.97 ** t)
        S += cur
    need = 100000 - g["visits"]
    fav = g["favorites"] / max(1, g["visits"])
    return (math.log(L + 1) + math.log(S) - math.log(need)
            + 3.0 * fav + 0.05 * (g["avg_session_min"] / 10.0)
            - 2.0 * max(0.0, -rt) + 0.5 * (upf - 0.5))


def platform_drift(games):
    """Last-day over first-day daily visits of established games
    (visits >= 25,000). No-breakout weeks drift down hard (~0.81);
    quiet weeks stay ~0.93 and up."""
    d0 = d1 = n = 0
    for g in games:
        dv = g["daily_visits"]
        if g["visits"] < 25000 or not dv:
            continue
        d0 += dv[0]
        d1 += dv[-1]
        n += 1
    if n == 0 or d0 <= 0:
        return 1.0
    return d1 / d0


def choose_k(ps):
    """Pick count k in 0..10 maximising the expected checker score, by
    Monte Carlo over the calibrated breakout probabilities (fixed seed,
    so two runs write byte-identical answers)."""
    p = sorted(ps, reverse=True)
    n = len(p)
    rng = random.Random(0x9E3779B9)
    sims = 1000
    tot = [0.0] * 11
    for _ in range(sims):
        B = 0
        pref = [0.0] * 11
        for j in range(n):
            if rng.random() < p[j]:
                B += 1
                if j < 10:
                    for k in range(j + 1, 11):
                        pref[k] += W[j]
        tot[0] += 1.0 if B == 0 else 0.0
        for k in range(1, 11):
            tot[k] += pref[k] / D[max(k, min(B, 10))]
    best = 0
    for k in range(1, 11):
        if tot[k] > tot[best]:
            best = k
    return best


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_file = sys.argv[1] if len(sys.argv) > 1 else None
    if in_file is None:
        files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not files:
            raise SystemExit("no .in file under " + in_dir)
        in_file = os.path.join(in_dir, files[0])
    cid = os.path.basename(in_file)[:-3]  # strip ".in"
    with open(in_file, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    games = snap.get("games", [])

    picks = []
    if platform_drift(games) >= 0.88:
        scored = []
        for g in games:
            if g["visits"] >= 25000:
                continue
            p = 1.0 / (1.0 + math.exp(-(-1.75 + 1.31 * phys_score(g))))
            scored.append((g["id"], p))
        scored.sort(key=lambda t: (-t[1], str(t[0])))
        k = choose_k([p for _, p in scored])
        picks = [gid for gid, _ in scored[:k]]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, cid + ".out"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(picks))


if __name__ == "__main__":
    main()
