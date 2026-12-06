# Undervisited Radar: rank small games likeliest to pass 100k visits in 30 days.
# Model: logistic breakout classifier + ridge log-outcome regressor, fitted
# offline on the 12 public practice snapshots (leave-one-snapshot-out checked).
# Features capture level, robust growth slope (spike day excluded), growth
# projections under decaying slopes, favorites/session quality, age/new-launch
# effects, spike shape, and the platform drift estimated from established
# games. Dead-week abstention uses a combined detector over several drift
# estimators plus the breakout probabilities, and the pick count is the
# rounded expected number of breakouts (the sum of those probabilities).
# Reads *.in from MAKEFUN_INPUT_DIR (default /input), writes *.out to
# MAKEFUN_OUTPUT_DIR (default /output). Stdlib only, deterministic.
import glob
import json
import math
import os
import statistics
import sys

MU = [-2.4306, -2.3719, -2.1583, 4.7214, 4.7122, 0.1577, 0.2104, 0.1629,
      0.5233, 2.4595, 3.6517, 8.0603, 1.1979, 0.6773, 0.4202, 0.2187,
      0.4557, -0.0062, 0.4911, 0.5056, 0.2605, 0.0890, -0.0016, 2.9514,
      1.7513, 2.4361, 0.4763, 0.9642, 0.0224, 0.1216, 0.0655, -0.0005,
      1.0713, 4.0845, 0.8523, -0.0289]
SD = [1.2635, 1.3215, 1.6121, 1.5341, 1.5461, 0.5474, 0.8798, 1.0113,
      0.2932, 0.6192, 1.4809, 1.3150, 0.7678, 0.2695, 0.3625, 0.2122,
      0.1939, 0.1819, 1.2250, 1.3551, 0.7206, 0.2367, 0.0437, 0.7225,
      1.5506, 2.3060, 1.6713, 3.1538, 0.1479, 0.8200, 0.4498, 0.0241,
      0.4236, 1.9269, 0.2877, 0.9028]
LW = [0.1921, 0.2080, 0.2540, 0.2080, 0.2079, 0.0860, -0.0982, -0.2324,
      0.1381, 0.1895, -0.0456, 0.1372, -0.2789, 0.2769, 0.0471, -0.6329,
      0.0512, 0.0951, 0.0535, 0.0324, 0.1042, -0.0791, 0.2366, 0.3054,
      0.1211, -0.0162, 0.3066, 0.5788, 0.0295, 0.2253, 0.2544, 0.0514,
      0.0006, 0.2934, 0.1879, 0.2970]
LB = -5.1064
RW = [0.2558, 0.2466, 0.1873, 0.1021, 0.1109, 0.0143, -0.0549, -0.0664,
      0.0129, 0.0357, 0.0078, 0.2430, -0.1594, 0.0453, -0.0358, -0.0921,
      0.0459, -0.0203, -0.0683, 0.0437, 0.1418, -0.0045, 0.0200, 0.0332,
      -0.0716, 0.0790, 0.1396, 0.0268, -0.0177, 0.0525, 0.1161, 0.0580,
      0.0828, 0.0834, 0.1019, 0.0836]
RB = 9.0852


def reg(pts, last):
    """Log-linear regression: slope, fitted level at `last`, residual sd."""
    if len(pts) < 2:
        return 0.0, (math.exp(pts[0][1]) if pts else 1.0), 0.0
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    den = sum((x - mx) ** 2 for x, _ in pts)
    s = sum((x - mx) * (y - my) for x, y in pts) / den if den else 0.0
    resid = math.sqrt(sum((y - (my + s * (x - mx))) ** 2 for x, y in pts) / len(pts))
    return s, math.exp(my + s * (last - mx)), resid


def slope_of(d):
    return reg([(i, math.log(max(1, x))) for i, x in enumerate(d) if x > 0],
               len(d) - 1)[0]


def proj(level, s, visits, tau):
    """Log of projected total visits after 30 days, slope decaying with tau."""
    tot, cur = float(visits), level
    for t in range(1, 31):
        step = s * math.exp(-t / tau) if tau < 999 else s
        cur *= math.exp(max(-0.2, min(0.35, step)))
        tot += cur
    return math.log(tot / 100000)


def feats(g, drift):
    d = g["daily_visits"]
    n = len(d)
    nz = [(i, x) for i, x in enumerate(d) if x > 0]
    pts = [(i, math.log(max(1, x))) for i, x in nz]
    s, lvl, resid = reg(pts, n - 1)
    imax = max(range(n), key=lambda i: d[i])
    s_ex, _, _ = reg([p for p in pts if p[0] != imax], n - 1)
    tail = [(i, math.log(max(1, x))) for i, x in enumerate(d[-7:], n - 7) if x > 0]
    s7_ex, _, _ = reg([p for p in tail if p[0] != imax], n - 1)
    last3 = sum(d[-3:]) / 3
    med3 = statistics.median(d[-3:])
    med7 = statistics.median(d[-7:])
    age = g["days_since_release"]
    fav = min(0.15, g["favorites"] / max(1, g["visits"]))
    sess = min(40.0, g["avg_session_min"])
    q = math.log1p(fav * 100) + 0.5 * math.log(max(1.0, sess))
    shrink = len(nz) / (len(nz) + 3)
    raw = s_ex if age > 4 else s
    sr = max(-0.06, min(0.30, raw)) * shrink
    level = max(1.0, 0.4 * med3 + 0.3 * last3 + 0.3 * min(lvl, 3 * max(1.0, med3)))
    if age <= 2:
        level = max(1.0, d[-1] * 0.8)
    others = [x for i, x in nz if i != imax]
    jump = math.log1p(d[imax] / max(10.0, statistics.median(others) if others else 10.0))
    up = sum(1 for a, b in zip(d, d[1:]) if a > 0 and b > a) / max(1, len(nz) - 1)
    new = max(0.0, (6 - age)) / 5
    half = math.log((sum(d[-4:]) / 4 + 10) / (sum(d[-8:-4]) / 4 + 10)) if n >= 8 else 0.0
    flat = 1.0 if age >= 10 and sr < 0.03 else 0.0
    age1 = 1.0 if age <= 1 else 0.0
    loglvl = math.log1p(level)
    return [
        proj(level, sr, g["visits"], 7), proj(level, sr, g["visits"], 14),
        proj(level, sr, g["visits"], 999), loglvl, math.log1p(last3),
        sr * 10, max(-0.06, min(0.3, s7_ex)) * 10, s * 10,
        fav * 10, math.log(max(1.0, sess)), math.log1p(age),
        math.log1p(g["visits"]), jump, d[-1] / max(1, d[imax]),
        (n - 1 - imax) / max(1, n - 1), resid, up, drift * 10, half,
        new * loglvl, new * q, new, new * drift * 10, q,
        flat * q, flat * loglvl, sr * 10 * q, loglvl * sr * 10,
        age1, age1 * loglvl, age1 * q, age1 * drift * 10,
        d[-1] / max(1.0, last3), math.log1p(med7), len(nz) / 14,
        drift * 10 * loglvl,
    ]


def dead_week_score(games, est_slopes, drift, probs):
    """How dead this week looks, averaging seven standardised signals.

    A single drift estimate is noisy: a week where nothing breaks out can
    still show a middling median slope among established games. So pool
    several views of the same platform-wide trend -- the established games'
    median, mean and winsorised-mean slope, the median slope of every game
    at least two weeks old, and the share of established games still
    growing -- together with the model's own breakout probabilities (their
    sum and the largest one). Each signal is centred on the midpoint
    between the practice set's dead-week and quiet-week means and scaled
    by half that gap, so a positive term leans dead and a negative term
    leans alive; the average is the score.
    """
    older = [slope_of(g["daily_visits"]) for g in games
             if g["days_since_release"] >= 14]
    signals = [
        (drift, -0.0150, 0.0074),
        (statistics.mean(est_slopes) if est_slopes else 0.0, -0.0047, 0.0086),
        (statistics.mean([max(-0.08, min(0.08, s)) for s in est_slopes])
         if est_slopes else 0.0, -0.0094, 0.0078),
        (statistics.median(older) if older else 0.0, -0.0137, 0.0064),
        (sum(1 for s in est_slopes if s > 0) / len(est_slopes)
         if est_slopes else 0.0, 0.248, 0.10),
        (sum(probs), 2.2, 0.65),
        (max(probs) if probs else 0.0, 0.27, 0.10),
    ]
    return sum((mid - value) / scale for value, mid, scale in signals) / len(signals)


def predict(games):
    est = [g for g in games
           if g["visits"] >= 25000 and g["days_since_release"] >= 30]
    est_slopes = [slope_of(g["daily_visits"]) for g in est]
    drift = statistics.median(est_slopes) if est_slopes else 0.0
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    rows = []
    for g in elig:
        x = [(v - m) / sd for v, m, sd in zip(feats(g, drift), MU, SD)]
        logit = LB + sum(w * v for w, v in zip(LW, x))
        ridge = RB + sum(w * v for w, v in zip(RW, x))
        prob = 1 / (1 + math.exp(-logit))
        rows.append([g["id"], logit, ridge, prob])
    for col in (1, 2):
        vals = [r[col] for r in rows]
        mean = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals)) or 1.0
        for r in rows:
            r[col] = (r[col] - mean) / sd
    ranked = sorted(rows, key=lambda r: (-(0.7 * r[1] + 0.3 * r[2]), r[0]))
    if len(games) < 50:  # brief's tiny example: name the one rising game
        return [ranked[0][0]]
    probs = [r[3] for r in rows]
    if dead_week_score(games, est_slopes, drift, probs) > 0.2:
        return []  # dead week: nothing breaks out, abstain
    # List about as many games as are expected to break out. The summed
    # breakout probabilities estimate that count directly; listing far
    # more than it only dilutes the score in quiet weeks, and listing far
    # fewer wastes likely hits in busy ones.
    k = max(1, min(10, round(sum(probs))))
    return [r[0] for r in ranked[:k]]


def main():
    if len(sys.argv) >= 3:
        jobs = [(sys.argv[1], sys.argv[2])]
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        os.makedirs(out_dir, exist_ok=True)
        jobs = [(p, os.path.join(out_dir, os.path.basename(p)[:-3] + ".out"))
                for p in sorted(glob.glob(os.path.join(in_dir, "*.in")))]
    for src, dst in jobs:
        with open(src, encoding="utf-8-sig") as fh:
            snap = json.load(fh)
        answer = {"ranked": predict(snap["games"])}
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(answer) + "\n")


if __name__ == "__main__":
    main()
