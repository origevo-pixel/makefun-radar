"""Undervisited Radar: rank the games most likely to break out.

Reads every snapshot in /input/<id>.in and writes /output/<id>.out with
a ranked shortlist (at most 10 ids) of eligible games (visits < 25,000)
expected to reach 100,000 total visits within 30 days. The model is an
equal-weight ensemble of a logistic regression and a gradient-boosted
tree ensemble, both fitted on the 12 public practice snapshots.
Pure standard library, deterministic.
"""

import json
import math
import os
import statistics
import sys

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"

ELIGIBLE_VISITS = 25_000
TARGET_VISITS = 100_000
MAX_PICKS = 10

# Fitted logistic model (trained on the 12 practice snapshots). Feature
# order follows feature_vector(); first weight is the intercept, and
# MU / SD standardise features 1..29.
WEIGHTS = [
    -4.3421, -0.0711, 0.2848, 1.1179, -1.2589, 0.3816, 0.3935, -0.5137, 0.5661, 0.5692, 0.1565, 0.4174, -0.4078, 0.8042, 0.3789,
    0.1828, -0.2188, -0.3262, 0.3703, 0.0842, -0.129, 1.0315, 0.4333, 0.5087, 0.0915, 0.4836, 0.6396, -0.3701, -0.7306, -0.1377,
]
MU = [
    4.6818, 0.1629, 4.6921, 0.8127, 1.0493, 1.3899, 1.7356, 0.1437, 0.8011, 0.1506, 0.2059, 0.1566, 1.0381, 0.986, 1.3075,
    8.2254, 8.0594, 0.2384, 0.8523, -3.364, -3.3491, 0.2346, -0.3263, 0.1559, 0.4669, 0.7594, 3.5728, 0.0023, -0.007,
]
SD = [
    1.5892, 1.0113, 1.577, 1.4171, 0.5969, 0.7748, 1.6858, 0.3507, 2.0027, 0.4364, 0.1832, 0.6877, 0.228, 0.677, 0.894,
    39.222, 1.3163, 0.4344, 0.2877, 1.6219, 1.6449, 1.1044, 0.89, 1.5212, 0.1813, 0.2406, 1.5817, 0.6664, 1.0818,
]

# Fitted decision rules: below NONE_DRIFT nothing can break out;
# QUIET_DRIFT / NORMAL_DRIFT split quiet, normal and viral weeks,
# which cap the pick count differently.
NONE_DRIFT = 0.86
QUIET_DRIFT = 0.97
NORMAL_DRIFT = 1.15
PICK_THRESHOLD = 0.25  # minimum model probability for a pick
CAP_QUIET = 6
CAP_NORMAL = 8
CAP_VIRAL = 10
FALLBACK_PROB = 0.15  # else take the single best game if at least this likely


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _log_slope(points):
    """Least-squares slope/intercept of log(value) over day index."""
    xs = [i for i, _ in points]
    ys = [math.log(v) for _, v in points]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    var = sum((x - mx) ** 2 for x in xs)
    if var <= 1e-9:
        return 0.0, my
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var
    return slope, my - slope * mx


def platform_drift(games):
    """Median per-game ratio of last-3-days to first-3-days daily visits.
    Established games count too: week kind is a platform property."""
    ratios = []
    for game in games:
        daily = game.get("daily_visits") or []
        if len(daily) < 3:
            continue
        first = sum(daily[:3]) / 3.0
        if first * 3 >= 20:  # same >=20/day screen used when fitting
            ratios.append(sum(daily[-3:]) / 3.0 / first)
    return statistics.median(ratios) if ratios else 1.0


def raw_features(game):
    """One game's trajectory/quality features as a tuple, or None."""
    daily = game.get("daily_visits") or []
    n = len(daily)
    nonzero = [(i, v) for i, v in enumerate(daily) if v > 0]
    if not nonzero:
        return None

    # Unweighted log-linear fit over the days the game actually had visits.
    if len(nonzero) > 1:
        slope, intercept = _log_slope(nonzero)
    else:
        slope = 0.0
        intercept = math.log(nonzero[0][1])
    fit_last = math.exp(intercept + slope * (n - 1))

    ratio7 = math.log(
        (sum(daily[-7:]) / 7.0 + 5.0) / (sum(daily[:7]) / 7.0 + 5.0)
    )

    recent = sum(daily[-3:]) / 3.0
    prev3 = sum(daily[-6:-3]) / 3.0 if n >= 6 else recent
    r3 = (recent + 5.0) / (prev3 + 5.0)

    # One-day spike: last day huge compared with the game's own typical day.
    med_prev = (
        statistics.median([v for _, v in nonzero[:-1]])
        if len(nonzero) > 1
        else nonzero[0][1]
    )
    spike = max(daily[-1] / max(med_prev, 1.0), 0.05)

    # Slope over the nonzero days inside the last 7 calendar days.
    win7 = [(i, v) for i, v in nonzero if i >= n - 7]
    slope7 = _log_slope(win7)[0] if len(win7) > 1 else 0.0

    # Growth consistency: share of adjacent visited day pairs that went up.
    pairs = [
        (daily[i - 1], daily[i]) for i in range(1, n)
        if daily[i] > 0 and daily[i - 1] > 0
    ]
    consist = sum(1 for a, b in pairs if b > a) / len(pairs) if pairs else 0.5

    # Stability of the recent level: weakest of the last 3 days vs mean.
    stab = (min(daily[-3:]) / recent) if recent > 0 else 0.0

    total14 = sum(daily)
    visits = game.get("visits") or 0
    return (
        slope, fit_last, ratio7, recent, daily[-1], r3, spike,
        (max(daily) / total14) if total14 else 0.0,
        (game.get("favorites") or 0) / visits if visits else 0.0,
        game.get("avg_session_min") or 0.0,
        visits, len(nonzero), slope7, consist, stab,
        math.log(game.get("days_since_release") or 99),
    )


def feature_vector(f, drift):
    """The 30-number vector the models were fitted on."""
    (slope, fit_last, ratio7, recent, last, r3, spike, maxshare,
     favshare, sess, visits, nz, slope7, consist, stab, log_dsr) = f
    launch = 1.0 if nz <= 5 else 0.0
    log_recent = math.log(max(recent, 1.0))
    required = (TARGET_VISITS - visits) / 30.0  # daily avg still needed
    fav20 = favshare * 20.0
    slope10 = slope * 10.0
    log_last = math.log(max(last, 1.0) / required)
    return [
        1.0, log_recent, slope10, math.log(max(fit_last, 1.0)), ratio7,
        fav20, sess / 10.0, favshare * sess * 2.0, launch,
        launch * log_recent, launch * favshare * 20.0, maxshare,
        math.log(spike), drift, fav20 * log_recent / 5.0,
        sess / 10.0 * log_recent / 5.0, r3 - 1.0, math.log(max(visits, 1)),
        max(0.0, slope) * log_recent, min(nz, 14) / 14.0,
        math.log(max(recent, 1.0) / required), log_last, slope10 * drift,
        launch * log_last, slope7 * 10.0, consist, stab, log_dsr,
        launch * slope7 * 10.0, (slope7 - slope) * 10.0,
    ]


def breakout_probability(vector):
    z = WEIGHTS[0]
    for w, value, mu, sd in zip(WEIGHTS[1:], vector[1:], MU, SD):
        z += w * (value - mu) / sd
    return _sigmoid(z)


# Gradient-boosted trees (fitted on the same snapshots), stored in
# weights.txt as plain text: first line "init lr", then one tree per
# line in pre-order — an internal node is "feature:threshold", a leaf
# its value in hundredths (-103 means -1.03); feature indexes the
# feature vector without its leading 1.0. Raw score = init + lr *
# (sum of reached leaf values). Unreadable file: logistic alone.
def _parse_node(tokens, pos):
    token = tokens[pos]
    if ":" in token:
        feature, threshold = token.split(":", 1)
        left, pos = _parse_node(tokens, pos + 1)
        right, pos = _parse_node(tokens, pos)
        return [int(feature), float(threshold), left, right], pos
    return [int(token) / 100.0], pos + 1


def _load_gbm():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "weights.txt")
    try:
        with open(path, encoding="utf-8") as fh:
            lines = [ln.split() for ln in fh if ln.strip()]
        init, lr = float(lines[0][0]), float(lines[0][1])
        trees = [_parse_node(tokens, 0)[0] for tokens in lines[1:]]
        return init, lr, trees
    except Exception:
        return None


GBM = _load_gbm()


def gbm_probability(vector):
    if GBM is None:
        return breakout_probability(vector)
    init, lr, trees = GBM
    values = vector[1:]
    raw = init
    for tree in trees:
        node = tree
        while len(node) == 4:
            feature, threshold, left, right = node
            node = left if values[feature] <= threshold else right
        raw += lr * node[0]
    return _sigmoid(raw)


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)

    # Week-kind gate: on a very weak platform nothing breaks out — any
    # pick scores 0 while an empty list scores 1.
    if drift < NONE_DRIFT:
        return []

    scored = []
    for game in games:
        visits = game.get("visits") or 0
        if visits >= ELIGIBLE_VISITS:
            continue
        feats = raw_features(game)
        if feats is None:
            continue
        vec = feature_vector(feats, drift)
        # Equal-weight average of the logistic and GBM probabilities.
        prob = 0.5 * breakout_probability(vec) + 0.5 * gbm_probability(vec)
        scored.append((prob, game["id"]))
    # Deterministic order: probability desc, then id asc for exact ties.
    scored.sort(key=lambda item: (-item[0], item[1]))

    cap = CAP_QUIET if drift < QUIET_DRIFT else (
        CAP_NORMAL if drift < NORMAL_DRIFT else CAP_VIRAL
    )
    picks = [gid for prob, gid in scored if prob >= PICK_THRESHOLD][:cap]
    if not picks and scored and scored[0][0] >= FALLBACK_PROB:
        picks = [scored[0][1]]
    return picks[:MAX_PICKS]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not os.path.isdir(INPUT_DIR):
        return 0
    for name in sorted(os.listdir(INPUT_DIR)):
        if name.endswith(".in"):
            with open(os.path.join(INPUT_DIR, name), encoding="utf-8") as fh:
                picks = rank_snapshot(json.load(fh))
            out = os.path.join(OUTPUT_DIR, name[:-3] + ".out")
            with open(out, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
