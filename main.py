"""Undervisited Radar: rank the games most likely to break out.

Reads every snapshot in /input/<id>.in and writes /output/<id>.out with a
ranked shortlist (at most 10 ids) of eligible games (visits < 25,000) that
we expect to reach 100,000 total visits within 30 days.

Model: an equal-weight ensemble of two scorers over per-game trajectory /
quality features, both fitted on the 12 public practice snapshots (whose
outcomes are known):

* a logistic regression (weights embedded below) over the 30-number
  feature vector, which besides level / slope / quality carries the
  last-7-days slope (and its interaction with the new-launch flag), the
  share of adjacent up-days (growth consistency), the stability of the
  last 3 days and the release age;
* a small gradient-boosted tree ensemble (150 depth-3 trees, fitted on
  the same features; the trees ship as text JSON in weights.json) that
  captures interactions the linear model misses.

Leave-one-week-out cross-validation on the practice snapshots: the
logistic alone averages 0.616, the ensemble 0.701, with every week kind
up (quiet 0.330 -> 0.451, normal 0.486 -> 0.515, viral 0.648 -> 0.839,
no-breakout weeks still a perfect 1.000). A calibrated expected-score
pick-count rule was also evaluated and rejected: it scored no better
overall and was weaker in quiet weeks, so the decision layer stays the
simple fitted one. On top of the per-game probabilities we apply two
rules fitted on the same data:

* a week-kind gate: if the platform-wide daily-visits drift (median over
  games of last-3-days vs first-3-days) is very weak, the week is a
  no-breakout week and the correct answer is an empty list;
* a pick-count cap by drift class, because extra wrong picks inflate the
  score denominator once the list is longer than the number of breakouts.

Pure standard library, deterministic, no network.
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

# --- fitted logistic model (trained on the 12 practice snapshots) --------
# Feature order is the order produced by feature_vector() below; the first
# weight is the intercept. MU / SD standardise features 1..29.
WEIGHTS = [
    -4.3421, -0.0711, 0.2848, 1.1179, -1.2589, 0.3816, 0.3935, -0.5137,
    0.5661, 0.5692, 0.1565, 0.4174, -0.4078, 0.8042, 0.3789, 0.1828,
    -0.2188, -0.3262, 0.3703, 0.0842, -0.129, 1.0315, 0.4333, 0.5087,
    0.0915, 0.4836, 0.6396, -0.3701, -0.7306, -0.1377,
]
MU = [
    4.6818, 0.1629, 4.6921, 0.8127, 1.0493, 1.3899, 1.7356, 0.1437,
    0.8011, 0.1506, 0.2059, 0.1566, 1.0381, 0.986, 1.3075, 8.2254,
    8.0594, 0.2384, 0.8523, -3.364, -3.3491, 0.2346, -0.3263, 0.1559,
    0.4669, 0.7594, 3.5728, 0.0023, -0.007,
]
SD = [
    1.5892, 1.0113, 1.577, 1.4171, 0.5969, 0.7748, 1.6858, 0.3507,
    2.0027, 0.4364, 0.1832, 0.6877, 0.228, 0.677, 0.894, 39.222,
    1.3163, 0.4344, 0.2877, 1.6219, 1.6449, 1.1044, 0.89, 1.5212,
    0.1813, 0.2406, 1.5817, 0.6664, 1.0818,
]

# --- fitted decision rules -------------------------------------------------
NONE_DRIFT = 0.86      # below this platform drift, answer with an empty list
QUIET_DRIFT = 0.97     # drift below this: quiet week, cap the picks harder
NORMAL_DRIFT = 1.15    # drift below this: normal week; above it: viral week
PICK_THRESHOLD = 0.25  # minimum model probability for a pick
CAP_QUIET = 6
CAP_NORMAL = 8
CAP_VIRAL = 10
FALLBACK_PROB = 0.15   # if nothing clears the threshold, still take the
                       # single best game when it is at least this likely


def platform_drift(games):
    """Median per-game ratio of last-3-days to first-3-days daily visits.

    Established games are included on purpose: the week kind (viral /
    normal / quiet / none) is a platform-wide property of the snapshot.
    """
    ratios = []
    for game in games:
        daily = game.get("daily_visits") or []
        if len(daily) < 3:
            continue
        first = sum(daily[:3]) / 3.0
        last = sum(daily[-3:]) / 3.0
        if first * 3 >= 20:  # same >=20/day screen used when fitting
            ratios.append(last / first)
    if not ratios:
        return 1.0
    return statistics.median(ratios)


def raw_features(game):
    """Trajectory and quality features for one game, or None if it has no
    visit history at all."""
    daily = game.get("daily_visits") or []
    n = len(daily)
    nonzero = [(i, v) for i, v in enumerate(daily) if v > 0]
    if not nonzero:
        return None

    # Unweighted log-linear fit over the days the game actually had visits.
    if len(nonzero) > 1:
        xs = [i for i, _ in nonzero]
        ys = [math.log(v) for _, v in nonzero]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        var = sum((x - mx) ** 2 for x in xs)
        slope = (
            sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var
            if var > 1e-9
            else 0.0
        )
        intercept = my - slope * mx
    else:
        slope = 0.0
        intercept = math.log(nonzero[0][1])
    fit_last = math.exp(intercept + slope * (n - 1))

    first7 = sum(daily[:7]) / 7.0
    last7 = sum(daily[-7:]) / 7.0
    ratio7 = math.log((last7 + 5.0) / (first7 + 5.0))

    recent = sum(daily[-3:]) / 3.0
    prev3 = sum(daily[-6:-3]) / 3.0 if n >= 6 else recent
    r3 = (recent + 5.0) / (prev3 + 5.0)

    # One-day spike: last day huge compared with the game's own typical day.
    if len(nonzero) > 1:
        med_prev = statistics.median([v for _, v in nonzero[:-1]])
    else:
        med_prev = nonzero[0][1]
    spike = max(daily[-1] / max(med_prev, 1.0), 0.05)

    # Slope over the nonzero days inside the last 7 calendar days: how the
    # game is moving right now, as opposed to over its whole history.
    last7 = [(i, v) for i, v in nonzero if i >= n - 7]
    if len(last7) > 1:
        xs7 = [i for i, _ in last7]
        ys7 = [math.log(v) for _, v in last7]
        mx7 = sum(xs7) / len(xs7)
        my7 = sum(ys7) / len(ys7)
        var7 = sum((x - mx7) ** 2 for x in xs7)
        slope7 = (
            sum((x - mx7) * (y - my7) for x, y in zip(xs7, ys7)) / var7
            if var7 > 1e-9
            else 0.0
        )
    else:
        slope7 = 0.0

    # Growth consistency: of the adjacent day pairs that both had visits,
    # the share that went up. Steady growers score high; one-spike wonders
    # and sawtooth series score low.
    pairs = [
        (daily[i - 1], daily[i])
        for i in range(1, n)
        if daily[i] > 0 and daily[i - 1] > 0
    ]
    consist = (
        sum(1 for a, b in pairs if b > a) / len(pairs) if pairs else 0.5
    )

    # Stability of the recent level: the weakest of the last 3 days
    # relative to their mean. A breakout base holds its level; a spike
    # that is already collapsing does not.
    stab = (min(daily[-3:]) / recent) if recent > 0 else 0.0

    total14 = sum(daily)
    visits = game.get("visits") or 0
    return {
        "slope": slope,
        "fit_last": fit_last,
        "ratio7": ratio7,
        "recent": recent,
        "last": daily[-1],
        "r3": r3,
        "spike": spike,
        "maxshare": (max(daily) / total14) if total14 else 0.0,
        "favshare": (game.get("favorites") or 0) / visits if visits else 0.0,
        "sess": game.get("avg_session_min") or 0.0,
        "visits": visits,
        "nz": len(nonzero),
        "slope7": slope7,
        "consist": consist,
        "stab": stab,
        "log_dsr": math.log(game.get("days_since_release") or 99),
    }


def feature_vector(f, drift):
    """The 30-number vector the logistic model was fitted on."""
    launch = 1.0 if f["nz"] <= 5 else 0.0
    log_recent = math.log(max(f["recent"], 1.0))
    required = (TARGET_VISITS - f["visits"]) / 30.0  # daily avg still needed
    return [
        1.0,
        log_recent,
        f["slope"] * 10.0,
        math.log(max(f["fit_last"], 1.0)),
        f["ratio7"],
        f["favshare"] * 20.0,
        f["sess"] / 10.0,
        f["favshare"] * f["sess"] * 2.0,
        launch,
        launch * log_recent,
        launch * f["favshare"] * 20.0,
        f["maxshare"],
        math.log(f["spike"]),
        drift,
        f["favshare"] * 20.0 * log_recent / 5.0,
        f["sess"] / 10.0 * log_recent / 5.0,
        f["r3"] - 1.0,
        math.log(max(f["visits"], 1)),
        max(0.0, f["slope"]) * log_recent,
        min(f["nz"], 14) / 14.0,
        math.log(max(f["recent"], 1.0) / required),
        math.log(max(f["last"], 1.0) / required),
        f["slope"] * 10.0 * drift,
        launch * math.log(max(f["last"], 1.0) / required),
        f["slope7"] * 10.0,
        f["consist"],
        f["stab"],
        f["log_dsr"],
        launch * f["slope7"] * 10.0,
        (f["slope7"] - f["slope"]) * 10.0,
    ]


def breakout_probability(vector):
    z = WEIGHTS[0]
    for j, value in enumerate(vector[1:]):
        z += WEIGHTS[j + 1] * (value - MU[j]) / SD[j]
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


# --- gradient-boosted trees (fitted on the same practice snapshots) ------
# weights.json holds {"init": f0, "lr": rate, "trees": [...]}. A tree is a
# nested list: a leaf is [value]; an internal node is
# [feature, threshold, left, right], where feature indexes the feature
# vector without its leading 1.0 (0 = log recent level, and so on). The
# raw score is init + lr * (sum of the leaf values reached); a sigmoid
# turns it into a probability. If the file cannot be read we fall back to
# the logistic score alone rather than failing the run.
def _load_gbm():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "weights.json")
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data["init"], data["lr"], data["trees"]
    except Exception:
        return None


GBM = _load_gbm()


def _tree_output(node, values):
    while len(node) == 4:
        feature, threshold, left, right = node
        node = left if values[feature] <= threshold else right
    return node[0]


def gbm_probability(vector):
    if GBM is None:
        return breakout_probability(vector)
    init, lr, trees = GBM
    values = vector[1:]
    raw = init
    for tree in trees:
        raw += lr * _tree_output(tree, values)
    if raw >= 0:
        return 1.0 / (1.0 + math.exp(-raw))
    er = math.exp(raw)
    return er / (1.0 + er)


def ensemble_probability(vector):
    """Equal-weight average of the logistic and GBM probabilities."""
    return 0.5 * breakout_probability(vector) + 0.5 * gbm_probability(vector)


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)

    # Week-kind gate: a very weak platform means nothing breaks out, and
    # any pick on such a week scores 0 while an empty list scores 1.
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
        prob = ensemble_probability(feature_vector(feats, drift))
        scored.append((prob, game["id"]))
    # Deterministic order: probability desc, then id asc for exact ties.
    scored.sort(key=lambda item: (-item[0], item[1]))

    if drift < QUIET_DRIFT:
        cap = CAP_QUIET
    elif drift < NORMAL_DRIFT:
        cap = CAP_NORMAL
    else:
        cap = CAP_VIRAL
    picks = [gid for prob, gid in scored if prob >= PICK_THRESHOLD][:cap]
    if not picks and scored and scored[0][0] >= FALLBACK_PROB:
        picks = [scored[0][1]]
    return picks[:MAX_PICKS]


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if not os.path.isdir(INPUT_DIR):
        return 0
    for name in sorted(os.listdir(INPUT_DIR)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(INPUT_DIR, name), encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank_snapshot(snapshot)
        out_name = name[: -len(".in")] + ".out"
        with open(os.path.join(OUTPUT_DIR, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
