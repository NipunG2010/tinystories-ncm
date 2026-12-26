"""Analyze XSum batch means with NumPy, keeping timing and branch replays separate."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from main_table import mixture


FIXED = ("6", "7", "8", "9")
TIMED = (*FIXED, "random", "entropy", "gain")
REPLAYS = ("gain_replay", "hardest", "easiest", "expected_random", "oracle")
METRICS = ("seconds", "rougeL", "rouge1", "rouge2", "words", "unsupported_name",
           "unsupported_number", "has_name", "has_number")
CAL, TEST = 28, 189  # per device
TOLERANCE = .01
HERE = Path(__file__).resolve().parent


def validate(data, dev):
    count = 3 if dev else CAL+TEST
    if set(data) != set((*TIMED, *REPLAYS)):
        raise ValueError("Incomplete XSum policies")
    for name, rows in data.items():
        if rows.shape != (2, count, len(METRICS)) or not np.isfinite(rows).all():
            raise ValueError(f"Invalid XSum measurements for {name}")
        fractions = rows[:, :, [1, 2, 3, 5, 6, 7, 8]]
        if ((fractions < 0).any() or (fractions > 1).any() or (rows[:, :, 4] < 0).any()
                or (rows[:, :, 5:7] > rows[:, :, 7:9]).any()
                or (name in TIMED and (rows[:, :, 0] <= 0).any())
                or (name in REPLAYS and (rows[:, :, 0] != 0).any())):
            raise ValueError(f"Out-of-range metrics for {name}")
    np.testing.assert_allclose(data["expected_random"][:, :, 1:],
                               (data["7"]+data["9"])[:, :, 1:]/2, rtol=0, atol=1e-12)
    np.testing.assert_allclose((data["hardest"]+data["easiest"])[:, :, 1:],
                               (data["7"]+data["9"])[:, :, 1:], rtol=0, atol=1e-12)
    if any((data[k][:, :, 1] > data["oracle"][:, :, 1]+1e-12).any() for k in REPLAYS):
        raise ValueError("Replay above the eight-of-sixteen oracle")


def calibrate(data, n):
    """Maximize calibration F1 within each measured budget, never reading test rows."""
    weights, feasible = [], []
    for worker in range(2):
        table = {k: data[k][worker, :n, :2] * [1, -1] for k in (*FIXED, "gain")}
        fastest = min(FIXED, key=lambda k: table[k][:, 0].mean())
        fits = table[fastest][:, 0].mean() <= table["gain"][:, 0].mean()
        feasible.append(bool(fits))
        weights.append(mixture(table, "gain", FIXED) if fits else {fastest: 1.})
    return weights, feasible


def draws(n):
    """Resample whole paired batches independently inside each device."""
    rng = np.random.default_rng(20261226)
    return rng.multinomial(n, np.full(n, 1/n), size=(2, 10000)).astype(float)/(2*n)


def interval(delta, counts):
    boot = sum(w @ d for w, d in zip(counts, delta, strict=True))
    return [float(delta.mean()), *np.quantile(boot, [.025, .975]).tolist()]


def evaluate(data, *, dev=False):
    validate(data, dev)
    n = 1 if dev else CAL
    weights, feasible = calibrate(data, n)
    test = {k: v[:, n:] for k, v in data.items()}
    test["mixture"] = np.stack([sum(w*test[k][i] for k, w in mix.items())
                                for i, mix in enumerate(weights)])
    # A rehearsal has only two comparison batches per partition. Do not infer
    # a timing, significance or pass decision from it.
    means = {}
    for k, rows in test.items():
        means[k] = dict(zip(METRICS, rows.mean(axis=(0, 1)).tolist(), strict=True))
        if dev or k in REPLAYS:
            del means[k]["seconds"]
    if dev:
        del means["mixture"]
        return dict(development=True, means=means)

    counts = draws(TEST)
    gain = test["gain"]
    primary = {}
    for k in ("random", "entropy", "mixture"):
        baseline = test[k]
        ratios = gain[:, :, 0].mean(1) / baseline[:, :, 0].mean(1)
        delta = gain-baseline
        ci = {m: interval(delta[:, :, METRICS.index(m)], counts)
              for m in ("rougeL", "unsupported_name", "unsupported_number")}
        success = (ci["rougeL"][1] > 0 and np.all((.98 <= ratios) & (ratios <= 1.02))
                   and max(ci["unsupported_name"][2], ci["unsupported_number"][2]) <= TOLERANCE)
        primary[k] = dict(**ci, ratios=ratios.tolist(), passed=bool(success))
    secondary = {k: interval(test["gain_replay"][:, :, 1]-test[k][:, :, 1], counts)
                 for k in ("hardest", "easiest", "expected_random")}
    dominant = [k for k in FIXED if means[k]["seconds"] <= means["gain"]["seconds"]
                and means[k]["rougeL"] >= means["gain"]["rougeL"]]
    timing = {}
    for k in (*TIMED, "mixture"):
        t = test[k][:, :, 0]
        timing[k] = dict(mean=t.mean(1).tolist(),
                         words_per_second=(test[k][:, :, 4].mean(1)*16/t.mean(1)).tolist())
        # A weighted mean of two times is not a draw from their mixture.
        if k in TIMED:
            timing[k].update(median=np.median(t, axis=1).tolist(),
                             p95=np.quantile(t, .95, axis=1).tolist())
    return dict(development=False, weights=weights, feasible=feasible, means=means,
                timing=timing, primary=primary, secondary=secondary, dominant=dominant,
                primary_passed=all(feasible) and not dominant and all(x["passed"] for x in primary.values()),
                secondary_passed=all(secondary[k][1] > 0 for k in ("hardest", "easiest")))


def check(path, result):
    if hashlib.sha256(path.read_bytes()).hexdigest() != (HERE/"xsum.sha256").read_text().strip():
        raise ValueError("Different input file")
    audit = json.loads((HERE.parent/"results/tinystories/xsum-v1/analysis.json").read_bytes())

    def compare(actual, expected):
        if isinstance(actual, dict):
            if actual.keys() != expected.keys():
                raise ValueError("Different result fields")
            for key, value in actual.items():
                compare(value, expected[key])
        elif isinstance(actual, list):
            for left, right in zip(actual, expected, strict=True):
                compare(left, right)
        elif isinstance(actual, float):
            np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0)
        elif actual != expected:
            raise ValueError("Different XSum decision")

    compare(result, {k: audit[k] for k in result})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=HERE/"xsum.npz")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dev", action="store_true")
    mode.add_argument("--check", action="store_true", help="Compare with the published GPU audit")
    args = parser.parse_args()
    with np.load(args.archive, allow_pickle=False) as saved:
        result = evaluate(dict(saved), dev=args.dev)
    if args.check:
        check(args.archive, result)
        print("XSum verified. Primary", result["primary_passed"], "secondary", result["secondary_passed"])
    else:
        print(json.dumps(result, indent=2, allow_nan=False))
