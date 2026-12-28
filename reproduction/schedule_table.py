"""Recompute the two schedule decisions and the separate TinyStories decoder test."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from budget_table import CONTROLS, TASKS, format_gains
from main_table import FIXED, HERE, SIZE, mixture
from medium_table import SCORERS

CAL, TEST = 120, 1680
EIGHT, TWELVE = "gain12_8", "gain12_12"
PRIMARY = (EIGHT, "fixed", "expanded")
POLICIES = ("direct", "mean12", EIGHT, TWELVE, "variable", "fixed", "expanded")


def calibrate(data, worker):
    low, target, high = (data[k][:, 0].mean() for k in ("direct", EIGHT, TWELVE))
    if not low < target < high:
        raise ValueError("Calibration times do not bracket the target")
    w = (target-low)/(high-low)
    mixes = dict(variable={"direct": 1-w, TWELVE: w}, fixed=mixture(data, EIGHT, FIXED),
                 expanded=mixture(data, EIGHT, CONTROLS))
    order = np.random.default_rng(139000+worker).permutation(TEST)
    actions = []
    for mix in mixes.values():
        first, last = next(iter(mix)), next(reversed(mix))
        actions.append(np.where(order < round(TEST*mix[last]), last, first))
    return mixes, np.column_stack(actions)


def analyze(data, worker):
    def measurements(name, shape):
        x = data.pop(name)
        if x.shape != shape or not np.isfinite(x).all() or np.any(x <= 0):
            raise ValueError(f"Invalid measurements for {name}")
        return x

    cal = {k: measurements("calibration/"+k, (CAL, 2)) for k in (*CONTROLS, EIGHT, TWELVE)}
    mixes, actions = calibrate(cal, worker)
    np.testing.assert_array_equal(data.pop("actions"), actions)
    counts = {k: dict(Counter(col.tolist())) for k, col in zip(mixes, actions.T, strict=True)}
    test = {k: measurements(k, (TEST, 3)) for k in POLICIES}
    pairs = [("variable", k) for k in (*PRIMARY, "direct", TWELVE)]
    if worker == 0:
        test["context"] = measurements("context", (TEST, 3))
        pairs.append(("context", EIGHT))
    delta = np.column_stack([test[b][:, 1:] - test[a][:, 1:] for a, b in pairs])
    # Preserve first occurrence of each joint branch, matching the audit's RNG order.
    rng = np.random.default_rng(139002+worker)
    draws = np.zeros((10000, delta.shape[1]))
    for branch in dict.fromkeys(map(tuple, actions)):
        part = delta[(actions == branch).all(axis=1)]
        n = len(part)
        draws += rng.multinomial(n, np.full(n, 1/n), len(draws)) @ part
    estimates = np.vstack((delta.mean(0), np.quantile(draws/TEST, [.025, .975], axis=0))).T
    comparisons = {}
    for (a, b), values in zip(pairs, estimates.reshape(-1, 2, 3), strict=True):
        x, y = test[a][:, 0], test[b][:, 0]
        ratio = x.mean()/y.mean()
        comparisons[a+"_vs_"+b] = dict(mean_ratio=ratio, p95_ratio=np.percentile(x, 95)/np.percentile(y, 95),
            gains=dict(zip(SCORERS, values.tolist(), strict=True)), both_positive=bool((values[:, 1] > 0).all()),
            matched=bool(.98 <= ratio <= 1.02))
    primary = [comparisons["variable_vs_"+k] for k in PRIMARY]
    passed = all(r["matched"] and r["both_positive"] for r in primary) and primary[0]["p95_ratio"] <= 1.12
    result = dict(mixes=mixes, counts=counts, comparisons=comparisons, passed=bool(passed))
    if worker == 0:
        d = data.pop("decoder_counts")
        if (d.shape != (TEST, 5) or d.dtype.kind not in "iu" or (d < 0).any() or (d[:, 4] > SIZE).any()
                or (d[:, [0, 2]] == 0).any() or (d[:, [1, 3]] > d[:, [0, 2]]).any()):
            raise ValueError("Invalid decoder counts")
        original, old, contextual, new, changed = map(int, d.sum(0))
        result["changed_texts"] = changed
        result["policies"] = {k: dict(repeats=dict(word_pairs=n, space_repeats=r, space_pct=100*r/n))
                              for k, n, r in [(EIGHT, original, old), ("context", contextual, new)]}
        dec = comparisons["context_vs_"+EIGHT]
        result["context_passed"] = dec["both_positive"] and dec["mean_ratio"] <= 1.05 and new/contextual < old/original
    if data:
        raise ValueError("Unexpected input arrays")
    return result


def check(actual, expected):
    # The public data cover the decisions. Raw-text diagnostics stay in the worker audit.
    if actual.keys() != expected.keys():
        raise ValueError("Different policies, calibration choices or comparisons")
    for key, value in actual.items():
        ref = expected[key]
        if isinstance(value, dict):
            check(value, ref)
        else:
            np.testing.assert_allclose(value, ref, atol=1e-11, rtol=0, err_msg=key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE/"schedules.npz")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check and hashlib.sha256(args.input.read_bytes()).hexdigest() != (HERE/"schedules.sha256").read_text().strip():
        raise ValueError("Input digest differs from the archived study")
    with np.load(args.input, allow_pickle=False) as saved:
        if {k.partition("/")[0] for k in saved} != set(TASKS):
            raise ValueError("Unexpected checkpoints")
        report = {t: analyze({k.split("/", 1)[1]: saved[k] for k in saved if k.startswith(t+"/")}, w)
                  for w, t in enumerate(TASKS)}
    report["passed"] = all(report[t]["passed"] for t in TASKS)
    if args.check:
        audit = json.loads((HERE.parent/"results/tinystories/schedules-v1/analysis.json").read_bytes())
        for t in TASKS:
            audit[t].pop("eligible80")
            policies = audit[t].pop("policies")
            if t == "tinystories":
                audit[t]["policies"] = {
                    k: dict(repeats={f: policies[k]["repeats"][f] for f in ("word_pairs", "space_repeats", "space_pct")})
                    for k in (EIGHT, "context")}
        check(report, audit)
    for t in TASKS:
        print(t, report[t]["counts"])
        for name, r in report[t]["comparisons"].items():
            print(name, format_gains(r["gains"]), f"mean {r['mean_ratio']:.5f} p95 {r['p95_ratio']:.5f}")
    tiny = report["tinystories"]
    print("Space repeats per word pair (%)", *(v["repeats"]["space_pct"] for v in tiny["policies"].values()))
    print("Changed texts", tiny["changed_texts"], "schedules pass", report["passed"], "decoder pass", tiny["context_passed"])
