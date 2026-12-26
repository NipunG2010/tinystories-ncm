"""Reproduce the LM1B medium training-size test from actual timed batch means."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from main_table import FIXED, mixture
from medium_table import (HERE, LOCAL, POLICIES, PREFIX, SCALE_CAL as CAL, SCALE_TEST as TEST,
                          SCORERS, SMALL, export, validate)


def analyze(data):
    validate(data, (*POLICIES, PREFIX), CAL, TEST)
    test = {k: v[:, CAL:] for k, v in data.items()}
    mixes = [mixture({k: v[w, :CAL] for k, v in data.items()}, LOCAL) for w in (0, 1)]
    test["mixture"] = np.stack([sum(p*test[k][w] for k, p in mix.items())
                                for w, mix in enumerate(mixes)])
    means = {k: v.mean(1) for k, v in test.items()}
    dominant = {s: [[k for k in FIXED if means[k][w, 0] <= means[LOCAL][w, 0]
                     and means[k][w, j] <= means[LOCAL][w, j]] for w in (0, 1)]
                for j, s in enumerate(SCORERS, 1)}
    rng = np.random.default_rng(20261226)
    counts = rng.multinomial(TEST, np.full(TEST, 1/TEST), (2, 10000))
    results = {}
    for k in (PREFIX, SMALL, "random12_8", "entropy12_8", "mixture"):
        delta = test[k][:, :, 1:] - test[LOCAL][:, :, 1:]
        draws = (counts @ delta).sum(0)/(2*TEST)
        estimates = np.vstack((delta.mean((0, 1)), np.quantile(draws, [.025, .975], axis=0)))
        results[k] = (means[LOCAL][:, 0]/means[k][:, 0], estimates)
    passed = (not any(any(v) for v in dominant.values()) and
              all(np.all((.98 <= r) & (r <= 1.02)) and (v[1] > 0).all() for r, v in results.values()))
    return mixes, dominant, results, passed


def check(path, mixes, dominant, results, passed):
    if hashlib.sha256(path.read_bytes()).hexdigest() != (HERE/"medium_scale.sha256").read_text().strip():
        raise ValueError("Different input file")
    audit = json.loads((HERE.parent/"results/tinystories/medium-scale-v1/analysis.json").read_bytes())
    if passed != audit["passed"]:
        raise ValueError("Joint decision changed")
    for j, s in enumerate(SCORERS):
        for k, (_, rows) in results.items():
            ref = audit["primary"][s][k]
            np.testing.assert_allclose(rows[:, j], [ref["gain"], *ref["interval"]], atol=1e-11, rtol=0)
        for w, mix in enumerate(mixes):
            ref = audit[f"worker{w}"][s]
            expected = ref["learned"]["calibration"]["mixture"]
            if mix.keys() != expected.keys() or dominant[s][w] != ref["dominant"]:
                raise ValueError("Calibration or dominance changed")
            for k, weight in mix.items():
                np.testing.assert_allclose(weight, expected[k], atol=1e-11, rtol=0)
            for k, (times, _) in results.items():
                np.testing.assert_allclose(times[w], ref["time_ratios"][k], atol=1e-11, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE/"medium_scale.npz")
    parser.add_argument("--export", type=Path, help="Create --input from audited worker ZIPs")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.export:
        export(args.export, args.input, scale=True)
    with np.load(args.input, allow_pickle=False) as saved:
        output = analyze(dict(saved))
    if args.check:
        check(args.input, *output)
    mixes, dominant, results, passed = output
    for k, (ratios, rows) in results.items():
        print(k, *(f"{s} {m:.5f} ({lo:.5f}, {hi:.5f})" for s, (m, lo, hi) in zip(SCORERS, rows.T)),
              "time ratios", ratios)
    print("Fixed schedules", mixes, "dominating", dominant, "joint pass", passed)
