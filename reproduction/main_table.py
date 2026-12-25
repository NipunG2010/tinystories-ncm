"""Recalculate the primary gain-repeat table from individual batch measurements."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CORPORA = (("tinystories", 55000), ("lm1b-small", 56000))
FIXED = ("direct", "mean9", "mean12", "sample9", "sample12", "mean10", "mean11")
POLICIES = (*FIXED, "random12_8", "entropy12_8", "gain12_8")
FIELDS = ("corpus", "policy", "seed", "seconds", "gpt2", "pythia")
CALIBRATION, TEST, SIZE = 80, 520, 16


def load(path):
    # Require a complete rectangular design. Position within a batch is
    # irrelevant because every passage was scored and every batch has size 16.
    data = {}
    with path.open(encoding="ascii", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader)) != FIELDS:
            raise ValueError("Incorrect columns")
        for task, name, seed, seconds, gpt, pythia in reader:
            key = task, name, int(seed)
            if key in data:
                raise ValueError(f"Duplicate measurement {key}")
            data[key] = [float(seconds), float(gpt), float(pythia) if pythia else np.nan]
    tables = {}
    for task, start in CORPORA:
        tables[task] = {}
        for name in POLICIES:
            rows = np.array([data.pop((task, name, s)) for s in range(start, start+CALIBRATION+TEST)])
            if not np.isnan(rows[:CALIBRATION, 2]).all():
                raise ValueError("Pythia must be absent during calibration")
            for block in (rows[:, :2], rows[CALIBRATION:, 2]):
                if not np.isfinite(block).all() or (block <= 0).any():
                    raise ValueError("Invalid loss or time")
            tables[task][name] = rows
    if data:
        raise ValueError("Unexpected seeds or policies")
    return tables


def mixture(calibration, selector="gain12_8", fixed=FIXED):
    # A linear loss at a single time constraint attains its minimum at
    # a feasible single setting or an interpolation across the budget.
    budget = calibration[selector][:, 0].mean()
    metrics = {k: calibration[k][:, :2].mean(0) for k in fixed}
    candidates = []
    for a, (left, _) in metrics.items():
        if left <= budget:
            candidates.append({a: 1.})
        for b, (right, _) in metrics.items():
            if left < budget < right:
                w = (budget-left)/(right-left)
                candidates.append({a: 1-w, b: w})
    if not candidates:
        raise ValueError("No fixed policy fits the calibration time budget")
    return min(candidates, key=lambda m: sum(w*metrics[k][1] for k, w in m.items()))


def evaluate(table, worker):
    mix = mixture({k: v[:CALIBRATION] for k, v in table.items()})
    test = {k: v[CALIBRATION:] for k, v in table.items()}
    test["mixture"] = sum(w * test[k] for k, w in mix.items())
    rng = np.random.default_rng(20261221+worker)
    counts = rng.multinomial(TEST, np.full(TEST, 1/TEST), size=10000).astype(float)
    learned = test["gain12_8"]
    result = {}
    for k in ("random12_8", "entropy12_8", "mixture"):
        control = test[k]
        delta = control[:, 1:] - learned[:, 1:]
        ratio = learned[:, 0].mean() / control[:, 0].mean()
        bounds = np.quantile(counts @ delta / TEST, [.025, .975], axis=0)
        result[k] = (ratio, np.vstack((delta.mean(0), bounds)))
    slower = [k for k in FIXED if test[k][:, 0].mean() < learned[:, 0].mean()]
    dominant = [[k for k in slower if test[k][:, j].mean() < learned[:, j].mean()] for j in (1, 2)]
    passed = not any(dominant) and all(.98 <= r <= 1.02 and (v[1] > 0).all() for r, v in result.values())
    return mix, result, passed


def check(output, reference):
    mix, results, passed = output
    if passed != reference["passed"]:
        raise ValueError("Joint decision changed")
    for j, source in enumerate((reference, reference["pythia"])):
        record = source["learned"]
        weights = record["calibration"]["mixture"]
        if weights.keys() != mix.keys():
            raise ValueError("Calibration selected different policies")
        for k in mix:
            np.testing.assert_allclose(mix[k], weights[k], rtol=0, atol=1e-11)
        for k, (ratio, estimates) in results.items():
            comp = record["fixed_mixture"] if k == "mixture" else record["gain_vs"][k]
            expected = [comp["gain"]["value"], *comp["gain"]["interval"]]
            np.testing.assert_allclose(estimates[:, j], expected, rtol=0, atol=1e-11)
            np.testing.assert_allclose(ratio, comp["time_ratio"]["value"], rtol=0, atol=1e-11)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify against the original audit after calculation")
    parser.add_argument("--input", type=Path, default=HERE/"batches.csv")
    args = parser.parse_args()
    tables = load(args.input)
    outputs = {k: evaluate(tables[k], i) for i, (k, _) in enumerate(CORPORA)}
    if args.check:
        canonical = (HERE/"batches.sha256").read_text().strip()
        if hashlib.sha256(args.input.read_bytes()).hexdigest() != canonical:
            raise ValueError("Input digest differs from the original study")
        reference = json.loads((HERE.parent/"results/tinystories/gain-repeat-v1/analysis.json").read_bytes())
        for k, output in outputs.items():
            check(output, reference[k])
    print("| Checkpoint | Control | GPT-2 gain (95% CI) | Pythia gain (95% CI) | Time ratio |")
    print("|---|---|---:|---:|---:|")
    labels = ("TinyStories", "LM1B small")
    for label, (_, results, _) in zip(labels, outputs.values(), strict=True):
        for name, (ratio, estimates) in zip(("Random", "Entropy", "Fixed mixture"), results.values(), strict=True):
            scores = [f"{m:.5f} ({lo:.5f} to {hi:.5f})" for m, lo, hi in estimates.T]
            print(f"| {label} | {name} | {scores[0]} | {scores[1]} | {ratio:.5f} |")
    print()
    for label, (mix, _, passed) in zip(labels, outputs.values(), strict=True):
        weights = ", ".join(f"{v:.2%} {k}" for k, v in mix.items())
        print(f"* {label} {'passed' if passed else 'failed'} with {weights}.")
    if args.check:
        print("Verified both mixtures, 12 gains with intervals, six time ratios and both decisions.")


if __name__ == "__main__":
    main()
