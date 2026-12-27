"""Recalculate the three-budget test from paired batch times and losses."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from main_table import FIXED, HERE, mixture
from medium_table import SCORERS, validate


TASKS = ("tinystories", "lm1b-small")
COUNTS = (4, 8, 12)
CONTROLS = (*FIXED, *(f"{rule}12_{n}" for n in COUNTS for rule in ("random", "entropy")))
POLICIES = (*CONTROLS, *(f"gain12_{n}" for n in COUNTS))
CAL, TEST = 80, 640


def estimate(delta, draws):
    ci = np.quantile(draws @ delta / TEST, [.025, .975], axis=0)
    return dict(zip(SCORERS, np.vstack((delta.mean(0), ci)).T.tolist(), strict=True))


def evaluate(calibration, test, draws):
    means = {k: v.mean(0) for k, v in test.items()}
    budgets, advantages = {}, {}
    for n in COUNTS:
        name = f"gain12_{n}"
        controls = {rule: test[f"{rule}12_{n}"] for rule in ("random", "entropy")}
        mixes = {}
        for label, menu in (("fixed", FIXED), ("combined", CONTROLS)):
            mix = mixes[label] = mixture(calibration, name, menu)
            controls[label] = sum(weight * test[k] for k, weight in mix.items())
        ratios = {k: float(means[name][0] / v[:, 0].mean()) for k, v in controls.items()}
        gaps = {k: v[:, 1:] - test[name][:, 1:] for k, v in controls.items()}
        advantages[n] = gaps["fixed"]
        effects = {k: estimate(v, draws) for k, v in gaps.items()}
        dominant = {s: [k for k in CONTROLS if means[k][0] <= means[name][0]
                        and means[k][j] <= means[name][j]] for j, s in enumerate(SCORERS, 1)}
        passed = (all(.98 <= r <= 1.02 for r in ratios.values()) and not any(dominant.values())
                  and all(ci[1] > 0 for row in effects.values() for ci in row.values()))
        budgets[name] = dict(mixes=mixes, ratios=ratios, effects=effects, dominant=dominant, passed=passed)
    ordering = {f"12_vs_{n}": estimate(advantages[12] - advantages[n], draws) for n in (4, 8)}
    ordered = (all(.98 <= b["ratios"]["fixed"] <= 1.02 for b in budgets.values())
               and all(ci[1] > 0 for row in ordering.values() for ci in row.values()))
    return dict(budgets=budgets, fixed_advantage=ordering, ordering_passed=ordered,
                passed=all(b["passed"] for b in budgets.values()))


def replay(calibration, test, draws):
    """Exploratory only. Mix direct and learned 12 to match each smaller budget."""
    results = {}
    for name in ("gain12_4", "gain12_8"):
        mix = mixture(calibration, name, ("direct", "gain12_12"))
        expected = sum(p * test[k] for k, p in mix.items())
        ratio = expected[:, 0].mean() / test[name][:, 0].mean()
        gains = estimate(test[name][:, 1:] - expected[:, 1:], draws)
        results[name] = (mix.get("gain12_12", 0.), ratio, gains)
    return results


def analyze(saved):
    if set(saved) != {f"{task}/{k}" for task in TASKS for k in POLICIES}:
        raise ValueError("Unexpected checkpoint or policy set")
    data = {k: np.stack([saved[f"{t}/{k}"] for t in TASKS]) for k in POLICIES}
    validate(data, POLICIES, CAL, TEST)
    results, exploratory = {}, {}
    for w, task in enumerate(TASKS):
        calibration = {k: v[w, :CAL] for k, v in data.items()}
        test = {k: v[w, CAL:] for k, v in data.items()}
        rng = np.random.default_rng(20261227 + w)
        draws = rng.multinomial(TEST, np.full(TEST, 1/TEST), 10000)
        results[task] = evaluate(calibration, test, draws)
        exploratory[task] = replay(calibration, test, draws)
    for key in ("passed", "ordering_passed"):
        results[key] = all(results[t][key] for t in TASKS)
    return results, exploratory


def check(results, path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != (HERE/"budgets.sha256").read_text().strip():
        raise ValueError("Different input file")
    audit = json.loads((HERE.parent/"results/tinystories/budgets-v1/analysis.json").read_bytes())
    for task in TASKS:
        audit[task].pop("policies")
        audit[task].pop("eligible80")

    def compare(actual, expected):
        if isinstance(actual, dict):
            if actual.keys() != expected.keys():
                raise ValueError("Different comparison or calibration policies")
            for k in actual:
                compare(actual[k], expected[k])
        elif isinstance(actual, float) or (isinstance(actual, list) and actual and isinstance(actual[0], float)):
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11)
        elif actual != expected:
            raise ValueError(f"Different decision or dominating policy: {actual} vs {expected}")

    compare(results, audit)


def format_gains(scores):
    return " ".join(f"{s} {m:.5f} ({lo:.5f}, {hi:.5f})" for s, (m, lo, hi) in scores.items())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE/"budgets.npz")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as saved:
        report, exploratory = analyze(saved)
    if args.check:
        check(report, args.input)
    for task in TASKS:
        for name, row in report[task]["budgets"].items():
            for control, scores in row["effects"].items():
                print(task, name, control, format_gains(scores), f"time ratio {row['ratios'][control]:.5f}")
            print("Calibrated mixtures", json.dumps(row["mixes"]), "passed", row["passed"])
        for label, scores in report[task]["fixed_advantage"].items():
            print(task, label, format_gains(scores))
    print("Joint pass", report["passed"], "ordering pass", report["ordering_passed"])
    print("Exploratory replay. Positive gains favor mixing direct and learned 12.")
    for task, rows in exploratory.items():
        for name, (p, ratio, gains) in rows.items():
            print(task, name, f"12 on {p:.2%} of batches", format_gains(gains), f"time ratio {ratio:.5f}")
