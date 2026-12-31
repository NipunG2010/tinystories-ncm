"""Post hoc timing sensitivity for the archived allocation and XSum experiments."""
import hashlib
from itertools import combinations

import numpy as np

import budget_table as b
from break_even import fastest, interval
import xsum_table as x


def archive(name):
    path = b.HERE / (name + ".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Different input file")
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def weights(rng, n):
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), 10000)])/n


def margins():
    """Refit the expanded frontier to each scorer's test means in every paired draw."""
    data = archive("budgets")
    for worker, task in enumerate(b.TASKS):
        w = weights(np.random.default_rng(20261227 + worker), b.TEST)
        means = {p: w @ data[f"{task}/{p}"][b.CAL:] for p in b.POLICIES}
        menu = np.stack([means[p] for p in b.CONTROLS], axis=1)
        for k in b.COUNTS:
            selector = means[f"gain12_{k}"]
            for j, scorer in enumerate(b.SCORERS, 1):
                cost = fastest(menu[:, :, 0], menu[:, :, j], selector[:, j])
                if not np.isfinite(cost).all():
                    raise ValueError("Unattainable loss in frontier analysis")
                print(task, k, scorer, "margin ms", interval(cost-selector[:, 0], 1000),
                      "selector minus sample12 loss", round(selector[0, j]-means["sample12"][0, j], 5))


def xsum():
    """Resample calibration and test separately, keeping paired policies within device."""
    data = archive("xsum")
    x.validate(data, False)
    fixed, feasible = x.calibrate(data, x.CAL)
    if not all(feasible):
        raise ValueError("Infeasible original time budget")
    joint = []
    for worker, mix in enumerate(fixed):
        rng = np.random.default_rng(20261231 + worker)
        cal, test = weights(rng, x.CAL), weights(rng, x.TEST)
        c = {p: cal @ data[p][worker, :x.CAL, :2] for p in (*x.FIXED, "gain")}
        scores = {p: test @ data[p][worker, x.CAL:, 1] for p in c}
        frozen = scores["gain"]-sum(v*scores[p] for p, v in mix.items())
        # Select the calibration optimum before reading the corresponding test score.
        budget = c["gain"][:, 0]
        candidates = []
        for p in x.FIXED:
            candidates.append((p, np.where(c[p][:, 0] <= budget, c[p][:, 1], -np.inf), scores[p]))
        for p, q in combinations(x.FIXED, 2):
            a, b_ = c[p][:, 0], c[q][:, 0]
            share = np.divide(budget-a, b_-a, out=np.zeros_like(a), where=b_ != a)
            valid = (share > 0) & (share < 1)
            fit = (1-share)*c[p][:, 1]+share*c[q][:, 1]
            candidates.append((p+q, np.where(valid, fit, -np.inf), (1-share)*scores[p]+share*scores[q]))
        labels, fits, values = zip(*candidates)
        if not np.isfinite(np.max(fits, axis=0)).all():
            raise ValueError("Infeasible resampled time budget")
        idx = np.argmax(fits, axis=0)
        delta = scores["gain"]-np.choose(idx, values)
        np.testing.assert_allclose(delta[0], frozen[0])
        joint.append(delta)
        print("XSum T4", worker, "fixed", points(frozen), "recalibrated", points(delta),
              "7/9 fraction", np.mean(idx[1:] == labels.index("79")))
    print("XSum pooled recalibrated", points(np.mean(joint, axis=0)))


def points(delta):
    lower, upper = np.quantile(100*delta[1:], [.025, .975])
    return f"{100*delta[0]:.3f} [{lower:.3f}, {upper:.3f}]"


if __name__ == "__main__":
    margins()
    xsum()
