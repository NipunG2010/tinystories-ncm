"""TinyStories retrospective comparison at equal mean batch Distinct-3 and a time cap."""
from itertools import combinations

import numpy as np

from timing_sensitivity import archive, b, fastest, weights


def frontier(panel, *, floor=False):
    """Each column is one policy minus the common reference (time, diversity, losses).

    LP vertices use one policy, two at equal diversity, or three when time binds.
    A missing solution remains infinite and cannot enter an interval.
    """
    t, d, *loss = panel.transpose(2, 1, 0)
    losses = np.stack(loss, axis=-1)
    best = np.full((len(panel), len(loss)), np.inf)

    def consider(ids, shares, valid):
        value = np.zeros_like(best)
        for i, w in zip(ids, shares, strict=True):
            valid &= (w >= 0) & (w <= 1)
            value += w[:, None]*losses[i]
        np.minimum(best, value, where=valid[:, None], out=best)

    def divide(num, den):
        return np.divide(num, den, out=np.zeros_like(num), where=den != 0)

    policies = range(len(t))
    for i in policies:
        consider([i], [np.ones(len(panel))], (t[i] <= 0) & ((d[i] >= 0) if floor else (d[i] == 0)))
    for i, j in combinations(policies, 2):
        den = d[j]-d[i]
        a = divide(d[j], den)
        consider([i, j], [a, 1-a], (den != 0) & (a*t[i]+(1-a)*t[j] <= 1e-12))
        # If both settings already match diversity, only time can bind.
        a = divide(t[j], t[j]-t[i])
        valid = a*d[i]+(1-a)*d[j] >= -1e-12 if floor else (d[i] == 0) & (d[j] == 0)
        consider([i, j], [a, 1-a], valid & (t[i] != t[j]))
    for i, j, k in combinations(policies, 3):
        det = (t[i]-t[k])*(d[j]-d[k])-(t[j]-t[k])*(d[i]-d[k])
        a = divide(t[j]*d[k]-t[k]*d[j], det)
        c = divide(t[k]*d[i]-t[i]*d[k], det)
        consider([i, j, k], [a, c, 1-a-c], det != 0)
    return best


def panels():
    counts, data = archive("diversity"), archive("budgets")
    if set(counts) != set(b.POLICIES):
        raise ValueError("Incomplete policy set")
    draws = weights(np.random.default_rng(20261227), b.TEST)
    means = {}
    for p, x in counts.items():
        if x.shape != (b.TEST,) or x.dtype != np.uint16 or x.min() < 1 or x.max() > 16*78:
            raise ValueError("Invalid batch triple counts")
        table = data["tinystories/"+p][b.CAL:]
        means[p] = draws @ np.column_stack((table[:, 0], x/(16*78), table[:, 1:]))
    base = means["entropy12_12"]
    learned = (*b.FIXED, *(f"gain12_{k}" for k in b.COUNTS))
    menus = (b.CONTROLS, learned, b.POLICIES)
    return means, [np.stack([means[p]-base for p in menu], axis=1) for menu in menus]


if __name__ == "__main__":
    means, menus = panels()
    for p in ("entropy12_12", "gain12_12"):
        print(p, "time, diversity, losses", means[p][0])
    for mode in ("time only", "minimum diversity", "equal diversity"):
        def solve(panel):
            if mode == "time only":
                return np.column_stack([fastest(panel[:,:,j], panel[:,:,0], np.zeros(len(panel)))
                                        for j in (2, 3)])
            return frontier(panel, floor=mode == "minimum diversity")

        controls, learned, combined = map(solve, menus)
        for name, alternative in (("learned", learned), ("combined", combined)):
            for j, scorer in enumerate(b.SCORERS):
                effect = controls[:, j]-alternative[:, j]
                missing = int((~np.isfinite(effect[1:])).sum())
                print(mode, scorer, name, "control minus alternative", effect[0],
                      "infeasible draws", missing, "paired 95%",
                      None if missing else np.quantile(effect[1:], [.025, .975]))
