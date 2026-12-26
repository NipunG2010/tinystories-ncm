"""Verify frozen gain rankings and measure the value of three refinement budgets."""
import argparse
from pathlib import Path

import numpy as np

from check_transfer import check_manifest, read, ts
from check_transfer_timing import audit_groups, pythia_groups, repeats, trigrams
from check_routing import best_fixed, losses, totals
import budgets as b
import transfer
import transfer_timing as t


def check_design():
    study = b.PLAN
    assert len(set(study.policies)) == len(study.policies) == 16
    assert (study.calibration, study.test, t.BATCH) == (80, 640, 16)
    used = set(range(124000, 124004))
    for w in (0, 1):
        assert b.params(w).shape == (3, 1153)
        seeds = study.seeds(w)
        assert min(seeds) >= 120000 and len(set(seeds)) == 720 and used.isdisjoint(seeds)
        used.update(seeds)
        for split in (range(80), range(80, 720)):
            for col in zip(*(study.order(w, i) for i in split), strict=True):
                assert all(col.count(k) == len(split)//16 for k in study.policies)
    assert study.order(0, 0) == study.order(1, 0)[::-1]


def check_ranks(folder, worker, groups):
    x = np.load(folder/"features.npy", allow_pickle=False)
    assert x.shape == (len(b.PLAN.seeds(worker))*t.BATCH, 1153)
    assert x.dtype == np.float32 and np.isfinite(x).all() and (x[:, 385:] >= 0).all()
    mean, scale, coef = b.params(worker)
    predicted = ((x-mean)/scale @ coef).reshape(-1, t.BATCH)
    for rule in ("gain", "entropy", "random"):
        # Initial codes and sampling use the same seed at every budget.
        def scores(n):
            return np.array([u["ranking"] for u in groups[f"{rule}12_{n}"]["timings"]])

        base = scores(8)
        for n in (4, 12):
            np.testing.assert_array_equal(scores(n), base)
        if rule == "gain":
            np.testing.assert_allclose(base, predicted, atol=1e-5, rtol=1e-5)
        if rule == "entropy":
            np.testing.assert_array_equal(base.ravel(), x[:, 0])


def analyze(data, worker, cal):
    """Each policy has columns for seconds, GPT-2 loss and held-out Pythia loss."""
    if set(data) != set(b.PLAN.policies):
        raise ValueError("Unexpected policies")
    n = len(data["direct"])-cal
    for rows in data.values():
        if rows.shape != (n+cal, 3) or min(n, cal) < 1 or not np.isnan(rows[:cal, 2]).all():
            raise ValueError("Invalid splits")
        for part in (rows[:, :2], rows[cal:, 2]):
            if not np.isfinite(part).all() or (part <= 0).any():
                raise ValueError("Invalid time or unscoreable passage")
    rng = np.random.default_rng(20261227+worker)
    weights = rng.multinomial(n, np.full(n, 1/n), 10000)/n

    def estimate(delta):
        bounds = np.quantile(weights @ delta, [.025, .975], axis=0)
        return {s: [float(m), *ci.tolist()] for s, m, ci in
                zip(("gpt2", "pythia"), delta.mean(0), bounds.T, strict=True)}

    test = {k: v[cal:] for k, v in data.items()}
    metrics = {k: v[:cal, :2].mean(0) for k, v in data.items()}
    results, fixed_deltas = {}, {}
    for count, name in zip(t.COUNTS, b.LEARNED, strict=True):
        actual = test[name]
        controls = {rule: test[f"{rule}12_{count}"] for rule in ("random", "entropy")}
        mixes = {}
        for key, pool in (("fixed", t.EXPANDED_FIXED), ("combined", b.CONTROLS)):
            mix = best_fixed({k: metrics[k] for k in pool}, metrics[name][0])
            mixes[key] = mix
            if mix:
                controls[key] = sum(p*test[k] for k, p in mix.items())
        if "fixed" in controls:
            fixed_deltas[count] = controls["fixed"][:, 1:]-actual[:, 1:]
        ratios = {k: float(actual[:, 0].mean()/v[:, 0].mean()) for k, v in controls.items()}
        effects = {k: estimate(v[:, 1:]-actual[:, 1:]) for k, v in controls.items()}
        dominant = {s: [k for k in b.CONTROLS if test[k][:, 0].mean() <= actual[:, 0].mean()
                        and test[k][:, j].mean() <= actual[:, j].mean()]
                    for j, s in enumerate(("gpt2", "pythia"), 1)}
        passed = (all(mixes.values()) and not any(dominant.values())
                  and all(.98 <= r <= 1.02 for r in ratios.values())
                  and all(ci[1] > 0 for result in effects.values() for ci in result.values()))
        results[name] = dict(mixes=mixes, ratios=ratios, effects=effects, dominant=dominant, passed=passed)
    ordering = {f"12_vs_{k}": estimate(fixed_deltas[12]-fixed_deltas[k]) for k in (4, 8)
                if k in fixed_deltas and 12 in fixed_deltas}
    ordered = (len(ordering) == 2 and all(ci[1] > 0 for v in ordering.values() for ci in v.values())
               and all(.98 <= r["ratios"]["fixed"] <= 1.02 for r in results.values()))
    return dict(budgets=results, fixed_advantage=ordering, ordering_passed=ordered,
                passed=all(row["passed"] for row in results.values()))


def audit(folder, worker):
    plan = b.PLAN
    meta = check_manifest(folder, worker, plan.seeds(worker))
    assert meta["frozen_fit"] == b.FITS[worker]
    groups = audit_groups(folder, worker, plan, worker, meta)
    check_ranks(folder, worker, groups)
    cut = plan.calibration*t.BATCH
    independent = pythia_groups(groups, read(folder/"pythia.json"), worker, cut)
    data, stats = {}, {}
    eligible = [i for i in range(cut, cut+plan.test*t.BATCH)
                if all(d["rows"][i]["words"] >= 80 for d in groups.values())]
    for k, d in groups.items():
        pythia = losses(independent[k])
        pythia[:cut] = np.nan
        data[k] = np.column_stack([totals(d)[:, 1], *(v.reshape(-1, t.BATCH).mean(1)
                                   for v in (losses(d), pythia))])
        rows, times = d["rows"][cut:], d["timings"][plan.calibration:]
        stats[k] = dict(**ts.summarize(rows, times), peak_bytes=max(m["peak_bytes"] for m in times),
                        mismatches=sum(r["mismatch"] for r in rows) if k in t.ROUTES else None,
                        repeats=repeats(rows)[0], distinct3_80=trigrams(
                            ts.words_in(d["rows"][i]["text"])[:80] for i in eligible)["distinct3"]
                        if eligible else None)
    return dict(**analyze(data, worker, plan.calibration), policies=stats, eligible80=len(eligible)), data


def check_decisions():
    def fake(time, loss):
        rows = np.tile([time, loss, loss], (6, 1)).astype(float)
        rows[:2, 2] = np.nan
        return rows

    data = {k: fake(4, 2) for k in b.CONTROLS}
    data["direct"] = fake(1, 5)
    for i, name in enumerate(b.LEARNED, 1):
        for rule in ("random", "entropy"):
            data[f"{rule}12_{4*i}"] = fake(1+i, 5-i)
        data[name] = fake(1+i, 5-i-.1*i)
    result = analyze(data, 0, 2)
    assert result["passed"] and result["ordering_passed"]
    for col, val in ((0, 4.1), (2, 1.85)):
        changed = {k: v.copy() for k, v in data.items()}
        changed["gain12_12"][2:, col] = val
        result = analyze(changed, 0, 2)
        assert not result["ordering_passed"] and result["passed"] == (col == 2)
    data["gain12_4"][:2, 0] = .5
    result = analyze(data, 0, 2)
    assert not result["passed"] and not result["ordering_passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions for the audit")
    check_design()
    check_decisions()
    print("Verified design, selector digests, calibration and paired decisions", flush=True)
    if args.root:
        report, arrays = {}, {}
        for w, task in enumerate(transfer.TASKS):
            report[task], data = audit(args.root/f"worker{w}", w)
            arrays.update({f"{task}/{k}": v for k, v in data.items()})
        for key in ("passed", "ordering_passed"):
            report[key] = all(report[task][key] for task in transfer.TASKS)
            print(key, report[key])
        ts.save(args.root/"analysis.json", report)
        np.savez_compressed(args.root/"batches.npz", **arrays)
