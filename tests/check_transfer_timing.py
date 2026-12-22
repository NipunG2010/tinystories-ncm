"""Audit transfer timing, then compare policies separately on each corpus."""
import argparse
from pathlib import Path
import re

import numpy as np

from check_transfer import check_manifest, check_score, read, ts
from check_adaptive import ranks
from check_diversity import trigrams
from analyze_repeats import summarize as repeats
from check_routing import best_fixed, compare, dominating, losses, paired, passes, totals
import transfer
import transfer_timing as t


def audit(folder, worker, repeat=False):
    seeds = t.seeds(worker, repeat)
    meta = check_manifest(folder, worker, seeds)
    assert meta.get("repeat", False) is repeat
    assert meta["cuda_graph"] is False and meta["calibration"] == t.CALIBRATION
    assert meta["orders"] == [list(t.order(worker, i, repeat)) for i in range(len(seeds))]
    groups = {}
    for name in (t.REPEAT if repeat else t.POLICIES):
        data = groups[name] = read(folder/f"{name}.json")
        rows, times = data["rows"], data["timings"]
        assert [(p["seed"], p["index"]) for p in rows] == [
            (s, i) for s in seeds for i in range(t.BATCH)]
        assert [m["seed"] for m in times] == seeds
        for p in rows:
            check_score(p)
            assert type(p["eos"]) is bool and p["refined"] in (0, 1)
        hashes = [m["draft_sha256"] for m in times]
        assert len(set(hashes)) == len(seeds) and all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes)
        assert hashes == [m["draft_sha256"] for m in groups["direct"]["timings"]]
        for m in times:
            assert m["count"] == t.BATCH and 0 < m["seconds"] < np.inf and m["peak_bytes"] > 0
        flags = np.array([p["refined"] for p in rows])
        if name in t.EXPANDED_FIXED:
            assert (flags == int(name in t.MEAN_LEVELS)).all()
            assert all("ranking" not in m for m in times)
            continue
        rule, level, count = t.ROUTES[name]
        scores = np.array([m["ranking"] for m in times])
        assert scores.shape == (len(seeds), t.BATCH) and np.isfinite(scores).all()
        if rule == "entropy":
            assert 0 <= scores.min() and scores.max() <= np.log((4096, 8192)[worker])+1e-5
        elif rule == "margin":
            assert scores.max() <= 0
        else:
            assert 0 <= scores.min() and scores.max() < 1
        if name != rule:
            assert np.array_equal(scores, [m["ranking"] for m in groups[rule]["timings"]])
        assert np.array_equal(flags, ranks(scores) < count)
        for i, p in enumerate(rows):
            branch = f"mean{level}" if p["refined"] else "direct"
            p["mismatch"] = p["text"] != groups[branch]["rows"][i]["text"]
    return groups


def evaluate(groups, worker, *, expanded=False):
    # Calibrate the time budget and fixed mixture without using held-out rows.
    policies = t.REPEAT if expanded else t.POLICIES
    groups = {k: groups[k] for k in policies}
    controls = t.EXPANDED_FIXED if expanded else t.FIXED
    cut = t.CALIBRATION*t.BATCH
    valid = np.isfinite([losses(d)[:cut] for d in groups.values()]).all(0)
    assert valid.any()
    metrics = {k: (float(totals(groups[k])[:t.CALIBRATION, 1].mean()),
                   float(losses(groups[k])[:cut][valid].mean())) for k in controls}
    test = {k: dict(rows=d["rows"][cut:], timings=d["timings"][t.CALIBRATION:])
            for k, d in groups.items()}
    scores = {k: losses(d) for k, d in test.items()}
    common = np.isfinite(list(scores.values())).all(0)
    assert common.any()
    eligible = [i for i in range(len(common)) if all(d["rows"][i]["words"] >= 80 for d in test.values())]
    stats = {}
    for k, d in test.items():
        rows, times = d["rows"], d["timings"]
        ms = totals(d)[:, 1]*1000
        assert len(ms) == t.TEST
        s = stats[k] = ts.summarize(rows, times)
        s.update(passage_nll=float(scores[k][common].mean()), mean_ms=float(ms.mean()),
                 median_ms=float(np.median(ms)), p95_ms=float(np.quantile(ms, .95)),
                 peak_bytes=max(m["peak_bytes"] for m in times),
                 mismatches=sum(p["mismatch"] for p in rows) if k in t.ROUTES else None,
                 repeats=repeats(rows)[0], distinct3_80=trigrams(
                     ts.words_in(rows[i]["text"])[:80] for i in eligible)["distinct3"] if eligible else None)
    rng = np.random.default_rng(20261221+worker)
    draws = rng.multinomial(t.TEST, np.full(t.TEST, 1/t.TEST), 10000)
    weights = np.vstack((np.ones(t.TEST, dtype=int), draws))
    summary = dict(common_scored=int(common.sum()), eligible80=len(eligible), policies=stats)

    def at_budget(selector, random):
        budget = float(totals(groups[selector])[:t.CALIBRATION, 1].mean())
        mix = best_fixed(metrics, budget)
        calibration = dict(budget_seconds=budget, seconds_and_loss=metrics, mixture=mix, scored=int(valid.sum()))
        entropy = test[selector]
        alternatives = (*controls, random) if expanded else (*controls, random, "margin")
        comparisons = {k: paired(entropy, test[k], weights, common, workers=1) for k in alternatives}
        faster = dominating(comparisons, controls)
        fixed = None
        if mix:
            loss = sum(p*scores[k] for k, p in mix.items())
            loss[~common] = np.nan
            cost = sum(p*totals(test[k]) for k, p in mix.items())
            fixed = compare(entropy, loss, cost, weights, workers=1)
            fixed.update(expected_ms=float(cost[:, 1].mean()*1000), expected_loss=float(np.nanmean(loss)))
        random_ok = passes(comparisons[random])
        fixed_ok = fixed is not None and passes(fixed) and not faster
        return dict(calibration=calibration, **({} if expanded else summary),
                    entropy_vs=comparisons, faster_lower_loss=faster,
                    fixed_mixture=fixed, random_passed=random_ok, fixed_passed=fixed_ok,
                    passed=random_ok and fixed_ok)

    if not expanded:
        return at_budget("entropy", "random")
    budgets = {"entropy": at_budget("entropy", "random")}
    for count in t.COUNTS:
        budgets[f"entropy12_{count}"] = at_budget(f"entropy12_{count}", f"random12_{count}")
    return dict(**summary, budgets=budgets, passed=budgets["entropy12_8"]["passed"])


def analyze(root, repeat=False):
    report = {}
    for worker, task in enumerate(transfer.TASKS):
        groups = audit(root/f"worker{worker}", worker, repeat)
        r = report[task] = evaluate(groups, worker)
        print(task, "random", r["entropy_vs"]["random"], "mixture", r["fixed_mixture"],
              "faster with lower loss", r["faster_lower_loss"], "passed", r["passed"])
        if repeat:
            extra = r["expanded"] = evaluate(groups, worker, expanded=True)
            print(task, "level twelve, eight rows", extra["budgets"]["entropy12_8"])
    report["passed"] = all(v["passed"] for v in report.values())
    if repeat:
        report["level12_passed"] = all(report[k]["expanded"]["passed"] for k in transfer.TASKS)
    ts.save(root/"analysis.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--repeat", action="store_true")
    analyze(**vars(parser.parse_args()))
