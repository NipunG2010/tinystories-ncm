"""Audit transfer timing, then compare policies separately on each corpus."""
import argparse
import hashlib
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
import gain as g
import judge
import rescore


def check_gain(folder, corpus, groups, repeat=False, *, seeds=None):
    training = read(folder/"training.json")
    if seeds is None:
        seeds = g.training_seeds(corpus, repeat)
    assert training["seeds"] == seeds and 0 < training["seconds"] < np.inf
    hashes = training["hashes"]
    assert len(hashes) == len(set(hashes)) == len(seeds)
    assert all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes)
    test = groups["direct"]["timings"]
    assert set(hashes).isdisjoint(m["draft_sha256"] for m in test)
    assert set(seeds).isdisjoint(m["seed"] for m in test)
    for name in ("direct", "refined"):
        rows = training[name]
        assert [(p["seed"], p["index"]) for p in rows] == [
            (s, i) for s in seeds for i in range(t.BATCH)]
        for p in rows:
            check_score(p)

    def matrix(file, batches):
        x = np.load(folder/file, allow_pickle=False)
        assert x.shape == (batches*t.BATCH, 1153) and x.dtype == np.float32
        assert np.isfinite(x).all() and (x[:, 385:] >= 0).all()
        assert 0 <= x[:, 0].min() and x[:, 0].max() <= np.log(8192 if corpus else 4096)+1e-5
        return x

    x = matrix("training.npy", len(seeds))
    params = g.fit(x, training["direct"], training["refined"])
    np.testing.assert_allclose(params, training["params"], atol=1e-6, rtol=1e-5)
    mean, scale, coef = np.asarray(training["params"], dtype=np.float32)
    timed = matrix("features.npy", len(test))
    entropy = [m["ranking"] for m in groups["entropy12_8"]["timings"]]
    np.testing.assert_array_equal(timed[:, 0].reshape(-1, t.BATCH), entropy)
    predictions = [m["ranking"] for m in groups["gain12_8"]["timings"]]
    expected = (timed-mean)/scale @ coef
    np.testing.assert_allclose(expected.reshape(-1, t.BATCH), predictions, atol=1e-5, rtol=1e-5)
    scored = np.isfinite(losses(dict(rows=training["direct"])) - losses(dict(rows=training["refined"])))
    return dict(seconds=training["seconds"], paired=int(scored.sum()), features=x.shape[1])


def audit(folder, worker, repeat=False, gain=False, *, readers=False):
    study = t.reader_plan() if readers else t.plan(repeat, gain)
    corpus = 0 if readers else worker
    meta = check_manifest(folder, worker, study.seeds(worker), corpus=corpus)
    assert meta.get("reader_fit") == (t.READER_FIT if readers else None)
    assert meta.get("repeat", False) is repeat and meta.get("gain", False) is gain
    return audit_groups(folder, worker, study, corpus, meta)


def audit_records(folder, worker, study, meta):
    seeds = study.seeds(worker)
    assert meta["cuda_graph"] is False and meta["calibration"] == study.calibration
    assert meta["orders"] == [list(study.order(worker, i)) for i in range(len(seeds))]
    groups = {}
    for name in study.policies:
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
    return groups


def audit_groups(folder, worker, study, corpus, meta):
    seeds = study.seeds(worker)
    groups = audit_records(folder, worker, study, meta)
    for name, data in groups.items():
        rows, times = data["rows"], data["timings"]
        flags = np.array([p["refined"] for p in rows])
        if name in t.EXPANDED_FIXED:
            assert (flags == int(name in t.MEAN_LEVELS)).all()
            assert all("ranking" not in m for m in times)
            continue
        rule, level, count = t.ROUTES[name]
        scores = np.array([m["ranking"] for m in times])
        assert scores.shape == (len(seeds), t.BATCH) and np.isfinite(scores).all()
        if rule == "entropy":
            assert 0 <= scores.min() and scores.max() <= np.log(8192 if corpus else 4096)+1e-5
        elif rule == "margin":
            assert scores.max() <= 0
        elif rule == "random":
            assert 0 <= scores.min() and scores.max() < 1
        if name != rule and rule in groups:
            assert np.array_equal(scores, [m["ranking"] for m in groups[rule]["timings"]])
        assert np.array_equal(flags, ranks(scores) < count)
        for i, p in enumerate(rows):
            branch = f"mean{level}" if p["refined"] else "direct"
            p["mismatch"] = p["text"] != groups[branch]["rows"][i]["text"]
    return groups


def pythia_groups(groups, report, worker, cut):
    """Change held-out losses only. Keep GPT-2 calibration and measured timings."""
    assert report["worker"] == worker and report["dtype"] == "torch.float32"
    assert report["model"] == rescore.MODEL and report["revision"] == rescore.REVISION
    assert 0 < report["seconds"] < np.inf
    scores = report["scores"]
    used = set()
    rescored = {}
    for name, data in groups.items():
        rows = data["rows"][:cut]
        for p in data["rows"][cut:]:
            digest = hashlib.sha256(p["text"].strip().encode()).hexdigest()
            nll, tokens = scores[digest]
            assert 0 < nll < np.inf and type(tokens) is int and 0 < tokens < 2047
            used.add(digest)
            rows.append(dict(p, nll=nll, scored_tokens=tokens))
        rescored[name] = dict(data, rows=rows)
    assert used == scores.keys()
    return rescored


def judge_labels(report, worker, design, prompts):
    """Validate the exact prompt manifest and decode constrained A/B/T predictions."""
    assert report["worker"] == worker and report["model"] == judge.MODEL
    assert report["revision"] == judge.REVISION and report["labels"] == "ABT"
    assert report["dtype"] == "torch.float16" and report["parameters"] == 4022468096
    assert all(0 < report[k] < np.inf for k in ("seconds", "setup_seconds"))
    assert report["design"] == design
    logits = np.asarray(report["logits"], dtype=float)
    assert len(logits) == len(prompts) and np.isfinite(logits).all()
    if len(prompts):
        assert logits.shape == (len(prompts), 3)
    logits = logits.reshape(-1, 3)
    labels = logits.argmax(axis=1)
    labels[(logits == logits.max(axis=1, keepdims=True)).sum(axis=1) > 1] = 2
    return labels.reshape(-1, 2).T


def judge_results(groups, report, worker):
    """Only an order-stable preference counts as a win or loss. Report instability separately."""
    design, prompts = judge.sample(groups, worker)
    first, second = judge_labels(report, worker, design, prompts)
    wins = (first == 0) & (second == 1)
    losses = (first == 1) & (second == 0)
    ties = (first == 2) & (second == 2)
    unstable = ~(wins | losses | ties)
    seeds = design["seeds"]
    scores = np.full((len(seeds), t.BATCH), .5)
    for (seed, i), win, loss in zip(design["pairs"], wins, losses, strict=True):
        scores[seeds.index(seed), i] = 1 if win else 0 if loss else .5
    rng = np.random.default_rng(20261226+worker)
    draws = rng.choice(scores.mean(axis=1), (10000, len(seeds))).mean(axis=1)
    return dict(model=report["model"], revision=report["revision"], seconds=report["seconds"],
                setup_seconds=report["setup_seconds"], drafts=scores.size, identical=scores.size-len(first),
                differing=len(first), learned_wins=int(wins.sum()), entropy_wins=int(losses.sum()),
                stable_ties=int(ties.sum()), inconsistent=int(unstable.sum()),
                always_a=int(((first == 0) & (second == 0)).sum()),
                always_b=int(((first == 1) & (second == 1)).sum()),
                preference_on_different=float(.5 + (wins.mean()-losses.mean())/2) if len(first) else None,
                preference=float(scores.mean()), interval=np.quantile(draws, [.025, .975]).tolist())


def evaluate(groups, worker, *, expanded=False, gain=False, readers=False, study=None):
    # Calibrate the time budget and fixed mixture without using held-out rows.
    if readers:
        gain = True
    if study is None:
        study = t.reader_plan() if readers else t.plan(expanded, gain)
    groups = {k: groups[k] for k in study.policies}
    controls = t.EXPANDED_FIXED if expanded or gain else t.FIXED
    cut = study.calibration*t.BATCH
    valid = np.isfinite([losses(d)[:cut] for d in groups.values()]).all(0)
    assert valid.any()
    metrics = {k: (float(totals(groups[k])[:study.calibration, 1].mean()),
                   float(losses(groups[k])[:cut][valid].mean())) for k in controls}
    test = {k: dict(rows=d["rows"][cut:], timings=d["timings"][study.calibration:])
            for k, d in groups.items()}
    scores = {k: losses(d) for k, d in test.items()}
    common = np.isfinite(list(scores.values())).all(0)
    assert common.any()
    eligible = [i for i in range(len(common)) if all(d["rows"][i]["words"] >= 80 for d in test.values())]
    stats = {}
    for k, d in test.items():
        rows, times = d["rows"], d["timings"]
        ms = totals(d)[:, 1]*1000
        assert len(ms) == study.test
        s = stats[k] = ts.summarize(rows, times)
        s.update(passage_nll=float(scores[k][common].mean()), mean_ms=float(ms.mean()),
                 median_ms=float(np.median(ms)), p95_ms=float(np.quantile(ms, .95)),
                 peak_bytes=max(m["peak_bytes"] for m in times),
                 mismatches=sum(p["mismatch"] for p in rows) if k in t.ROUTES else None,
                 repeats=repeats(rows)[0], distinct3_80=trigrams(
                     ts.words_in(rows[i]["text"])[:80] for i in eligible)["distinct3"] if eligible else None)
    rng = np.random.default_rng(20261221+worker)
    draws = rng.multinomial(study.test, np.full(study.test, 1/study.test), 10000)
    weights = np.vstack((np.ones(study.test, dtype=int), draws))
    summary = dict(common_scored=int(common.sum()), eligible80=len(eligible), policies=stats)

    def at_budget(selector, random, *others):
        budget = float(totals(groups[selector])[:study.calibration, 1].mean())
        mix = best_fixed(metrics, budget)
        calibration = dict(budget_seconds=budget, seconds_and_loss=metrics, mixture=mix, scored=int(valid.sum()))
        routed = test[selector]
        comparisons = {k: paired(routed, test[k], weights, common, workers=1)
                       for k in (*controls, random, *others)}
        faster = dominating(comparisons, controls)
        fixed = None
        if mix:
            loss = sum(p*scores[k] for k, p in mix.items())
            loss[~common] = np.nan
            cost = sum(p*totals(test[k]) for k, p in mix.items())
            fixed = compare(routed, loss, cost, weights, workers=1)
            fixed.update(expected_ms=float(cost[:, 1].mean()*1000), expected_loss=float(np.nanmean(loss)))
        random_ok = passes(comparisons[random])
        fixed_ok = fixed is not None and passes(fixed) and not faster
        return dict(calibration=calibration, **({} if expanded or gain else summary),
                    **{"gain_vs" if t.ROUTES[selector][0] == "gain" else "entropy_vs": comparisons},
                    faster_lower_loss=faster,
                    fixed_mixture=fixed, random_passed=random_ok, fixed_passed=fixed_ok,
                    passed=random_ok and fixed_ok)

    if gain:
        if "small12_8" in groups:
            summary["small"] = at_budget("small12_8", "random12_8", "entropy12_8", "gain12_8")
        learned = at_budget("gain12_8", "random12_8", "entropy12_8")
        learned["entropy_passed"] = passes(learned["gain_vs"]["entropy12_8"])
        learned["passed"] = learned["passed"] and learned["entropy_passed"]
        return dict(**summary, learned=learned, entropy=at_budget("entropy12_8", "random12_8"),
                    passed=learned["passed"])
    if not expanded:
        return at_budget("entropy", "random", "margin")
    budgets = {"entropy": at_budget("entropy", "random")}
    for count in t.COUNTS:
        budgets[f"entropy12_{count}"] = at_budget(f"entropy12_{count}", f"random12_{count}")
    return dict(**summary, budgets=budgets, passed=budgets["entropy12_8"]["passed"])


def analyze(root, repeat=False, gain=False):
    report = {}
    for worker, task in enumerate(transfer.TASKS):
        folder = root/f"worker{worker}"
        groups = audit(folder, worker, repeat, gain)
        if gain:
            training = check_gain(folder, worker, groups, repeat)
            r = report[task] = evaluate(groups, worker, gain=True)
            r["training"] = training
            if repeat:
                study = t.plan(repeat=True, gain=True)
                scores = read(folder/"pythia.json")
                independent = pythia_groups(groups, scores, worker, study.calibration*t.BATCH)
                result = r["pythia"] = evaluate(independent, worker, gain=True)
                assert result["learned"]["calibration"] == r["learned"]["calibration"]
                result["scoring"] = {k: v for k, v in scores.items() if k != "scores"}
                result["scoring"]["distinct_texts"] = len(scores["scores"])
                r["gpt2_passed"] = r["passed"]
                r["passed"] = r["gpt2_passed"] and result["passed"]
                r["qwen"] = judge_results(groups, read(root/f"qwen{worker}.json"), worker)
                print(task, "exploratory Qwen preference", r["qwen"])
            print(task, "learned vs entropy", r["learned"]["gain_vs"]["entropy12_8"],
                  "passed", r["passed"])
            continue
        r = report[task] = evaluate(groups, worker)
        print(task, "random", r["entropy_vs"]["random"], "mixture", r["fixed_mixture"],
              "faster with lower loss", r["faster_lower_loss"], "passed", r["passed"])
        if repeat:
            extra = r["expanded"] = evaluate(groups, worker, expanded=True)
            print(task, "level twelve, eight rows", extra["budgets"]["entropy12_8"])
    report["passed"] = all(v["passed"] for v in report.values())
    if repeat and not gain:
        report["level12_passed"] = all(report[k]["expanded"]["passed"] for k in transfer.TASKS)
    ts.save(root/"analysis.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--repeat", action="store_true", help="With --gain, audit the 4,096-pair replication")
    parser.add_argument("--gain", action="store_true")
    analyze(**vars(parser.parse_args()))
