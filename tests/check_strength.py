"""Verify the selective strength experiment locally or audit two completed workers."""
import argparse
import hashlib
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from check_transfer import check_manifest, check_score, read, ts
from analyze_repeats import summarize as repeats
from check_adaptive import ranks
from check_diversity import trigrams
from check_compact import minimum_total
from check_transfer_timing import pythia_groups
from check_routing import losses, paired, passes, totals
import gain
import rescore
import strength as s
import transfer_timing as t


def check_plan(plan=s.PLAN):
    assert t.BATCH == 16 and plan.test == {s.DISTILL: 360, s.WEIGHTED: 280}.get(plan, 600)
    assert plan.calibration == 0
    assert len(set(plan.policies)) == len(plan.policies) == {s.ALLOCATION: 5, s.WEIGHTED: 7}.get(plan, 6)
    seen = {start+i for start in s.WARMUP.values() for i in range(4)}
    for worker in (0, 1):
        seen.update(t.reader_plan().seeds(worker))
        for repeat in (False, True):
            seen.update(gain.training_seeds(worker, repeat))
            seen.update(t.plan(repeat, gain=True).seeds(worker))
        for earlier in s.WARMUP:
            if earlier != plan:
                seen.update(earlier.seeds(worker))
    for study in s.STUDENTS:
        for worker in (0, 1):
            fit = s.fit_seeds(worker, study)
            assert len(set(fit)) == (288 if study == s.WEIGHTED else 256) and seen.isdisjoint(fit)
            seen.update(fit)
    for worker in (0, 1):
        seeds = plan.seeds(worker)
        assert seen.isdisjoint(seeds) and len(set(seeds)) == plan.test
        seen.update(seeds)
        orders = [plan.order(worker, i) for i in range(len(seeds))]
        for column in zip(*orders, strict=True):
            assert all(column.count(name) == len(seeds)//len(plan.policies) for name in plan.policies)
    assert len(s.parameters(plan)) == {s.PLAN: 2, s.ALLOCATION: 3}.get(plan, 1)
    print("Frozen fits and disjoint, balanced schedules verified.", flush=True)


def check_fit(folder, fit, seeds, *, split=None):
    assert fit["seeds"] == seeds and fit["optimizer"] == s.OPTIMIZER and 0 < fit["seconds"] < np.inf
    hashes = set(fit["hashes"])
    assert len(hashes) == len(fit["hashes"]) == len(seeds)
    assert all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes)
    assert fit.get("split") == split
    if split is not None:
        assert fit["finetune"] == s.FINETUNE and fit["repeat_weight"] == s.REPEAT_WEIGHT
        assert len(fit["emphasized"]) == len(seeds)-split and sum(fit["emphasized"]) > 0
        assert all(type(n) is int and 0 <= n <= t.BATCH*ts.LENGTH for n in fit["emphasized"])
    assert len(fit["losses"]) == len(seeds)
    for i, row in enumerate(fit["losses"]):
        assert len(row) == (1 if split is not None and i < split else 2)
        assert all(0 < value < np.inf for value in row)
    w = np.load(folder/"weights.npy", allow_pickle=False)
    assert w.shape == (2, 1153, 384) and w.dtype == np.float32 and np.isfinite(w).all()
    assert w[0].any() and w[1].any() and not np.array_equal(w[0], w[1])
    assert hashlib.sha256(w.tobytes()).hexdigest() == fit["sha256"]
    return hashes


def check_batches(groups, features, seeds, *, plan=s.PLAN):
    params = s.parameters(plan)
    assert set(groups) == set(plan.policies)
    assert features.shape == (len(seeds)*16, 1153) and features.dtype == np.float32
    assert np.isfinite(features).all() and (features[:, 385:] >= 0).all()
    assert features[:, 0].min() >= 0 and features[:, 0].max() <= np.log(4096)+1e-5
    hashes = [m["draft_sha256"] for m in groups[plan.policies[0]]["timings"]]
    assert len(set(hashes)) == len(seeds) and all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes)
    skipped, scored = {}, {}
    for name in plan.policies:
        rule, step = s.ARMS[name] if plan == s.PLAN else (name, "fixed")
        if name in s.FALLBACK:
            rule = "original"
        rows, times = groups[name]["rows"], groups[name]["timings"]
        assert [m["seed"] for m in times] == seeds
        assert [m["draft_sha256"] for m in times] == hashes
        assert all(m["count"] == 16 and 0 < m["seconds"] < np.inf for m in times)
        assert [(p["seed"], p["index"]) for p in rows] == [(seed, i) for seed in seeds for i in range(16)]
        if name in ("direct", "local", "latent", "weighted", "mean12"):
            assert all("ranking" not in m for m in times)
            assert all(p["refined"] == int(name == "mean12") for p in rows)
        else:
            mean, std, coef = params[rule]
            scores = np.asarray([m["ranking"] for m in times])
            expected = (features[:, :len(mean)]-mean)/std @ coef
            np.testing.assert_allclose(scores, expected.reshape(-1, 16), atol=1e-5, rtol=1e-5)
            if plan == s.PLAN or name in s.FALLBACK:
                reference = groups[rule+"_unit" if plan == s.PLAN else "original"]["timings"]
                np.testing.assert_array_equal(scores, [m["ranking"] for m in reference])
            np.testing.assert_array_equal([p["refined"] for p in rows], ranks(scores) < 8)
        for i, p in enumerate(rows):
            check_score(p)
            assert type(p["eos"]) is bool and p["scored_tokens"] > 0
            score = (p["scored_tokens"], p["nll"])
            assert scored.setdefault(p["text"].strip(), score) == score
            if plan != s.PLAN:
                if rule in params:
                    fallback = s.FALLBACK.get(name, "direct")
                    ref = groups["mean12" if p["refined"] else fallback]["rows"][i]
                    p["mismatch"] = (p["text"], p["eos"]) != (ref["text"], ref["eos"])
                    if plan == s.WEIGHTED and p["refined"]:
                        original = groups["original"]["rows"][i]
                        assert (p["text"], p["eos"]) == (original["text"], original["eos"])
            elif not p["refined"]:
                output = p["text"], p["eos"]
                assert skipped.setdefault(i, output) == output
        if step == "adaptive":
            energy = np.array([m["energy"] for m in times])
            scales = np.array([m["scales"] for m in times])
            assert energy.shape == scales.shape == (len(seeds), 8)
            assert np.isfinite(energy).all() and (energy > 0).all()
            x = energy.clip(s.FIT["low"], s.FIT["high"])
            predicted = s.FIT["scale"] + s.FIT["slope"] * (x-x.mean(1, keepdims=True))
            np.testing.assert_allclose(scales, predicted, rtol=0, atol=2e-7)
            np.testing.assert_allclose(scales.mean(1), s.FIT["scale"], rtol=0, atol=2e-7)
    return set(hashes)


def summarize(groups, pythia, *, plan=s.PLAN):
    """Pool equal-sized devices, resampling the same whole batches within each."""
    stats, repeat_rates, contrasts = {}, {}, {}
    n = len(groups[plan.policies[0]]["rows"])
    eligible = [i for i in range(n) if all(g["rows"][i]["words"] >= 80 for g in groups.values())]
    assert eligible and n % 32 == 0
    batches = n//32
    rng = np.random.default_rng({s.PLAN: 20261234, s.ALLOCATION: 20261235,
                                 s.DISTILL: 20261236, s.WEIGHTED: 20261237}[plan])
    weights = np.hstack([rng.multinomial(batches, np.full(batches, 1/batches), size=10000)
                         for _ in range(2)])
    weights = np.vstack([np.ones(2*batches), weights])
    seconds = {}
    by_worker, affected, repeat_counts = {}, {}, {}
    for name, data in groups.items():
        rows = data["rows"]
        rep, counts = repeats(rows)
        # The decision uses the all-draft rates below.
        refined = np.array([p["refined"] for p in rows], dtype=bool)
        rep["space_repeats_by_route"] = dict(refined=int(counts[refined, 1].sum()),
                                             skipped=int(counts[~refined, 1].sum()))
        pairs, spaces = (weights @ counts[:, :2].reshape(-1, 16, 2).sum(1)).T
        repeat_rates[name] = 100 * spaces/pairs
        if plan != s.PLAN:
            repeat_counts[name] = counts[:, 1]
            affected[name] = 100 * (weights @ (counts[:, 1] > 0).reshape(-1, 16).sum(1))/n
            denom, numer = counts[:, :2].reshape(2, -1, 2).sum(1).T
            by_worker[name] = 100 * numer/denom
        words, elapsed = totals(data).T
        seconds[name] = elapsed.reshape(2, batches).sum(1)
        first80 = trigrams(ts.words_in(rows[i]["text"])[:80] for i in eligible)
        stats[name] = dict(drafts=n, gpt2=float(losses(data).mean()), pythia=float(losses(pythia[name]).mean()),
                           repeats=rep, first80=first80, matched=len(eligible), mean_words=float(words.sum()/n),
                           eos=sum(p["eos"] for p in rows), words_per_second=float(words.sum()/elapsed.sum()),
                           median_ms=float(1000*np.median(elapsed)), p95_ms=float(1000*np.quantile(elapsed, .95)),
                           peak_bytes=max(m["peak_bytes"] for m in data["timings"]))
        if name.endswith("_adaptive"):
            scales = np.array([m["scales"] for m in data["timings"]])
            stats[name].update(scale_std=float(scales.std()), scale_range=[float(scales.min()), float(scales.max())])

    def compare(candidate, control):
        a, b = groups[candidate], groups[control]
        result = paired(a, b, weights)
        other = paired(pythia[candidate], pythia[control], weights)
        ratio = seconds[candidate]/seconds[control]
        delta = repeat_rates[control]-repeat_rates[candidate]
        diversity = stats[candidate]["first80"]["distinct3"] - stats[control]["first80"]["distinct3"]
        result.update(pythia_gain=other["gain"], pythia_by_worker=other["gain_by_worker"],
                      time_ratio_by_worker=ratio.tolist(), distinct3_change=diversity,
                      repeat_drop_pp=float(delta[0]), repeat_interval=np.quantile(delta[1:], [.025, .975]).tolist(),
                      changed_routes=sum(x["refined"] != y["refined"] for x, y in zip(a["rows"], b["rows"], strict=True)),
                      passed=bool(passes(result) and passes(other) and np.all((.98 <= ratio) & (ratio <= 1.02))
                                  and delta[0] >= 0 and diversity >= -.002))
        if plan != s.PLAN:
            changes = affected[candidate]-affected[control]
            drops = by_worker[control]-by_worker[candidate]
            result.update(repeat_drop_by_worker_pp=drops.tolist(), affected_change_pp=float(changes[0]),
                          affected_interval=np.quantile(changes[1:], [.025, .975]).tolist())
            if plan in s.STUDENTS and candidate not in s.FALLBACK:
                del result["passed"]  # Descriptive full-branch controls only
            else:
                result["passed"] = bool(result["passed"] and result["repeat_interval"][0] > 0
                                        and drops.min() > 0 and changes[0] <= 1.
                                        and result["reference_matches"] == n)
        contrasts[candidate+"_vs_"+control] = result

    if plan in s.STUDENTS:
        second = "weighted" if plan == s.WEIGHTED else "latent"
        compare("hybrid", "original")
        compare("local", "direct")
        compare(second, "direct")
        if plan == s.WEIGHTED:
            compare("targeted", "original")
            compare("targeted", "hybrid")
            compare("weighted", "local")
        else:
            compare("local", "latent")
        compare("mean12", "direct")
        # On the frozen skipped subset compare the student and teacher against direct.
        skip = np.array([not p["refined"] for p in groups["original"]["rows"]])
        assert (skip.reshape(-1, 16).sum(1) == 8).all()
        skipped = {name: dict(repeated_pairs=int(repeat_counts[name][skip].sum()),
                              gpt2=float(losses(groups[name])[skip].mean()),
                              pythia=float(losses(pythia[name])[skip].mean()))
                   for name in ("direct", "local", second, "mean12")}
        report = dict(stats=stats, contrasts=contrasts, skipped=skipped,
                      hybrid_passed=contrasts["hybrid_vs_original"]["passed"])
        if plan == s.WEIGHTED:
            report["targeted_passed"] = contrasts["targeted_vs_original"]["passed"]
        return report
    if plan == s.ALLOCATION:
        compare("balanced", "original")
        compare("expanded", "original")
        compare("balanced", "expanded")
        a, b = repeat_counts["direct"], repeat_counts["mean12"]
        floor = int(minimum_total(a, b))
        skipped = np.array([not p["refined"] for p in groups["original"]["rows"]])
        bound = dict(minimum_pairs=floor, original_pairs_above_minimum=int(np.where(skipped, a, b).sum())-floor,
                     skipped_direct=int(a[skipped].sum()), skipped_if_refined=int(b[skipped].sum()))
        assert bound["original_pairs_above_minimum"] >= 0
        return dict(stats=stats, contrasts=contrasts, hindsight=bound,
                    balanced_passed=contrasts["balanced_vs_original"]["passed"])

    for rule in ("original", "compact"):
        compare(rule+"_fixed", rule+"_unit")
        compare(rule+"_adaptive", rule+"_fixed")
        compare(rule+"_adaptive", rule+"_unit")
    for step in ("unit", "fixed", "adaptive"):
        compare("compact_"+step, "original_"+step)
    fixed = contrasts["original_fixed_vs_original_unit"]["passed"]
    adaptive = fixed and contrasts["original_adaptive_vs_original_fixed"]["passed"]
    return dict(stats=stats, contrasts=contrasts, fixed_passed=fixed, adaptive_passed=adaptive)


def analyze(root, *, plan=s.PLAN):
    pooled = {k: dict(rows=[], timings=[]) for k in plan.policies}
    rescored = {k: dict(rows=[], timings=[]) for k in plan.policies}
    seen = set()
    for worker in (0, 1):
        folder = root/f"worker{worker}"
        seeds = plan.seeds(worker)
        meta = check_manifest(folder, worker, seeds, corpus=0)
        assert meta["fit"] == s.FIT and meta["original"] == t.READER_FIT
        if plan in s.STUDENTS:
            fit_hashes = check_fit(folder, meta["distillation"], s.fit_seeds(worker, plan),
                                   split=256 if plan == s.WEIGHTED else None)
            assert seen.isdisjoint(fit_hashes)
            seen.update(fit_hashes)
        else:
            digests = s.ALLOCATION_FITS if plan == s.ALLOCATION else dict(compact=s.COMPACT_FIT)
            assert all(meta[k] == v for k, v in digests.items())
        assert meta["orders"] == [list(plan.order(worker, i)) for i in range(len(seeds))]
        assert meta["cuda_graph"] is False and 0 < meta["setup_seconds"] < np.inf
        groups = {name: read(folder/f"{name}.json") for name in plan.policies}
        assert all(m["peak_bytes"] > 0 for data in groups.values() for m in data["timings"])
        hashes = check_batches(groups, np.load(folder/"features.npy", allow_pickle=False), seeds, plan=plan)
        assert seen.isdisjoint(hashes)
        seen.update(hashes)
        other = pythia_groups(groups, read(folder/"pythia.json"), worker, 0)
        for target, source in ((pooled, groups), (rescored, other)):
            for name in plan.policies:
                for field in ("rows", "timings"):
                    target[name][field].extend(source[name][field])
    report = summarize(pooled, rescored, plan=plan)
    if plan in s.STUDENTS:
        fits = [read(root/f"worker{i}"/"manifest.json")["distillation"] for i in (0, 1)]
        assert fits[0]["sha256"] != fits[1]["sha256"]
        report["fits"] = [{key: fit[key] for key in ("seconds", "sha256", "optimizer")} for fit in fits]
        if plan == s.WEIGHTED:
            for entry, fit in zip(report["fits"], fits, strict=True):
                entry.update(split=fit["split"], finetune=fit["finetune"], repeat_weight=fit["repeat_weight"],
                             emphasized=sum(fit["emphasized"]))
    ts.save(root/"analysis.json", report)
    print({k: v for k, v in report.items() if k.endswith("_passed")})


def check_weighting():
    # Isolated pair, teacher-approved repeat, run of three, and a row boundary.
    pred = torch.tensor([[1, 1, 2, 2, 3, 3, 3], [3, 4, 4, 5, 6, 7, 7]])
    ids = torch.tensor([[1, 9, 2, 2, 3, 8, 3], [0, 9, 4, 5, 6, 0, 1]])
    mask = torch.tensor([[0, 1, 0, 0, 0, 1, 0], [0, 1, 0, 0, 0, 1, 1]], dtype=torch.bool)
    assert torch.equal(s.repeat_errors(pred, ids), mask)
    logits = torch.nn.functional.one_hot(pred, 10).float().requires_grad_()
    value, count = s.weighted_loss(logits, ids)
    plain = torch.nn.functional.cross_entropy(logits.transpose(1, 2), ids)
    grad, = torch.autograd.grad(plain, logits)
    value.backward()
    assert count == 5 and s.REPEAT_WEIGHT == 7
    torch.testing.assert_close(logits.grad, torch.where(mask.unsqueeze(-1), 7*grad, grad))


def check_decision():
    """A pooled win must not hide a loss or timing imbalance on one card."""
    def group(loss, times=(1., 1.)):
        rows = [dict(text="a b "*40, scored_tokens=1, nll=v, words=80,
                     adjacent_repeats=0, refined=i < 8, eos=False) for v in loss for i in range(16)]
        return dict(rows=rows, timings=[dict(seconds=t, peak_bytes=1, scales=[s.FIT["scale"]]*8) for t in times])

    groups = {name: group((3., 3.)) for name in s.ARMS}
    groups["original_fixed"] = group((2., 2.))
    groups["original_adaptive"] = group((1., 1.))
    rows = groups["original_unit"]["rows"]
    rows[0].update(text="a a "+"a b "*39, adjacent_repeats=2)
    rows[-1].update(text="b b "+"a b "*39, adjacent_repeats=1)
    good = summarize(groups, groups)
    assert good["stats"]["original_unit"]["repeats"]["space_repeats_by_route"] == dict(refined=2, skipped=1)
    assert len(good["contrasts"]) == 9 and good["adaptive_passed"]
    assert good["contrasts"]["original_fixed_vs_original_unit"]["gain"]["value"] == 1.
    assert not summarize(groups, dict(groups, original_fixed=group((1., 3.1))))["fixed_passed"]
    shifted = dict(groups, original_fixed=group((2., 2.), (.97, 1.03)))
    assert not summarize(shifted, shifted)["adaptive_passed"]

    # Only the last eight rows in each batch benefit. An oracle should flip all routes.
    groups = {name: group((2., 2.)) for name in s.ALLOCATION.policies}
    for name, data in groups.items():
        for i, row in enumerate(data["rows"]):
            useful = i % 16 >= 8
            row["refined"] = dict(direct=False, mean12=True, balanced=useful,
                                  expanded=not useful, original=not useful)[name]
            if name not in ("direct", "mean12"):
                row["mismatch"] = False
            if useful and not row["refined"]:
                row.update(nll=3., text="b b "+"a b "*39, adjacent_repeats=1)
    result = summarize(groups, groups, plan=s.ALLOCATION)
    assert result["balanced_passed"]
    assert result["hindsight"] == dict(minimum_pairs=0, original_pairs_above_minimum=16,
                                        skipped_direct=16, skipped_if_refined=0)
    assert result["contrasts"]["balanced_vs_original"]["changed_routes"] == 32
    row = groups["balanced"]["rows"][0]
    row["mismatch"] = True
    assert not summarize(groups, groups, plan=s.ALLOCATION)["balanced_passed"]
    row["mismatch"] = False
    for row in groups["balanced"]["rows"][16:24]:
        row.update(text="b b "+"a b "*39, adjacent_repeats=1)
    assert not summarize(groups, groups, plan=s.ALLOCATION)["balanced_passed"]

    groups = {name: group((2., 2.)) for name in s.DISTILL.policies}
    for name, data in groups.items():
        for i, row in enumerate(data["rows"]):
            selected = i % 16 < 8
            if name in ("hybrid", "original"):
                row.update(refined=selected, mismatch=False)
            else:
                row.update(refined=name == "mean12")
            if name == "direct" or (name == "original" and not selected):
                row.update(nll=3., text="b b "+"a b "*39, adjacent_repeats=1)
    result = summarize(groups, groups, plan=s.DISTILL)
    assert result["hybrid_passed"] and result["skipped"]["direct"]["repeated_pairs"] == 16
    assert result["contrasts"]["hybrid_vs_original"]["changed_routes"] == 0
    groups["hybrid"]["rows"][8]["mismatch"] = True
    assert not summarize(groups, groups, plan=s.DISTILL)["hybrid_passed"]
    groups["targeted"] = groups.pop("hybrid")
    groups["weighted"] = groups.pop("latent")
    groups["hybrid"] = groups["original"]
    assert not summarize(groups, groups, plan=s.WEIGHTED)["targeted_passed"]
    groups["targeted"]["rows"][8]["mismatch"] = False
    result = summarize(groups, groups, plan=s.WEIGHTED)
    assert result["targeted_passed"] and not result["hybrid_passed"]
    assert result["contrasts"]["targeted_vs_hybrid"]["passed"]
    assert result["skipped"]["weighted"]["repeated_pairs"] == 0


@torch.no_grad()
def smoke(plan=s.PLAN):
    """On CPU compare each actual partial pass to independently decoded full branches."""
    torch.set_num_threads(3)
    _, model, codec, bpe, _ = ts.load_hierarchy("cpu", 1., 1.)
    tokens = []

    def pick(logits):
        tokens.append(logits.argmax(-1))
        return tokens[-1]

    opts = dict(temperature=1., top_k=0, top_p=1., use_kv_cache=True, return_latent=True)
    runtime = SimpleNamespace(model=model, tokenizer=SimpleNamespace(vqvae=codec), sampling=opts,
                              eos=bpe.eos_token_id, decoder=codec.decoder, pick_tokens=pick,
                              decode=lambda ids: ts.decoded(ids, bpe)["text"])
    params = s.parameters(plan)
    predictors = {k: gain.Predictor(torch.from_numpy(v)) for k, v in params.items()}
    seed = {s.PLAN: 612310, s.ALLOCATION: 612311, s.DISTILL: 612312, s.WEIGHTED: 612630}[plan]
    local = None
    sizes = []
    if plan in s.STUDENTS:
        split = 1 if plan == s.WEIGHTED else None
        fit_seeds = [612631, 612632] if plan == s.WEIGHTED else [612313, 612314]
        with TemporaryDirectory() as tmp, patch.object(t, "initial_codes", lambda _: model.draw_initial(16)):
            folder = Path(tmp)
            students, fit = s.distill(runtime, fit_seeds, folder, split=split)
            check_fit(folder, fit, fit_seeds, split=split)
            w = torch.from_numpy(np.load(folder/"weights.npy", allow_pickle=False))

        def apply(name, z):
            sizes.append((name, len(z)))
            return students[name](z)
        local = {k: lambda z, k=k: apply(k, z) for k in students}
    torch.manual_seed(seed)
    _, draft, _ = t.draft(runtime, model.draw_initial(16), 8, "entropy")
    mean = t.refine(model, codec, runtime.eos, draft, 11, "mean")
    with (patch.object(t, "initial_codes", lambda _: model.draw_initial(16)),
          patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "reset_peak_memory_stats"),
          patch.object(torch.cuda, "max_memory_allocated", return_value=0),
          patch.object(t, "refine", wraps=t.refine) as calls):
        groups, features = s.run_batches(runtime, predictors, 0, [seed], plan=plan, local=local)
        expected = {s.PLAN: [8]*6, s.ALLOCATION: [8, 8, 8, 16], s.DISTILL: [8, 8, 16],
                    s.WEIGHTED: [8, 8, 8, 16]}[plan]
        assert [len(c.args[3]) for c in calls.call_args_list] == expected
        assert sizes == {s.DISTILL: [("local", 8), ("local", 16), ("latent", 16)],
                         s.WEIGHTED: [("local", 8), ("weighted", 8), ("local", 16),
                                      ("weighted", 16)]}.get(plan, [])
    for name, ids in zip(plan.order(0, 0), tokens, strict=True):
        step = s.ARMS[name][1] if plan == s.PLAN else "fixed"
        record, = groups[name]["timings"]
        if name in ("mean12", "direct", "local", "latent", "weighted"):
            idx = np.arange(16 if name == "mean12" else 0)
        else:
            idx = np.argsort(-np.asarray(record["ranking"]), kind="stable")[:8]
        target = draft.clone()
        if name in ("hybrid", "targeted", "local", "latent", "weighted"):
            # Independent implementation including both zero-padded endpoints.
            matrix = w[1 if name in ("latent", "weighted", "targeted") else 0]
            a, b, c = matrix[:-1].chunk(3)
            target += draft @ b + matrix[-1]
            target[:, 1:] += draft[:, :-1] @ a
            target[:, :-1] += draft[:, 1:] @ c
            student = students[s.FALLBACK.get(name, name)]
            torch.testing.assert_close(target, student(draft), atol=1e-5, rtol=1e-5)
        if step == "adaptive":
            energy = (mean[idx]-draft[idx]).double().square().mean((1, 2)).numpy()
            np.testing.assert_allclose(energy, record["energy"], atol=1e-7)
            scale = torch.tensor(record["scales"])[:, None, None]
        else:
            scale = 1. if step == "unit" else s.FIT["scale"]
        target[idx] = mean[idx] if step == "unit" else torch.lerp(draft[idx], mean[idx], scale)
        assert torch.equal(ids, codec.decoder(target).argmax(-1)), name
    print("All", len(tokens), "arms matched full-branch token IDs.", flush=True)
    del runtime, model, codec, calls
    s.score_gpt2(groups, "cpu")
    check_batches(groups, features, [seed], plan=plan)
    if plan != s.PLAN:
        assert not any(p.get("mismatch") for data in groups.values() for p in data["rows"])
    report = rescore.score_policies(groups, 0, 0, device="cpu")
    pythia = pythia_groups(groups, report, 0, 0)
    assert np.isfinite([losses(group) for group in pythia.values()]).all()
    print("Both scorers and audit passed on", len(report["scores"]), "unique texts.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    s.add_plan_args(parser)
    parser.add_argument("root", nargs="?", type=Path)
    args = parser.parse_args()
    check_plan(args.plan)
    check_weighting()
    check_decision()
    if args.smoke:
        smoke(args.plan)
    if args.root:
        analyze(args.root, plan=args.plan)
