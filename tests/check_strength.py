"""Verify the selective strength experiment locally or audit two completed workers."""
import argparse
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from check_transfer import check_manifest, check_score, read, ts
from analyze_repeats import summarize as repeats
from check_adaptive import ranks
from check_diversity import trigrams
from check_transfer_timing import pythia_groups
from check_routing import losses, paired, passes, totals
import gain
import rescore
import strength as s
import transfer_timing as t


def check_plan():
    assert t.BATCH == 16 and len(s.ARMS) == 6 and s.PLAN.test == 600
    seen = set()
    for worker in (0, 1):
        seen.update(t.reader_plan().seeds(worker) + gain.training_seeds(worker, True))
    for worker in (0, 1):
        seeds = s.PLAN.seeds(worker)
        assert seen.isdisjoint(seeds) and len(set(seeds)) == 600
        seen.update(seeds)
        orders = [s.PLAN.order(worker, i) for i in range(len(seeds))]
        for column in zip(*orders, strict=True):
            assert all(column.count(name) == 100 for name in s.ARMS)
    s.parameters()
    print("Frozen fits and disjoint, balanced schedules verified.", flush=True)


def check_batches(groups, features, seeds):
    params = s.parameters()
    assert features.shape == (len(seeds)*16, 1153) and features.dtype == np.float32
    assert np.isfinite(features).all() and (features[:, 385:] >= 0).all()
    assert features[:, 0].min() >= 0 and features[:, 0].max() <= np.log(4096)+1e-5
    hashes = [m["draft_sha256"] for m in groups["original_unit"]["timings"]]
    assert len(set(hashes)) == len(seeds) and all(re.fullmatch("[a-f0-9]{64}", h) for h in hashes)
    skipped, scored = {}, {}
    for name, (rule, step) in s.ARMS.items():
        rows, times = groups[name]["rows"], groups[name]["timings"]
        assert [m["seed"] for m in times] == seeds
        assert [m["draft_sha256"] for m in times] == hashes
        assert all(m["count"] == 16 and 0 < m["seconds"] < np.inf for m in times)
        assert [(p["seed"], p["index"]) for p in rows] == [(seed, i) for seed in seeds for i in range(16)]
        mean, std, coef = params[rule]
        scores = np.asarray([m["ranking"] for m in times])
        expected = (features[:, :len(mean)]-mean)/std @ coef
        np.testing.assert_allclose(scores, expected.reshape(-1, 16), atol=1e-5, rtol=1e-5)
        unit = groups[rule+"_unit"]["timings"]
        np.testing.assert_array_equal(scores, [m["ranking"] for m in unit])
        np.testing.assert_array_equal([p["refined"] for p in rows], ranks(scores) < 8)
        for i, p in enumerate(rows):
            check_score(p)
            assert type(p["eos"]) is bool and p["scored_tokens"] > 0
            score = (p["scored_tokens"], p["nll"])
            assert scored.setdefault(p["text"].strip(), score) == score
            if not p["refined"]:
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


def summarize(groups, pythia):
    """Pool equal-sized devices, resampling the same whole batches within each."""
    stats, repeat_rates, contrasts = {}, {}, {}
    n = len(groups["original_unit"]["rows"])
    eligible = [i for i in range(n) if all(g["rows"][i]["words"] >= 80 for g in groups.values())]
    assert eligible and n % 32 == 0
    batches = n//32
    rng = np.random.default_rng(20261234)
    weights = np.hstack([rng.multinomial(batches, np.full(batches, 1/batches), size=10000)
                         for _ in range(2)])
    weights = np.vstack([np.ones(2*batches), weights])
    seconds = {}
    for name, data in groups.items():
        rows = data["rows"]
        rep, counts = repeats(rows)
        # Post hoc breakdown only. The decision uses the all-draft rates below.
        refined = np.array([p["refined"] for p in rows], dtype=bool)
        rep["space_repeats_by_route"] = dict(refined=int(counts[refined, 1].sum()),
                                             skipped=int(counts[~refined, 1].sum()))
        pairs, spaces = (weights @ counts[:, :2].reshape(-1, 16, 2).sum(1)).T
        repeat_rates[name] = 100 * spaces/pairs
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
        contrasts[candidate+"_vs_"+control] = result

    for rule in ("original", "compact"):
        compare(rule+"_fixed", rule+"_unit")
        compare(rule+"_adaptive", rule+"_fixed")
        compare(rule+"_adaptive", rule+"_unit")
    for step in ("unit", "fixed", "adaptive"):
        compare("compact_"+step, "original_"+step)
    fixed = contrasts["original_fixed_vs_original_unit"]["passed"]
    adaptive = fixed and contrasts["original_adaptive_vs_original_fixed"]["passed"]
    return dict(stats=stats, contrasts=contrasts, fixed_passed=fixed, adaptive_passed=adaptive)


def analyze(root):
    pooled = {k: dict(rows=[], timings=[]) for k in s.ARMS}
    rescored = {k: dict(rows=[], timings=[]) for k in s.ARMS}
    seen = set()
    for worker in (0, 1):
        folder = root/f"worker{worker}"
        seeds = s.PLAN.seeds(worker)
        meta = check_manifest(folder, worker, seeds, corpus=0)
        assert meta["fit"] == s.FIT and meta["original"] == t.READER_FIT and meta["compact"] == s.COMPACT_FIT
        assert meta["orders"] == [list(s.PLAN.order(worker, i)) for i in range(len(seeds))]
        assert meta["cuda_graph"] is False and 0 < meta["setup_seconds"] < np.inf
        groups = {name: read(folder/f"{name}.json") for name in s.ARMS}
        assert all(m["peak_bytes"] > 0 for data in groups.values() for m in data["timings"])
        hashes = check_batches(groups, np.load(folder/"features.npy", allow_pickle=False), seeds)
        assert seen.isdisjoint(hashes)
        seen.update(hashes)
        other = pythia_groups(groups, read(folder/"pythia.json"), worker, 0)
        for target, source in ((pooled, groups), (rescored, other)):
            for name in s.ARMS:
                for field in ("rows", "timings"):
                    target[name][field].extend(source[name][field])
    report = summarize(pooled, rescored)
    ts.save(root/"analysis.json", report)
    print("Fixed passed", report["fixed_passed"], "adaptive passed", report["adaptive_passed"])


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


@torch.inference_mode()
def smoke():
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
    predictors = {k: gain.Predictor(torch.from_numpy(v)) for k, v in s.parameters().items()}
    seed = 612310
    torch.manual_seed(seed)
    _, draft, _ = t.draft(runtime, model.draw_initial(16), 8, "entropy")
    mean = t.refine(model, codec, runtime.eos, draft, 11, "mean")
    with (patch.object(t, "initial_codes", lambda _: model.draw_initial(16)),
          patch.object(torch.cuda, "synchronize"), patch.object(torch.cuda, "reset_peak_memory_stats"),
          patch.object(torch.cuda, "max_memory_allocated", return_value=0),
          patch.object(t, "refine", wraps=t.refine) as calls):
        groups, features = s.run_batches(runtime, predictors, 0, [seed])
        assert [len(c.args[3]) for c in calls.call_args_list] == [8]*6
    for name, ids in zip(s.PLAN.order(0, 0), tokens, strict=True):
        _, step = s.ARMS[name]
        record, = groups[name]["timings"]
        idx = np.argsort(-np.asarray(record["ranking"]), kind="stable")[:8]
        target = draft.clone()
        if step == "adaptive":
            energy = (mean[idx]-draft[idx]).double().square().mean((1, 2)).numpy()
            np.testing.assert_allclose(energy, record["energy"], atol=1e-7)
            scale = torch.tensor(record["scales"])[:, None, None]
        else:
            scale = 1. if step == "unit" else s.FIT["scale"]
        target[idx] = mean[idx] if step == "unit" else torch.lerp(draft[idx], mean[idx], scale)
        assert torch.equal(ids, codec.decoder(target).argmax(-1)), name
    print("All six partial passes matched full-branch token IDs.", flush=True)
    s.score_gpt2(groups, "cpu")
    check_batches(groups, features, [seed])
    report = rescore.score_policies(groups, 0, 0, device="cpu")
    pythia = pythia_groups(groups, report, 0, 0)
    assert np.isfinite([losses(group) for group in pythia.values()]).all()
    print("Both scorers and audit passed on", len(report["scores"]), "unique texts.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("root", nargs="?", type=Path)
    args = parser.parse_args()
    check_plan()
    check_decision()
    if args.smoke:
        smoke()
    if args.root:
        analyze(args.root)
