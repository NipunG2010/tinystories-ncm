"""Check true partial-batch refinement against both full paths and audit timings."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from check_tinystories import ts
from check_adaptive import audit_passage, audit_recipe, benefit
from analyze_refinement import read
from analyze_repeats import summarize as repeats
from check_diversity import trigrams
from check_replay import repeated_phrase
from check_sncm import review_pairs
import adaptive
import replay
import routing as r


CALIBRATION = 16  # batches per worker, timing only


@torch.inference_mode()
def check():
    torch.set_num_threads(3)
    assert r.seeds(0)+r.seeds(1) == list(range(29000, 29128))
    assert r.seeds(0, True)+r.seeds(1, True) == list(range(33000, 33128))
    assert r.seeds(0, level9=True)+r.seeds(1, level9=True) == list(range(37000, 37576))
    blocks = r.orders(0, False, True)
    assert [b[::-1] for b in blocks] == r.orders(1, False, True)
    assert all(set(position) == set(r.LEVEL9) for position in zip(*blocks[1:], strict=True))
    check_paired()
    parts = ts.load_hierarchy("cpu", .5, 1.)
    _, model, codec, bpe, _ = parts
    coupler = replay.load_conditioned(model, codec)
    editor = replay.load_editor(ts.ROOT/"results/tinystories/edits-v2", bpe, "cpu")
    fold = replay.duplicate_filter(bpe, "cpu")
    for policy, depth, passes in (("direct9", 9, 0), ("direct10", 10, 0), ("refined7", 7, 1)):
        eager, _, _, cfg = r.recipe(parts, coupler, editor, fold, policy, 16)
        audit_recipe(cfg, depth)
        torch.manual_seed(420000)
        output = eager(1)
        reference, _ = replay.prepare_recipe(parts, coupler, editor, depth, "early", .5, 2,
                                             refinements=passes)
        model.schedule.update({8: 1., 16: 1.})
        torch.manual_seed(420000)
        assert output[0, -1] == passes and torch.equal(output[:, :-1], fold(reference(1)))
        print("Fixed depth verified", policy, flush=True)
    pair, _ = adaptive.prepare(parts, coupler, editor, fold)
    torch.manual_seed(420001)
    _, scores, direct, refined = pair(16)
    calls = []

    def tracked(model, codec, eos, z, index, choice):
        calls.append(len(z))
        return adaptive.refine(model, codec, eos, z, index, choice)

    # Obtain the ninth-level logits from the normal KV-cached sampler, independently
    # of the stand-alone refinement pass. Replace only the last draw by its mean.
    logits9 = []
    sampler = model.pair_sampler

    def inspect(net, logits, temp, top_k, top_p):
        if logits.size(1) == 76:
            logits9.append(logits)
        return sampler(net, logits, temp, top_k, top_p)

    model.pair_sampler = inspect
    torch.manual_seed(420001)
    z = parts[0](16, 9, trajectory=True)[:, 7]
    model.pair_sampler = sampler
    logits, = logits9
    q = model._soft_code_embedding(logits, 8, 1.)
    latent, _ = codec.vq.get_next_autoregressive_input(8, z.clone(), q)
    next_ids = codec.decoder(latent).argmax(-1)
    for _ in range(2):
        next_ids, _ = editor.edit(next_ids, .6)
    next_ids = fold(next_ids)
    assert not torch.equal(next_ids, refined)
    for policy in ("entropy", "random9", "probability", "next_refined", "next_entropy", "next_random8"):
        _, run, refresh, cfg = r.recipe(parts, coupler, editor, fold, policy, 16)
        is_next = policy.startswith("next_")
        assert cfg["mean_level"] == (9 if is_next else 12)
        torch.manual_seed(420001)
        refresh()
        with patch.object(r, "refine", tracked):
            output = run(16)
        mask = output[:, -1].bool()
        assert int(mask.sum()) == {"random9": 9, "next_refined": 16}.get(policy, 8)
        if policy.endswith("entropy"):
            assert mask.equal(scores[:, 0] >= scores[:, 0].topk(8).values[-1])
        assert torch.equal(output[:, :-1], torch.where(mask[:, None], next_ids if is_next else refined, direct))
        print("Routed branch verified", policy, flush=True)
    assert calls == [8, 9, 8, 16, 8, 8]
    for policy in r.PRIMARY:
        generate, _, _, _ = r.recipe(parts, coupler, editor, fold, policy, 1)
        torch.manual_seed(420002)
        result = generate(1)
        if policy == "direct":
            plain = result[0, :-1]
        elif policy == "refined":
            full = result[0, :-1]
        elif policy == "entropy":
            routed = result[0]
        assert result.shape == (1, 129)
    assert torch.equal(routed[:-1], full if routed[-1] else plain)
    print("Single-request selection verified.")


def audit(folder, worker, size, repeat, level9=False):
    meta = read(folder/"manifest.json")
    assert meta.get("repeat", False) is repeat
    assert meta.get("level9", False) is level9 and not (level9 and repeat)
    assert meta["worker"] == worker and meta["seeds"] == r.seeds(worker, repeat, level9)
    blocks = r.orders(worker, repeat, level9)
    assert meta["order"] == blocks[0]
    if level9:
        assert size == 16 and meta["blocks"] == blocks
    cases = (*r.CASES, *r.FIXED_DEPTHS) if repeat else r.CASES
    if level9:
        cases = r.LEVEL9
    assert meta["revisions"] == ts.REVISIONS and meta["dtype"] == "amp" and "T4" in meta["hardware"]
    seeds = [s + (1000 if size == 1 else 0) for s in meta["seeds"]]
    groups = {}
    for name in (r.PRIMARY if size == 1 else cases):
        data = groups[name] = read(folder/f"{name}-{size}.json")
        cfg, rows, times = data["settings"], data["rows"], data["timings"]
        audit_recipe(cfg, r.FIXED_DEPTHS.get(name, 8))
        assert cfg["policy"] == name and cfg["final_pass"] == "selected mean"
        if level9:
            assert cfg["mean_level"] == (None if name.startswith("direct") else
                                         9 if name.startswith("next_") else 12)
        assert cfg["cuda_graph"] == (size == 16) and cfg["peak_bytes"] > 0
        assert cfg["threshold"] == (r.THRESHOLD if size == 1 and name == "entropy" else None)
        assert [(t["seed"], t["count"], t["offset"]) for t in times] == [(s, size, 0) for s in seeds]
        assert all(0 < t["seconds"] < np.inf for t in times)
        assert [(p["seed"], p["index"]) for p in rows] == [(s, i) for s in seeds for i in range(size)]
        mask = np.array([p["refined"] for p in rows]).reshape(-1, size)
        assert np.isin(mask, [0, 1]).all()
        rule = name.removeprefix("next_")
        if rule.startswith(("direct", "refined")):
            assert (mask == int(rule.startswith("refined"))).all()
        elif size == 16:
            count = int(rule[6:]) if rule.startswith("random") else 8
            assert (mask.sum(1) == count).all()
        if size == 16:
            assert 0 < cfg["capture_seconds"] < np.inf
            scored = data["rows"] = read(folder/f"{name}-scored.json")
            for raw, p in zip(rows, scored, strict=True):
                assert raw.items() <= p.items()
                audit_passage(p)
        else:
            assert "capture_seconds" not in cfg
            for p in rows:
                assert 0 <= p["native_tokens"] <= ts.LENGTH and p["eos"] == (p["native_tokens"] < ts.LENGTH)
                p["words"] = len(ts.words_in(p["text"]))
    for name, data in groups.items():
        if name in r.FIXED_DEPTHS:
            continue  # Different number of levels, no eight-level reference.
        full = "next_refined" if name.startswith("next_") else "refined"
        for i, p in enumerate(data["rows"]):
            branch = full if p["refined"] else "direct"
            p["mismatch"] = p["text"] != groups[branch]["rows"][i]["text"]
    return groups


def losses(data):
    return np.array([p["nll"]/p["scored_tokens"] if p["scored_tokens"] else np.nan
                     for p in data["rows"]])


def totals(data):
    words = np.array([p["words"] for p in data["rows"]]).reshape(-1, 16).sum(1)
    seconds = [t["seconds"] for t in data["timings"]]
    return np.column_stack((words, seconds))


def compare(entropy, control_loss, control_totals, weights, *, workers=2):
    """Positive gain favors entropy. Resample the same batches for scores and time."""
    def estimate(x):
        return dict(value=float(x[0]), interval=np.quantile(x[1:], [.025, .975]).tolist())

    ew, et = (weights @ totals(entropy)).T
    cw, ct = (weights @ control_totals).T
    delta = (control_loss-losses(entropy)).reshape(-1, 16)
    valid = np.isfinite(delta)
    counts = weights @ valid.sum(1)
    assert counts.min() > 0
    sums = np.nansum(delta, axis=1)
    by_worker = [float(np.nanmean(block)) for block in np.split(delta, workers)]
    return dict(paired=int(counts[0]), gain=estimate((weights @ sums)/counts),
                gain_by_worker=by_worker, time_ratio=estimate(et/ct),
                throughput_ratio=estimate((ew/et)/(cw/ct)))


def paired(entropy, control, weights, common=None, *, workers=2):
    control_loss = losses(control)
    if common is not None:
        control_loss[~common] = np.nan
    result = compare(entropy, control_loss, totals(control), weights, workers=workers)
    pairs = list(zip(entropy["rows"], control["rows"], strict=True))
    result["identical_texts"] = sum(a["text"] == b["text"] for a, b in pairs)
    if "mismatch" in control["rows"][0]:
        result["different_decisions"] = sum(a["refined"] != b["refined"] for a, b in pairs)
        control_loss[[a["mismatch"] or b["mismatch"] for a, b in pairs]] = np.nan
        clean = compare(entropy, control_loss, totals(control), weights, workers=workers)
        result["reference_matches"] = clean["paired"]
        result["gain_on_matches"] = clean["gain"]
    return result


def check_paired():
    # Two batches per GPU. Use the same resampled indices for both policies.
    control = dict(rows=[dict(words=4, text="a", nll=6, scored_tokens=2, refined=0, mismatch=False)
                         for _ in range(64)], timings=[dict(seconds=2)]*4)
    entropy = dict(rows=[dict(p, nll=4, refined=1) for p in control["rows"]],
                   timings=[dict(seconds=1)]*4)
    entropy["rows"][0].update(text="b", nll=8, mismatch=True)
    control["rows"][-1].update(nll=0, scored_tokens=0)
    weights = np.array([[1, 1, 1, 1], [2, 0, 0, 2], [0, 2, 2, 0]])
    result = paired(entropy, control, weights)
    assert result["paired"] == 63 and result["gain"]["value"] == 61/63
    assert result["reference_matches"] == 62 and result["gain_on_matches"]["interval"] == [1., 1.]
    assert result["time_ratio"]["value"] == .5 and result["throughput_ratio"]["value"] == 2.
    assert result["identical_texts"] == 63 and result["different_decisions"] == 64
    metrics = {"direct": (1., 4.), "direct9": (3., 2.), "refined": (4., 3.),
               "next_refined": (2., 3.5)}
    assert best_fixed(metrics, 2.) == {"direct": .5, "direct9": .5}
    assert best_fixed(metrics, 4.) == {"direct9": 1.}
    assert best_fixed(metrics, .5) is None
    assert not passes(result)  # speed ratio outside the prespecified tolerance
    result["time_ratio"]["value"] = 1.02
    assert passes(result)
    result["gain"]["interval"][0] = 0.
    assert not passes(result)
    # Held-out fixed mixture takes two seconds at a loss of three. One unscored
    # direct passage must also drop out of the paired comparison against random.
    cases = {k: dict(rows=[dict(p, nll=loss*2) for p in entropy["rows"]],
                     timings=[dict(seconds=seconds)]*4)
             for k, (seconds, loss) in metrics.items()}
    cases.update(next_entropy=dict(rows=entropy["rows"], timings=control["timings"]),
                 next_random8=control, entropy=entropy, random8=control)
    cases["direct"]["rows"][1].update(nll=0, scored_tokens=0)
    result = level9_comparison(cases, weights, best_fixed(metrics, 2.))
    assert result["passed"] and not result["faster_lower_loss"]
    assert result["fixed_mixture"]["expected_loss"] == 3.
    assert result["fixed_mixture"]["expected_ms"] == 2000.
    assert result["fixed_mixture"]["paired"] == result["next_entropy_vs"]["next_random8"]["paired"] == 62
    assert not level9_comparison(cases, weights, None)["passed"]


def time_matched(comparison):
    return .98 <= comparison["time_ratio"]["value"] <= 1.02


def passes(comparison):
    return (time_matched(comparison) and
            comparison["gain"]["interval"][0] > 0 and min(comparison["gain_by_worker"]) > 0)


def selection_diagnostic(pooled, weights, prefix=""):
    """Separate selection on reference branches from numerical differences at execution."""
    delta = losses(pooled["direct"])-losses(pooled[prefix+"refined"])
    results = {}
    for name in ("entropy", "random8"):
        mask = np.array([p["refined"] for p in pooled[prefix+name]["rows"]], bool)
        record = results[name] = benefit(delta, mask, weights[1:])
        record.update(selected=float(np.nanmean(delta[mask])), skipped=float(np.nanmean(delta[~mask])))
        if np.isfinite(delta).all():
            np.testing.assert_allclose(record["gain"], (record["selected"]-record["skipped"])/4,
                                       atol=1e-12)
    return results


FIXED = ("direct", "direct9", "next_refined", "refined")


def dominating(comparisons, fixed):
    return [k for k in fixed if comparisons[k]["time_ratio"]["value"] > 1
            and comparisons[k]["gain"]["value"] < 0]


def best_fixed(metrics, budget):
    """Minimize calibration loss over whole-batch mixtures at a mean time budget."""
    # A linear objective with one cost bound needs at most two settings.
    candidates = []
    for left, (t, _) in metrics.items():
        if t > budget:
            continue
        candidates.append({left: 1.})
        for right, (u, _) in metrics.items():
            if t < budget < u:
                fraction = (budget-t)/(u-t)
                candidates.append({left: 1.-fraction, right: fraction})
    return min(candidates, key=lambda mix: sum(metrics[k][1]*p for k, p in mix.items()), default=None)


def calibrate(workers):
    data = {name: dict(rows=[p for w in workers for p in w[name]["rows"][:16*r.BLOCK]],
                       timings=[t for w in workers for t in w[name]["timings"][:r.BLOCK]])
            for name in r.LEVEL9}
    common = np.isfinite([losses(d) for d in data.values()]).all(0)
    assert common.any()
    metrics = {k: (float(totals(data[k])[:, 1].mean()), float(losses(data[k])[common].mean()))
               for k in FIXED}
    budget = float(totals(data["next_entropy"])[:, 1].mean())
    return dict(budget_seconds=budget, seconds_and_loss=metrics, scored=int(common.sum()),
                mixture=best_fixed(metrics, budget))


def level9_comparison(pooled, weights, mixture):
    selector = pooled["next_entropy"]
    scores = {k: losses(d) for k, d in pooled.items()}
    common = np.isfinite(list(scores.values())).all(0)
    comparisons = {name: paired(selector, d, weights, common) for name, d in pooled.items()
                   if name != "next_entropy"}
    result = dict(next_entropy_vs=comparisons, faster_lower_loss=dominating(comparisons, FIXED),
                  passed=False)
    if mixture:
        loss = sum(p*scores[k] for k, p in mixture.items())
        cost = sum(p*totals(pooled[k]) for k, p in mixture.items())
        loss[~common] = np.nan
        comparison = result["fixed_mixture"] = compare(selector, loss, cost, weights)
        comparison.update(expected_ms=float(cost[:, 1].mean()*1000),
                          expected_loss=float(np.nanmean(loss)))
        result["passed"] = passes(comparisons["next_random8"]) and passes(comparison)
    return result


def evaluate(workers, size, start=0, mixture=None):
    # Workers have disjoint seeds. Concatenate in worker order after splitting each one.
    pooled = {}
    stats = {}
    for name in workers[0]:
        rows = [p for w in workers for p in w[name]["rows"][start*size:]]
        times = [t for w in workers for t in w[name]["timings"][start:]]
        pooled[name] = dict(rows=rows, timings=times)
        ms = np.array([t["seconds"] for t in times])*1000
        record = stats[name] = dict(samples=len(rows), mean_ms=float(ms.mean()),
            median_ms=float(np.median(ms)), p95_ms=float(np.quantile(ms, .95)),
            words_per_second=sum(p["words"] for p in rows)*1000/float(ms.sum()),
            mismatches=None if name in r.FIXED_DEPTHS else sum(p["mismatch"] for p in rows),
            refined=sum(p["refined"] for p in rows),
            peak_bytes=[w[name]["settings"]["peak_bytes"] for w in workers])
        record["fraction_refined"] = record["refined"]/len(rows)
        if size == 16:
            record.update(ts.summarize(rows, times), repeats=repeats(rows)[0],
                          repeated_six=sum(repeated_phrase(p["text"]) for p in rows),
                          capture_seconds=[w[name]["settings"]["capture_seconds"] for w in workers])
    if size == 1:
        return stats
    eligible = [i for i in range(len(pooled["direct"]["rows"]))
                if all(group["rows"][i]["words"] >= 80 for group in pooled.values())]
    batches = len(pooled["direct"]["timings"])//2
    rng = np.random.default_rng(20261221)
    draws = [rng.multinomial(batches, np.full(batches, 1/batches), 10000) for _ in workers]
    # Row zero is the observed result. Resample separately within each GPU.
    weights = np.vstack((np.ones(2*batches, dtype=int), np.hstack(draws)))
    for name, data in pooled.items():
        rows = data["rows"]
        stats[name]["distinct3_80"] = trigrams(ts.words_in(rows[i]["text"])[:80]
                                               for i in eligible)["distinct3"]
        stats[name]["passage_nll"] = float(np.mean([p["nll"]/p["scored_tokens"] for p in rows
                                                    if p["scored_tokens"]]))
    comparisons = {name: paired(pooled["entropy"], data, weights)
                   for name, data in pooled.items() if name != "entropy"}
    result = dict(eligible80=len(eligible), policies=stats, entropy_vs=comparisons,
                  selection_diagnostic=selection_diagnostic(pooled, weights))
    if "next_entropy" in pooled:
        result.update(level9_comparison(pooled, weights, mixture))
        result["next_selection_diagnostic"] = selection_diagnostic(pooled, weights, "next_")
    return result


def reader_pilot(root, workers, control):
    """Prepare only the first session's pilot. Identical texts are automatic ties."""
    models = ("entropy", control)
    rows = {k: [p for w in workers for p in w[k]["rows"][CALIBRATION*16:]] for k in models}
    differing = [i for i, (a, b) in enumerate(zip(*rows.values(), strict=True))
                 if a["text"] != b["text"]]
    rng = np.random.default_rng(20261222)
    sample = rng.choice(differing, 48, replace=False)
    packets, private = root/"reader-pilot", root/"reader-keys"
    packets.mkdir(exist_ok=True)
    private.mkdir(exist_ok=True)
    for reader in range(1, 4):
        indices = rng.permutation(sample)
        pairs, keys = review_pairs(rows, models, 20261222+reader, matched=True, indices=indices)
        for i, pair, key in zip(indices, pairs, keys, strict=True):
            assert pair["A"] != pair["B"] and pair.keys() == {"id", "A", "B"}
            assert {key[s]["model"] for s in "AB"} == set(models)
            for side in "AB":
                p = rows[key[side]["model"]][i]
                assert pair[side] == p["text"]
                assert (key[side]["seed"], key[side]["index"]) == (p["seed"], p["index"])
        ts.save(packets/f"reader-{reader}.json", pairs)
        ts.save(private/f"reader-{reader}.json", keys)


def analyze(root):
    meta = read(root/"worker0/manifest.json")
    repeat, level9 = meta.get("repeat", False), meta.get("level9", False)
    workers = [audit(root/f"worker{i}", i, 16, repeat, level9) for i in range(2)]
    if level9:
        calibration = calibrate(workers)
        test = evaluate(workers, 16, r.BLOCK, calibration["mixture"])
        ts.save(root/"analysis.json", dict(calibration=calibration, held_out=test))
        print("Fixed calibration", calibration)
        print("Random", test["next_entropy_vs"]["next_random8"])
        print("Fixed mixture", test.get("fixed_mixture"), "passed", test["passed"])
        print("Faster fixed settings with lower loss", test["faster_lower_loss"])
        return
    calibration = {name: float(np.mean([t["seconds"] for w in workers
                                        for t in w[name]["timings"][:CALIBRATION]]))
                   for name in r.CASES if name.startswith("random") or name == "entropy"}
    control = min((name for name in calibration if name.startswith("random")),
                  key=lambda name: abs(calibration[name]-calibration["entropy"]))
    test = evaluate(workers, 16, CALIBRATION)
    comparison = test["entropy_vs"][control]
    matched = time_matched(comparison)
    single = evaluate([audit(root/f"worker{i}", i, 1, repeat) for i in range(2)], 1)
    report = dict(calibration_seconds=calibration, control=control, time_matched=matched,
                  held_out=test, full=evaluate(workers, 16), single=single)
    if repeat:
        report["passed"] = passes(comparison)
        report["faster_lower_loss"] = dominating(test["entropy_vs"], (*r.FIXED_DEPTHS, "direct", "refined"))
    ts.save(root/"analysis.json", report)
    if matched and not repeat:
        reader_pilot(root, workers, control)
    print("Chosen control", control, "matched", matched, comparison)
    for name, s in test["policies"].items():
        print(name, "words/s", round(s["words_per_second"]), "PPL", round(s["gen_ppl"], 4),
              "D3@80", round(s["distinct3_80"], 4), "repeats", s["repeats"]["space_repeats"],
              "mismatches", s["mismatches"])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        analyze(Path(sys.argv[1]))
