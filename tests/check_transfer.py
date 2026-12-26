"""Verify cached vs stand-alone refinement, then audit the private transfer pilot."""
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf

from check_tinystories import ts
from check_adaptive import evaluate
from analyze_refinement import read
import transfer as t
import transfer_timing as timing
import gain
from models.next_concept import NextConceptTransformer
from models.vqvae import VQVAE


@torch.inference_mode()
def check():
    torch.set_num_threads(2)
    assert set(t.seeds(0)).isdisjoint(t.seeds(1))
    used = set(t.seeds(0)+t.seeds(1))
    for worker, task in enumerate(t.TASKS):
        for repeat, batches in ((False, 1024), (True, 256)):
            fit = gain.training_seeds(worker, repeat)
            assert len(fit) == len(set(fit)) == batches and used.isdisjoint(fit)
            used.update(fit)
        for study, count in ((timing.plan(), 8), (timing.plan(repeat=True), 16),
                             (timing.plan(gain=True), 10), (timing.plan(repeat=True, gain=True), 10)):
            policies = study.policies
            fresh = study.seeds(worker)
            assert len(set(fresh)) == (600 if count == 10 else 576) and used.isdisjoint(fresh)
            used.update(fresh)
            assert len(set(policies)) == count
            for split in (range(study.calibration), range(study.calibration, len(fresh))):
                orders = [study.order(worker, i) for i in split]
                for position in zip(*orders, strict=True):
                    assert all(position.count(k) == len(split)//len(policies) for k in policies)
        torch.manual_seed(123)
        cfg = OmegaConf.load(t.config_path(worker))
        cfg.model.update(n_layer=2, n_embd=48, n_head=3, vocab_size=[32]*(11+worker))
        cfg.tokenizer.vqvae.update(embed_dim=24, in_vocab_size=128, vqvae_vocab_size=[32]*12)
        codec = VQVAE(**cfg.tokenizer.vqvae).eval()
        model = NextConceptTransformer(codec, cfg.model).eval()
        if worker:
            # Make omitted convolutions and off-by-one shared biases detectable.
            for conv, bias in zip(model.post_upsample_convs, model.lm_heads.biases, strict=True):
                conv.weight.normal_(std=.03)
                bias.normal_()
        initial = torch.tensor([[3], [5]])
        eos = (0, 101)[worker]
        options = dict(temperature=1., top_k=0, top_p=1., use_kv_cache=True,
                       return_latent=True, return_trajectory=True)
        state = torch.get_rng_state()
        codes, scores, arms = t.trace(model, codec, eos, initial, options, verify=True)
        torch.set_rng_state(state)
        with patch.object(codec.vq, "get_next_autoregressive_input",
                          wraps=codec.vq.get_next_autoregressive_input) as resize:
            expected, direct = model.generate(initial, torch.full_like(initial, eos), max_levels=8, **options)
            assert [call.args[0] for call in resize.call_args_list] == list(range(7))
        assert torch.equal(codes, expected) and torch.equal(arms["direct"], direct[:, -1])
        torch.set_rng_state(state)
        full, trajectory = model.generate(initial, torch.full_like(initial, eos), **options)
        reconstructed, = codec.vq.idx_to_zhats(full, return_zlevels=False)
        assert torch.equal(trajectory, torch.stack(reconstructed, dim=1))
        assert torch.equal(trajectory[:, :8], direct)
        assert torch.equal(trajectory[:, -1], codec.vq.idx_to_z_q(full))
        check_quantization(codec.vq, trajectory[:, -1])
        assert list(arms) == list(t.BRANCHES)
        assert scores.shape == (2, 2) and torch.isfinite(scores).all()
        for name in t.BRANCHES[1:]:
            assert torch.isfinite(arms[name]).all() and not torch.equal(arms[name], arms["direct"])
        print(task, "cached logits, eight-level prefix and draft match", flush=True)
        check_timing(model, codec, eos, options)
        print(task, "timed branches, selected rows and sampling verified", flush=True)


def check_quantization(vq, z):
    """Skipping unused histories must leave the codes and requested tensors identical."""
    codes, full, resized = vq.z_to_idx(z, return_zhats=True, return_zlevels=True)
    assert torch.equal(vq.z_to_idx(z), codes)
    for options, expected in ((dict(return_zhats=True), full), (dict(return_zlevels=True), resized)):
        ids, levels = vq.z_to_idx(z, **options)
        assert torch.equal(ids, codes)
        assert all(torch.equal(a, b) for a, b in zip(levels, expected, strict=True))


def check_timing(model, codec, eos, options):
    initial = torch.arange(16).view(-1, 1)
    runtime = SimpleNamespace(model=model, tokenizer=SimpleNamespace(vqvae=codec),
                              eos=eos, sampling=options, decoder=codec.decoder,
                              pick_tokens=lambda x: x.argmax(-1))
    state = torch.get_rng_state()
    codes, scores, arms = t.trace(model, codec, eos, initial, options, verify=True)
    for level in (10, 11):
        arms[f"mean{level}"] = t.refine(model, codec, eos, arms["direct"], level-1, "mean")
    expected = {k: codec.decoder(z).argmax(-1) for k, z in arms.items()}
    features = gain.features(arms["direct"], scores[:, 0])
    direct = [dict(nll=float(v), scored_tokens=1) for v in scores[:, 0]]
    refined = [dict(nll=0., scored_tokens=1)]*16
    params = gain.fit(features.numpy(), direct, refined)
    predictor = gain.Predictor(torch.from_numpy(params))
    for policy in (*timing.REPEAT, "gain12_4", "gain12_8", "gain12_12", "small12_8", "local4k12_8"):
        torch.set_rng_state(state)
        with patch.object(timing, "refine", wraps=t.refine) as calls:
            ids, prefix, selected, ranking = timing.generate(runtime, initial, policy, predictor)
        assert torch.equal(prefix, codes)
        if policy in timing.EXPANDED_FIXED:
            assert torch.equal(ids, expected[policy]) and selected is None and ranking is None
            assert calls.call_count == int(policy.startswith("mean"))
            continue
        rule, level, count = timing.ROUTES[policy]
        assert calls.call_count == 1 and calls.call_args.args[3].size(0) == count
        assert calls.call_args.args[4:] == (level-1, "mean")
        if rule == "gain":
            assert torch.equal(features, predictor.last)
            mean, scale, coef = params
            np.testing.assert_allclose(ranking.numpy(), (features.numpy()-mean)/scale @ coef, atol=1e-6)
        elif rule in timing.RULES:
            assert torch.equal(ranking, scores[:, ("entropy", "margin").index(rule)])
        else:
            assert ((ranking >= 0) & (ranking < 1)).all()
        keep = ranking.argsort(descending=True, stable=True)[:count]
        assert torch.equal(selected, keep)
        assert torch.equal(ids, expected["direct"].index_copy(0, keep, expected[f"mean{level}"][keep]))

    # A compact fit drops the neighbor differences in training and inference alike.
    width = 1 + 2*codec.embed_dim
    compact = features[:, :width].numpy()
    params = gain.fit(compact, direct, refined, latent_penalty=4.)
    predictor = gain.Predictor(torch.from_numpy(params))
    torch.set_rng_state(state)
    ids, prefix, selected, ranking = timing.generate(runtime, initial, "gain12_8", predictor)
    assert torch.equal(prefix, codes)
    np.testing.assert_array_equal(predictor.last.numpy(), compact)
    mean, scale, coef = params
    prediction = (compact-mean)/scale @ coef
    np.testing.assert_allclose(ranking.numpy(), prediction, atol=1e-6)
    np.testing.assert_array_equal(selected.numpy(), np.argsort(-prediction, kind="stable")[:8])
    assert torch.equal(ids, expected["direct"].index_copy(0, selected, expected["mean12"][selected]))


def check_manifest(folder, worker, seeds, *, corpus=None):
    corpus = worker if corpus is None else corpus
    meta = read(folder/"manifest.json")
    assert meta["worker"] == worker and meta["task"] == t.CHECKPOINTS[corpus]
    assert meta["batch"] == 16 and meta["seeds"] == seeds
    assert meta["revisions"] == ts.REVISIONS and meta["dtype"] == "fp32"
    assert "T4" in meta["hardware"]
    assert meta["checked_levels"] == t.CHECKED_LEVELS or (
        "repeat" not in meta and meta["checked_levels"] == [9, 12])
    # Earlier Windows packages included CRLF for LM1B. Git checkouts use LF.
    config = t.config_path(corpus).read_bytes().replace(b"\r\n", b"\n")
    assert meta["config_sha256"] in {hashlib.sha256(data).hexdigest()
                                     for data in (config, config.replace(b"\n", b"\r\n"))}
    assert meta["bert_revision"] == (t.BERT_REVISION if corpus else None)
    assert meta["eos"] == (101 if corpus else 0) and meta["cut_at_eos"] is (corpus == 0)
    return meta


def audit(folder, worker):
    meta = check_manifest(folder, worker, t.seeds(worker))
    assert 0 < meta["profile_seconds"] < np.inf and meta["peak_bytes"] > 0
    rows = read(folder/"pairs.json")
    assert [(p["seed"], p["index"]) for p in rows] == [
        (s, i) for s in t.seeds(worker) for i in range(16)]
    codes = np.array([p["codes"] for p in rows])
    vocab = (4096, 8192)[worker]
    widths = OmegaConf.load(t.config_path(worker)).tokenizer.vqvae.vector_quantizer_config.levels.manual_levels
    assert codes.shape == (2048, sum(widths[:8])) and codes.dtype.kind == "i"
    assert codes.min() >= 0 and codes.max() < vocab
    assert len({tuple(c[:-64]) for c in codes}) == len(rows)
    for p in rows:
        assert 0 <= p["entropy"] <= np.log(vocab)+1e-5 and -np.inf < p["margin"] <= 0
        for name in t.BRANCHES:
            arm = p[name]
            ids = arm["ids"]
            assert len(ids) == ts.LENGTH and all(type(i) is int and 0 <= i < (8192, 30528)[worker]
                                                 for i in ids)
            assert arm["eos"] == (meta["eos"] in ids)
            check_score(arm)
    return rows


def check_score(p):
    words = ts.words_in(p["text"])
    assert p["words"] == len(words)
    assert p["adjacent_repeats"] == sum(a == b for a, b in zip(words, words[1:]))
    assert 0 <= p["scored_tokens"] < ts.LENGTH and 0 <= p["nll"] < np.inf
    assert p["scored_tokens"] or p["nll"] == 0


def analyze(root):
    results = {}
    for worker, task in enumerate(t.TASKS):
        rows = audit(root/f"worker{worker}", worker)
        report = results[task] = {}
        for name in ("mean9", "mean12"):
            paired = [dict(direct=p["direct"], refined=p[name], entropy=p["entropy"],
                           margin=p["margin"]) for p in rows]
            result = report[name] = evaluate(paired, worker)
            policies = result["policies"]
            entropy = policies["entropy"]
            result["gain_over_direct"] = policies["direct"]["passage_nll"]-entropy["passage_nll"]
            print(task, name, "vs expected random", entropy["gain"], entropy["interval"],
                  "vs direct", result["gain_over_direct"], "unscored", result["unscored_pairs"])
        report["sampled"] = {name: ts.summarize([p[name] for p in rows])
                             for name in ("sample9", "sample12")}
        primary = report["mean9"]
        report["passed"] = (primary["policies"]["entropy"]["interval"][0] > 0
                            and primary["gain_over_direct"] > 0)
    results["advance"] = all(r["passed"] for r in results.values())
    print("Advance to transfer timing", results["advance"])
    ts.save(root/"analysis.json", results)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        analyze(Path(sys.argv[1]))
