"""Check the paired sampler locally or analyze two held-out T4 archives."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

from check_tinystories import ts
from analyze_refinement import read
from analyze_repeats import summarize as repeats
from check_diversity import trigrams
from check_replay import repeated_phrase
import adaptive as a
import replay
from verify_edits import CHECKPOINT_SHA256, EDITOR_SHA256, prepare_recipe


@torch.inference_mode()
def check():
    torch.set_num_threads(2)
    assert a.seeds(0)+a.seeds(1) == list(range(25000, 25256))
    assert ranks(np.zeros(16)).tolist() == list(range(16))
    delta = np.tile([1.]*8+[-1.]*8, 2)
    boot = np.array([[2, 0], [0, 2]])
    assert benefit(delta, delta > 0, boot)["gain"] == .5
    assert benefit(delta, delta < 0, boot)["gain"] == -.5
    delta[0] = np.nan
    assert benefit(delta, delta > 0, boot)["gain"] == .5
    logits = torch.tensor([[[0., 0.]], [[2., 0.]]])
    scores = a.uncertainty(logits, .5)
    np.testing.assert_allclose(scores[0], [np.log(2.), 0.], atol=1e-6)
    assert scores[1, 0] < scores[0, 0] and scores[1, 1] == -4.
    parts = ts.load_hierarchy("cpu", .5, 1.)
    _, model, codec, bpe, _ = parts
    coupler = replay.load_conditioned(model, codec)
    editor = replay.load_editor(ts.ROOT/"results/tinystories/edits-v2", bpe, "cpu")
    fold = replay.duplicate_filter(bpe, "cpu")
    pair, cfg = a.prepare(parts, coupler, editor, fold)
    assert cfg["temperatures"][:4] == [1., 1., .6, .65]
    torch.manual_seed(24680)
    codes, scores, direct, refined = pair(2)
    state = torch.get_rng_state()
    assert codes.shape == (2, sum(model.levels[:8]))
    assert scores.shape == (2, 2) and torch.isfinite(scores).all()
    assert not torch.equal(direct, refined)
    for passes, actual in enumerate((direct, refined)):
        generate, _ = prepare_recipe(parts, coupler, editor, 8, "early", .5, 2, refinements=passes)
        model.schedule.update({8: 1., 16: 1.})
        torch.manual_seed(24680)
        assert torch.equal(actual, fold(generate(2)))
        assert torch.equal(state, torch.get_rng_state())
    print("Both paths match the original eager decoders and random state.", flush=True)
    rows = [ts.decoded(ids, bpe) for ids in direct.tolist()+refined.tolist()]
    ts.score_rows(rows, "cpu", ts.load_transformer("openai-community/gpt2", "cpu"))
    assert all(r["scored_tokens"] and np.isfinite(r["nll"]) for r in rows)
    print("Paired GPT-2 scoring passed.")


def audit_recipe(cfg, depth=8):
    assert cfg["levels"] == [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128]
    schedule = ts.level_temperatures(cfg["levels"], .5, 1.)
    schedule.update({8: 1., 16: 1.})
    assert cfg["depth"] == depth and cfg["temperatures"] == list(schedule.values())
    assert cfg["conditioned"] and cfg["strength"] == .5 and cfg["corrected_levels"] == [2, 3]
    assert cfg["checkpoint_sha256"] == CHECKPOINT_SHA256 and cfg["editor_sha256"] == EDITOR_SHA256
    assert cfg["edit_passes"] == 2 and cfg["editor_threshold"] == .6 and cfg["duplicate_filter"]


def audit_passage(p):
    assert 0 <= p["native_tokens"] <= ts.LENGTH and p["eos"] == (p["native_tokens"] < ts.LENGTH)
    assert len(ts.words_in(p["text"])) == p["words"]
    assert 0 <= p["scored_tokens"] < ts.LENGTH and 0 <= p["nll"] < np.inf
    assert p["scored_tokens"] or p["nll"] == 0


def audit(folder, worker):
    meta = read(folder/"manifest.json")
    assert meta["worker"] == worker and meta["split"] == ("development", "confirmation")[worker]
    assert meta["batch"] == a.BATCH and meta["seeds"] == a.seeds(worker)
    assert meta["config_sha256"] == hashlib.sha256(ts.CONFIG.read_bytes()).hexdigest()
    assert "T4" in meta["hardware"] and meta["dtype"] == "amp" and meta["revisions"] == ts.REVISIONS
    cfg = meta["settings"]
    audit_recipe(cfg)
    assert cfg["final_pass"] == dict(direct="plain", refined="mean")
    rows = read(folder/"pairs.json")
    assert [(r["seed"], r["index"]) for r in rows] == [
        (seed, i) for seed in meta["seeds"] for i in range(a.BATCH)]
    codes = np.array([r["codes"] for r in rows])
    assert codes.shape == (len(rows), sum(cfg["levels"][:8])) and codes.dtype.kind == "i"
    assert codes.min() >= 0 and codes.max() < 4096
    for r in rows:
        assert 0 <= r["entropy"] <= np.log(4096)+1e-5 and -np.inf < r["margin"] <= 0
        for branch in a.BRANCHES:
            audit_passage(r[branch])
    prefixes = {tuple(row[:-64]) for row in codes}
    assert len(prefixes) == len(rows)
    return rows, prefixes


def ranks(values):
    """Rank 0 is selected first. A stable sort breaks ties by batch index."""
    order = np.argsort(-np.asarray(values).reshape(-1, a.BATCH), kind="stable")
    return np.argsort(order).ravel()


def benefit(delta, mask, weights):
    # Every passage has probability 1/2 under uniform eight-of-sixteen allocation.
    valid = np.isfinite(delta)
    contributions = np.where(valid, (mask.astype(float)-.5)*delta, 0.)
    by_batch = np.stack((contributions, valid), 1).reshape(-1, a.BATCH, 2).sum(1)
    gains, counts = (weights @ by_batch).T
    assert counts.min() > 0
    return dict(gain=float(contributions.sum()/valid.sum()),
                interval=np.quantile(gains/counts, [.025, .975]).tolist())


def evaluate(rows, worker):
    rng = np.random.default_rng(20261221+worker)
    n = len(rows)
    batches = n//a.BATCH
    weights = rng.multinomial(batches, np.full(batches, 1/batches), 10000)
    nll = np.array([[r[b]["nll"]/r[b]["scored_tokens"] if r[b]["scored_tokens"] else np.nan
                     for r in rows] for b in a.BRANCHES])
    delta = nll[0]-nll[1]
    valid = np.isfinite(delta)
    report = dict(pairs=n, unscored_pairs=int((~valid).sum()), improved=int((delta > 0).sum()),
                  worsened=int((delta < 0).sum()), tied=int((delta == 0).sum()),
                  identical=sum(r["direct"]["text"] == r["refined"]["text"] for r in rows),
                  random_expected_nll=float(nll[:, valid].mean()), policies={}, quartiles={})
    masks = dict(direct=np.zeros(n, bool), refined=np.ones(n, bool),
                 random=ranks(rng.random(n)) < 8, oracle=ranks(np.where(valid, delta, 0.)) < 8)
    for name in ("entropy", "margin"):
        rank = ranks([r[name] for r in rows])
        masks[name] = rank < 8
        report["quartiles"][name] = [
            float(delta[valid & (rank//4 == k)].mean()) for k in range(4)]
    groups = {name: [r["refined" if use else "direct"] for r, use in zip(rows, mask, strict=True)]
              for name, mask in masks.items()}
    # Require the very same eligible drafts across every policy.
    eligible = [i for i, r in enumerate(rows) if min(r[b]["words"] for b in a.BRANCHES) >= 80]
    report["eligible80"] = len(eligible)
    for name, group in groups.items():
        mask = masks[name]
        if name not in a.BRANCHES:
            assert (mask.reshape(-1, a.BATCH).sum(1) == 8).all()
        stats = ts.summarize(group)
        stats.update(benefit(delta, mask, weights))
        stats["passage_nll"] = float(np.where(mask, nll[1], nll[0])[valid].mean())
        np.testing.assert_allclose(report["random_expected_nll"]-stats["passage_nll"],
                                   stats["gain"], atol=1e-12)
        words = [ts.words_in(p["text"]) for p in group]
        stats.update(refined=int(mask.sum()), distinct3=trigrams(words)["distinct3"],
                     distinct3_80=trigrams(words[i][:80] for i in eligible)["distinct3"],
                     repeated_six=sum(repeated_phrase(p["text"]) for p in group),
                     repeats=repeats(group)[0])
        report["policies"][name] = stats
    assert report["policies"]["oracle"]["gain"]+1e-12 >= max(
        report["policies"][name]["gain"] for name in ("entropy", "margin", "random"))
    return report


def analyze(root):
    dev, confirmation = [audit(root/f"worker{i}", i) for i in range(2)]
    assert dev[1].isdisjoint(confirmation[1])
    results = {}
    for worker, (split, data) in enumerate(zip(("development", "confirmation"), (dev, confirmation))):
        report = results[split] = evaluate(data[0], worker)
        print(split, report["pairs"], "unscored", report["unscored_pairs"],
              "quartiles highest first", report["quartiles"])
        for name, stats in report["policies"].items():
            print(name, "gain", stats["gain"], stats["interval"], "PPL", stats["gen_ppl"],
                  "D3@80", stats["distinct3_80"], "repeats", stats["repeats"]["space_repeats"])
    results["advance"] = (results["development"]["policies"]["entropy"]["gain"] > 0 and
                          results["confirmation"]["policies"]["entropy"]["interval"][0] > 0)
    ts.save(root/"analysis.json", results)
    print("Advance to conditional timing:", results["advance"])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        analyze(Path(sys.argv[1]))
