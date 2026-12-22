"""Verify the matched TinyStories run and score repeats using SNCM's definition."""
import sys
from pathlib import Path

import numpy as np
import torch

from check_tinystories import audit, ts
from analyze_refinement import check_trials, read
from check_early import pool
from compare_sncm import CASES, EDITOR_SHA256, HASHES, REVISION, comparison, load_sncm, seeds
from verify_edits import CHECKPOINT_SHA256, load_conditioned, load_editor


@torch.inference_mode()
def replay():
    torch.set_num_threads(4)
    components = ts.load_hierarchy("cpu", .5, 1.)
    _, model, codec, bpe, _ = components
    coupler = load_conditioned(model, codec)
    editor = load_editor(ts.ROOT/"results/tinystories/edits-v2", bpe, "cpu")
    sparse = load_sncm("cpu")
    outputs = {}
    for case in CASES:
        generate, _ = comparison(components, coupler, editor, sparse, *case)
        torch.manual_seed(7033)
        ids = generate(2)
        assert ids.shape == (2, 128) and ids.min() >= 0 and ids.max() < 8192
        outputs[case] = ids
    original = outputs[6, "sncm"]
    torch.manual_seed(7033)
    assert torch.equal(original, sparse[0](2, .9))
    torch.manual_seed(7034)
    assert not torch.equal(original, sparse[0](2, .9))
    assert torch.equal(editor.edit(editor.edit(original, .6)[0], .6)[0], outputs[6, "sncm-edit2"])
    print("Verified both checkpoints, seed handling and editor replay")


def repeat_rate(text):
    # train_tinystories_large.story_health_metrics averages per-story fractions.
    words = text.lower().split()
    return sum(a == b for a, b in zip(words, words[1:])) / max(1, len(words)-1)


def review_pairs(rows, models, seed, *, matched, indices=None):
    # Use a shared row only when the two variants start with the same draft.
    if indices is not None and not matched:
        raise ValueError("Explicit draft indices require matched outputs")
    rng = np.random.default_rng(seed)
    pairs, keys = [], []
    for i, index in enumerate([None]*24 if indices is None else indices):
        sides = [(name, rows[name]) for name in models]
        rng.shuffle(sides)
        pair, key = {"id": i}, {"id": i}
        for side, (name, group) in zip("ABC"[:len(models)], sides, strict=True):
            if not matched or index is None:
                index = 16*(64*(i%2) + i//2*5 + rng.integers(5)) + rng.integers(16)
            row = group[index]
            pair[side] = row["text"]
            key[side] = dict(model=name, seed=row["seed"], index=row["index"])
        pairs.append(pair)
        keys.append(key)
    return pairs, keys


def blind_review(root, rows, *, models=("6-sncm", "9-early-edit2"), seed=194533, matched=False):
    root.mkdir(exist_ok=True)
    pairs, keys = review_pairs(rows, models, seed, matched=matched)
    ts.save(root/"blind.json", pairs)
    ts.save(root/"key.json", keys)


def check_sampler(path, depth, mode, cfg):
    assert cfg["edit_passes"] == (2 if mode.endswith("edit2") else 0)
    assert cfg["editor_sha256"] == (EDITOR_SHA256 if cfg["edit_passes"] else None)
    assert cfg["editor_threshold"] == (.60 if cfg["edit_passes"] else None)
    if mode.startswith("sncm"):
        assert depth == 6
        audit(path, levels=[1, 8, 20, 40, 76, 128], expected_temperatures=[.85]*6)
        assert cfg["revision"] == REVISION and cfg["sha256"] == HASHES and cfg["steps"] == 7500
        assert cfg["top_p"] == (1. if mode == "sncm-full" else .9) and cfg["tail_temperature"] == 0
        assert cfg["sparsity"] == 4 and cfg["coherence_thresh"] == .6
    else:
        audit(path)
        assert cfg["checkpoint_sha256"] == CHECKPOINT_SHA256
        assert cfg["corrected_levels"] == ([] if depth == 12 else [2, 3])
        assert cfg["final_pass"] == ("mean" if mode == "early-edit2" else "plain")


def collect(root, cases, seed_fn, check):
    rows = {f"{d}-{m}": [] for d, m in cases}
    latency = {k: [] for k in rows}
    rows["GPT-Neo"] = []
    times = {k: [] for k in rows}
    for w in (0, 1):
        worker = root/f"worker{w}"
        batch_seeds = seed_fn(w)
        dtype, ar = check_trials(worker, batch_seeds)
        for depth, mode in cases:
            name = f"{depth}-{mode}"
            path = worker/("amp-" + name)
            meta = read(path/"manifest.json")
            cfg = meta["models"]["ncm"]
            assert meta["worker"] == w and "T4" in meta["hardware"] and meta["seeds"] == batch_seeds
            assert meta["batch"] == meta["samples_per_seed"] == 16 and meta["revisions"] == ts.REVISIONS
            assert meta["models"]["ar"]["dtype"] == dtype
            assert read(path/"ar.json") == ar["rows"] and read(path/"ar_timings.json") == ar["times"]
            assert cfg["depth"] == depth
            check(path, depth, mode, cfg)
            group = read(path/"ncm_scored.json")
            assert len({r["text"] for r in group}) > 16, "Check for a repeated private seed"
            rows[name].extend(group)
            times[name].extend(read(path/"ncm_timings.json"))
            single = read(worker/f"latency-{name}.json")
            assert [(t["seed"], t["count"]) for t in single] == [(s+1000, 1) for s in batch_seeds[:32]]
            assert all(t["seconds"] > 0 for t in single)
            latency[name].extend(1000*t["seconds"] for t in single)
        rows["GPT-Neo"].extend(read(path/"ar_scored.json"))
        times["GPT-Neo"].extend(ar["times"])
    return rows, times, latency


def summarize(root, rows, times, latency, bases):
    pool(root, rows, times, bases)
    stats = read(root/"pooled.json")
    for name, group in rows.items():
        record = stats[name]
        record["sncm_repeat_pct"] = 100*np.mean([repeat_rate(r["text"]) for r in group])
        record["eos_count"] = sum(r["eos"] for r in group)
        record["once_upon_a_time"] = sum(r["text"].strip().lower().startswith("once upon a time") for r in group)
        if name in latency:
            record["single_median_ms"], record["single_p95_ms"] = np.quantile(latency[name], [.5, .95])
        print(name, "repeats %, latency ms", record["sncm_repeat_pct"], record.get("single_median_ms"))
    ts.save(root/"pooled.json", stats)


def analyze(root):
    assert seeds(0) + seeds(1) == list(range(7000, 7128))
    rows, times, latency = collect(root, CASES, seeds, check_sampler)
    summarize(root, rows, times, latency, ("6-sncm", "6-sncm-full", "6-sncm-edit2", "9-early-edit2", "12-plain"))
    blind_review(root, rows)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        analyze(Path(sys.argv[1]))
    else:
        replay()
