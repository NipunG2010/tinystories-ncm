"""Check graph inputs on CPU or audit a completed TinyStories replay run."""
import re
import sys
from pathlib import Path

import numpy as np
import torch

from check_tinystories import audit, ts
from analyze_refinement import read
from check_sncm import blind_review, check_sampler, collect, summarize
from replay import (CASES, DIRECT_CASES, DIVERSITY_CASES, OVERRIDES, calibration, duplicate_filter,
                    load_conditioned, load_editor, load_sncm, recipe, seeds)
from verify_edits import CHECKPOINT_SHA256, EDITOR_SHA256


@torch.inference_mode()
def check_inputs():
    torch.set_num_threads(4)
    parts = ts.load_hierarchy("cpu", .5, 1.)
    _, model, codec, bpe, _ = parts
    coupler = load_conditioned(model, codec)
    editor = load_editor(ts.ROOT/"results/tinystories/edits-v2", bpe, "cpu")
    sparse = load_sncm("cpu")
    assert seeds(0) + seeds(1) == list(range(9000, 9128))
    assert len(set(CASES)) == len(CASES)
    assert seeds(0, True) + seeds(1, True) == list(range(11000, 11128))
    assert seeds(0, diversity=True) + seeds(1, diversity=True) == list(range(13000, 13128))
    assert len(set(DIVERSITY_CASES)) == len(DIVERSITY_CASES) == 27
    fold = duplicate_filter(bpe, "cpu")
    for text in (" bat batman", " a a a ball", " very very good", " had had fun", " a a", " red. red.",
                 " vroom vroom.", " zoom zoom."):
        ids = torch.tensor([bpe.encode(text)])
        assert torch.equal(ids, fold(ids))
    line = bpe.encode(" a a red red ball.")
    eos = bpe.eos_token_id
    assert fold(torch.tensor([line + [eos] + line]))[0].tolist() == (
        bpe.encode(" a red ball.") + [eos] + line + [bpe.pad_token_id]*2)
    runs = duplicate_filter(bpe, "cpu", long_runs=True)
    for text in (" bat bat batman", " a a a", " had had had fun", " very very very good",
                 " zoom zoom zoom.", " knock knock knock.", " red. red. red."):
        ids = torch.tensor([bpe.encode(text)])
        assert torch.equal(runs(ids), ids)
    line = bpe.encode(" a a a a red red ball and and and more.")
    expected = bpe.encode(" a red ball and more.")
    assert runs(torch.tensor([line + [eos] + line]))[0].tolist() == (
        expected + [eos] + line + [bpe.pad_token_id]*(len(line)-len(expected)))
    outputs = {}
    for depth, mode in dict.fromkeys(CASES + DIRECT_CASES + DIVERSITY_CASES):
        eager, run, refresh, cfg = recipe(parts, coupler, editor, sparse, depth, mode, 2, fold)
        assert cfg["depth"] == depth
        if mode in OVERRIDES:
            expected_schedule = list(ts.level_temperatures(cfg["levels"], .5, 1.).values())
            label = mode.removesuffix("-fold").split("-")[-1]
            prefix = next(k for k in ("first2t", "first4t", "flat") if label.startswith(k))
            n = {"first2t": 2, "first4t": 4, "flat": 7}[prefix]
            expected_schedule[:n] = [int(label[len(prefix):]) / 100] * n
            assert cfg["temperatures"] == list(model.schedule.values()) == expected_schedule
        torch.manual_seed(9000)
        expected = eager(2)
        torch.manual_seed(9000)
        if refresh:
            refresh()
        ids = run(2)
        assert torch.equal(expected, ids) and ids.shape == (2, 128)
        assert 0 <= ids.min() and ids.max() < 8192
        outputs[depth, mode] = ids
        print("CPU inputs verified", depth, mode, flush=True)
    assert torch.equal(outputs[8, "early-edit2"], outputs[8, "graph"])
    assert torch.equal(outputs[6, "sncm"], outputs[6, "sncm-graph"])
    assert torch.equal(editor.edit(outputs[8, "graph-once"], .6)[0], outputs[8, "graph"])
    for mode in ("graph-warm", "graph-hot", "graph-direct"):
        assert not torch.equal(outputs[8, "graph"], outputs[8, mode])
    for depth in (8, 9):
        assert torch.equal(fold(outputs[depth, "graph-direct"]), outputs[depth, "graph-direct-fold"])
    assert torch.equal(editor.edit(outputs[8, "graph-direct"], .6)[0], outputs[8, "graph-direct-three"])
    for mode in OVERRIDES:
        control = "graph-direct-fold" if mode.endswith("-fold") else "graph"
        assert not torch.equal(outputs[8, mode], outputs[8, control])


def check_case(path, depth, mode, cfg):
    assert cfg["cuda_graph"] == ("graph" in mode)
    if cfg["cuda_graph"]:
        for size in (1, 16):
            record = read(path.parent/f"capture-{depth}-{mode}-{size}.json")
            assert record["seconds"] > 0 and record["seeds"] == [1729, 1730, 1729]
    if mode.startswith("sncm"):
        check_sampler(path, depth, mode.removesuffix("-graph"), cfg)
        return
    if mode == "graph-original":
        audit(path, expected_temperatures=[1.]*11)
        assert depth == 12 and cfg["final_pass"] == "plain" and not cfg["edit_passes"]
        assert not cfg["conditioned"] and cfg["strength"] is None and not cfg["corrected_levels"]
        assert cfg["checkpoint_sha256"] is cfg["editor_sha256"] is None
        return
    if mode in calibration.TREATMENTS:
        mode, label = calibration.TREATMENTS[mode]
        assert (cfg["control"], cfg["calibration"]) == (mode, label)
    else:
        assert "calibration" not in cfg
    temps = list(ts.level_temperatures(cfg["levels"], .5, 1.).values())
    if mode in OVERRIDES:
        temps[:len(OVERRIDES[mode])] = OVERRIDES[mode]
    elif mode == "graph-warm":
        temps[:2] = [.65, .65 + .05]
    elif mode in ("graph-hot", "graph-direct-hot-fold"):
        temps[:2] = [.80, .80 + .05]
    audit(path, expected_temperatures=temps)
    assert cfg["checkpoint_sha256"] == CHECKPOINT_SHA256 and cfg["editor_sha256"] == EDITOR_SHA256
    assert cfg["strength"] == .5 and cfg["conditioned"] and cfg["corrected_levels"] == [2, 3]
    assert cfg["edit_passes"] == {"graph-once": 1, "graph-direct-three": 3}.get(mode, 2)
    assert cfg["editor_threshold"] == .6 and cfg.get("duplicate_filter", False) == mode.endswith("-fold")
    assert cfg["final_pass"] == ("plain" if mode.startswith("graph-direct") else "mean")


def clean_audit(root):
    """Report every change the standalone rule makes to real validation openings."""
    torch.set_num_threads(4)
    bpe = ts.load_hierarchy("cpu", .5, 1.)[3]
    fold = duplicate_filter(bpe, "cpu")
    path = ts.fetch("hazyresearch/ncm-datasets", "tinystories/valid_bpe_8192.bin")
    tokens = np.memmap(path, mode="r", dtype="<u2")
    ends = np.flatnonzero(tokens == bpe.eos_token_id)
    starts = np.r_[0, ends[:-1]+1]
    changes = []
    for offset in range(0, len(ends), 256):
        ids = torch.full((min(256, len(ends)-offset), ts.LENGTH), bpe.pad_token_id)
        for j in range(len(ids)):
            i = offset+j
            row = tokens[starts[i]:min(ends[i]+1, starts[i]+ts.LENGTH)]
            ids[j, :len(row)] = torch.from_numpy(row.astype("int64"))
        after = fold(ids)
        for index in ids.ne(after).any(1).nonzero().flatten().tolist():
            changes.append(dict(index=offset+index,
                                before=ts.decoded(ids[index].tolist(), bpe)["text"],
                                after=ts.decoded(after[index].tolist(), bpe)["text"]))
    print("Clean excerpts changed", len(changes), "of", len(ends))
    ts.save(root/"clean-current.json", dict(total=len(ends), changed=len(changes), changes=changes))


def check_cleanup(raw, filtered):
    """Allow only deletions of the second copy of a space-prefixed whole word."""
    changed = removed = 0
    for a, b in zip(raw, filtered, strict=True):
        assert (a["seed"], a["index"], a["eos"]) == (b["seed"], b["index"], b["eos"])
        before, after = a["text"], b["text"]
        if before == after:
            continue
        parts, start = [], 0
        for pair in re.finditer(r"( [A-Za-z]+)\1(?=[\s,.!?;:])", before):
            parts.append(re.escape(before[start:pair.end(1)]))
            parts.append("(?:" + re.escape(pair[1]) + ")?")
            start = pair.end()
        parts.append(re.escape(before[start:]))
        assert re.fullmatch("".join(parts), after), (a["seed"], a["index"])
        assert a["words"] > b["words"]
        changed += 1
        removed += a["words"] - b["words"]
    return dict(changed=changed, removed=removed)


def repeated_phrase(text):
    """Flag any six-word sequence seen twice in a passage, including overlaps."""
    words = ts.words_in(text)
    spans = [tuple(words[i:i+6]) for i in range(len(words)-5)]
    return len(spans) != len(set(spans))


def analyze(root):
    if (root/"worker0/amp-8-graph-direct-fold").is_dir():
        rows, times, latency = collect(root, DIRECT_CASES, lambda w: seeds(w, True), check_case)
        counts = {d: check_cleanup(rows[f"{d}-graph-direct"], rows[f"{d}-graph-direct-fold"])
                  for d in (8, 9)}
        print("Filtered passages and removed words", counts)
        ts.save(root/"cleanup.json", counts)
        ts.save(root/"phrase_repeats.json", {name: sum(repeated_phrase(r["text"]) for r in group)
                                             for name, group in rows.items()})
        summarize(root, rows, times, latency, ("8-graph", "6-sncm-graph", "6-sncm-full-graph",
                                              "8-graph-direct", "9-graph-direct"))
        blind_review(root, rows, models=("8-graph", "8-graph-direct-fold"), seed=125791, matched=True)
        blind_review(root/"systems", rows,
                     models=("8-graph-direct-fold", "6-sncm-graph", "GPT-Neo"), seed=429063)
        clean_audit(root)
        return
    assert seeds(0) + seeds(1) == list(range(9000, 9128))
    rows, times, latency = collect(root, CASES, seeds, check_case)
    for eager, graph in (("8-early-edit2", "8-graph"), ("6-sncm", "6-sncm-graph")):
        for x, y in zip(rows[eager], rows[graph], strict=True):
            assert all(x[k] == y[k] for k in ("seed", "index", "text", "native_tokens", "eos"))
        print(graph, "matched all", len(rows[graph]), "eager outputs")
    summarize(root, rows, times, latency, ("8-early-edit2", "6-sncm", "8-graph",
                                           "6-sncm-graph", "6-sncm-full-graph"))
    blind_review(root, rows, models=("8-graph", "6-sncm-graph"), seed=928041)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        analyze(Path(sys.argv[1]))
    else:
        check_inputs()
