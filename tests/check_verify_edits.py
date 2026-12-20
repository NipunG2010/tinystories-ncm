"""Replay the editor comparison locally or audit the disjoint T4 outputs."""
import sys
from pathlib import Path

import torch

from check_tinystories import audit, ts
from check_early import pool
from analyze_refinement import check_trials, read
from verify_edits import CASES, CHECKPOINT_SHA256, EDITOR_SHA256, load_conditioned, load_editor, prepare, seeds


@torch.inference_mode()
def replay():
    torch.set_num_threads(4)
    components = ts.load_hierarchy("cpu", .5, 1.)
    _, model, codec, bpe, _ = components
    editor = load_editor(ts.ROOT/"results/tinystories/edits-v2", bpe, "cpu")
    coupler = load_conditioned(model, codec)
    assert seeds(0) + seeds(1) == list(range(6000, 6128))
    results = {}
    for depth, mode in CASES:
        generate, meta = prepare(components, coupler, editor, depth, mode)
        torch.manual_seed(6012)
        ids = generate(2)
        assert ids.shape == (2, 128)
        assert meta["temperatures"][0] == CASES[depth, mode][1] and meta["temperatures"][-1] == 1.
        results[depth, mode] = ids
    for depth, mode in ((12, "plain"), (10, "twice-early"), (9, "early")):
        assert torch.equal(results[depth, mode+"-edit"], editor.edit(results[depth, mode], .6)[0])
    assert torch.equal(results[9, "early-edit2"], editor.edit(results[9, "early-edit"], .6)[0])
    assert not torch.equal(results[9, "coupled-edit80"], results[9, "coupled-edit65"])
    generate, _ = prepare(components, coupler, editor, 12, "plain")
    torch.manual_seed(6012)
    assert torch.equal(generate(2), results[12, "plain"])
    print("Verified checkpoint, seeds, temperature reset and both editor passes")


def analyze(root):
    rows = {f"{d}-{mode}": [] for d, mode in CASES}
    rows["GPT-Neo"] = []
    timings = {name: [] for name in rows}
    starts = set()
    changed = {f"{length}/{threshold}": 0 for length in (127, 128) for threshold in (.60, .85)}
    for i in (0, 1):
        worker = root/f"worker{i}"
        clean = read(worker/"clean_check.json")
        assert len(set(clean["starts"])) == 512 and starts.isdisjoint(clean["starts"])
        starts.update(clean["starts"])
        for key in changed:
            assert len(clean[key]) == 512 and all(type(x) is bool for x in clean[key])
            changed[key] += sum(clean[key])
        precision, ar = check_trials(worker, seeds(i))
        for (depth, mode), (sampler, temp, passes) in CASES.items():
            case = f"{depth}-{mode}"
            path = worker/("amp-" + case)
            audit(path)
            meta = read(path/"manifest.json")
            cfg = meta["models"]["ncm"]
            assert meta["worker"] == i and "T4" in meta["hardware"] and meta["seeds"] == seeds(i)
            assert meta["batch"] == meta["samples_per_seed"] == 16 and meta["revisions"] == ts.REVISIONS
            assert cfg["depth"] == depth and cfg["checkpoint_sha256"] == CHECKPOINT_SHA256
            assert cfg["final_pass"] == {9: "mean", 10: "twice", 12: "plain"}[depth]
            assert cfg["strength"] == (None if sampler == "plain" else .5 if "early" in sampler else 1.)
            assert cfg["corrected_levels"] == ([] if depth == 12 else [2, 3] if "early" in sampler else list(range(2, 8)))
            assert meta["ncm_temperature"] == temp and cfg["temperatures"][-1] == 1.
            assert cfg["edit_passes"] == passes and cfg["editor_threshold"] == (.60 if passes else None)
            assert cfg["editor_sha256"] == (EDITOR_SHA256 if passes else None)
            assert meta["models"]["ar"]["dtype"] == precision
            assert read(path/"ar.json") == ar["rows"] and read(path/"ar_timings.json") == ar["times"]
            rows[case].extend(read(path/"ncm_scored.json"))
            timings[case].extend(read(path/"ncm_timings.json"))
        rows["GPT-Neo"].extend(read(worker/"amp-12-plain/ar_scored.json"))
        timings["GPT-Neo"].extend(ar["times"])
    print("Clean excerpts changed out of", len(starts), changed)
    ts.save(root/"clean_totals.json", dict(total=len(starts), changed=changed))
    pool(root, rows, timings, ("12-plain", "12-plain-edit", "10-twice-early", "10-twice-early-edit",
                               "9-early", "9-early-edit", "9-coupled-edit", "GPT-Neo"))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        replay()
    else:
        analyze(Path(sys.argv[1]))
