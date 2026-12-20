"""Exercise the calibration path on CPU, or audit a downloaded two-T4 run."""
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from check_diversity import length_check, review, SNCM
from check_replay import (check_case, collect, duplicate_filter, load_conditioned, load_editor,
                          read, recipe, summarize, ts)
from check_sncm import blind_review
import calibration as cal


def check_counts(root):
    report = read(root/"concepts.json")
    assert report["fit"] == cal.FIT and report["probe"] == cal.PROBE
    with np.load(root/"counts.npz", allow_pickle=False) as arrays:
        data = {k: torch.from_numpy(arrays[k]) for k in arrays}
    fit = {"train", *("fit-"+k for k in cal.CONTROLS)}
    probe = {"probe", "other", "ramp", *cal.CONTROLS, *cal.TREATMENTS}
    assert set(data) == fit | probe and set(report["stats"]) == probe
    for key, v in data.items():
        assert v.shape == (25, 4096) and v.min() >= 0
        assert v.sum(1).eq(cal.FIT if key in fit else cal.PROBE).all()
        if key in probe:
            stats = cal.diagnostics(data["probe"], v)
            for width in stats:
                for metric, value in stats[width].items():
                    assert abs(value-report["stats"][key][width][metric]) < 1e-10
            if key not in ("probe", "other"):
                assert torch.equal(v[0], data["ramp"][0])
    return report, data


@torch.inference_mode()
def test():
    torch.set_num_threads(4)
    assert cal.seeds(0)+cal.seeds(1) == list(range(17000, 17128))
    assert len(set(cal.CASES)) == len(cal.CASES) == 17
    # Known counts establish the sign, smoothing, clipping and codebook boundaries.
    a = cal.counts(torch.zeros(100, 25, dtype=torch.long))
    b = cal.counts(torch.ones(100, 25, dtype=torch.long))
    for width in (8, 16):
        delta = cal.correction(a, b, "full")[width]
        assert delta.shape == (width, 4096) and delta[0, :3].tolist() == [1.5, -1.5, 0.]
        assert torch.equal(cal.correction(a, b, "half")[width], delta/2)
        assert cal.correction(a, a, "pooled")[width].count_nonzero() == 0
        assert list(cal.correction(a, b, f"width{width}")) == [width]
        assert cal.diagnostics(a, b)[str(width)]["js_bits"] == 1.

    parts = ts.load_hierarchy("cpu", .5, 1.)
    sample, model, codec, bpe, _ = parts
    coupler = load_conditioned(model, codec)
    editor = load_editor(ts.ROOT/"results/tinystories/edits-v2", bpe, "cpu")
    fold = duplicate_filter(bpe, "cpu")
    # A tiny synthetic stream tests the full data path without fitting on validation data.
    rng = np.random.default_rng(1234)
    stream = rng.integers(2, 8192, 8*ts.LENGTH, dtype=np.uint16)
    starts = np.arange(8)*ts.LENGTH
    with tempfile.TemporaryDirectory() as folder, patch.object(cal, "FIT", 4), patch.object(cal, "PROBE", 2), \
            patch.object(cal, "training_data", return_value=(stream, None, starts)):
        biases = cal.fit(Path(folder), model, codec, bpe, coupler)
        _, data = check_counts(Path(folder))
        for mode, (control, label) in cal.TREATMENTS.items():
            for w, expected in cal.correction(data["train"], data["fit-"+control], label).items():
                assert torch.equal(biases[mode][w], expected)
    assert model.pair_sampler is None
    for depth, mode in cal.CASES:
        if depth == 6:
            continue  # The SNCM recipes are covered by check_replay.py.
        eager, run, refresh, cfg = recipe(parts, coupler, editor, None, depth, mode, 2, fold, biases)
        torch.manual_seed(17000)
        expected = eager(2)
        torch.manual_seed(17000)
        refresh()
        assert torch.equal(run(2), expected)
        if mode == "graph-original":
            assert model.pair_sampler is None and cfg["temperatures"] == [1.]*11
            torch.manual_seed(17000)
            assert torch.equal(codec.decoder(sample(2)).argmax(-1), expected)
        if mode in cal.TREATMENTS:
            control, label = cal.TREATMENTS[mode]
            assert cfg["temperatures"][:2] == [cal.CONTROLS[control]]*2
            assert cfg["calibration"] == label and cfg["control"] == control
            assert cfg["edit_passes"] == 2
            assert cfg.get("duplicate_filter", False) == (control == cal.DIRECT)
        print("Verified calibration recipe", mode, flush=True)
    for control in cal.CONTROLS:
        zero = {8: torch.zeros(8, 4096), 16: torch.zeros(16, 4096)}
        base = cal.draw(model, coupler, 0, 4, 101, cal.CONTROLS[control])
        same = cal.draw(model, coupler, 0, 4, 101, cal.CONTROLS[control], zero)
        assert torch.equal(base, same)
        zero[8][:, 5] = 10000
        changed = cal.draw(model, coupler, 0, 4, 101, cal.CONTROLS[control], zero)
        assert torch.equal(changed[0], base[0]) and changed[1:9, 5].eq(4).all()
    print("Calibration CPU checks passed")


def analyze(root):
    reports = [check_counts(root/f"worker{w}") for w in range(2)]
    assert reports[0][0]["starts_sha256"] == reports[1][0]["starts_sha256"]
    for key in ("train", *("fit-"+k for k in cal.CONTROLS)):
        assert torch.equal(reports[0][1][key], reports[1][1][key]), key
    rows, times, latency = collect(root, cal.CASES, cal.seeds, check_case)
    direct, refined = "8-"+cal.DIRECT, "8-"+cal.REFINED
    summarize(root, rows, times, latency, (direct, refined, "12-graph-original", SNCM, "GPT-Neo"))
    length_check(root, rows)
    primary = "8-graph-direct-full-fold"
    review(root, rows, [direct, primary, "8-graph-full", "GPT-Neo"])
    blind_review(root, rows, models=(direct, primary), seed=260001, matched=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test()
    else:
        analyze(Path(sys.argv[1]))
