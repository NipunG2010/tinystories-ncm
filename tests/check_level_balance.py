"""Exercise the fork on CPU with a small generator and the actual frozen codec."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_level_balance as analysis
import level_balance as b
from level_balance import s, ts


def losses():
    widths = [2, 4, 8]
    x = torch.randn(3, sum(widths), 6, requires_grad=True)
    y = torch.randint(6, x.shape[:2])
    parts = b.per_level(x, y, widths)
    torch.testing.assert_close((parts.mean(0) @ torch.tensor(widths).float()) / sum(widths),
                               F.cross_entropy(x.flatten(0, 1), y.flatten()))
    expected = sum(F.cross_entropy(z.flatten(0, 1), t.flatten())
                   for z, t in zip(x.split(widths, 1), y.split(widths, 1), strict=True)) / 3
    torch.testing.assert_close(parts.mean(), expected)
    torch.testing.assert_close(torch.autograd.grad(expected, x)[0], torch.autograd.grad(parts.mean(), x)[0])


def screening():
    def arm(nll, repeated=False):
        rows = [dict(text="a a a a" if repeated else f"a b c {chr(100+i)}",
                     nll=nll, words=4, adjacent_repeats=3 if repeated else 0,
                     scored_tokens=3) for i in range(16)] * 2
        table = analysis.batches(rows)
        return dict(**analysis.text_metrics(table.mean(0)), coverage=1., batches=table,
                    early=np.array([nll, nll+1]))

    control = arm(9.)
    assert not analysis.contrast(control, control)["passes_screen"]
    assert analysis.contrast(control, arm(8.))["passes_screen"]
    bad = analysis.contrast(control, arm(7., repeated=True))
    assert bad["criteria"]["gpt2"] and not bad["criteria"]["repetition"]
    assert not bad["criteria"]["diversity"] and not bad["passes_screen"]


def fork():
    _, ref, codec, bpe, _ = ts.load_hierarchy("cpu", 1., None)
    path = ts.fetch("hazyresearch/ncm-datasets", "tinystories/valid_bpe_8192.bin")
    data = np.memmap(path, mode="r", dtype="<u2")
    starts = np.random.default_rng(s.SEED).choice(s.story_starts(data, 0), 128, replace=False)
    valid = data[starts[:, None] + np.arange(ts.LENGTH)]
    test = b.held_out([], valid)
    assert len(set(map(bytes, test))) == b.SAMPLES
    assert not set(map(bytes, test)) & set(map(bytes, valid))
    assert b.sha(valid) == "b13ac9812cfdc6dfd776c4e06719264cdfc522c31ddaaa2d337768b005a09ca5"
    ids = torch.tensor(test[:2*s.BATCH].astype(np.int64))
    cfg = s.OmegaConf.load(ts.CONFIG).model
    cfg.n_layer, cfg.n_head, cfg.n_embd = 2, 2, 64

    def init():
        return s.SplitNCM(codec, cfg).partition("cpu", "cpu"), torch.amp.GradScaler("cpu", init_scale=128.)

    model, scaler = init()
    opt = s.FactoredRMS(model.parameters(), {ids.device: s.normalize})
    s.update_batch(model, codec, opt, scaler, ids[:s.BATCH])
    with tempfile.TemporaryDirectory() as d:
        s.save_checkpoint(Path(d), model, opt, scaler, 1, dict(windows_sha256=[b.sha(test), b.sha(valid)]))
        state = torch.load(Path(d) / "checkpoint.pt", weights_only=True, map_location="cpu")
    torch.manual_seed(b.SEED + 2)
    loss, skipped = s.update_batch(model, codec, opt, scaler, ids[s.BATCH:])
    assert not skipped
    for arm, fn in zip(b.ARMS, (s.objective, b.balanced), strict=True):
        branch, scale = init()
        branch.load_state_dict(state["model"], strict=True)
        # Each fork reads its own copy of the optimizer tensors.
        resumed = b.restore_optimizer(branch, deepcopy(state), s.normalize, scale)
        torch.manual_seed(b.SEED + 2)
        other, skipped = s.update_batch(branch, codec, resumed, scale, ids[s.BATCH:], fn)
        assert not skipped and resumed.param_groups[0]["updates"] == 2
        assert scale.state_dict() == scaler.state_dict()
        if arm == "code":
            assert torch.equal(other, loss)
            for p, q in zip(model.parameters(), branch.parameters(), strict=True):
                assert torch.equal(p, q)
        else:
            assert torch.isfinite(other) and not torch.equal(other, loss)
            assert any(not torch.equal(p, q) for p, q in zip(model.parameters(), branch.parameters(), strict=True))
        probe = b.probe(branch, codec, ids[:4])
        assert probe.shape == (4, 2, 11) and np.isfinite(probe).all()
        val = s.evaluate(branch, [s.encode(codec, ids[:4])])
        np.testing.assert_allclose(np.average(probe[:, 0].mean(0), weights=branch.levels[1:]), val, rtol=1e-6)
        with patch.object(b, "SAMPLES", 4), patch.object(b, "BATCH", 2):
            rows = b.generate(branch, codec, ref.draw_initial, bpe)
            roots = [r["root"] for r in rows]
            if arm == "code":
                control = roots
            else:
                assert roots == control and len(roots) == 4
    print("Matched resumed update, distinct balanced gradient, shared roots and held-out probe", b.sha(test))


if __name__ == "__main__":
    torch.manual_seed(592)
    torch.set_num_threads(3)
    losses()
    screening()
    fork()
