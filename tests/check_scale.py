"""Verify parameter counts, teacher forcing, split gradients and factored updates on CPU."""
import io
from pathlib import Path
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"kaggle"))
import scale as s


def shapes():
    with torch.device("meta"):
        cfg = OmegaConf.load(s.ts.CONFIG)
        codec = s.VQVAE(**cfg.tokenizer.vqvae)
        for layers, width, expected in s.SIZES.values():
            cfg.model.n_layer, cfg.model.n_embd, cfg.model.n_head = layers, width, width//64
            model = s.SplitNCM(codec, cfg.model).partition("meta", "meta")
            assert sum(p.numel() for p in model.parameters()) == expected
            assert all(p.ndim <= 2 for p in model.parameters())
            n = sum(p.numel() for p in model.transformer.blocks[:model.cut].parameters())
            assert .45 < n/expected < .55
            print("Generator", expected, "parameter + gradient bytes", 8*n, 8*(expected-n))


def optimizer():
    p = torch.nn.Parameter(torch.tensor([[.25, .5], [.125, -.25]]))
    opt = s.FactoredRMS([p], {p.device: s.normalize})
    for t, g in enumerate((torch.zeros_like(p), torch.tensor([[0., -2.], [1., 4.]]),
                           torch.tensor([[1., .5], [0., .75]])), 1):
        old = p.detach().clone()
        p.grad = g
        stat = g.square() if t == 1 else stat.lerp(g.square(), t**-.8)
        v = stat.mean(1, True) @ stat.mean(0, True) / stat.mean().clamp_min(1e-30)
        step = g / (v + 1e-30).sqrt()
        expected = old - (1e-4*t/32) * step/max(1., step.square().mean().sqrt().item())
        assert opt.step()
        torch.testing.assert_close(p, expected, atol=5e-8, rtol=0)


def gradients():
    torch.manual_seed(572)
    codec = s.load_codec()
    path = s.ts.fetch("hazyresearch/ncm-datasets", "tinystories/valid_bpe_8192.bin")
    valid = np.memmap(path, mode="r", dtype="<u2")
    start = s.story_starts(valid, 0)[0]
    ids = torch.tensor(valid[start:start+s.ts.LENGTH].astype(np.int64))[None]
    x, y = s.encode(codec, ids)
    assert not x.requires_grad and y.min() >= 0 and y.max() < 4096
    codes = codec.encode(ids)
    assert torch.equal(codes[:, 1:], y)
    torch.testing.assert_close(x[:, :1], codec.encoder.wte(torch.zeros_like(ids[:, :1])))
    # Changing the final target cannot affect any input.
    codes[:, -128:] = (codes[:, -128:] + 1) % 4096
    torch.testing.assert_close(x[:, 1:], codec.vq.idx_to_ncm_input(codes))
    cfg = OmegaConf.load(s.ts.CONFIG).model
    cfg.n_layer, cfg.n_head, cfg.n_embd = 3, 2, 128
    plain = s.NextConceptTransformer(codec, cfg)
    split = s.SplitNCM(codec, cfg).partition("cpu", "cpu")
    split.load_state_dict(plain.state_dict())
    def backward(model):
        torch.manual_seed(101)
        loss = s.objective(model, x, y)
        loss.backward()
        return loss.detach()
    before = backward(split)
    torch.testing.assert_close(before, backward(plain))
    for a, b in zip(split.parameters(), plain.parameters(), strict=True):
        assert a.grad is not None and torch.isfinite(a.grad).all()
        torch.testing.assert_close(a.grad, b.grad)
    opt = s.FactoredRMS(split.parameters(), {x.device: s.normalize})
    assert opt.step()
    assert not any(p.grad is not None for p in codec.parameters())
    assert all(torch.isfinite(p).all() for p in split.parameters())
    after = s.evaluate(split, [(x,y)])
    assert after < s.evaluate(plain, [(x,y)])
    buf = io.BytesIO()
    torch.save((split.state_dict(), opt.state_dict()), buf)
    buf.seek(0)
    state, optim = torch.load(buf, weights_only=True)
    plain.load_state_dict(state)
    copy = s.FactoredRMS(plain.parameters(), {x.device: s.normalize})
    copy.load_state_dict(optim)
    assert copy.param_groups[0]["updates"] == 1
    assert copy.step() and opt.step()
    for a,b in zip(split.parameters(), plain.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    print("Matched dropout, gradients, teacher forcing and two optimizer steps with state reload")


if __name__ == "__main__":
    shapes()
    optimizer()
    gradients()
