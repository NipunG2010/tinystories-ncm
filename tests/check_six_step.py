"""Use eight simulated CPU devices and the released TinyStories codec."""
from contextlib import chdir
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import jax
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"kaggle"))
import six_step as s


@torch.inference_mode()
def main():
    d = s.d
    torch.set_num_threads(4)
    torch.manual_seed(459)
    assert jax.local_device_count() == 8
    _, released, codec, bpe, _ = d.ts.load_hierarchy("cpu", 1., None)
    codec.requires_grad_(False)
    tokens = torch.randint(2, 8192, (8, 128))
    data, errors = s.paired(codec, tokens.numpy(), True)
    x, y = data["full"]
    for actual, ref in zip((x, y), d.batch(codec, tokens.numpy()), strict=True):
        np.testing.assert_array_equal(actual, ref)
    assert all(e.shape == (8,) for e in errors.values())
    xs, ys = data["six"]
    np.testing.assert_array_equal(ys[:, :24], y[:, :24])
    assert (ys[:, 24:] != y[:, 24:]).any()
    vq = codec.vq
    ids = codec.encode(tokens)
    z = torch.zeros(8, 128, 384)
    vq.accumulate_level(0, z, vq.embeddings[0](ids[:, :1]))
    start = 0
    for i, width in enumerate(vq.levels[1:], 1):
        np.testing.assert_array_equal(xs[:, 1+start:1+start+width], s.pool(z, width))
        if i in s.SHORT:
            chosen = torch.tensor(ys[:, start:start+width], dtype=torch.long)
            vq.accumulate_level(i, z, vq.embeddings[i](chosen))
        start += width
    np.testing.assert_array_equal(errors["six"], (codec.decoder(z).argmax(-1)!=tokens).sum(1))
    assert s.score(np.array([[1., 500.]*5+[1.]]), s.SHORT) == 1.
    print("Full path matches release. Six-step inputs, reconstruction and weights verified.", flush=True)
    cfg = d.sp.s.OmegaConf.load(d.ts.CONFIG).model
    cfg.n_layer, cfg.n_embd, cfg.n_head = 1, 128, 2
    model = d.sp.s.NextConceptTransformer(codec, cfg).eval().requires_grad_(False)
    base = d.sp.frozen(model)
    blocks = base.pop("blocks")
    base = d.replicate(base)
    models = {}
    for arm, (a, b) in zip(s.ARMS, data.values(), strict=True):
        state, fixed = d.initialize(blocks, 4)
        if arm == "control":
            stats = [{"bytes_limit": 16*s.GIB, "bytes_in_use": 10*s.GIB}]*8
            with patch.object(s, "memory", return_value=stats):
                n = s.choose_batch(state, fixed, base, (x,y), {})
            print("Batch choice", n, flush=True)
        state, metrics = d.train_step(state, fixed, base, a[:1], b[:1], np.int32(1))
        assert np.isfinite(metrics).all() and np.all(np.asarray(metrics[1])>0)
        models[arm] = state[0], fixed
    assert not np.array_equal(*(np.asarray(p["mlp.c_proj"]) for p, _ in models.values()))
    with TemporaryDirectory() as folder, chdir(folder), patch.object(d, "BATCH", 1):
        s.generate(models, base, released, codec, bpe, count=1)
        timings = json.loads(Path("times.json").read_text())
        assert len(timings) == 4 and all(row["seconds"]>0 for row in timings)
        rows = [json.loads(Path(f"{arm}-{key}.json").read_text(encoding="utf8"))[0]
                for arm in s.ARMS for key in s.PATHS]
        assert len({(r["root"], r["index"], r["seed"]) for r in rows}) == 1
    print("Paired update and all four sampling cells passed.")


if __name__ == "__main__":
    main()
