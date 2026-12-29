"""Run with XLA_FLAGS=--xla_force_host_platform_device_count=8."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from contextlib import chdir
import json

import jax
import jax.numpy as jnp
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"kaggle"))
import dense_growth as d


def main():
    assert jax.local_device_count() == d.CHIPS
    torch.set_num_threads(4)
    torch.manual_seed(458)
    _, released, codec, bpe, _ = d.ts.load_hierarchy("cpu", 1., None)
    codec.requires_grad_(False)
    cfg = d.sp.s.OmegaConf.load(d.ts.CONFIG).model
    cfg.n_layer, cfg.n_embd, cfg.n_head = 1, 256, 4
    model = d.sp.s.NextConceptTransformer(codec, cfg).eval().requires_grad_(False)
    x, y = d.encode(codec, torch.randint(2, 8192, (1, 128)))
    base = d.sp.frozen(model)
    blocks = base.pop("blocks")
    model.transformer.blocks[0].mlp.c_proj.weight.requires_grad_(True)
    gold = torch.nn.functional.cross_entropy(model(x).transpose(1, 2), y, reduction="none")
    gold.mean().backward()
    expected = model.transformer.blocks[0].mlp.c_proj.weight.grad.numpy()
    x, y = x.numpy(), y.numpy().astype(np.int32)

    def probe(p, fixed, base, x, y):
        def objective(p):
            return d.losses(p, fixed, base, x, y, jnp.float32).mean()/d.CHIPS
        return jax.value_and_grad(objective)(p)

    check = jax.pmap(probe, axis_name="tp", in_axes=(0, 0, None, None, None))
    devices = d.replicate(base)
    models = {}
    for factor in (2, 4):
        state, fixed = d.initialize(blocks, factor)
        loss, g = check(state[0], fixed, base, x, y)
        np.testing.assert_allclose(np.asarray(loss)*d.CHIPS, gold.detach().mean(), atol=.0001)
        # A perturbation of a parent projection fans out to every output copy
        # and one full set of incoming neurons. Collapse the adjoints back.
        grad = np.asarray(g["mlp.c_proj"])[:, 0].reshape(1024*factor, factor, 256)
        grad = grad.reshape(factor, 1024, factor, 256).sum(2).mean(0).T
        np.testing.assert_allclose(grad, expected, atol=1e-5, rtol=.002)
        panel = np.asarray(d.evaluate(state[0], fixed, devices, x, y))
        assert panel.shape == (1, 640) and np.isfinite(panel).all()
        assert abs(panel.mean()-gold.detach().mean().item()) < .04
        for i in (1, 2):
            state, metrics = d.train_step(state, fixed, devices, x, y, np.int32(i))
            assert np.isfinite(metrics).all() and np.all(np.asarray(metrics[1]) > 0)
        assert np.any(np.asarray(state[0]["mlp.c_proj"])[:, 1:])
        models["small" if factor == 2 else "large"] = (state[0], fixed)
        print("Passed", factor, "loss", panel.mean(), "gradient error", abs(grad-expected).max(), flush=True)
    with TemporaryDirectory() as folder, chdir(folder):
        d.snapshot(state[0], Path("large.npyseq"))
        with open("large.npyseq", "rb") as f:
            for name in d.MATRICES:
                for shard in np.asarray(state[0][name]):
                    np.testing.assert_array_equal(np.load(f), shard.astype(jnp.bfloat16).view(np.uint16))
            assert not f.read(1)
        d.BATCH = 1
        d.generate(models, devices, released, codec, bpe, count=1)
        rows = [json.loads(p.read_text(encoding="utf8"))[0] for p in Path.cwd().glob("*.json")]
        assert len(rows) == 4 and len({r["root"] for r in rows}) == 1
        print("Export and paired crossover sampling passed")


if __name__ == "__main__":
    main()
