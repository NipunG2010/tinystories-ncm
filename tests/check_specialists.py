"""Run with XLA_FLAGS=--xla_force_host_platform_device_count=8 and the cached codec."""
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch
import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"kaggle"))
import specialists as m
from specialist_inference import residuals


def main():
    assert len(jax.devices()) == 8
    torch.set_num_threads(4)
    codec, model = m.load()
    valid = np.memmap(m.s.ts.fetch("hazyresearch/ncm-datasets", "tinystories/valid_bpe_8192.bin"),
                      mode="r", dtype="<u2")
    start = m.s.story_starts(valid, 0)[0]
    ids = torch.tensor(valid[start:start+128].astype(np.int64))[None]
    x, y = m.s.encode(codec, ids)
    a, b = m.pack(x.numpy(), y.numpy())
    np.testing.assert_array_equal(m.unpack(b), y.numpy())
    np.testing.assert_array_equal(m.unpack(a[:, :, 1:]), x[:, 1:].numpy())
    base = m.devices(model)
    init = m.init_fn(16)
    seeds = np.full(8, m.SEED, np.int32)
    state = init(seeds)
    predict = jax.pmap(lambda p, base, x: m.scores(base, p, x, jnp.float32))
    gold = model(x).numpy()
    actual = m.unpack(np.asarray(predict(state[0], base, a)))
    print("Max logit error", np.max(abs(actual-gold)), flush=True)
    np.testing.assert_allclose(actual, gold, atol=.002, rtol=.0001)
    fp = jax.pmap(lambda p, base, x, y: m.losses(p, base, x, y, jnp.bfloat16))
    ref = m.evaluate(fp, state[0], base, [(a, b)])
    ce = torch.nn.functional.cross_entropy(torch.from_numpy(gold).transpose(1, 2), y, reduction="none")
    err = np.abs(m.level_means(ce.numpy())-ref)
    print("BF16", err.mean(), err.max(), flush=True)
    assert err.mean() < .04 and err.max() < .3
    separate = init(seeds)
    shared, specialists = m.trainer(True), m.trainer(False)
    for t in (1, 2):
        state, (loss, size) = shared(state, base, a, b, np.int32(t))
        separate, (local, norms) = specialists(separate, base, a, b, np.int32(t))
        assert np.isfinite([loss, size, local, norms]).all() and np.all(np.asarray(norms) > 0)
        if t == 1:
            np.testing.assert_allclose(loss, np.average(local, weights=m.GROUPS), atol=1e-5)
            np.testing.assert_allclose(loss, np.average(ref[0], weights=m.LEVELS), atol=1e-5)
        for w in state[0]:
            assert (np.asarray(w) == np.asarray(w)[0]).all()
        assert not np.array_equal(separate[0][1][0], separate[0][1][-1])
    print("Both updates passed", flush=True)
    # Make the new residuals large enough to catch any wrong band or layer routing.
    shift = jax.pmap(lambda w, i: w + jax.random.normal(jax.random.PRNGKey(i), w.shape)*.002)
    up, down = separate[0]
    down = shift(down, np.arange(8, dtype=np.int32))
    with TemporaryDirectory() as folder:
        m.snapshot([state, ((up, down),)], 2, Path(folder))
        for arm, pair in zip(m.ARMS, (state[0], (up, down))):
            params = tuple(w.astype(jnp.bfloat16).astype(jnp.float32) for w in pair)
            expected = m.unpack(np.asarray(predict(params, base, a)))
            with residuals(model, Path(folder)/"weights.npyseq", arm, width=16):
                tr = model.transformer
                _, kv = model._kv_prefix(tr.wte(x[:, :1]), torch.zeros(1, 1, 1, 1),
                                         (model.rope_cos[:1], model.rope_sin[:1]))
                outputs = []
                for i, h in enumerate(x[:, 1:].split(m.LEVELS, 1)):
                    rope = (getattr(model, f"rope_cos_gen_{i}"), getattr(model, f"rope_sin_gen_{i}"))
                    outputs.append(model._kv_level(tr.wte(h)+tr.wle.weight[i], kv,
                                                   torch.zeros(1, 1, h.size(1), h.size(1)+1), rope, i))
                np.testing.assert_allclose(torch.cat(outputs, 1).numpy(), expected, atol=.002, rtol=.0001)
        np.testing.assert_array_equal(model(x).numpy(), gold)
    print("Both inference exports passed")
    seeds = np.tile(np.array(m.REPEAT_SEEDS, np.int32), (8, 1))
    init = m.init_fn(16, repeat=True)
    paired = []
    test = jax.pmap(jax.vmap(lambda p, base, a, b: m.losses(p, base, a, b, jnp.bfloat16),
                             in_axes=(0, None, None, None)))
    for shared in (True, False):
        state = init(seeds)
        run = m.trainer(shared, repeat=True)
        for t in (1, 2):
            state, (values, norms) = run(state, base, a, b, np.int32(t))
            assert values.shape == norms.shape == (8, 6)
            assert np.isfinite([values, norms]).all()
        panel = m.evaluate(test, state[0], base, [(a, b)])
        assert panel.shape == (1, 6, 11) and len(m.mean_loss(panel)) == 6
        delta = np.asarray(state[0][1])
        assert len({r.tobytes() for r in delta[0]}) == 6
        assert np.array_equal(delta[0], delta[-1]) == shared
        paired.append(state)
    with TemporaryDirectory() as folder:
        m.snapshot(paired, 2, Path(folder))
        with residuals(model, Path(folder)/"weights.npyseq", "specialists", width=16, replica=5):
            _, z = model.generate(torch.ones(1, 1, dtype=torch.long), torch.zeros(1, 1, dtype=torch.long),
                                  use_kv_cache=True, return_latent=True)
            assert z.isfinite().all()
    print("Six paired initializations, both updates, panel and cached generation passed")


if __name__ == "__main__":
    main()
