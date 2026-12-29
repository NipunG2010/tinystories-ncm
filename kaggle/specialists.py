"""Eight TPU-resident NCM specialists versus a matched shared residual MLP."""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import torch

import scale as s
from level_balance import held_out

LEVELS = (8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128)
GROUPS = (sum(LEVELS[:4]), *LEVELS[4:])
OFFSETS = np.cumsum((0, *GROUPS))
WIDTH = 14336
BATCH = 8
SEED = 153100
REPEAT_SEEDS = tuple(range(SEED+1, SEED+7))
REPEAT_WIDTH = 2304
MAX_STEPS = 32768
ARMS = ("shared", "specialists")


def load():
    codec = s.load_codec()
    model = s.NextConceptTransformer(codec, s.OmegaConf.load(s.ts.CONFIG).model)
    path = s.ts.fetch("hazyresearch/ncm-checkpoints", "tinystories/generator.pt")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    if tuple(model.levels) != (1, *LEVELS) or model.config.attn_pattern != "block_diagonal":
        raise ValueError("Expected the released block-diagonal hierarchy")
    return codec, model.eval().requires_grad_(False)


def pack(x, y):
    """Repeat the prefix. Pad only within each device, never across levels."""
    if x.shape != (len(y), 641, 384) or y.shape[1:] != (640,):
        raise ValueError("Bad codec output")
    a = np.zeros((8, len(y), 129, 384), np.float32)
    b = np.zeros((8, len(y), 128), np.int32)
    a[:, :, 0] = x[:, 0]
    for i, n in enumerate(GROUPS):
        start = OFFSETS[i]
        a[i, :, 1:1+n] = x[:, 1+start:1+start+n]
        b[i, :, :n] = y[:, start:start+n]
    return a, b


def unpack(values):
    return np.concatenate([row[:, :n] for row, n in zip(values, GROUPS, strict=True)], axis=1)


def frozen(model):
    tr = model.transformer
    layers = [block.state_dict() for block in tr.blocks]
    stack = lambda rows: torch.stack(rows).numpy()
    return dict(
        blocks={key: stack([layer[key] for layer in layers]) for key in layers[0]},
        inp=tr.wte.weight.numpy().T, bias=tr.wte.bias.numpy(),
        norm=tr.ln_f.weight.numpy(), shift=tr.ln_f.bias.numpy(),
        level=tr.wle(model.lvl_1L[0]).numpy(),
        cos=model.rope_cos.numpy(), sin=model.rope_sin.numpy(),
        mask=model.attn_mask_for_masking[0, 0].numpy(),
        proj=stack([h.proj.weight.T for h in model.lm_heads]),
        book=stack([h.E for h in model.lm_heads]),
        sq=stack([h.E_sq for h in model.lm_heads]),
        scale=stack([h.log_inv_T.exp()/h.d_scale for h in model.lm_heads]))


def layout(index, base):
    """Take exact submatrices of the released mask, including its EOS row."""
    start = jnp.array(OFFSETS[:-1], jnp.int32)[index]
    n = jnp.array(GROUPS)[index]
    pos = jnp.arange(128)
    ids = start + jnp.minimum(pos, n-1)
    full = jnp.concatenate([jnp.zeros(1, jnp.int32), ids+1])
    mask = base["mask"][full[:, None], full[None, :]]
    # Padded queries may attend to real keys, never the reverse.
    mask = jnp.where(jnp.arange(129) <= n, mask, -jnp.inf)
    return dict(blocks=base["blocks"], inp=base["inp"], bias=base["bias"],
                norm=base["norm"], shift=base["shift"], level=base["level"][ids],
                cos=base["cos"][full], sin=base["sin"][full], mask=mask,
                valid=pos < n, first=index == 0,
                heads={key: base[key][jnp.where(index == 0, jnp.arange(4), index+3)]
                       for key in ("proj", "book", "sq", "scale")})


def norm(x, weight, bias):
    x = x - x.mean(-1, keepdims=True)
    return x * lax.rsqrt(jnp.mean(x*x, -1, keepdims=True)+1e-6) * weight + bias


def scores(base, params, x, dtype):
    def dot(a, b):
        return jnp.matmul(a.astype(dtype), b.astype(dtype), preferred_element_type=jnp.float32)

    def block(x, inputs):
        w, (up, down) = inputs

        def linear(h, name):
            return dot(h, w[name+".weight"].T) + w[name+".bias"]

        def rotate(v, key):
            v = v * lax.rsqrt(jnp.mean(v*v, -1, keepdims=True)+1e-6) * w[key]
            a, b = jnp.split(v, 2, -1)
            return v*base["cos"] + jnp.concatenate([-b, a], -1)*base["sin"]

        h = norm(x, w["ln_1.weight"], w["ln_1.bias"])
        qkv = linear(h, "attn.c_attn").reshape(*h.shape[:2], 3, 12, 64)
        q, k, v = qkv.transpose(2, 0, 3, 1, 4)
        q, k = rotate(q, "attn.q_norm.weight"), rotate(k, "attn.k_norm.weight")
        attn = jax.nn.softmax(dot(q, k.swapaxes(-1, -2))/8 + base["mask"], -1)
        context = dot(attn, v).transpose(0, 2, 1, 3).reshape(x.shape)
        x = x + linear(context, "attn.c_proj")
        h = norm(x, w["ln_2.weight"], w["ln_2.bias"])
        x = x + linear(jax.nn.gelu(linear(h, "mlp.c_fc"), approximate=False), "mlp.c_proj")
        # The shared EOS cache must remain exactly independent of the expert.
        delta = dot(jax.nn.gelu(dot(h[:, 1:], up)), down) / (up.shape[1]/768)**.5
        return x.at[:, 1:].add(delta), None

    x = (jnp.matmul(x, base["inp"], precision=lax.Precision.HIGHEST)
         + base["bias"]).at[:, 1:].add(base["level"])
    x, _ = lax.scan(jax.checkpoint(block), x, (base["blocks"], params))
    x = norm(x[:, 1:], base["norm"], base["shift"])

    def head(h, i):
        w = base["heads"]
        z = jnp.matmul(h, w["proj"][i], precision=lax.Precision.HIGHEST)
        sim = jnp.matmul(z, w["book"][i].T, precision=lax.Precision.HIGHEST)
        return (2*sim - w["sq"][i])*w["scale"][i]

    def coarse(h):
        parts = jnp.split(h, (8, 24, 48, 80), axis=1)
        return jnp.pad(jnp.concatenate([head(parts[i], i) for i in range(4)], 1),
                       ((0, 0), (0, 48), (0, 0)))

    return lax.cond(base["first"], coarse, lambda h: head(h, 0), x)


def losses(params, base, x, y, dtype):
    logits = scores(base, params, x, dtype)
    target = jnp.take_along_axis(logits, y[..., None], axis=-1)[..., 0]
    return jnp.where(base["valid"], jax.nn.logsumexp(logits, -1)-target, 0.)


def initialize(seed, width):
    # Identical starting function for every level, both arms and the frozen model.
    params = (jax.random.normal(jax.random.PRNGKey(seed), (12, 768, width))/768**.5,
              jnp.zeros((12, width, 768)))
    return (params, jax.tree.map(jnp.zeros_like, params), jax.tree.map(jnp.zeros_like, params))


def update(state, base, x, y, t, shared):
    def objective(params):
        per_code = losses(params, base, x, y, jnp.bfloat16)
        count = 640 if shared else base["valid"].sum()
        return per_code.sum()/(x.shape[0]*count)

    params, m, v = state
    loss, g = jax.value_and_grad(objective)(params)
    if shared:
        # Each device contributes its actual code count, including the short bands.
        loss, g = lax.psum((loss, g), "band")
    size = jnp.sqrt(sum(jnp.sum(a*a) for a in g))
    g = jax.tree.map(lambda a: a/jnp.maximum(1., size), g)
    m = jax.tree.map(lambda a, b: .9*a + .1*b, m, g)
    v = jax.tree.map(lambda a, b: .99*a + .01*b*b, v, g)
    rate = 2e-5*jnp.minimum(t/128., 1.)
    params = jax.tree.map(lambda p, a, b: p-rate*(a/(1-.9**t))/(jnp.sqrt(b/(1-.99**t))+1e-8),
                          params, m, v)
    return (params, m, v), (loss, size)


def trainer(shared, repeat=False):
    def step(*args):
        return update(*args, shared)
    if repeat:
        step = jax.vmap(step, in_axes=(0, None, None, None, None))
    return jax.pmap(step, axis_name="band",
                    in_axes=(0, 0, 0, 0, None), donate_argnums=(0,))


def devices(model):
    return jax.pmap(layout, in_axes=(0, None))(np.arange(8, dtype=np.int32), frozen(model))


def init_fn(width, repeat=False):
    def init(seed):
        return initialize(seed, width)
    return jax.pmap(jax.vmap(init) if repeat else init)


def encode(codec, windows):
    x, y = s.encode(codec, torch.from_numpy(windows.astype(np.int64)))
    return pack(x.numpy(), y.numpy())


def level_means(loss):
    return np.stack([v.mean(1) for v in np.split(loss, np.cumsum(LEVELS)[:-1], axis=1)], 1)


def evaluate(fn, params, base, batches):
    rows = []
    for x, y in batches:
        values = np.asarray(fn(params, base, x, y))
        if values.ndim == 4:
            rows.append(np.stack([level_means(unpack(v)) for v in values.swapaxes(0, 1)], axis=1))
        else:
            rows.append(level_means(unpack(values)))
    panel = np.concatenate(rows)
    if not np.isfinite(panel).all():
        raise ArithmeticError("Nonfinite panel")
    return panel


def check_topology():
    devices = jax.local_devices()
    print(jax.__version__, devices, flush=True)
    if (jax.process_count() != 1 or len(devices) != 8 or
            any(d.platform != "tpu" or not any(tag in d.device_kind.lower() for tag in ("v5e", "v5 lite"))
                for d in devices)):
        raise RuntimeError("Requires one eight-chip v5e TPU host")


def snapshot(states, step, out):
    """Export BF16 inference weights one band at a time, only one shared copy."""
    tmp = out/"weights.tmp"
    with tmp.open("wb") as f:
        for state, count in zip(states, (1, 8), strict=True):
            for i in range(count):
                for matrix in state[0]:
                    # Index locally. A global slice can trigger a full TPU all-gather.
                    local = next(s.data for s in matrix.addressable_shards
                                 if getattr(s.index[0], "start", s.index[0]) == i)
                    shard = np.asarray(local).reshape(matrix.shape[1:]).astype(jnp.bfloat16).view(np.uint16)
                    np.save(f, shard, allow_pickle=False)
    tmp.replace(out/"weights.npyseq")
    return dict(step=step, bytes=(out/"weights.npyseq").stat().st_size)


def mean_loss(panel):
    return np.average(panel.mean(0), weights=LEVELS, axis=-1).tolist()


def main(repeat=False):
    deadline = float(os.environ["NCM_DEADLINE"])
    check_topology()
    torch.set_num_threads(min(16, len(os.sched_getaffinity(0))))
    codec, model = load()
    train, dev = s.get_windows(MAX_STEPS)
    if len(train) != MAX_STEPS*BATCH:
        raise ValueError("Mismatched Scale v1 window schedule")
    out = Path.cwd()
    width = REPEAT_WIDTH if repeat else WIDTH
    seeds = np.tile(np.array(REPEAT_SEEDS, np.int32), (8, 1)) if repeat else np.full(8, SEED, np.int32)
    report = dict(width=width, groups=GROUPS, batch=BATCH, seed=seeds[0].tolist(),
                  parameters_per_branch=2*12*768*width, frozen=sum(p.numel() for p in model.parameters()),
                  jax=jax.__version__, device=jax.devices()[0].device_kind,
                  train_sha256=hashlib.sha256(train).hexdigest(),
                  dev_sha256=hashlib.sha256(dev).hexdigest(), history=[])
    base = devices(model)
    batches = [encode(codec, ids) for ids in np.split(dev, len(dev)//BATCH)]
    init = init_fn(width, repeat)
    states = [init(seeds) for _ in ARMS]
    steps = [trainer(True, repeat), trainer(False, repeat)]
    def predict(p, b, x, y):
        return losses(p, b, x, y, jnp.bfloat16)
    test = jax.pmap(jax.vmap(predict, in_axes=(0, None, None, None)) if repeat else predict)
    reference = evaluate(test, states[0][0], base, batches)
    x, y = s.encode(codec, torch.tensor(dev[:BATCH].astype(np.int64)))
    check = torch.nn.functional.cross_entropy(model(x).transpose(1, 2), y, reduction="none")
    truth = level_means(check.numpy())
    error = np.abs((truth[:, None] if repeat else truth)-reference[:BATCH])
    report["bf16_mean_abs_error"] = float(error.mean())
    if error.mean() > .04 or error.max() > .3:
        raise ValueError("Frozen reference drift")
    np.save(out/"frozen.npy", reference)
    print("Frozen", mean_loss(reference), report, flush=True)
    start = time.monotonic()
    if start >= deadline:
        raise TimeoutError("No training time after startup")

    def assess(t):
        row = dict(step=t, seconds=time.monotonic()-start)
        for name, state in zip(ARMS, states, strict=True):
            panel = evaluate(test, state[0], base, batches)
            np.save(out/f"{name}-{t}.npy", panel)
            row[name] = mean_loss(panel)
        report["history"].append(row)
        report["memory"] = [{k: int(v) for k, v in (d.memory_stats() or {}).items()
                             if k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit")}
                            for d in jax.local_devices()]
        s.write_report(out, report)
        print(row, flush=True)

    def batch(i):
        return encode(codec, train[i*BATCH:(i+1)*BATCH])

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(batch, 0)
        for t in range(1, MAX_STEPS+1):
            x, y = future.result()
            if t < MAX_STEPS:
                future = pool.submit(batch, t)
            metrics = []
            for i, step in enumerate(steps):
                states[i], pair = step(states[i], base, x, y, np.int32(t))
                metrics.append(np.asarray(pair))
            if not np.isfinite(metrics).all():
                raise ArithmeticError(f"Nonfinite update {t}")
            if t == 1 or t % 128 == 0:
                print(t, "windows/s", round(t*BATCH/(time.monotonic()-start), 2),
                      "loss", metrics[0][0, 0], metrics[1][0], flush=True)
            done = t == MAX_STEPS or time.monotonic() >= deadline
            if done or t in (1, 128, 512, 2560) or t % 2048 == 0:
                assess(t)
            if done or t % 8192 == 0:
                report["export"] = snapshot(states, t, out)
                s.write_report(out, report)
            if done:
                break

    # Reuse the Scale follow-up panel once at the terminal step, without selecting on it.
    panel = held_out(train, dev)
    report["panel_sha256"] = hashlib.sha256(panel).hexdigest()
    report["panel"] = {}
    trained = [state[0] for state in states]
    del states
    frozen_params = jax.pmap(lambda p: jax.tree.map(jnp.zeros_like, p))(trained[0])
    predictors = [("frozen", frozen_params), *zip(ARMS, trained)]
    results = {name: [] for name, _ in predictors}
    for ids in np.split(panel, len(panel)//BATCH):
        batch_inputs = encode(codec, ids)
        for name, params in predictors:
            results[name].append(evaluate(test, params, base, [batch_inputs]))
    for name, rows in results.items():
        values = np.concatenate(rows)
        np.save(out/f"panel-{name}.npy", values)
        report["panel"][name] = mean_loss(values)
    report["status"] = "complete" if t == MAX_STEPS else "time_limit"
    s.write_report(out, report)
    print(report["status"], report["panel"], flush=True)


if __name__ == "__main__":
    main("--repeat" in sys.argv)
