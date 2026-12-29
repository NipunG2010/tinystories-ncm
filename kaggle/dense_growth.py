"""Grow the released NCM into two dense, eight-way tensor-parallel generators."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import time

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
import torch

import specialists as sp
from scale import encode, get_windows, ts, write_report

CHIPS, DEPTH, BATCH = 8, 3, 8
ARMS = {"small": 2, "large": 4}
SEED, STEPS = 154000, 32768
MATRICES = ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")


def grow(blocks, index, factor, depth=DEPTH):
    """Split incoming weights nonuniformly across identical channel copies."""
    layers, width = blocks["ln_1.weight"].shape
    if width*factor % (64*CHIPS):
        raise ValueError("Need whole attention heads per chip")
    params, fixed = {}, {}
    for key, value in blocks.items():
        if key.endswith(".weight") and key[:-7] in MATRICES:
            continue
        if key.endswith("_norm.weight"):
            fixed[key] = jnp.repeat(value, depth, axis=0)
        elif key in ("attn.c_attn.bias", "mlp.c_fc.bias"):
            groups = 3 if key.startswith("attn") else 1
            v = value.reshape(layers, groups, -1)
            local = v.shape[-1]*factor//CHIPS
            v = v[..., (index*local+jnp.arange(local)) % v.shape[-1]]
            fixed[key] = jnp.repeat(v.reshape(layers, -1), depth, axis=0)
        else:
            v = jnp.tile(value, (1, factor))
            v = jnp.repeat(v, depth, axis=0)
            if key.endswith("c_proj.bias"):
                v = v * (jnp.arange(layers*depth)[:, None] % depth == 0)
            fixed[key] = v
    for i, name in enumerate(MATRICES):
        # PyTorch stores [out,in]. Split Q,K,V separately, along heads.
        w = blocks[name+".weight"]
        groups = 3 if i == 0 else 1
        out, inp = w.shape[1]//groups, w.shape[2]
        split_in = i % 2 == 1
        rows = jnp.arange(out*factor//(1 if split_in else CHIPS))
        cols = jnp.arange(inp*factor//(CHIPS if split_in else 1))
        if split_in:
            cols = cols + index*cols.size
        else:
            rows = rows + index*rows.size
        # The same coefficients on every chip sum to one across input copies.
        a = jax.random.uniform(jax.random.PRNGKey(SEED+i), (layers, factor, inp),
                               minval=.5, maxval=1.5)
        a = (a/a.sum(1, keepdims=True)).reshape(layers, -1)[:, cols]
        tiled = w.reshape(layers, groups, out, inp)[:, :, rows % out, :]
        tiled = tiled[..., cols % inp].reshape(layers, -1, cols.size)
        tiled = tiled.swapaxes(1, 2)*a[:, :, None]
        tiled = jnp.repeat(tiled, depth, axis=0)
        if split_in:
            # New blocks start as exact identities, including projection biases.
            tiled = tiled * (jnp.arange(layers*depth)[:, None, None] % depth == 0)
        params[name] = tiled
    return params, fixed


def forward(params, fixed, base, inputs, dtype, level=None):
    """Replicate the residual stream. Partition attention heads and MLP neurons."""
    def dot(x, w):
        return jnp.matmul(x.astype(dtype), w.astype(dtype), preferred_element_type=jnp.float32)

    if level is None:
        pos = jnp.arange(inputs.shape[1])
    else:
        start = jnp.array(np.cumsum((0, *sp.LEVELS[:-1])), jnp.int32)[level]
        length = jnp.array(sp.LEVELS)[level]
        pos = jnp.where(jnp.arange(129) == 0, 0, start+jnp.minimum(jnp.arange(129), length))
    mask = base["mask"][pos[:, None], pos[None, :]]
    if level is not None:
        mask = jnp.where(jnp.arange(129) <= length, mask, -jnp.inf)
    cos, sin = base["cos"][pos], base["sin"][pos]

    def block(x, weights):
        p, f = weights

        def linear(h, name, combine=False):
            y = dot(h, p[name])
            if combine:
                y = lax.psum(y, "tp")
            return y + f[name+".bias"]

        def rotate(v, key):
            v = v*lax.rsqrt(jnp.mean(v*v, -1, keepdims=True)+1e-6)*f[key]
            a, b = jnp.split(v, 2, -1)
            return v*cos + jnp.concatenate([-b, a], -1)*sin

        h = sp.norm(x, f["ln_1.weight"], f["ln_1.bias"])
        qkv = linear(h, "attn.c_attn").reshape(*h.shape[:2], 3, -1, 64)
        q, k, v = qkv.transpose(2, 0, 3, 1, 4)
        q, k = rotate(q, "attn.q_norm.weight"), rotate(k, "attn.k_norm.weight")
        a = jax.nn.softmax(dot(q, k.swapaxes(-1, -2))/8+mask, -1)
        context = dot(a, v).transpose(0, 2, 1, 3).reshape(*h.shape[:2], -1)
        x = x + linear(context, "attn.c_proj", True)
        h = sp.norm(x, f["ln_2.weight"], f["ln_2.bias"])
        h = jax.nn.gelu(linear(h, "mlp.c_fc"), approximate=False)
        return x + linear(h, "mlp.c_proj", True), None

    x = jnp.matmul(inputs, base["inp"], precision=lax.Precision.HIGHEST)+base["bias"]
    x = x.at[:, 1:].add(base["level"][pos[1:]-1])
    factor = fixed["ln_1.weight"].shape[-1]//x.shape[-1]
    x = jnp.tile(x, (1, 1, factor))
    x, _ = lax.scan(jax.checkpoint(block), x, (params, fixed))
    x = sp.norm(x[:, 1:], jnp.tile(base["norm"], factor), jnp.tile(base["shift"], factor))
    return x.reshape(*x.shape[:2], factor, -1).mean(2)


def head(base, x, i):
    z = jnp.matmul(x, base["proj"][i], precision=lax.Precision.HIGHEST)
    sim = jnp.matmul(z, base["book"][i].T, precision=lax.Precision.HIGHEST)
    return (2*sim-base["sq"][i])*base["scale"][i]


def losses(p, fixed, base, x, targets, dtype=jnp.bfloat16):
    h = forward(p, fixed, base, x, dtype)
    parts = jnp.split(h, np.cumsum(sp.LEVELS)[:-1], axis=1)
    logits = jnp.concatenate([head(base, v, i) for i, v in enumerate(parts)], 1)
    goal = jnp.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
    return jax.nn.logsumexp(logits, -1)-goal


def update(state, fixed, base, x, y, t):
    def objective(p):
        # The transpose of psum sums adjoints from eight identical scalar losses.
        return losses(p, fixed, base, x, y).mean()/CHIPS

    params, m, v = state
    loss, g = jax.value_and_grad(objective)(params)
    size = jnp.sqrt(lax.psum(sum(jnp.sum(a*a) for a in g.values()), "tp"))
    g = jax.tree.map(lambda a: a/jnp.maximum(1., size), g)
    m = jax.tree.map(lambda a, b: (.9*a.astype(jnp.float32)+.1*b).astype(jnp.bfloat16), m, g)
    v = jax.tree.map(lambda a, b: .99*a+.01*b*b, v, g)
    factor = fixed["ln_1.weight"].shape[-1]//base["norm"].size
    rate = (2e-6/factor)*jnp.minimum(t/128., 1.)
    def step(p, a, b):
        return p-rate*(a.astype(jnp.float32)/(1-.9**t))/(jnp.sqrt(b/(1-.99**t))+1e-8)
    return (jax.tree.map(step, params, m, v), m, v), (loss*CHIPS, size)


def initialize(blocks, factor, depth=DEPTH):
    def init(index, blocks):
        p, f = grow(blocks, index, factor, depth)
        m = jax.tree.map(lambda a: jnp.zeros_like(a, dtype=jnp.bfloat16), p)
        return (p, m, jax.tree.map(jnp.zeros_like, p)), f
    return jax.pmap(init, in_axes=(0, None))(np.arange(CHIPS, dtype=np.int32), blocks)


train_step = jax.pmap(update, axis_name="tp", in_axes=(0, 0, 0, None, None, None),
                      donate_argnums=(0,))
evaluate = jax.pmap(losses, axis_name="tp", in_axes=(0, 0, 0, None, None), out_axes=None)


def replicate(base):
    return jax.pmap(lambda i, b: b, in_axes=(0, None))(np.arange(CHIPS, dtype=np.int32), base)


def draw(p, fixed, base, x, level, seed):
    h = forward(p, fixed, base, x, jnp.bfloat16, level)
    logits = head(base, h, level)
    ids = jax.random.categorical(jax.random.PRNGKey(seed), logits)
    return ids, jnp.all(jnp.isfinite(logits))


sample = jax.pmap(draw, axis_name="tp", in_axes=(0, 0, 0, None, None, None), out_axes=None)


@torch.inference_mode()
def generate(models, base, released, codec, bpe, count=1024):
    """Cross over after the supplied root and seven predicted levels."""
    paths = {name: (name, name) for name in models}
    if len(models) == 2:
        paths.update(small_large=("small", "large"), large_small=("large", "small"))
    rows = {key: [] for key in paths}
    for i in range(count//BATCH):
        seed = SEED+100+12*i
        torch.manual_seed(seed)
        roots = released.draw_initial(BATCH)
        prefix = codec.encoder.wte(torch.zeros_like(roots))
        vq = codec.vq
        drafts = {}
        for key, (early, late) in paths.items():
            if early in drafts:
                z, ids = drafts[early]
                z = z.clone()
                start = 7
            else:
                z, ids, start = torch.zeros(BATCH, 128, 384), roots, 0
            for j in range(start, len(sp.LEVELS)):
                if j == 7 and start == 0:
                    drafts[early] = z.clone(), ids
                z, x = vq.get_next_autoregressive_input(j, z, vq.embeddings[j](ids))
                padded = torch.nn.functional.pad(torch.cat([prefix, x], 1), (0, 0, 0, 128-x.size(1)))
                chosen, ok = sample(*models[early if j < 7 else late], base, padded.numpy(),
                                    np.int32(j), np.int32(seed+j+1))
                if not bool(ok):
                    raise ArithmeticError("Nonfinite sampling logits")
                ids = torch.tensor(np.asarray(chosen)[:, :x.size(1)], dtype=torch.long)
            vq.accumulate_level(11, z, vq.embeddings[11](ids))
            logits = codec.decoder(z)
            if not logits.isfinite().all():
                raise ArithmeticError("Nonfinite decoder logits")
            for k, tokens in enumerate(logits.argmax(-1).tolist()):
                rows[key].append(dict(seed=seed, index=k, root=int(roots[k, 0]),
                                      **ts.decoded(tokens, bpe)))
        if (i+1) % 16 == 0:
            print("Generated", (i+1)*BATCH, list(paths), flush=True)
    for key, group in rows.items():
        ts.save(Path(key+".json"), group)


def snapshot(params, path):
    """Write BF16 bits in matrix then chip order without a full parameter gather."""
    with path.open("xb") as f:
        for name in MATRICES:
            value = params[name]
            shards = sorted(value.addressable_shards, key=lambda s: getattr(s.index[0], "start", s.index[0]))
            if len(shards) != CHIPS:
                raise ValueError("Incomplete tensor partition")
            for shard in shards:
                a = np.asarray(shard.data).reshape(value.shape[1:])
                if not np.isfinite(a).all():
                    raise ArithmeticError("Nonfinite weights")
                np.save(f, a.astype(jnp.bfloat16).view(np.uint16), allow_pickle=False)
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def batch(codec, ids):
    x, y = encode(codec, torch.from_numpy(ids.astype(np.int64)))
    return x.numpy(), y.numpy().astype(np.int32)


def main():
    deadline = float(os.environ["NCM_DEADLINE"])
    sp.check_topology()
    torch.set_num_threads(min(16, len(os.sched_getaffinity(0))))
    _, released, codec, bpe, info = ts.load_hierarchy("cpu", 1., None)
    released.requires_grad_(False)
    codec.requires_grad_(False)
    if (released.use_post_upsample_conv or bpe.eos_token_id != 0
            or tuple(released.levels) != (1, *sp.LEVELS) or released.config.attn_pattern != "block_diagonal"):
        raise ValueError("Unexpected TinyStories hierarchy")
    train, valid = get_windows(STEPS)
    panel = sp.held_out(train, valid)
    report = dict(seed=SEED, batch=BATCH, steps=STEPS, revisions=ts.REVISIONS, source=info,
                  jax=jax.__version__, hardware=jax.devices()[0].device_kind, history=[],
                  hashes=[hashlib.sha256(a).hexdigest() for a in (train, valid, panel)],
                  trainable={}, status="initializing")
    out = Path.cwd()
    base = sp.frozen(released)
    blocks = base.pop("blocks")
    base = replicate(base)
    states, fixed = {}, {}
    dev = [batch(codec, ids) for ids in np.split(valid, len(valid)//BATCH)]
    x, y = dev[0]
    gold = torch.nn.functional.cross_entropy(released(torch.from_numpy(x)).transpose(1, 2),
                                             torch.tensor(y, dtype=torch.long), reduction="none")
    report["bf16_mae"] = {}
    for name, factor in ARMS.items():
        states[name], fixed[name] = initialize(blocks, factor)
        params = states[name][0]
        count = sum(a.size for a in params.values())
        if count != 36*12*(768*factor)**2:
            raise ValueError("Unexpected model size")
        report["trainable"][name] = count
        actual = np.asarray(evaluate(params, fixed[name], base, x, y))
        err = abs(sp.level_means(actual)-sp.level_means(gold.numpy()))
        report["bf16_mae"][name] = float(err.mean())
        print(name, count, "initial error", err.mean(), err.max(), flush=True)
        if not np.isfinite(err).all() or err.mean() > .04 or err.max() > .3:
            raise ValueError("Initial predictions differ from released model")

    def assess(t):
        row = dict(step=t, seconds=time.monotonic()-start)
        for name in ARMS:
            a = np.concatenate([sp.level_means(np.asarray(evaluate(states[name][0], fixed[name],
                                                                   base, x, y))) for x, y in dev])
            row[name] = sp.mean_loss(a)
            np.save(out/f"{name}-{t}.npy", a)
        report["history"].append(row)
        report["memory"] = [{k: int(v) for k, v in (d.memory_stats() or {}).items()
                             if k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit")}
                            for d in jax.local_devices()]
        write_report(out, report)
        print(row, flush=True)

    start = time.monotonic()
    assess(0)
    # This reference uses the same TP sampling path and precision as continued models.
    generate({"initial": (states["small"][0], fixed["small"])}, base, released, codec, bpe)
    if time.monotonic() >= deadline:
        raise TimeoutError("No training time after startup")
    report["status"] = "training"
    log = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(batch, codec, train[:BATCH])
        for t in range(1, STEPS+1):
            x, y = future.result()
            if t < STEPS:
                future = pool.submit(batch, codec, train[t*BATCH:(t+1)*BATCH])
            row = []
            for name in ARMS:
                states[name], metrics = train_step(states[name], fixed[name], base, x, y, np.int32(t))
                pair = np.asarray(metrics)
                if not np.isfinite(pair).all() or pair[1].min() <= 0 or not np.allclose(pair, pair[:, :1]):
                    raise ArithmeticError(f"Invalid {name} gradients or loss at {t}")
                row.append(pair[:, 0])
            log.append(row)
            done = t == STEPS or time.monotonic() >= deadline
            if done or t in (1, 128, 512, 2560) or t % 1024 == 0:
                np.save(out/"updates.npy", np.asarray(log))
                assess(t)
            if done:
                break

    models = {name: (states[name][0], fixed[name]) for name in ARMS}
    del states
    report["status"] = "evaluating"
    report["weights"] = {}
    for name, (params, _) in models.items():
        report["weights"][name] = snapshot(params, out/(name+".npyseq"))
        write_report(out, report)
    groups = {key: [] for key in ("released", *ARMS)}
    for ids in np.split(panel, len(panel)//BATCH):
        x, y = batch(codec, ids)
        scores = released(torch.from_numpy(x))
        ce = torch.nn.functional.cross_entropy(scores.transpose(1, 2), torch.tensor(y, dtype=torch.long),
                                               reduction="none")
        groups["released"].append(sp.level_means(ce.numpy()))
        for name, model in models.items():
            groups[name].append(sp.level_means(np.asarray(evaluate(*model, base, x, y))))
    report["panel"] = {}
    for key, chunks in groups.items():
        data = np.concatenate(chunks)
        np.save(out/f"panel-{key}.npy", data)
        report["panel"][key] = sp.mean_loss(data)
    write_report(out, report)
    generate(models, base, released, codec, bpe)
    report["status"] = "complete" if t == STEPS else "time_limit"
    write_report(out, report)
    print(report["status"], report["panel"], flush=True)


if __name__ == "__main__":
    main()
