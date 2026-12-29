"""Teach a 4B NCM to use six predictions, with an identical full-path control."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import time

import jax
import numpy as np
import torch
from torch.nn import functional as F

import dense_growth as d

FULL = tuple(range(1, 12))
SHORT = FULL[::2]
PATHS = {"full": FULL, "six": SHORT}
EXITS = {"full": FULL, "eight": (*FULL[:7], FULL[-1])}
EXIT_SEED = 165000
ARMS = ("control", "recode")
SEED = 155000
PARAMS = 36 * 12 * 3072**2
GIB = 2**30


def pool(z, width):
    return F.interpolate(z.transpose(1, 2), size=width, mode="area").transpose(1, 2)


def targets(vq, z, prefix, path):
    """Quantize against the remaining error after only the retained codes.

    Score skipped levels as auxiliary tasks at equal training cost. Never
    accumulate those guesses into the context used by a later prediction.
    """
    rest, latent = z.clone(), torch.zeros_like(z)
    xs, ys = [prefix], []
    for i, n in enumerate(vq.levels):
        if i:
            xs.append(pool(latent, n))
        u = rest if i == FULL[-1] else vq._down_for_quant(rest, i, n)
        dist = vq._distances(u.flatten(0, 1), vq.embeddings[i].weight)
        ids = dist.argmin(1).view(len(z), n)
        if i:
            ys.append(ids)
        if not i or i in path:
            delta = vq.accumulate_level(i, torch.zeros_like(z), vq.embeddings[i](ids))
            latent.add_(delta)
            rest.sub_(delta)
    return torch.cat(xs, 1).numpy(), torch.cat(ys, 1).numpy().astype(np.int32), latent


@torch.inference_mode()
def paired(codec, ids, reconstruct=False, *, paths=PATHS):
    tokens = torch.from_numpy(ids.astype(np.int64))
    z = codec.encode_z(tokens).float()
    prefix = codec.encoder.wte(torch.zeros_like(tokens[:, :1]))
    data, errors = {}, {}
    for key, path in paths.items():
        x, y, latent = targets(codec.vq, z, prefix, path)
        data[key] = x, y
        if reconstruct:
            logits = codec.decoder(latent)
            if not logits.isfinite().all():
                raise ArithmeticError("Nonfinite reconstruction")
            errors[key] = (logits.argmax(-1) != tokens).sum(1).numpy()
    return data, errors


def mixed_batch(data, step):
    """Use each story once. Alternate which half takes the shortcut."""
    full, short = data["full"], data["eight"]
    if len(full[0]) % 2:
        raise ValueError("Need balanced pairs")
    result = []
    for a, b in zip(full, short, strict=True):
        mixed = a.copy()
        # Block-diagonal attention isolates the final prediction. Leave
        # all intermediate training inputs and labels identical to control.
        mixed[step % 2::2, -128:] = b[step % 2::2, -128:]
        result.append(mixed)
    return tuple(result)


def score(a, path):
    cols = np.array(path)-1
    return float(np.average(a.mean(0)[cols], weights=np.array(d.sp.LEVELS)[cols]))


def memory():
    return [{k: int(v) for k, v in (dev.memory_stats() or {}).items()
             if k in ("bytes_in_use", "bytes_limit", "peak_bytes_in_use")}
            for dev in jax.local_devices()]


def choose_batch(state, fixed, base, data, report):
    """Compile before donation. Both optimizers are already resident."""
    x, y = data
    devices = memory()
    report["before_training"] = devices
    report["plans"] = []
    for n in (8, 4, 2):
        try:
            exe = d.train_step.lower(state, fixed, base, x[:n], y[:n], np.int32(1)).compile()
            stats = exe.memory_analysis()
        except NotImplementedError:
            return 4
        except RuntimeError as e:
            if not any(tag in str(e).lower() for tag in ("resource_exhausted", "out of memory")):
                raise
            print("Insufficient compile memory at batch", n, flush=True)
            continue
        if not stats or not all("bytes_in_use" in m and "bytes_limit" in m for m in devices):
            return 4
        extra = stats.temp_size_in_bytes + stats.output_size_in_bytes - stats.alias_size_in_bytes
        # Some backends report aggregate sizes. Normalize against the known
        # size of the single optimizer in the compiled step's arguments.
        if stats.argument_size_in_bytes >= PARAMS*10:
            extra /= d.CHIPS
        projected = max((m["bytes_in_use"] + extra + x[:n].nbytes + y[:n].nbytes)
                        / m["bytes_limit"] for m in devices)
        report["plans"].append(dict(batch=n, peak_fraction=projected))
        print("Projected high-water fraction", n, projected, flush=True)
        if projected <= .94:
            return n
    raise MemoryError("No feasible paired training batch")


@torch.inference_mode()
def generate(models, base, released, codec, bpe, count=1024, *, paths=PATHS, seed_base=SEED):
    """Counterbalance order. Time from supplied roots through CPU token decoding."""
    vq = codec.vq
    keys = [(arm, path) for arm in ARMS for path in paths]
    rows = {k: [] for k in keys}
    times = []
    for i in range(-1, count//d.BATCH):
        seed = seed_base + 12*(i+1)
        torch.manual_seed(seed)
        roots = released.draw_initial(d.BATCH)
        order = keys[i % 4:] + keys[:i % 4]
        prefixes = {}
        for arm, path in order:
            start = time.perf_counter()
            prefix = codec.encoder.wte(torch.zeros_like(roots))
            z = torch.zeros(len(roots), 128, 384)
            vq.accumulate_level(0, z, vq.embeddings[0](roots))
            for level in paths[path]:
                width = vq.levels[level]
                x = F.pad(torch.cat((prefix, pool(z, width)), 1), (0, 0, 0, 128-width))
                chosen, ok = d.sample(*models[arm], base, x.numpy(),
                                      np.int32(level-1), np.int32(seed+level))
                if not bool(ok):
                    raise ArithmeticError("Nonfinite sampled logits")
                ids = torch.tensor(np.asarray(chosen)[:, :width], dtype=torch.long)
                fork = "eight" in paths and level == 7
                if fork:
                    before = z.clone()
                vq.accumulate_level(level, z, vq.embeddings[level](ids))
                if fork:
                    # Freeze a routing signal before either suffix is visible.
                    risk = (z-before).square().mean((1, 2)).tolist()
                    digest = hashlib.sha256(z.numpy()).hexdigest()
                    if prefixes.setdefault(arm, digest) != digest:
                        raise RuntimeError("Mismatched shared prefix")
            logits = codec.decoder(z)
            if not logits.isfinite().all():
                raise ArithmeticError("Nonfinite decoder logits")
            tokens = logits.argmax(-1).tolist()
            seconds = time.perf_counter()-start
            if i >= 0:
                times.append(dict(seed=seed, arm=arm, path=path, seconds=seconds))
                for k, ids in enumerate(tokens):
                    features = dict(prefix=digest, risk=risk[k]) if "eight" in paths else {}
                    rows[arm, path].append(dict(seed=seed, index=k, root=int(roots[k, 0]),
                                                **features, **d.ts.decoded(ids, bpe)))
        if i >= 0 and (i+1) % 16 == 0:
            print("Generated per cell", (i+1)*d.BATCH, flush=True)
    for (arm, path), group in rows.items():
        d.ts.save(Path(f"{arm}-{path}.json"), group)
    d.ts.save(Path("times.json"), times)


def main(dual_exit=False):
    paths = EXITS if dual_exit else PATHS
    seed = EXIT_SEED if dual_exit else SEED
    short = "eight" if dual_exit else "six"
    deadline = float(os.environ["NCM_DEADLINE"])
    d.sp.check_topology()
    torch.set_num_threads(min(16, len(os.sched_getaffinity(0))))
    _, released, codec, bpe, info = d.ts.load_hierarchy("cpu", 1., None)
    released.requires_grad_(False)
    codec.requires_grad_(False)
    if (released.use_post_upsample_conv or bpe.eos_token_id != 0
            or tuple(released.levels) != (1, *d.sp.LEVELS)
            or getattr(codec.vq, "_stoch_encode", False)
            or released.config.attn_pattern != "block_diagonal"):
        raise ValueError("Unexpected hierarchy")
    train, valid = d.get_windows(d.STEPS)
    panel = d.sp.held_out(train, valid)
    out = Path.cwd()
    report = dict(status="initializing", source=info, revisions=d.ts.REVISIONS,
                  seed=seed, init_seed=d.SEED, paths=paths, params_each=PARAMS,
                  training="mixed" if dual_exit else "short",
                  jax=jax.__version__, hardware=jax.devices()[0].device_kind,
                  hashes=[hashlib.sha256(a).hexdigest() for a in (train, valid, panel)],
                  history=[], bf16_mae={})
    dev = [paired(codec, a, paths=paths)[0] for a in np.split(valid, len(valid)//d.BATCH)]
    x, y = dev[0]["full"]
    for actual, reference in zip((x, y), d.batch(codec, valid[:d.BATCH]), strict=True):
        np.testing.assert_array_equal(actual, reference)
    gold = F.cross_entropy(released(torch.from_numpy(x)).transpose(1, 2),
                           torch.tensor(y, dtype=torch.long), reduction="none")
    base = d.sp.frozen(released)
    blocks = base.pop("blocks")
    base = d.replicate(base)
    states, fixed = {}, {}
    for name in ARMS:
        states[name], fixed[name] = d.initialize(blocks, 4)
        p = states[name][0]
        if sum(a.size for a in p.values()) != PARAMS:
            raise ValueError("Wrong parameter count")
        loss = np.asarray(d.evaluate(p, fixed[name], base, x, y))
        err = abs(d.sp.level_means(loss)-d.sp.level_means(gold.numpy()))
        report["bf16_mae"][name] = float(err.mean())
        print(name, PARAMS, "initial error", err.mean(), err.max(), flush=True)
        if not np.isfinite(err).all() or err.mean() > .04 or err.max() > .3:
            raise ValueError("Initialization drift")
        if name == "control":
            first = loss
        else:
            np.testing.assert_array_equal(first, loss)
    del p
    n = choose_batch(states["control"], fixed["control"], base, (x, y), report)
    steps = len(train)//n
    report.update(batch=n, steps=steps, status="training")
    start = time.monotonic()

    def assess(t):
        row = dict(step=t, seconds=time.monotonic()-start, memory=memory())
        for name in ARMS:
            for key, path in paths.items():
                a = np.concatenate([d.sp.level_means(np.asarray(d.evaluate(
                    states[name][0], fixed[name], base, *data[key]))) for data in dev])
                row[name+"_"+key] = score(a, path)
                np.save(out/f"dev-{name}-{key}-{t}.npy", a)
        report["history"].append(row)
        d.write_report(out, report)
        print(t, row["seconds"], row["control_"+short], row["recode_"+short], row["memory"][0], flush=True)

    assess(0)
    if time.monotonic() >= deadline:
        raise TimeoutError("Setup exhausted the training budget")
    log = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(paired, codec, train[:n], paths=paths)
        for t in range(1, steps+1):
            data, _ = future.result()
            if t < steps:
                future = pool.submit(paired, codec, train[t*n:(t+1)*n], paths=paths)
            if dual_exit:
                data[short] = mixed_batch(data, t)
            row = []
            for name, key in zip(ARMS, paths, strict=True):
                states[name], metrics = d.train_step(states[name], fixed[name], base,
                                                     *data[key], np.int32(t))
                pair = np.asarray(metrics)
                if not np.isfinite(pair).all() or pair[1].min() <= 0 or not np.allclose(pair, pair[:, :1]):
                    raise ArithmeticError(f"Invalid {name} gradients or loss at {t}")
                row.append(pair[:, 0])
            log.append(row)
            done = t == steps or time.monotonic() >= deadline
            if done or t in (1, 128, 512, 2560) or t % 1024 == 0:
                np.save(out/"updates.npy", np.asarray(log))
                assess(t)
            if done:
                break
    models = {name: (states[name][0], fixed[name]) for name in ARMS}
    del states
    report.update(status="evaluating", weights={}, panel={})
    d.write_report(out, report)
    groups = {key: {name: [] for name in (*ARMS, "released")} for key in paths}
    errors = {key: [] for key in paths}
    for ids in np.split(panel, len(panel)//d.BATCH):
        data, counts = paired(codec, ids, reconstruct=True, paths=paths)
        for key, (x, y) in data.items():
            errors[key].append(counts[key])
            ce = F.cross_entropy(released(torch.from_numpy(x)).transpose(1, 2),
                                 torch.tensor(y, dtype=torch.long), reduction="none")
            groups[key]["released"].append(d.sp.level_means(ce.numpy()))
            for name, model in models.items():
                values = np.asarray(d.evaluate(*model, base, x, y))
                groups[key][name].append(d.sp.level_means(values))
    for key, path in paths.items():
        np.save(out/f"errors-{key}.npy", np.concatenate(errors[key]))
        for name, chunks in groups[key].items():
            a = np.concatenate(chunks)
            np.save(out/f"panel-{name}-{key}.npy", a)
            report["panel"][name+"_"+key] = score(a, path)
        d.write_report(out, report)
    generate(models, base, released, codec, bpe, paths=paths, seed_base=seed)
    for name, (params, _) in models.items():
        report["weights"][name] = d.snapshot(params, out/(name+".npyseq"))
        d.write_report(out, report)
    report["status"] = "complete" if t == steps else "time_limit"
    d.write_report(out, report)
    print(report["status"], report["panel"], flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dual-exit", action="store_true")
    main(parser.parse_args().dual_exit)
