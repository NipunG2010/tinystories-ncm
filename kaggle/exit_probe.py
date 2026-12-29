"""Single-accelerator check of the dual-exit training intervention."""
import hashlib
from pathlib import Path
import time

import jax
import numpy as np
import torch

import six_step as s

d = s.d
BATCH = 4
STEPS = 2048


def run(model, codec, train, valid, out, deadline):
    # Run in a dedicated process. The tensor-parallel primitives use this
    # axis size when JAX first traces the two training steps.
    if jax.device_count() != 1 or len(train) % BATCH or len(valid) % BATCH:
        raise ValueError("Expected one device and whole batches")
    d.CHIPS = 1
    weights = d.sp.frozen(model)
    blocks = weights.pop("blocks")
    base = d.replicate(weights)
    states = {arm: d.initialize(blocks, 1, depth=1) for arm in s.ARMS}
    panel = [s.paired(codec, batch, paths=s.EXITS)[0]
             for batch in np.split(valid, len(valid)//BATCH)]
    report = dict(hardware=jax.devices()[0].device_kind, jax=jax.__version__,
                  revisions=d.ts.REVISIONS, batch=BATCH, paths=s.EXITS,
                  hashes=[hashlib.sha256(x).hexdigest() for x in (train, valid)],
                  history=[], status="running")

    def assess(step):
        row = dict(step=step)
        for arm, (state, fixed) in states.items():
            for path in s.EXITS:
                loss = np.concatenate([np.asarray(d.evaluate(state[0], fixed, base, *data[path]))
                                       for data in panel])
                final = loss[:, -128:].mean(1)
                if not np.isfinite(loss).all():
                    raise ArithmeticError("Invalid evaluation loss")
                name = arm+"_"+path
                np.save(out/f"{name}_{step}.npy", final)
                row[name] = float(final.mean())
        if step == 0:
            for path in s.EXITS:
                np.testing.assert_array_equal(np.load(out/f"control_{path}_0.npy"),
                                              np.load(out/f"recode_{path}_0.npy"))
        report["history"].append(row)
        d.write_report(out, report)
        print(row, flush=True)

    assess(0)
    updates = []
    for t, batch in enumerate(np.split(train, len(train)//BATCH), 1):
        data = s.paired(codec, batch, paths=s.EXITS)[0]
        values = []
        for arm, pair in zip(s.ARMS, (data["full"], s.mixed_batch(data, t)), strict=True):
            state, fixed = states[arm]
            state, stats = d.train_step(state, fixed, base, *pair, np.int32(t))
            states[arm] = state, fixed
            values.append(np.asarray(stats)[:, 0])
        if not np.isfinite(values).all() or min(v[1] for v in values) <= 0:
            raise ArithmeticError("Invalid update")
        updates.append(values)
        done = t*BATCH == len(train) or time.monotonic() >= deadline
        if done or t in (1, 128) or t % 512 == 0:
            np.save(out/"updates.npy", np.asarray(updates))
            assess(t)
        if done:
            break
    report["status"] = "complete" if t*BATCH == len(train) else "time_limit"
    d.write_report(out, report)
    return report


if __name__ == "__main__":
    deadline = time.monotonic()+5400
    if jax.device_count() != 1 or jax.devices()[0].platform not in ("gpu", "tpu"):
        raise RuntimeError("Select one accelerator before running")
    torch.set_num_threads(2)
    out = Path("probe")
    out.mkdir()
    _, model, codec, _, _ = d.ts.load_hierarchy("cpu", 1., None)
    model.requires_grad_(False)
    codec.requires_grad_(False)
    train, valid = d.get_windows(STEPS*BATCH//d.BATCH)
    run(model, codec, train, valid, out, deadline)
