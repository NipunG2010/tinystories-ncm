"""Test frozen LM1B-small rankings and an independent medium refit on each T4."""
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

import gain
import rescore
import tinystories as ts
import transfer
import transfer_timing as timing


SMALL_FIT = "ef0dca5fc19132ae2cb18332dd6d42c79190b4a14734660d0b8f5f351d01282f"
PLAN = timing.Plan((*timing.GAIN, "small12_8"), (77000, 78000), calibration=44, test=220)
BLOCK = 32


def small_params():
    return timing.frozen_params("selector_lm1b_small.json", SMALL_FIT, 1153)


def fit_seeds(worker):
    start = (75000, 76000)[worker]
    return list(range(start, start+256))


def extra_seeds(worker, block):
    start = 80000 + worker*10000 + block*BLOCK
    return list(range(start, start+BLOCK))


def supplement(runtime, worker, folder, deadline):
    """Collect separate fit pairs for a learning curve after sealing the primary archive."""
    if deadline-time.monotonic() < 150:
        return
    reference = ts.load_transformer("openai-community/gpt2", "cuda")
    folder.mkdir()
    estimate = 100.
    for block in range(10000//BLOCK):
        start = time.monotonic()
        if deadline-start < 1.4*estimate:
            break
        x, pairs = timing.training_pairs(runtime, worker, extra_seeds(worker, block), reference)
        np.save(folder/f"{block}.npy", x, allow_pickle=False)
        ts.save(folder/f"{block}.json", pairs)
        elapsed = time.monotonic()-start
        estimate = elapsed if block == 0 else max(estimate, elapsed)
        print(worker, "extra pairs", (block+1)*BLOCK*timing.BATCH, "seconds left",
              int(deadline-time.monotonic()), flush=True)
    if block:
        shutil.make_archive(f"extra{worker}", "zip", folder)


@torch.inference_mode()
def main(out, worker, deadline):
    out.mkdir(exist_ok=False)
    params = small_params()
    runtime = transfer.load(transfer.MEDIUM)
    transfer.batch(runtime, 79000+worker, 2, verify=True)
    torch.cuda.reset_peak_memory_stats()
    transfer.batch(runtime, 79002+worker, timing.BATCH)
    peak = torch.cuda.max_memory_allocated()
    capacity = torch.cuda.get_device_properties(0).total_memory
    print(worker, "medium peak bytes", peak, "device bytes", capacity, flush=True)
    if peak > .85*capacity:
        raise RuntimeError("Insufficient memory headroom for scoring")
    predictors = dict(small12_8=gain.Predictor(torch.from_numpy(params).cuda()),
                      gain12_8=timing.train(runtime, worker, out, fit_seeds(worker)))
    groups = timing.run_batches(runtime, worker, out, PLAN, predictors, transfer.MEDIUM,
                                79004+worker, gain=True, repeat=False, small_fit=SMALL_FIT,
                                profile_peak_bytes=peak, device_bytes=capacity)
    ts.score_gpt2(groups, "cuda")
    for name, data in groups.items():
        ts.save(out/f"{name}.json", data)
    scores = rescore.score_policies(groups, PLAN.calibration*timing.BATCH, worker)
    ts.save(out/"pythia.json", scores)
    shutil.make_archive(f"worker{worker}", "zip", out)
    print(worker, "primary archive complete", flush=True)
    supplement(runtime, worker, out.with_name(f"extra{worker}"), deadline)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), float(os.environ["NCM_DEADLINE"]))
