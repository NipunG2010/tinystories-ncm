"""Compare a frozen LM1B-small selector with local fits on LM1B medium."""
import argparse
import os
from pathlib import Path
import shutil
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
SCALE = timing.Plan((*PLAN.policies, "local4k12_8"), (114000, 115000), calibration=48, test=480)
BLOCK = 32


def small_params():
    return timing.frozen_params("selector_lm1b_small.json", SMALL_FIT, 1153)


def fit_seeds(worker):
    start = (75000, 76000)[worker]
    return list(range(start, start+256))


def scale_seeds(worker):
    start = (110000, 112000)[worker]
    return list(range(start, start+1024))


def nested_fits(runtime, worker, out):
    """Use one set of paired labels. The smaller fit sees only its first quarter."""
    start = time.perf_counter()
    x, pairs = timing.training_pairs(runtime, worker, scale_seeds(worker))
    pair_seconds = time.perf_counter()-start
    if len(x) != 16384:
        raise ValueError("Expected 16,384 training pairs")
    params, fit_seconds = {}, {}
    for name, n in (("local4k12_8", 4096), ("gain12_8", 16384)):
        start = time.perf_counter()
        params[name] = gain.fit(x[:n], pairs["direct"][:n], pairs["refined"][:n])
        fit_seconds[name] = time.perf_counter()-start
    np.save(out/"training.npy", x, allow_pickle=False)
    ts.save(out/"training.json", dict(**pairs, params=params["gain12_8"].tolist(),
            local4k=params["local4k12_8"].tolist(), pair_seconds=pair_seconds,
            fit_seconds=fit_seconds, seconds=pair_seconds+sum(fit_seconds.values())))
    return {name: gain.Predictor(torch.from_numpy(p).cuda()) for name, p in params.items()}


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
def main(out, worker, scale):
    study = SCALE if scale else PLAN
    warm = (116000 if scale else 79000)+worker
    out.mkdir(exist_ok=False)
    params = small_params()
    runtime = transfer.load(transfer.MEDIUM)
    transfer.batch(runtime, warm, 2, verify=True)
    torch.cuda.reset_peak_memory_stats()
    transfer.batch(runtime, warm+2, timing.BATCH)
    peak = torch.cuda.max_memory_allocated()
    capacity = torch.cuda.get_device_properties(0).total_memory
    print(worker, "medium peak bytes", peak, "device bytes", capacity, flush=True)
    if peak > .85*capacity:
        raise RuntimeError("Insufficient memory headroom for scoring")
    predictors = dict(small12_8=gain.Predictor(torch.from_numpy(params).cuda()))
    if scale:
        predictors.update(nested_fits(runtime, worker, out))
    else:
        predictors["gain12_8"] = timing.train(runtime, worker, out, fit_seeds(worker))
    groups = timing.run_batches(runtime, worker, out, study, predictors, transfer.MEDIUM,
                                warm+4, gain=True, repeat=False, small_fit=SMALL_FIT,
                                profile_peak_bytes=peak, device_bytes=capacity)
    ts.score_gpt2(groups, "cuda")
    for name, data in groups.items():
        ts.save(out/f"{name}.json", data)
    scores = rescore.score_policies(groups, study.calibration*timing.BATCH, worker)
    ts.save(out/"pythia.json", scores)
    shutil.make_archive(f"worker{worker}", "zip", out)
    print(worker, "primary archive complete", flush=True)
    if not scale:
        supplement(runtime, worker, out.with_name(f"extra{worker}"), float(os.environ["NCM_DEADLINE"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("--scale", action="store_true", help="Time nested 4K and 16K fits on fresh drafts")
    main(**vars(parser.parse_args()))
