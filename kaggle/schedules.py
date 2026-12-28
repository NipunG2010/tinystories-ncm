"""Calibrate once, then execute the chosen mixture on fresh batches."""
import argparse
from copy import copy
from pathlib import Path
from statistics import fmean
import time

import numpy as np
import torch

import budgets
import context_decode
import gain
import rescore
import tinystories as ts
import transfer
import transfer_timing as t


EIGHT, TWELVE = "gain12_8", "gain12_12"
CAL = t.Plan((*budgets.CONTROLS, EIGHT, TWELVE), (130000, 131000), 0, 120)
MIXES = ("variable", "fixed", "expanded")
BASE = ("direct", "mean12", EIGHT, TWELVE, *MIXES)
TEST = tuple(t.Plan(names, (132000, 135000), 0, 1680) for names in ((*BASE, "context"), BASE))
PERMUTATION = 139000


def calibrate(groups):
    """Use only calibration GPT-2 and wall time. No held-out measurements."""
    metrics = {}
    for name in CAL.policies:
        d = groups[name]
        metrics[name] = (fmean(m["seconds"] for m in d["timings"]),
                         fmean(p["nll"]/p["scored_tokens"] for p in d["rows"]))
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError("Nonfinite calibration")
    budget = metrics[EIGHT][0]
    low, high = metrics["direct"][0], metrics[TWELVE][0]
    if not low < budget < high:
        raise ValueError("Eight-row cost outside the direct/twelve bracket")
    fraction = (budget-low)/(high-low)
    mixes = {"variable": {"direct": 1-fraction, TWELVE: fraction}}
    for label, pool in (("fixed", t.EXPANDED_FIXED), ("expanded", budgets.CONTROLS)):
        mixes[label] = t.best_fixed({k: metrics[k] for k in pool}, budget)
    return mixes


def assignments(worker, mixes, *, plan=None, permutation=PERMUTATION):
    """Share a permutation so similar mixtures pay for extra work on similar batches."""
    seeds = (plan or TEST[worker]).seeds(worker)
    order = np.random.default_rng(permutation+worker).permutation(len(seeds))
    result = {}
    for label in MIXES:
        mix = mixes[label]
        cheap, expensive = next(iter(mix)), next(reversed(mix))
        count = round(len(seeds)*mix[expensive])
        result[label] = {s: expensive if rank < count else cheap
                         for s, rank in zip(seeds, order, strict=True)}
    return result


class ContextPicker:
    """Keep logits only until the untimed check against ordinary decoding."""
    def __init__(self, table):
        self.table = table

    def __call__(self, logits):
        self.logits = logits
        self.output = context_decode.decode(logits, self.table, 1.)
        return self.output

    def verify(self, runtime):
        plain = runtime.pick_tokens(self.logits)
        changed = self.output != plain
        protected = plain.le(1) | plain.eq(0).cumsum(1).gt(0) | self.output.le(1)
        if (changed & protected).any():
            raise RuntimeError("Special token or position beyond EOS changed")
        result = dict(original=[runtime.decode(ids) for ids in plain.tolist()],
                      edits=changed.sum(1).tolist())
        del self.logits, self.output
        return result


def scored(out, groups):
    ts.score_gpt2(groups, "cuda")
    for name, data in groups.items():
        ts.save(out/f"{name}.json", data)


@torch.inference_mode()
def main(out, worker):
    out.mkdir(exist_ok=False)
    runtime = transfer.load(worker)
    transfer.batch(runtime, 138000+worker, 2, verify=True)
    predictor = gain.Predictor(torch.from_numpy(budgets.params(worker)).cuda())
    params = dict.fromkeys((EIGHT, TWELVE, "variable", "context"), predictor)
    cal = out/"calibration"
    cal.mkdir()
    groups = t.run_batches(runtime, worker, cal, CAL, params, worker, 138002+worker,
                           frozen_fit=budgets.FITS[worker])
    scored(cal, groups)
    mixes = calibrate(groups)
    schedules = assignments(worker, mixes)
    ts.save(out/"mixtures.json", mixes)
    print(worker, "calibrated", mixes, flush=True)
    del groups

    context_meta = None
    if worker == 0:
        path = ts.fetch("hazyresearch/ncm-datasets", "tinystories/train_bpe_8192.bin")
        start = time.perf_counter()
        alternate = copy(runtime)
        alternate.pick_tokens = ContextPicker(context_decode.fit(path).cuda())
        torch.cuda.synchronize()
        context_meta = dict(train_sha256=context_decode.TRAIN_SHA256, weight=1.,
                            setup_seconds=time.perf_counter()-start)
    warmup = 138004+worker
    for name, schedule in schedules.items():
        schedule[warmup] = next(reversed(mixes[name]))

    def measure(model, seed, name, selector):
        if name == "context":
            rows, timing = t.measure(alternate, seed, EIGHT, selector)
            timing.update(alternate.pick_tokens.verify(model))
            return rows, timing
        return t.measure(model, seed, name, selector, schedule=schedules.get(name))

    groups = t.run_batches(runtime, worker, out, TEST[worker], params, worker, warmup,
                           measure_fn=measure, frozen_fit=budgets.FITS[worker], context=context_meta)
    if worker == 0:
        del alternate
    del runtime
    scored(out, groups)
    ts.save(out/"pythia.json", rescore.score_policies(groups, 0, worker))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("worker", type=int, choices=(0, 1))
    main(**vars(parser.parse_args()))
