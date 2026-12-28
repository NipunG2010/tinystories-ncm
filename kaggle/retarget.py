"""Does a different token decoder change which drafts merit refinement?"""
import argparse
from copy import copy
from functools import partial
from pathlib import Path
import time

import numpy as np
import torch

import context_decode
import gain
import rescore
import schedules as s
import tinystories as ts
import transfer
import transfer_timing as t


CAL = t.Plan(s.CAL.policies, (144000, 145000), 0, 120)
DECODERS = ("ordinary", "penalty")
ALTERNATES = ("plainfit", "frozen", *DECODERS)
TEST = t.Plan(("direct", "mean12", s.EIGHT, "random12_8", "entropy12_8",
               *s.MIXES, *ALTERNATES), (146000, 148000), 0, 960)
PERMUTATION = 150004


def fit_seeds(worker):
    start = (140000, 142000)[worker]
    return list(range(start, start+1024))


def fit(runtime, table, worker, out):
    """Train two selectors with identical input features and different gain labels."""
    start = time.perf_counter()
    context = copy(runtime)
    context.pick_tokens = partial(context_decode.decode, table=table, weight=1.)
    x, pairs = t.training_pairs(context, worker, fit_seeds(worker), alternate_picker=runtime.pick_tokens)
    params = {}
    for key, prefix in ((s.EIGHT, ""), ("plainfit", "alternate_")):
        direct, refined = pairs[prefix+"direct"], pairs[prefix+"refined"]
        if any(p["scored_tokens"] < 1 or not np.isfinite(p["nll"]) for rows in (direct, refined) for p in rows):
            raise ValueError("Both selectors require all training labels")
        params[key] = gain.fit(x, direct, refined)
    np.save(out/"training.npy", x, allow_pickle=False)
    ts.save(out/"training.json", dict(**pairs, params=params[s.EIGHT].tolist(),
            plainfit=params["plainfit"].tolist(), seconds=time.perf_counter()-start))
    params["frozen"] = t.reader_params()
    predictors = {k: gain.Predictor(torch.from_numpy(p).cuda()) for k, p in params.items()}
    predictors.update(dict.fromkeys((s.TWELVE, "variable", *DECODERS), predictors[s.EIGHT]))
    return predictors


def run(runtime, table, predictors, out, worker):
    context, penalty = copy(runtime), copy(runtime)
    context.pick_tokens = s.ContextPicker(table)
    # Remove rewards for common combinations, preserving penalties for poor matches.
    penalty.pick_tokens = s.ContextPicker(table.clamp_max(0))
    models = dict(ordinary=runtime, penalty=penalty)
    paths = {}

    def measure(plain, seed, name, predictor):
        model = models.get(name, context)
        policy = s.EIGHT if name in ALTERNATES else name
        rows, timing = t.measure(model, seed, policy, predictor, schedule=paths.get(name))
        if model is not plain:
            check = model.pick_tokens.verify(plain)
            timing["edits"] = check["edits"]
            if name in (s.EIGHT, "penalty"):
                timing["original"] = check["original"]
        return rows, timing

    def batches(folder, plan, warmup):
        return t.run_batches(runtime, worker, folder, plan, predictors, 0, warmup,
                             measure_fn=measure, reader_fit=t.READER_FIT,
                             train_sha256=context_decode.TRAIN_SHA256, weight=1.)

    cal = out/"calibration"
    cal.mkdir()
    groups = batches(cal, CAL, 150002+worker)
    s.scored(cal, groups)
    mixes = s.calibrate(groups)
    del groups
    ts.save(out/"mixtures.json", mixes)
    print(worker, "calibrated", mixes, flush=True)
    paths = s.assignments(worker, mixes, plan=TEST, permutation=PERMUTATION)
    warmup = 150006+worker
    for name, path in paths.items():
        path[warmup] = next(reversed(mixes[name]))
    return batches(out, TEST, warmup)


@torch.inference_mode()
def main(out, worker):
    out.mkdir(exist_ok=False)
    runtime = transfer.load(0)
    transfer.batch(runtime, 150000+worker, 2, verify=True)
    path = ts.fetch("hazyresearch/ncm-datasets", "tinystories/train_bpe_8192.bin")
    table = context_decode.fit(path).cuda()
    predictors = fit(runtime, table, worker, out)
    groups = run(runtime, table, predictors, out, worker)
    del runtime, predictors, table
    s.scored(out, groups)
    ts.save(out/"pythia.json", rescore.score_policies(groups, 0, worker))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("worker", type=int, choices=(0, 1))
    main(**vars(parser.parse_args()))
