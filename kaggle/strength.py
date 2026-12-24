"""Compare TinyStories refinement strengths or allocation rules on paired drafts."""
import argparse
import hashlib
from pathlib import Path
import time

import numpy as np
import torch

import gain
import rescore
import tinystories as ts
import transfer
import transfer_timing as timing


COMPACT_FIT = "bb2c377d78e9529f6c8af90c16a3a04e64acd96b7bd5c3cacb9ba3641368b602"
# Frozen from tests/check_codec.py on 64 real calibration openings.
FIT = dict(scale=1.1298460161182238, slope=-.31342875, low=.17065993, high=.21683437)
ARMS = {f"{rule}_{step}": (rule, step) for rule in ("original", "compact")
        for step in ("unit", "fixed", "adaptive")}
PLAN = timing.Plan(tuple(ARMS), (59000, 60000), calibration=0, test=600)
ALLOCATION_FITS = dict(expanded="273adfaf05e155aca7fc195d7066f1de50e08ef4b64db92eff675f8c840a10f8",
                       balanced="3918891199ec5b624f6ff6e78f9c2023b47c0e9933cd11544ccc87c93f1a3ab9")
ALLOCATION = timing.Plan(("original", "expanded", "balanced", "direct", "mean12"),
                         (62000, 63000), calibration=0, test=600)


def parameters():
    return dict(original=timing.reader_params(),
                compact=timing.frozen_params("selector_compact.json", COMPACT_FIT, 769))


def allocation_params():
    params = dict(original=timing.reader_params())
    for name, digest in ALLOCATION_FITS.items():
        params[name] = timing.frozen_params(f"selector_{name}.json", digest, 1153)
    return params


def fixed(draft, mean):
    return torch.lerp(draft, mean, FIT["scale"])


class Adaptive:
    """Vary the step across selected rows while keeping the batch mean fixed."""
    def __call__(self, draft, mean):
        self.energy = (mean-draft).square().mean((1, 2))
        x = self.energy.clamp(FIT["low"], FIT["high"])
        self.scales = FIT["scale"] + FIT["slope"] * (x-x.mean())
        return torch.lerp(draft, mean, self.scales[:, None, None])


def run_batches(runtime, predictors, worker, seeds, *, allocation=False):
    plan = ALLOCATION if allocation else PLAN
    adjustments = dict(unit=None, fixed=fixed, adaptive=Adaptive())
    groups = {name: dict(rows=[], timings=[]) for name in plan.policies}
    features = []
    for i, seed in enumerate(seeds):
        hashes = set()
        for name in plan.order(worker, i):
            if allocation:
                rule, step = name, "unit" if name == "direct" else "fixed"
            else:
                rule, step = ARMS[name]
            policy = rule if rule in ("direct", "mean12") else "gain12_8"
            adjust = adjustments[step]
            rows, record = timing.measure(runtime, seed, policy, predictors.get(rule), adjust=adjust)
            if name in ("original_unit", "original"):
                features.append(predictors[rule].last.cpu().numpy())
            if step == "adaptive":
                # In descending rank order. Audit transfers stay outside the timer.
                record.update(energy=adjust.energy.tolist(), scales=adjust.scales.tolist())
            hashes.add(record["draft_sha256"])
            groups[name]["timings"].append(record)
            groups[name]["rows"].extend(rows)
        if len(hashes) != 1:
            raise RuntimeError(f"Unpaired drafts at seed {seed}")
        if (i+1) % 30 == 0:
            print(worker, "paired batches", i+1, flush=True)
    return groups, np.concatenate(features)


def score_gpt2(groups, device):
    """Assign identical scores to identical texts, including all skipped rows."""
    scores = {p["text"].strip(): dict(text=p["text"].strip())
              for group in groups.values() for p in group["rows"]}
    ts.score_rows(list(scores.values()), device, ts.load_transformer("openai-community/gpt2", device))
    for group in groups.values():
        for row in group["rows"]:
            score = scores[row["text"].strip()]
            row.update({k: score[k] for k in ("words", "adjacent_repeats", "scored_tokens", "nll")})


@torch.inference_mode()
def main(out, worker, allocation=False):
    import transformers

    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    plan = ALLOCATION if allocation else PLAN
    params = allocation_params() if allocation else parameters()
    digests = ALLOCATION_FITS if allocation else dict(compact=COMPACT_FIT)
    warmup = 64000 if allocation else 61000
    predictors = {k: gain.Predictor(torch.from_numpy(v).cuda()) for k, v in params.items()}
    runtime = transfer.load(0)
    transfer.batch(runtime, warmup+worker, 2, verify=True)
    run_batches(runtime, predictors, worker, [warmup+2+worker], allocation=allocation)
    seeds = plan.seeds(worker)
    ts.save(out/"manifest.json", dict(worker=worker, task=transfer.TASKS[0], seeds=seeds,
            batch=timing.BATCH, fit=FIT, original=timing.READER_FIT, **digests,
            orders=[plan.order(worker, i) for i in range(len(seeds))], setup_seconds=time.perf_counter()-start,
            torch=torch.__version__, transformers=transformers.__version__,
            hardware=torch.cuda.get_device_name(), dtype="fp32", cuda_graph=False,
            revisions=ts.REVISIONS, bert_revision=None, eos=runtime.eos, cut_at_eos=runtime.cut_at_eos,
            checked_levels=transfer.CHECKED_LEVELS,
            config_sha256=hashlib.sha256(transfer.config_path(0).read_bytes()).hexdigest()))
    groups, features = run_batches(runtime, predictors, worker, seeds, allocation=allocation)
    np.save(out/"features.npy", features, allow_pickle=False)
    del runtime, predictors
    score_gpt2(groups, "cuda")
    for name, data in groups.items():
        ts.save(out/f"{name}.json", data)
    print(worker, "GPT-2 complete", flush=True)
    ts.save(out/"pythia.json", rescore.score_policies(groups, 0, worker))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("--allocation", action="store_true", help="Compare fixed-strength allocation policies")
    main(**vars(parser.parse_args()))
