"""Compare TinyStories refinement strengths, allocation and local distillation."""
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
DISTILL = timing.Plan(("original", "hybrid", "direct", "local", "latent", "mean12"),
                      (67000, 68000), calibration=0, test=360)
WEIGHTED = timing.Plan(("original", "hybrid", "targeted", "direct", "local", "weighted", "mean12"),
                       (72000, 73000), calibration=0, test=280)
STUDENTS = (DISTILL, WEIGHTED)
FALLBACK = {"hybrid": "local", "targeted": "weighted"}
WARMUP = {PLAN: 61000, ALLOCATION: 64000, DISTILL: 69000, WEIGHTED: 74000}
OPTIMIZER = dict(lr=.0003, weight_decay=.01)
FINETUNE = dict(lr=.00015, weight_decay=.01)
REPEAT_WEIGHT = 7


def parameters(plan=PLAN):
    if plan in STUDENTS:
        return dict(original=timing.reader_params())
    if plan == ALLOCATION:
        return allocation_params()
    return dict(original=timing.reader_params(),
                compact=timing.frozen_params("selector_compact.json", COMPACT_FIT, 769))


def allocation_params():
    params = dict(original=timing.reader_params())
    for name, digest in ALLOCATION_FITS.items():
        params[name] = timing.frozen_params(f"selector_{name}.json", digest, 1153)
    return params


def fixed(draft, mean):
    return torch.lerp(draft, mean, FIT["scale"])


def fit_seeds(worker, plan=DISTILL):
    start = ((70000, 71000) if plan == WEIGHTED else (65000, 66000))[worker]
    return list(range(start, start+(288 if plan == WEIGHTED else 256)))


def context(z):
    """Previous, current and next latent plus a bias. Never cross passage boundaries."""
    padded = torch.nn.functional.pad(z, (0, 0, 1, 1))
    return torch.cat((padded[:, :-2], z, padded[:, 2:], torch.ones_like(z[:, :, :1])), dim=2)


def repeat_errors(pred, teacher):
    """Only penalize wrong positions in a predicted repeat the teacher separates."""
    clash = (pred[:, :-1] == pred[:, 1:]) & (teacher[:, :-1] != teacher[:, 1:])
    pad = torch.nn.functional.pad
    return pred.ne(teacher) & (pad(clash, (0, 1)) | pad(clash, (1, 0)))


def weighted_loss(logits, ids):
    errors = repeat_errors(logits.detach().argmax(-1), ids)
    losses = torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids.flatten(), reduction="none")
    return (losses.view_as(ids) * (1 + (REPEAT_WEIGHT-1)*errors)).mean(), errors.sum()


@torch.no_grad()
def distill(runtime, seeds, out, *, split=None):
    """Compare targets or fork one token student for matched fine-tuning."""
    start = time.perf_counter()
    hashes, history = [], []
    decoder = runtime.decoder.requires_grad_(False)
    if decoder.training:
        raise ValueError("Expected a frozen decoder in evaluation mode")
    weights = torch.zeros((2, 1153, 384), device=next(decoder.parameters()).device, requires_grad=True)
    optimizer = torch.optim.AdamW([weights], **OPTIMIZER)
    if split is not None and not 0 < split < len(seeds):
        raise ValueError("Expected disjoint pretraining and fine-tuning batches")
    emphasized = []
    for i, seed in enumerate(seeds):
        if i == split:
            weights[1].copy_(weights[0])
            optimizer = torch.optim.AdamW([weights], **FINETUNE)
        torch.manual_seed(seed)
        codes, z, _ = timing.draft(runtime, timing.initial_codes(runtime), 8, None)
        hashes.append(timing.draft_hash(codes))
        mean = timing.refine(runtime.model, runtime.tokenizer.vqvae, runtime.eos, z, 11, "mean")
        target = fixed(z, mean)
        ids = decoder(target).argmax(-1)
        x = context(z)
        optimizer.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = decoder(z + x @ weights[0])
            ce = torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids.flatten())
            if split is None:
                second = torch.nn.functional.mse_loss(x @ weights[1], target-z)
            elif i < split:
                second = None
            else:
                second, count = weighted_loss(decoder(z + x @ weights[1]), ids)
                emphasized.append(count.item())
            (ce if second is None else ce + second).backward()
        optimizer.step()
        history.append([ce.item()] if second is None else [ce.item(), second.item()])
    frozen = weights.detach()
    raw = frozen.cpu().numpy()
    if (not np.isfinite(raw).all() or not all(np.isfinite(row).all() for row in history)
            or len(set(hashes)) != len(seeds)):
        raise ValueError("Invalid local fit or duplicate drafts")
    np.save(out/"weights.npy", raw, allow_pickle=False)
    fit = dict(seeds=seeds, hashes=hashes, optimizer=OPTIMIZER, losses=history,
               seconds=time.perf_counter()-start, sha256=hashlib.sha256(raw.tobytes()).hexdigest())
    if split is not None:
        fit.update(split=split, finetune=FINETUNE, repeat_weight=REPEAT_WEIGHT, emphasized=emphasized)
    names = ("local", "latent" if split is None else "weighted")
    return {k: lambda z, w=w: z + context(z) @ w for k, w in zip(names, frozen, strict=True)}, fit


class Adaptive:
    """Vary the step across selected rows while keeping the batch mean fixed."""
    def __call__(self, draft, mean):
        self.energy = (mean-draft).square().mean((1, 2))
        x = self.energy.clamp(FIT["low"], FIT["high"])
        self.scales = FIT["scale"] + FIT["slope"] * (x-x.mean())
        return torch.lerp(draft, mean, self.scales[:, None, None])


@torch.inference_mode()
def run_batches(runtime, predictors, worker, seeds, *, plan=PLAN, local=None):
    if (plan in STUDENTS) != (local is not None):
        raise ValueError("Local fit required for student studies only")
    adjustments = dict(unit=None, fixed=fixed, adaptive=Adaptive())
    groups = {name: dict(rows=[], timings=[]) for name in plan.policies}
    features = []
    for i, seed in enumerate(seeds):
        hashes = set()
        for name in plan.order(worker, i):
            fallback = None
            if plan == PLAN:
                rule, step = ARMS[name]
            else:
                rule = name
                if name in FALLBACK:
                    rule, fallback = "original", local[FALLBACK[name]]
                elif local and name in local:
                    rule, fallback = "direct", local[name]
                step = "unit" if rule == "direct" else "fixed"
            policy = rule if rule in ("direct", "mean12") else "gain12_8"
            adjust = adjustments[step]
            rows, record = timing.measure(runtime, seed, policy, predictors.get(rule),
                                          adjust=adjust, fallback=fallback)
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


@torch.no_grad()
def main(out, worker, plan=PLAN):
    import transformers

    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    params = parameters(plan)
    digests = {PLAN: dict(compact=COMPACT_FIT), ALLOCATION: ALLOCATION_FITS}.get(plan, {})
    warmup = WARMUP[plan]
    predictors = {k: gain.Predictor(torch.from_numpy(v).cuda()) for k, v in params.items()}
    runtime = transfer.load(0)
    transfer.batch(runtime, warmup+worker, 2, verify=True)
    local = None
    if plan in STUDENTS:
        local, fit = distill(runtime, fit_seeds(worker, plan), out, split=256 if plan == WEIGHTED else None)
        digests["distillation"] = fit
        print(worker, "local fit seconds", fit["seconds"], flush=True)
    run_batches(runtime, predictors, worker, [warmup+2+worker], plan=plan, local=local)
    seeds = plan.seeds(worker)
    ts.save(out/"manifest.json", dict(worker=worker, task=transfer.TASKS[0], seeds=seeds,
            batch=timing.BATCH, fit=FIT, original=timing.READER_FIT, **digests,
            orders=[plan.order(worker, i) for i in range(len(seeds))], setup_seconds=time.perf_counter()-start,
            torch=torch.__version__, transformers=transformers.__version__,
            hardware=torch.cuda.get_device_name(), dtype="fp32", cuda_graph=False,
            revisions=ts.REVISIONS, bert_revision=None, eos=runtime.eos, cut_at_eos=runtime.cut_at_eos,
            checked_levels=transfer.CHECKED_LEVELS,
            config_sha256=hashlib.sha256(transfer.config_path(0).read_bytes()).hexdigest()))
    groups, features = run_batches(runtime, predictors, worker, seeds, plan=plan, local=local)
    np.save(out/"features.npy", features, allow_pickle=False)
    del runtime, predictors
    score_gpt2(groups, "cuda")
    for name, data in groups.items():
        ts.save(out/f"{name}.json", data)
    print(worker, "GPT-2 complete", flush=True)
    ts.save(out/"pythia.json", rescore.score_policies(groups, 0, worker))


def add_plan_args(parser):
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--allocation", dest="plan", action="store_const", const=ALLOCATION,
                       help="Compare fixed-strength allocation policies")
    study.add_argument("--distill", dest="plan", action="store_const", const=DISTILL,
                       help="Test a local residual on skipped drafts")
    study.add_argument("--weighted", dest="plan", action="store_const", const=WEIGHTED,
                       help="Compare matched fine-tuning with and without repeat weighting")
    parser.set_defaults(plan=PLAN)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("worker", type=int, choices=(0, 1))
    add_plan_args(parser)
    main(**vars(parser.parse_args()))
