"""Time real partial-batch refinement on the two released NCM checkpoints."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

import adaptive
import gain as g
import tinystories as ts
import transfer
from refinement import refine


FIXED = transfer.BRANCHES
RULES = {"entropy": adaptive.entropy, "margin": adaptive.margin}
POLICIES = (*FIXED, "random", *RULES)
EXPANDED_FIXED = (*FIXED, "mean10", "mean11")
MEAN_LEVELS = {f"mean{level}": level for level in range(9, 13)}
COUNTS = (4, 8, 12)
# Each route fixes the score, the absolute refinement level and the row budget.
ROUTES = {rule: (rule, 9, 8) for rule in ("random", *RULES)}
FULL_ROUTES = {f"{rule}12_{count}": (rule, 12, count)
               for count in COUNTS for rule in ("random", "entropy")}
ROUTES.update(FULL_ROUTES)
REPEAT = (*POLICIES, "mean10", "mean11", *FULL_ROUTES)
GAIN = (*EXPANDED_FIXED, "random12_8", "entropy12_8", "gain12_8")
ROUTES.update({f"gain12_{k}": ("gain", 12, k) for k in COUNTS})
ROUTES["small12_8"] = ROUTES["gain12_8"]
ROUTES["local4k12_8"] = ROUTES["gain12_8"]
BATCH = adaptive.BATCH
READER_FIT = "765e88982b474e91464ec094f6cdae5e10778bf7d8c53e1208fadd4a5f353a3a"
SMALL_FIT = "ef0dca5fc19132ae2cb18332dd6d42c79190b4a14734660d0b8f5f351d01282f"


@dataclass(frozen=True)
class Plan:
    policies: tuple
    starts: tuple
    calibration: int = 64
    test: int = 512

    def seeds(self, worker):
        start = self.starts[worker]
        return list(range(start, start+self.calibration+self.test))

    def order(self, worker, batch):
        k = batch % len(self.policies)
        rotated = self.policies[k:] + self.policies[:k]
        return rotated[::-1] if worker else rotated


def plan(repeat=False, gain=False):
    if gain:
        return Plan(GAIN, (55000, 56000) if repeat else (51000, 52000), 80, 520)
    return Plan(REPEAT, (45000, 46000)) if repeat else Plan(POLICIES, (43000, 44000))


def reader_plan():
    """Two devices, independent batches of the same TinyStories checkpoint."""
    return Plan(GAIN, (57000, 58000), 80, 640)


def frozen_params(filename, digest, width):
    raw = Path(__file__).with_name(filename).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected selector file {filename}")
    params = np.array(json.loads(raw), dtype=np.float32)
    if params.shape != (3, width) or not np.isfinite(params).all() or not (params[1] > 0).all():
        raise ValueError("Invalid selector")
    return params


def reader_params():
    return frozen_params("selector.json", READER_FIT, 1153)


def small_params():
    return frozen_params("selector_lm1b_small.json", SMALL_FIT, 1153)


def best_fixed(metrics, budget):
    """Minimize calibration loss over whole-batch mixtures at a mean time budget."""
    # A linear objective with one cost bound needs at most two settings.
    candidates = []
    for left, (t, _) in metrics.items():
        if t > budget:
            continue
        candidates.append({left: 1.})
        for right, (u, _) in metrics.items():
            if t < budget < u:
                fraction = (budget-t)/(u-t)
                candidates.append({left: 1.-fraction, right: fraction})
    return min(candidates, key=lambda mix: sum(metrics[k][1]*p for k, p in mix.items()), default=None)


def draft(runtime, initial, depth, rule):
    model = runtime.model
    prefix = torch.full_like(initial, runtime.eos)
    options = dict(runtime.sampling, return_trajectory=False, max_levels=depth)
    ranking = None
    if rule in RULES:
        sample = model._sample_level

        def observe(logits, temperature, top_k, top_p):
            nonlocal ranking
            if logits.size(1) == 64:
                if (temperature, top_k, top_p) != (1., 0, 1.):
                    raise ValueError("Expected unfiltered sampling")
                ranking = RULES[rule](logits.float().log_softmax(-1))
            return sample(logits, temperature, top_k, top_p)

        with patch.object(model, "_sample_level", observe):
            codes, z = model.generate(initial, prefix, **options)
    else:
        codes, z = model.generate(initial, prefix, **options)
    return codes[:, :sum(model.levels[:8])], z, ranking


def generate(runtime, initial, policy, predictor=None, *, adjust=None, fallback=None):
    """Only the chosen rows go through the extra level. Decode once per batch."""
    if ((policy not in EXPANDED_FIXED and policy not in ROUTES)
            or (adjust is not None and policy not in ("gain12_8", "mean12"))
            or (fallback is not None and policy not in ("gain12_8", "direct"))):
        raise ValueError(policy)
    rule, level, count = ROUTES.get(policy, (None, None, None))
    model, codec = runtime.model, runtime.tokenizer.vqvae
    depth = {"sample9": 9, "sample12": 12}.get(policy, 8)
    codes, z, ranking = draft(runtime, initial, depth, "entropy" if rule == "gain" else rule)
    selected = None
    if policy in MEAN_LEVELS:
        updated = refine(model, codec, runtime.eos, z, MEAN_LEVELS[policy]-1, "mean")
        z = updated if adjust is None else adjust(z, updated)
    elif rule:
        if rule == "random":
            ranking = torch.rand(len(z), device=z.device)
        elif rule == "gain":
            ranking = predictor(z, ranking)
        order = ranking.argsort(descending=True, stable=True)
        selected = order[:count]
        chosen = z.index_select(0, selected)
        updated = refine(model, codec, runtime.eos, chosen, level-1, "mean")
        if adjust is not None:
            updated = adjust(chosen, updated)
        z = z.index_copy(0, selected, updated)
        if fallback is not None:
            skipped = order[count:]
            z = z.index_copy(0, skipped, fallback(z.index_select(0, skipped)))
    elif fallback is not None:
        z = fallback(z)
    ids = runtime.pick_tokens(runtime.decoder(z))
    return ids, codes, selected, ranking


def initial_codes(runtime, batch=BATCH):
    return torch.multinomial(runtime.initial_probabilities, batch, replacement=True).view(batch, 1).cuda()


def draft_hash(codes):
    return hashlib.sha256(codes.contiguous().cpu().numpy().tobytes()).hexdigest()


def training_pairs(runtime, worker, seeds, reference=None, *, alternate_picker=None, batch=BATCH):
    """Label direct and refined branches, optionally decoding the same logits twice."""
    pickers = {"": runtime.pick_tokens}
    if alternate_picker is not None:
        pickers["alternate_"] = alternate_picker
    pairs = {prefix+branch: [] for prefix in pickers for branch in ("direct", "refined")}
    features, hashes = [], []
    for i, seed in enumerate(seeds):
        torch.manual_seed(seed)
        codes, z, entropy = draft(runtime, initial_codes(runtime, batch), 8, "entropy")
        hashes.append(draft_hash(codes))
        features.append(g.features(z, entropy).cpu().numpy())
        full = refine(runtime.model, runtime.tokenizer.vqvae, runtime.eos, z, 11, "mean")
        for branch, latent in (("direct", z), ("refined", full)):
            logits = runtime.decoder(latent)
            for prefix, pick in pickers.items():
                rows = pairs[prefix+branch]
                rows.extend(dict(seed=seed, index=j, text=runtime.decode(row))
                            for j, row in enumerate(pick(logits).tolist()))
            del logits
        if (i+1) % 128 == 0:
            print(worker, "training batches", i+1, flush=True)
    if reference is None:
        reference = ts.load_transformer("openai-community/gpt2", "cuda")
    for rows in pairs.values():
        ts.score_rows(rows, "cuda", reference)
    return np.concatenate(features), dict(seeds=seeds, hashes=hashes, **pairs)


def train(runtime, worker, out, seeds):
    start = time.perf_counter()
    x, pairs = training_pairs(runtime, worker, seeds)
    params = g.fit(x, pairs["direct"], pairs["refined"])
    np.save(out/"training.npy", x, allow_pickle=False)
    ts.save(out/"training.json", dict(**pairs, params=params.tolist(), seconds=time.perf_counter()-start))
    return g.Predictor(torch.from_numpy(params).cuda())


def measure(runtime, seed, policy, predictor=None, *, adjust=None, fallback=None, schedule=None):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if schedule is not None:
        policy = schedule[seed]
    tokens, codes, selected, ranking = generate(runtime, initial_codes(runtime), policy, predictor,
                                               adjust=adjust, fallback=fallback)
    ids = tokens.tolist()
    texts = [runtime.decode(row) for row in ids]
    elapsed = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated()
    # Keep audit transfers outside elapsed time. The text conversion above
    # already synchronizes the decoder and all of its dependencies.
    digest = draft_hash(codes)
    chosen = set(selected.tolist()) if selected is not None else set()
    rows = [dict(seed=seed, index=i, text=text, eos=runtime.eos in ids[i],
                 refined=int(i in chosen or policy in MEAN_LEVELS))
            for i, text in enumerate(texts)]
    timing = dict(seed=seed, count=BATCH, seconds=elapsed, peak_bytes=peak, draft_sha256=digest)
    if schedule is not None:
        timing["executed"] = policy
    if ranking is not None:
        timing["ranking"] = ranking.tolist()
    return rows, timing


def run_batches(runtime, worker, out, study, predictors, corpus, warmup, *, measure_fn=measure, **metadata):
    import transformers

    for name in study.policies:
        measure_fn(runtime, warmup, name, predictors.get(name))
    batch_seeds = study.seeds(worker)
    ts.save(out/"manifest.json", dict(worker=worker, task=transfer.CHECKPOINTS[corpus], **metadata,
            seeds=batch_seeds, calibration=study.calibration, batch=BATCH,
            orders=[study.order(worker, i) for i in range(len(batch_seeds))],
            torch=torch.__version__, transformers=transformers.__version__,
            hardware=torch.cuda.get_device_name(), dtype="fp32", cuda_graph=False,
            revisions=ts.REVISIONS, bert_revision=transfer.BERT_REVISION if corpus else None,
            eos=runtime.eos, cut_at_eos=runtime.cut_at_eos, checked_levels=transfer.CHECKED_LEVELS,
            config_sha256=hashlib.sha256(transfer.config_path(corpus).read_bytes()).hexdigest()))
    groups = {k: dict(rows=[], timings=[]) for k in study.policies}
    features = []
    for i, seed in enumerate(batch_seeds):
        hashes = set()
        for name in study.order(worker, i):
            predictor = predictors.get(name)
            rows, timing = measure_fn(runtime, seed, name, predictor)
            if name == "gain12_8":
                features.append(predictor.last.cpu().numpy())
            hashes.add(timing["draft_sha256"])
            groups[name]["rows"].extend(rows)
            groups[name]["timings"].append(timing)
        if len(hashes) != 1:
            raise RuntimeError(f"Different eight-level drafts at seed {seed}")
        if (i+1) % 32 == 0:
            print(worker, "paired batches", i+1, flush=True)
    if features:
        np.save(out/"features.npy", np.concatenate(features), allow_pickle=False)
    return groups


@torch.inference_mode()
def main(out, worker, repeat=False, gain=False, readers=False):
    if readers and (repeat or gain):
        raise ValueError("Reader study uses a frozen fit")
    out.mkdir(exist_ok=False)
    corpus = 0 if readers else worker
    runtime = transfer.load(corpus)
    transfer.batch(runtime, 42000+worker, 2, verify=True)
    study = reader_plan() if readers else plan(repeat, gain)
    predictors = {}
    if readers:
        predictors["gain12_8"] = g.Predictor(torch.from_numpy(reader_params()).cuda())
    elif gain:
        predictors["gain12_8"] = train(runtime, worker, out, g.training_seeds(worker, repeat))
    groups = run_batches(runtime, worker, out, study, predictors, corpus, 42002+worker,
                         reader_fit=READER_FIT if readers else None, repeat=repeat, gain=gain)
    del runtime
    reference = ts.load_transformer("openai-community/gpt2", "cuda")
    for name, data in groups.items():
        ts.score_rows(data["rows"], "cuda", reference)
        ts.save(out/f"{name}.json", data)
        print(worker, name, "scored", flush=True)
    if gain and repeat:
        import rescore

        del reference
        ts.save(out/"pythia.json", rescore.score_policies(groups, study.calibration*BATCH, worker))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("--repeat", action="store_true", help="With --gain, fit on 4,096 fresh pairs and add Pythia")
    parser.add_argument("--gain", action="store_true")
    parser.add_argument("--readers", action="store_true", help="Fresh TinyStories drafts for blinded comparisons")
    main(**vars(parser.parse_args()))
