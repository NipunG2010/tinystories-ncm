"""Time real partial-batch refinement on the two released NCM checkpoints."""
import argparse
import hashlib
from pathlib import Path
import time
from unittest.mock import patch

import torch

import adaptive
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
CALIBRATION = 64
TEST = 512
BATCH = adaptive.BATCH


def seeds(worker, repeat=False):
    start = ((45000, 46000) if repeat else (43000, 44000))[worker]
    return list(range(start, start+CALIBRATION+TEST))


def order(worker, batch, repeat=False):
    policies = REPEAT if repeat else POLICIES
    k = batch % len(policies)
    rotated = policies[k:] + policies[:k]
    return rotated[::-1] if worker else rotated


def generate(runtime, initial, policy):
    """Only the chosen rows go through the extra level. Decode once per batch."""
    if policy not in REPEAT:
        raise ValueError(policy)
    rule, level, count = ROUTES.get(policy, (None, None, None))
    model, codec = runtime.model, runtime.tokenizer.vqvae
    prefix = torch.full_like(initial, runtime.eos)
    depth = {"sample9": 9, "sample12": 12}.get(policy, 8)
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

    selected = None
    if policy in MEAN_LEVELS:
        z = refine(model, codec, runtime.eos, z, MEAN_LEVELS[policy]-1, "mean")
    elif rule:
        if rule == "random":
            ranking = torch.rand(len(z), device=z.device)
        selected = ranking.argsort(descending=True, stable=True)[:count]
        updated = refine(model, codec, runtime.eos, z.index_select(0, selected), level-1, "mean")
        z = z.index_copy(0, selected, updated)
    ids = runtime.pick_tokens(runtime.decoder(z))
    return ids, codes[:, :sum(model.levels[:8])], selected, ranking


def measure(runtime, seed, policy):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    initial = torch.multinomial(runtime.initial_probabilities, BATCH, replacement=True).view(BATCH, 1).cuda()
    tokens, codes, selected, ranking = generate(runtime, initial, policy)
    ids = tokens.tolist()
    texts = [runtime.decode(row) for row in ids]
    elapsed = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated()
    # Keep audit transfers outside elapsed time. The text conversion above
    # already synchronizes the decoder and all of its dependencies.
    digest = hashlib.sha256(codes.contiguous().cpu().numpy().tobytes()).hexdigest()
    chosen = set(selected.tolist()) if selected is not None else set()
    rows = [dict(seed=seed, index=i, text=text, eos=runtime.eos in ids[i],
                 refined=int(i in chosen or policy in MEAN_LEVELS))
            for i, text in enumerate(texts)]
    timing = dict(seed=seed, count=BATCH, seconds=elapsed, peak_bytes=peak, draft_sha256=digest)
    if ranking is not None:
        timing["ranking"] = ranking.tolist()
    return rows, timing


@torch.inference_mode()
def main(out, worker, repeat=False):
    import transformers

    out.mkdir(exist_ok=False)
    runtime = transfer.load(worker)
    transfer.batch(runtime, 42000+worker, 2, verify=True)
    policies = REPEAT if repeat else POLICIES
    for name in policies:
        measure(runtime, 42002+worker, name)
    batch_seeds = seeds(worker, repeat)
    ts.save(out/"manifest.json", dict(worker=worker, task=transfer.TASKS[worker],
            seeds=batch_seeds, calibration=CALIBRATION, batch=BATCH,
            repeat=repeat, orders=[order(worker, i, repeat) for i in range(len(batch_seeds))],
            torch=torch.__version__, transformers=transformers.__version__,
            hardware=torch.cuda.get_device_name(), dtype="fp32", cuda_graph=False,
            revisions=ts.REVISIONS, bert_revision=transfer.BERT_REVISION if worker else None,
            eos=runtime.eos, cut_at_eos=runtime.cut_at_eos, checked_levels=transfer.CHECKED_LEVELS,
            config_sha256=hashlib.sha256(transfer.config_path(worker).read_bytes()).hexdigest()))
    groups = {k: dict(rows=[], timings=[]) for k in policies}
    for i, seed in enumerate(batch_seeds):
        hashes = set()
        for name in order(worker, i, repeat):
            rows, timing = measure(runtime, seed, name)
            hashes.add(timing["draft_sha256"])
            groups[name]["rows"].extend(rows)
            groups[name]["timings"].append(timing)
        if len(hashes) != 1:
            raise RuntimeError(f"Different eight-level drafts at seed {seed}")
        if (i+1) % 32 == 0:
            print(worker, "paired batches", i+1, flush=True)
    del runtime
    reference = ts.load_transformer("openai-community/gpt2", "cuda")
    for name, data in groups.items():
        ts.score_rows(data["rows"], "cuda", reference)
        ts.save(out/f"{name}.json", data)
        print(worker, name, "scored", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("--repeat", action="store_true")
    main(**vars(parser.parse_args()))
