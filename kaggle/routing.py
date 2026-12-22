"""Time actual selective refinement. Score and decode each passage only once."""
import argparse
from pathlib import Path
import time

import torch

import replay
import tinystories as ts
from refinement import refine


PRIMARY = ("direct", "random8", "entropy", "refined")
CASES = (*PRIMARY, "probability", "random9", "random10", "random12", "random14")
FIXED_DEPTHS = {"direct9": 9, "direct10": 10, "refined7": 7}
LEVEL9 = (*PRIMARY, "direct9", "next_refined", "next_entropy", "next_random8")
BLOCK = 32  # batches per policy, one calibration block followed by eight rotations
# Median of the 2,048 development drafts from adaptive v1. Only used at batch one.
THRESHOLD = .3259585499763489


def seeds(worker, repeat=False, level9=False):
    if worker not in (0, 1):
        raise ValueError("Expected two T4 workers")
    if level9:
        count = BLOCK*(1+len(LEVEL9))
        start = 37000+worker*count
        return list(range(start, start+count))
    start = (33000 if repeat else 29000)+64*worker
    return list(range(start, start+64))


def orders(worker, repeat, level9):
    if level9:
        cases = list(LEVEL9)
        blocks = [cases] + [cases[i:]+cases[:i] for i in range(1, len(cases)+1)]
    else:
        blocks = [list(CASES) + (list(FIXED_DEPTHS) if repeat else [])]
    if bool(worker) != repeat:
        for block in blocks:
            block.reverse()
    return blocks


def score(logits, temp, policy):
    scaled = logits.float()/temp
    if policy == "entropy":
        logp = scaled.log_softmax(-1)
        return -(logp.exp()*logp).sum(-1).mean(-1)
    if policy == "probability":
        first, second = scaled.softmax(-1).topk(2, dim=-1).values.unbind(-1)
        return (second-first).mean(-1)
    raise ValueError(policy)


def recipe(parts, coupler, editor, fold, policy, size):
    if size not in (1, 16) or policy not in (PRIMARY if size == 1 else (*CASES, *FIXED_DEPTHS, *LEVEL9)):
        raise ValueError((policy, size))
    sample, model, codec, bpe, info = parts
    rule = policy.removeprefix("next_")
    index = 8 if rule != policy else 11
    ranking = selected = None

    def finish(z):
        return refine(model, codec, bpe.eos_token_id, z, index, "mean")

    def route(n, depth, *, initial=None):
        nonlocal selected
        z = sample(n, depth, initial=initial)
        if rule.startswith(("direct", "refined")):
            full = rule.startswith("refined")
            selected = z.new_full((n,), int(full), dtype=torch.long)
            return finish(z) if full else z
        random = rule.startswith("random")
        values = torch.rand(n, device=z.device) if random else ranking
        if n == 1:
            # Include the cost of the device-to-host decision in request latency.
            selected = (values >= (.5 if random else THRESHOLD)).long()
            return finish(z) if selected.item() else z
        count = int(rule[6:]) if random else n//2
        indices = values.argsort(descending=True, stable=True)[:count]
        selected = z.new_zeros((n,), dtype=torch.long).index_fill_(0, indices, 1)
        update = finish(z.index_select(0, indices))
        return z.index_copy(0, indices, update)

    eager, fixed, refresh, cfg = replay.recipe((route, model, codec, bpe, info), coupler, editor,
                                              None, FIXED_DEPTHS.get(policy, 8),
                                              replay.calibration.DIRECT, size, fold)
    if rule in ("entropy", "probability"):
        sampler = model.pair_sampler

        def observe(net, logits, temp, top_k, top_p):
            nonlocal ranking
            if logits.size(1) == 64:
                ranking = score(logits, temp, rule)
            return sampler(net, logits, temp, top_k, top_p)

        model.pair_sampler = observe

    def tagged(run):
        def generate(n):
            ids = run(n)
            return torch.cat((ids, selected[:, None]), dim=1)
        return generate

    cfg.update(policy=policy, final_pass="selected mean", cuda_graph=size == 16,
               mean_level=None if rule.startswith("direct") else index+1,
               threshold=THRESHOLD if size == 1 and policy == "entropy" else None)
    return tagged(eager), tagged(fixed), refresh, cfg


def measure(parts, coupler, editor, fold, policy, size, batch_seeds):
    eager, fixed, refresh, cfg = recipe(parts, coupler, editor, fold, policy, size)
    generate = eager
    if size == 16:
        torch.cuda.synchronize()
        start = time.perf_counter()
        generate = replay.capture(fixed, refresh, size)
        torch.cuda.synchronize()
        cfg["capture_seconds"] = time.perf_counter()-start
        replay.verify(eager, generate, size)
    choices = []

    def decode(n):
        output = generate(n)
        choices.append(output[:, -1])
        return output[:, :-1]

    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda"):
        rows, times = ts.benchmark(decode, parts[3], batch_seeds, size, size, "cuda")
    cfg["peak_bytes"] = torch.cuda.max_memory_allocated()
    # benchmark includes one unmeasured warm-up. Keep masks out of token decoding.
    flags = torch.cat(choices[1:]).tolist()
    for row, chosen in zip(rows, flags, strict=True):
        row["refined"] = chosen
    return dict(settings=cfg, timings=times, rows=rows)


def main(out, worker, repeat, level9):
    import transformers

    out.mkdir(exist_ok=False)
    parts = ts.load_hierarchy("cuda", .5, 1.)
    _, model, codec, bpe, _ = parts
    root = Path("/kaggle/input")
    checkpoint, = root.rglob("coupling-v2-worker1.pt")
    coupler = replay.load_conditioned(model, codec, checkpoint)
    editor = replay.load_editor(root, bpe, "cuda")
    fold = replay.duplicate_filter(bpe, "cuda")
    blocks = orders(worker, repeat, level9)
    batch_seeds = seeds(worker, repeat, level9)
    ts.save(out/"manifest.json", dict(worker=worker, order=blocks[0], seeds=batch_seeds,
            repeat=repeat, level9=level9, blocks=blocks,
            torch=torch.__version__, transformers=transformers.__version__, revisions=ts.REVISIONS,
            hardware=torch.cuda.get_device_name(), dtype="amp"))
    groups = {}
    for i, order in enumerate(blocks):
        subset = batch_seeds[i*BLOCK:(i+1)*BLOCK] if level9 else batch_seeds
        for policy in order:
            if not level9 and policy in PRIMARY:
                single = measure(parts, coupler, editor, fold, policy, 1, [s+1000 for s in subset])
                ts.save(out/f"{policy}-1.json", single)
            data = measure(parts, coupler, editor, fold, policy, 16, subset)
            if i == 0:
                groups[policy] = data
            else:
                group = groups[policy]
                cfg = group["settings"]
                cfg["capture_seconds"] += data["settings"]["capture_seconds"]
                cfg["peak_bytes"] = max(cfg["peak_bytes"], data["settings"]["peak_bytes"])
                group["timings"].extend(data["timings"])
                group["rows"].extend(data["rows"])
    for policy, data in groups.items():
        ts.save(out/f"{policy}-16.json", data)
    reference = ts.load_transformer("openai-community/gpt2", "cuda")
    for policy, data in groups.items():
        rows = data["rows"]
        ts.score_rows(rows, "cuda", reference)
        ts.save(out/f"{policy}-scored.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("worker", type=int, choices=(0, 1))
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--repeat", action="store_true")
    study.add_argument("--level9", action="store_true")
    main(**vars(parser.parse_args()))
