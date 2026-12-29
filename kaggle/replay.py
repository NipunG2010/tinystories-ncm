"""Fixed-batch CUDA graph inference for the two TinyStories generators."""
from pathlib import Path
import re
import sys
import time

import torch

import calibration
import tinystories as ts
from compare_sncm import comparison, load_sncm
from coupling import split_sampler
from edits import pack
from residual import benchmark_cases
from verify_edits import load_conditioned, load_editor, prepare_recipe


# Retain eager controls on the same cards. Vary one component of graph-8 at a time.
CASES = [(8, "early-edit2"), (6, "sncm"), (8, "graph"), (6, "sncm-graph"),
         (9, "graph"), (7, "graph"), (6, "graph"), (8, "graph-direct"),
         (8, "graph-once"), (8, "graph-warm"), (8, "graph-hot"), (6, "sncm-full-graph")]
DIRECT_CASES = [(8, "graph"), (6, "sncm-graph"), (8, "graph-direct"),
                (9, "graph-direct-fold"), (8, "graph-direct-three"), (6, "sncm-full-graph"),
                (8, "graph-direct-hot-fold"), (8, "graph-direct-fold"), (9, "graph-direct")]

# Only the seven predicted levels up to width 64 are sampled at depth eight.
# Keep the empirical initial code and use the original ramp after each override.
SWEEP = {f"{label}{t}": [t / 100] * count
         for label, count, values in (("flat", 7, (85, 95, 100, 105, 110, 120, 135)),
                                      ("first2t", 2, (100, 125, 150)),
                                      ("first4t", 4, (100, 115)))
         for t in values}
DIVERSITY_CASES = [(8, "graph"), (6, "sncm-graph"), (8, "graph-direct-fold")]
OVERRIDES = {}
for label, temperatures in SWEEP.items():
    for mode in (f"graph-{label}", f"graph-direct-{label}-fold"):
        DIVERSITY_CASES.append((8, mode))
        OVERRIDES[mode] = temperatures


def seeds(worker, direct=False, *, diversity=False):
    if worker not in (0, 1):
        raise ValueError("Expected two T4 workers")
    start = (13000 if diversity else 11000 if direct else 9000) + worker*64
    return list(range(start, start + 64))


def duplicate_filter(bpe, device, *, long_runs=False):
    """Collapse isolated whole-word pairs, optionally including longer runs."""
    pieces = [bpe.decode([i]) for i in range(len(bpe.vocab))]
    # Preserve common grammatical repetitions, intensifiers and sound effects.
    protect = set("had that very so really too bye no yes ha hee ho oh woof meow beep tick knock vroom zoom".split())
    word = torch.tensor([bool(re.fullmatch(r" [a-zA-Z]+", s)) and s.strip().lower() not in protect
                         for s in pieces], device=device)
    boundary = torch.tensor([bool(re.match(r"[\s,.!?;:]", s)) for s in pieces], device=device)

    def fold(ids):
        # Require a visible boundary after the second word. A continued BPE
        # piece can turn a repeated prefix into two different words.
        active = ids.eq(bpe.eos_token_id).cumsum(1).eq(0)
        adjacent = ids[:, :-1].eq(ids[:, 1:])
        if long_runs:
            # Propagate the boundary check back from the last token of each
            # run. A suffix like " bat bat batman" must survive intact.
            last = ids.size(1) - 1
            ends = torch.arange(last, device=ids.device).expand_as(adjacent)
            ends = ends.masked_fill(adjacent, last).flip(1).cummin(1).values.flip(1)
            visible = boundary[ids.gather(1, (ends + 1).clamp_max(last))]
            drop = adjacent & word[ids[:, 1:]] & active[:, 1:] & (ends < last) & visible
            drop = torch.nn.functional.pad(drop, (1, 0))
            return pack(ids, ids, ~drop, torch.zeros_like(drop), bpe.pad_token_id)
        pair = adjacent & ~torch.nn.functional.pad(adjacent[:, :-1], (1, 0))
        pair = pair & ~torch.nn.functional.pad(adjacent[:, 1:], (0, 1))
        drop = pair[:, :-1] & word[ids[:, 1:-1]] & boundary[ids[:, 2:]] & active[:, 1:-1]
        drop = torch.nn.functional.pad(drop, (1, 1))
        return pack(ids, ids, ~drop, torch.zeros_like(drop), bpe.pad_token_id)

    return fold


def recipe(components, coupler, editor, sparse, depth, mode, size, fold=None, biases=None):
    """Separate the reference, fixed-shape GPU work and per-request input refresh."""
    sample, model, codec, bpe, info = components
    if mode.startswith("sncm"):
        eager, settings = comparison(components, coupler, editor, sparse, depth,
                                     mode.removesuffix("-graph"))
        return eager, lambda n: sparse[0](n, settings["top_p"], default_rng=True), None, settings

    def build(parts):
        if mode == "graph-original":
            if depth != len(model.levels):
                raise ValueError("Original NCM requires the full hierarchy")
            fn, cfg = prepare_recipe(parts, coupler, editor, depth, "plain", 1., 0, refinements=0)
            cfg.update(conditioned=False, checkpoint_sha256=None)
            return fn, cfg
        passes = {"graph-once": 1, "graph-direct-three": 3}.get(mode, 2)
        fn, cfg = prepare_recipe(parts, coupler, editor, depth, "early", .5, passes,
                                 refinements=0 if mode.startswith("graph-direct") else 1)
        schedule = mode
        if mode in calibration.TREATMENTS:
            schedule, label = calibration.TREATMENTS[mode]
            if not biases or mode not in biases:
                raise ValueError(f"Missing fitted correction for {mode}")
            model.pair_sampler = split_sampler(coupler, .5, early_only=True, log_bias=biases[mode])
            cfg.update(calibration=label, control=schedule)
        if schedule in OVERRIDES:
            values = OVERRIDES[schedule]
            model.schedule.update(zip(model.levels[1:1+len(values)], values, strict=True))
            cfg["temperatures"] = list(model.schedule.values())
        if mode in ("graph-warm", "graph-hot", "graph-direct-hot-fold"):
            start = .65 if mode == "graph-warm" else .80
            model.schedule.update({8: start, 16: start + .05})
            cfg["temperatures"] = list(model.schedule.values())
        if mode.endswith("-fold"):
            if fold is None:
                raise ValueError("Expected a whole-word duplicate filter")
            cfg["duplicate_filter"] = True
            return lambda n: fold(fn(n)), cfg
        return fn, cfg

    eager, settings = build(components)
    initial = torch.empty((size, 1), dtype=torch.long, device=next(model.parameters()).device)

    def fixed(n, levels):
        return sample(n, levels, initial=initial)

    def refresh():
        initial.copy_(model.draw_initial(size))

    run, _ = build((fixed, model, codec, bpe, info))
    return eager, run, refresh, settings


@torch.no_grad()
def capture(run, refresh, size):
    """Capture once for a fixed batch. Callers own each returned token tensor."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        if refresh:
            refresh()
        for _ in range(3):
            with torch.autocast("cuda"):
                run(size)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    # Start a fresh cast cache so graph operations never reference temporary
    # half-precision weights allocated during warmup.
    with torch.cuda.graph(graph, stream=stream), torch.autocast("cuda"):
        static = run(size)

    def generate(n):
        if n != size:
            raise ValueError(f"Captured batch size is {size}, received {n}")
        if refresh:
            refresh()
        graph.replay()
        return static.clone()

    return generate


@torch.inference_mode()
def verify(eager, generate, size):
    """Catch stale first codes, frozen RNG state and stale output storage."""
    outputs = []
    for seed in (1729, 1730, 1729):
        torch.manual_seed(seed)
        with torch.autocast("cuda"):
            expected = eager(size)
        torch.manual_seed(seed)
        actual = generate(size)
        if not torch.equal(actual, expected):
            raise RuntimeError(f"Replay mismatch for batch {size}, seed {seed}")
        outputs.append(actual)
    if torch.equal(outputs[0], outputs[1]) or not torch.equal(outputs[0], outputs[2]):
        raise RuntimeError("Seed replay or output ownership failed")


def main(out, worker, study="replay"):
    out.mkdir(exist_ok=False)
    components = ts.load_hierarchy("cuda", .5, 1.)
    _, model, codec, bpe, _ = components
    if (bpe.eos_token_id, bpe.pad_token_id) != (0, 1):
        raise ValueError("Expected the TinyStories BPE")
    root = Path("/kaggle/input")
    checkpoint, = root.rglob("coupling-v2-worker1.pt")
    coupler = load_conditioned(model, codec, checkpoint)
    editor = load_editor(root, bpe, "cuda")
    sparse = load_sncm("cuda")
    biases = None
    if study == "calibration":
        cases, batch_seeds = calibration.CASES, calibration.seeds(worker)
        biases = calibration.fit(out, model, codec, bpe, coupler)
    else:
        cases = {"replay": CASES, "direct": DIRECT_CASES, "diversity": DIVERSITY_CASES}[study]
        batch_seeds = seeds(worker, study == "direct", diversity=study == "diversity")
    fold = duplicate_filter(bpe, "cuda") if study != "replay" else None

    def build(depth, mode, size=16):
        eager, run, refresh, settings = recipe(components, coupler, editor, sparse, depth, mode, size,
                                                fold, biases)
        settings["cuda_graph"] = "graph" in mode
        if not settings["cuda_graph"]:
            return eager, settings
        torch.cuda.synchronize()
        start = time.perf_counter()
        generate = capture(run, refresh, size)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        verify(eager, generate, size)
        print("Verified graph", worker, depth, mode, size, seconds, flush=True)
        ts.save(out/f"capture-{depth}-{mode}-{size}.json", dict(seconds=seconds, seeds=[1729, 1730, 1729]))
        return generate, settings

    for depth, mode in (reversed(cases) if worker else cases):
        generate, _ = build(depth, mode, 1)
        with torch.autocast("cuda"):
            _, times = ts.benchmark(generate, bpe, [s+1000 for s in batch_seeds[:32]], 1, 1, "cuda")
        ts.save(out/f"latency-{depth}-{mode}.json", times)
        del generate
    benchmark_cases(out, worker, batch_seeds, bpe, cases, build)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:])
