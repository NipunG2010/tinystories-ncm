"""Fixed-setting and independently temperature-tuned depth contrasts on two T4s."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import replay
import tinystories as ts

sys.path.insert(0, str(ts.ROOT / "tests"))
from analyze_repeats import summarize as repeats


DEPTHS = (8, 12)
FIXED = replay.calibration.DIRECT
FRONTIER = [(d, FIXED) for d in (8, 9, 12)]
ORIGINAL = "graph-original"
RUNS = (9, "whole-runs")
NEO = (0, "cached-neo")
SNCM = (6, "sncm-graph")
SYSTEMS = [RUNS, (9, FIXED), (12, FIXED), (12, ORIGINAL), SNCM, NEO]
GRID = (FIXED, "graph-direct-fold", "graph-direct-hot-fold",
        *("graph-direct-" + s + "-fold" for s in
          ("first2t125", "first2t150", "flat85", "flat95", "first4t100")))
BATCH = 16
BLOCK = 16  # paired seeds per block, 256 excerpts at batch 16
CAL_BLOCKS, TEST_BLOCKS = 4, 16
DIVERSITY_MARGIN, REPEAT_MARGIN, LENGTH_MARGIN, PPL_MARGIN = .01, .0005, .02, .03


def seeds(worker, stage, block, frontier=False, *, systems=False):
    if worker not in (0, 1):
        raise ValueError("Expected two workers")
    start = {"calibrate": 8900000, "test": 8910000, "latency": 8920000}[stage]
    start += (30000 if frontier else 0) + 1000 * worker + BLOCK * block
    if systems:
        start += 60000
    return list(range(start, start + BLOCK))


def cases(selection=None):
    if selection is None:
        return [(d, mode) for mode in GRID for d in DEPTHS]
    return list(dict.fromkeys([(8, FIXED), (12, FIXED), (12, ORIGINAL)] +
                              [(d, selection[str(d)]["mode"]) for d in DEPTHS]))


def label(case):
    return f"{case[0]}-{case[1]}"


def order(configs, worker, block):
    # Flip the paired order on each card and across cards, rotating the start.
    i = (block // 2) % len(configs)
    cycle = configs[i:] + configs[:i]
    return cycle[::-1] if (worker + block) % 2 else cycle


def block_totals(rows, timings):
    rep = repeats(rows)[0]
    triples = []
    for row in rows:
        w = ts.words_in(row["text"])
        triples.extend(zip(w, w[1:], w[2:]))
    return [sum(r["nll"] for r in rows), sum(r["scored_tokens"] for r in rows),
            rep["space_repeats"], rep["word_pairs"], len(set(triples))/len(triples),
            sum(r["words"] for r in rows), sum(t["seconds"] for t in timings),
            sum(r["scored_tokens"] > 0 for r in rows)]


def metrics(mean_block):
    loss, tokens, repeat, pairs, diversity, words, seconds, scored = np.moveaxis(mean_block, -1, 0)
    n = BLOCK * BATCH
    return dict(ppl=np.exp(loss/tokens), repeat=repeat/pairs, diversity=diversity,
                length=words/n, coverage=scored/n, wps=words/seconds, samples_s=n/seconds)


def choose(stats):
    anchor = stats[label((12, FIXED))]
    if anchor["coverage"] < .99:
        raise ValueError("Insufficient calibration coverage")
    selected = {}
    for depth in DEPTHS:
        def eligible(mode):
            s = stats[label((depth, mode))]
            return (s["coverage"] >= .99
                    and s["diversity"] >= anchor["diversity"] - DIVERSITY_MARGIN
                    and s["repeat"] <= anchor["repeat"] + REPEAT_MARGIN
                    and abs(s["length"]/anchor["length"] - 1) <= LENGTH_MARGIN)

        options = [mode for mode in GRID if eligible(mode)]
        mode = min(options, key=lambda m: stats[label((depth, m))]["ppl"]) if options else FIXED
        selected[str(depth)] = dict(mode=mode, eligible=options)
    return selected


def freeze(root):
    stats = {}
    workers = [json.loads((root/f"worker{i}"/"calibrate"/"blocks.json").read_bytes())
               for i in range(2)]
    for case in cases():
        blocks = [record[label(case)] for record in workers]
        if np.shape(blocks) != (2, CAL_BLOCKS, 8) or not np.isfinite(blocks).all():
            raise ValueError("Incomplete calibration")
        stats[label(case)] = metrics(np.mean(blocks, axis=(0, 1)))
    selection = choose(stats)
    print("Frozen schedules", selection, flush=True)
    for i in range(2):
        ts.save(root/f"worker{i}"/"selection.json", selection)


@torch.inference_mode()
def check_prefix(parts, coupler, editor, fold, device):
    sample = parts[0]
    configs = []
    states = []
    for depth, _ in FRONTIER:
        *_, cfg = replay.recipe(parts, coupler, editor, None, depth, FIXED, BATCH, fold)
        configs.append({k: v for k, v in cfg.items() if k != "depth"})
        torch.manual_seed(8899999)
        with torch.autocast(device, enabled=device == "cuda"):
            states.append(sample(BATCH, depth, trajectory=True)[:, :depth])
    if any(c != configs[0] for c in configs[1:]) or not torch.isfinite(states[-1]).all():
        raise RuntimeError("Inconsistent settings or invalid trajectory")
    for state in states[:-1]:
        if not torch.equal(state, states[-1][:, :state.shape[1]]):
            raise RuntimeError("Shorter trajectory differs from full-depth prefix")


def measure(folder, worker, stage, parts, coupler, editor, fold, configs, reference, frontier,
            *, controls=None):
    folder.mkdir()
    size = 1 if stage == "latency" else BATCH
    count = CAL_BLOCKS if stage == "calibrate" else TEST_BLOCKS
    meta, data = {}, {}

    def capture(case):
        if case == NEO:
            generate, _, info = controls["neo"]
            meta[label(case)] = dict(settings=info, capture_s=0)
            data[case] = dict(rows=[], times=[])
            return generate
        sparse = controls["sncm"] if case == SNCM else None
        mode = FIXED if case == RUNS else case[1]
        cleanup = controls["runs"] if case == RUNS else fold
        eager, run, refresh, cfg = replay.recipe(parts, coupler, editor, sparse, case[0], mode, size, cleanup)
        if case == RUNS:
            cfg["long_runs"] = True
        torch.cuda.synchronize()
        start = time.perf_counter()
        generate = replay.capture(run, refresh, size)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        replay.verify(eager, generate, size)
        meta[label(case)] = dict(settings=cfg, capture_s=seconds)
        data[case] = dict(rows=[], times=[])
        return generate

    def run(case, generate, block):
        tokenizer = controls["neo"][1] if case == NEO else parts[3]
        amp = case != NEO or controls["neo"][2]["dtype"] == "amp"
        with torch.autocast("cuda", enabled=amp):
            batch_seeds = seeds(worker, stage, block, frontier, systems=controls is not None)
            rows, times = ts.benchmark(generate, tokenizer, batch_seeds,
                                       size, size, "cuda", verbose=False)
        data[case]["times"].extend(times)
        if size > 1:
            data[case]["rows"].extend(rows)

    if stage == "calibrate":
        # Calibration never uses speed. Release each graph before the next capture.
        for case in order(configs, worker, 0):
            generate = capture(case)
            for block in range(count):
                run(case, generate, block)
            del generate
            print(worker, stage, case, flush=True)
    else:
        graphs = {case: capture(case) for case in order(configs, worker, 0)}
        for block in range(count):
            for case in order(configs, worker, block):
                run(case, graphs[case], block)
            print(worker, stage, block + 1, "of", count, flush=True)
        graphs.clear()
    ts.save(folder/"cases.json", meta)
    totals = {}
    for case, group in data.items():
        rows, times = group["rows"], group["times"]
        if size > 1:
            ts.score_rows(rows, "cuda", reference)
            totals[label(case)] = [block_totals(rows[j*size:(j+BLOCK)*size], times[j:j+BLOCK])
                                   for j in range(0, len(times), BLOCK)]
        ts.save(folder/(label(case)+".json"), group)
    if totals:
        ts.save(folder/"blocks.json", totals)


def main(root, worker, mode="test"):
    import transformers

    out = root/f"worker{worker}"
    calibrate = mode == "calibrate"
    if mode in ("frontier", "systems"):
        out.mkdir()
        configs = SYSTEMS if mode == "systems" else FRONTIER
    elif calibrate:
        out.mkdir()
        configs = cases()
    else:
        configs = cases(json.loads((out/"selection.json").read_bytes()))
    parts = ts.load_hierarchy("cuda", .5, 1.)
    _, model, codec, bpe, _ = parts
    checkpoint, = Path("/kaggle/input").rglob("coupling-v2-worker1.pt")
    coupler = replay.load_conditioned(model, codec, checkpoint)
    editor = replay.load_editor(Path("/kaggle/input"), bpe, "cuda")
    fold = replay.duplicate_filter(bpe, "cuda")
    check_prefix(parts, coupler, editor, fold, "cuda")
    controls = None
    if mode == "systems":
        from refinement import fastest_ar
        _, _, info = fastest_ar(out, worker, seeds(worker, "calibrate", 0, systems=True))
        ar, tokenizer, _ = ts.load_ar("cuda", native_half=info["dtype"] == "fp16")
        controls = dict(neo=(ar, tokenizer, info), sncm=replay.load_sncm("cuda"),
                        runs=replay.duplicate_filter(bpe, "cuda", long_runs=True))
    reference = ts.load_transformer("openai-community/gpt2", "cuda")
    stage = "calibrate" if calibrate else "test"
    ts.save(out/(stage+"-manifest.json"), dict(worker=worker, revisions=ts.REVISIONS,
            hardware=torch.cuda.get_device_name(), torch=torch.__version__,
            transformers=transformers.__version__, precision="cuda-fp16-autocast", prefix_seed=8899999))
    for name in ([stage] if calibrate else ["latency", stage]):
        measure(out/name, worker, name, parts, coupler, editor, fold, configs, reference,
                mode == "frontier", controls=controls)


if __name__ == "__main__":
    if sys.argv[2] == "freeze":
        freeze(Path(sys.argv[1]))
    else:
        main(Path(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:])
