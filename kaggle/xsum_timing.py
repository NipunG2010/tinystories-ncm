"""Run the two-device XSum comparison or rehearse both partitions on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import transfer_timing as timing
import xsum as xs


PLAN = timing.Plan((*xs.DEPTHS, *xs.ROUTES), (81000, 82000), calibration=28, test=189)
MANIFEST = xs.ts.ROOT / "results/tinystories/xsum-dev/analysis.json"


def partitions(parts, dev):
    """Verify the published split before selecting either dataset."""
    frozen = json.loads(MANIFEST.read_bytes())
    hashes = {k: hashlib.sha256(v.astype("<i8").tobytes()).hexdigest() for k, v in parts.items()}
    if hashes != frozen["split_sha256"]:
        raise ValueError("XSum article membership or ordering changed")
    if dev:
        fit, calibration, test = np.split(parts["dev"], [32, 64])
    else:
        fit, calibration, test = (parts[k] for k in ("fit", "calibration", "test"))
    # Keep each source batch together. The first half goes to device zero.
    return (fit.reshape(2, -1), calibration.reshape(2, -1, xs.BATCH),
            test.reshape(2, -1, xs.BATCH))


def prepare(out, runtime, sources, refs, ids):
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    x, scores = xs.training_pairs(runtime, sources[ids], [refs[i] for i in ids])
    seconds = time.perf_counter() - start
    np.savez(out/"training.npz", ids=ids, x=x, scores=scores, seconds=seconds)
    print(out.name, "paired fit rows", len(x), "seconds", seconds, flush=True)


def shared_fit(root, fit, device):
    """Use the same two ordered shards on both devices, with no test labels."""
    features, labels, seconds = [], [], []
    for worker, ids in enumerate(fit):
        with np.load(root/f"worker{worker}/training.npz", allow_pickle=False) as data:
            x, scores = data["x"], data["scores"]
            if (not np.array_equal(data["ids"], ids) or x.shape != (len(ids), 1153)
                    or scores.shape != (len(ids), 2) or not np.isfinite(scores).all()
                    or (scores < 0).any() or (scores > 1).any()):
                raise ValueError("Invalid XSum training shard")
            features.append(x)
            labels.append(scores)
            seconds.append(float(data["seconds"]))
    rules = xs.predictors(np.concatenate(features), np.concatenate(labels), device)
    digest = hashlib.sha256()
    for rule in rules.values():
        for tensor in (rule.mean, rule.scale, rule.coef):
            digest.update(tensor.cpu().numpy().tobytes())
    return rules, digest.hexdigest(), seconds


def text_hash(texts):
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()


def measure(runtime, sources, policy, rules, seed, device, *, schedule=None):
    rng = torch.Generator(device=device).manual_seed(seed) if policy == "random" or isinstance(policy, tuple) or schedule is not None else None
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    chosen = schedule[seed] if schedule is not None else policy
    rule, count = chosen if isinstance(chosen, tuple) else (chosen, None)
    prefix = torch.as_tensor(sources, device=device)
    predictor = rules["difficulty" if rule in ("hardest", "easiest") else "gain"]
    tokens, codes, selected, scores = xs.generate(
        runtime, prefix, rule, predictor=predictor, rng=rng, count=count)
    ids = tokens.tolist()
    texts = [runtime.decode(row) for row in ids]
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else 0
    # Save outputs for independent CPU scoring. Neither hashing nor replay is timed.
    width = sum(runtime.model.levels[:xs.DRAFT])
    record = dict(policy=policy, seconds=elapsed, peak_bytes=peak, text_sha256=text_hash(texts),
                  draft_sha256=timing.draft_hash(codes[:, :width]))
    if selected is not None:
        record.update(selected=selected.tolist(), scores=scores.tolist())
    if schedule is not None:
        record["executed"] = chosen
    if rule == "gain":
        x = rules["gain"].last
        p = rules["difficulty"]
        record["difficulty"] = (((x-p.mean)/p.scale) @ p.coef).tolist()
    return record, ids


@torch.inference_mode()
def run(root, worker, device, runtime, sources, splits, warmup):
    fit, calibration, test = splits
    start = time.perf_counter()
    rules, digest, pair_times = shared_fit(root, fit, device)
    fit_seconds = time.perf_counter() - start
    if device == "cuda":
        for policy in PLAN.policies:
            measure(runtime, sources[warmup], policy, rules, 80000+worker, device)
    records, outputs, features = [], [], []
    batches = np.concatenate((calibration[worker], test[worker]))
    for i, ids in enumerate(batches):
        seed = PLAN.starts[worker]+i
        timings, tokens = [], {}
        for policy in PLAN.order(worker, i):
            row, tokens[policy] = measure(runtime, sources[ids], policy, rules, seed, device)
            timings.append(row)
        if len({r["draft_sha256"] for r in timings if r["policy"] != 6}) != 1:
            raise RuntimeError("Inconsistent level-seven draft codes")
        outputs.append([tokens[p] for p in PLAN.policies])
        features.append(rules["gain"].last.cpu().numpy())
        records.append(dict(ids=ids.tolist(), seed=seed, timings=timings))
        if i == 0 or (i+1) % 20 == 0 or i+1 == len(batches):
            print(worker, "measured", i+1, "of", len(batches), flush=True)
    out = root/f"worker{worker}"
    np.savez(out/"outputs.npz", tokens=np.asarray(outputs, dtype=np.int32), x=np.stack(features))
    xs.ts.save(out/"timings.json", dict(
        worker=worker, development=device == "cpu", torch=torch.__version__, numpy=np.__version__,
        hardware=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        config_sha256=hashlib.sha256(xs.CONFIG.read_bytes()).hexdigest(),
        fit_sha256=digest, pair_seconds=pair_times, fit_seconds=fit_seconds, batches=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", action="store_true", help="CPU only, first 128 development IDs only")
    mode.add_argument("--prepare", type=int, choices=(0, 1), help="T4 fit shard")
    mode.add_argument("--measure", type=int, choices=(0, 1), help="T4 timing after both fit shards")
    args = parser.parse_args()
    device = "cpu" if args.dev else "cuda"
    if not args.dev and (not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name()):
        parser.error("The reserved comparison requires a T4")
    torch.set_num_threads(4 if args.dev else 2)
    torch.manual_seed(20261225)
    sources, refs, parts = xs.corpus()
    splits = partitions(parts, args.dev)
    runtime = xs.load(device)
    for worker in range(2):
        if args.dev or args.prepare == worker:
            prepare(args.root/f"worker{worker}", runtime, sources, refs, splits[0][worker])
    for worker in range(2):
        if args.dev or args.measure == worker:
            run(args.root, worker, device, runtime, sources, splits, parts["dev"][32:48])


if __name__ == "__main__":
    main()
