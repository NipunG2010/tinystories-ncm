"""Rehearse XSum schedules on development articles or measure the historical split again."""
import argparse
from pathlib import Path

import numpy as np
import torch
from rouge_score.rouge_scorer import RougeScorer

import xsum as xs
import xsum_timing as study


WIDTHS = (8, 12)
CONTROLS = (*xs.DEPTHS, *((r, k) for r in ("random", "entropy") for k in range(1, xs.BATCH)))
EXPANDED = (*CONTROLS, *((r, k) for r in ("low_entropy", "hardest", "easiest") for k in range(1, xs.BATCH)))
ARMS = (*EXPANDED, *(("gain", k) for k in WIDTHS))


def lock(metrics, seeds, worker):
    """Freeze the calibration mixtures and realized test assignments before test inference."""
    if set(metrics) != set(ARMS) or not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Incomplete calibration or invalid test seeds")
    for time, score in metrics.values():
        if not np.isfinite([time, score]).all() or time <= 0 or not 0 <= score <= 1:
            raise ValueError("Invalid calibration mean")
    order = np.random.default_rng(3200000+worker).permutation(len(seeds))
    mixes, assignments = {}, {}
    for prefix, policies in (("schedule", CONTROLS), ("expanded", EXPANDED)):
        menu = {p: (metrics[p][0], -metrics[p][1]) for p in policies}
        for k in WIDTHS:
            label = f"{prefix}_{k}"
            mix = study.timing.best_fixed(menu, metrics["gain", k][0])
            if not mix:
                raise ValueError("No feasible XSum control schedule")
            left, right = next(iter(mix)), next(reversed(mix))
            count = round(len(seeds)*mix[right])
            assignments[label] = {s: right if i < count else left for s, i in zip(seeds, order, strict=True)}
            mixes[label] = list(mix.items())
    return mixes, assignments


def phase(out, runtime, sources, refs, ids, seeds, worker, device, rules, schedules):
    plan = study.timing.Plan((*ARMS, *schedules), (0, 0), 0, len(ids))
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    history, outputs, features = [], [], []
    totals = {p: [] for p in plan.policies}
    for i, (batch, seed) in enumerate(zip(ids, seeds, strict=True)):
        rows, tokens = {}, {}
        for p in plan.order(worker, i):
            rows[p], tokens[p] = study.measure(runtime, sources[batch], p, rules, seed, device,
                                                schedule=schedules.get(p))
        if len({r["draft_sha256"] for p,r in rows.items() if r.get("executed", p) != 6}) != 1:
            raise ValueError("Draft mismatch")
        scores, decoded = {}, {}
        for p, row in rows.items():
            if p in schedules and tokens[p] != tokens[schedules[p][seed]]:
                raise ValueError("Executed schedule mismatch")
            chosen = row.get("executed", p)
            if isinstance(chosen, tuple):
                rule, count = chosen
                rank = np.asarray(row["scores"])
                order = np.argsort(-rank, kind="stable")
                idx = (order[::-1] if rule in xs.REVERSE else order)[:count]
                source = {"low_entropy": "entropy", "easiest": "hardest"}.get(rule, rule)
                if (rank.shape != (16,) or not np.isfinite(rank).all() or idx.tolist() != row["selected"]
                        or not np.array_equal(scores.setdefault(source, rank), rank)):
                    raise ValueError("Inconsistent subset ranking")
                expected = np.array(tokens[7])
                expected[idx] = np.array(tokens[9])[idx]
                np.testing.assert_array_equal(tokens[p], expected)
            # Cache independent scoring only within a batch, outside the timer.
            keys = [(j, tuple(t)) for j,t in zip(batch, tokens[p], strict=True)]
            for key in keys:
                if key not in decoded:
                    text = runtime.decode(list(key[1]))
                    decoded[key] = text, scorer.score(refs[key[0]], text)["rougeL"].fmeasure
            texts = [decoded[key][0] for key in keys]
            if study.text_hash(texts) != row["text_sha256"]:
                raise ValueError("Decoded text mismatch")
            row["rougeL"] = [decoded[key][1] for key in keys]
            totals[p].append((row["seconds"], np.mean(row["rougeL"])))
        history.append(dict(seed=seed, ids=batch.tolist(), timings=list(rows.values())))
        outputs.append([tokens[p] for p in plan.policies])
        features.append(rules["gain"].last.cpu().numpy())
        if i == 0 or (i+1) % 10 == 0:
            print(worker, out.name, i+1, "/", len(ids), flush=True)
    np.savez_compressed(out.with_suffix(".npz"), tokens=np.asarray(outputs, dtype=np.int32),
                        x=np.stack(features))
    xs.ts.save(out.with_suffix(".json"), dict(policies=plan.policies, batches=history))
    return {p: np.mean(v, axis=0).tolist() for p,v in totals.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Folder containing two matching training shards")
    parser.add_argument("out", type=Path, help="New worker directory")
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("--dev", action="store_true", help="Rehearse on development data on CPU")
    args = parser.parse_args()
    device, worker = ("cpu" if args.dev else "cuda"), args.worker
    if not args.dev and "T4" not in torch.cuda.get_device_name():
        parser.error("Timing requires a T4")
    torch.set_num_threads(4 if args.dev else 2)
    sources, refs, parts = xs.corpus()
    fit, cal, test = study.partitions(parts, args.dev)
    rules, digest, _ = study.shared_fit(args.root, fit, device)
    runtime = xs.load(device)
    args.out.mkdir(parents=True, exist_ok=False)
    if not args.dev:
        for p in ARMS:
            study.measure(runtime, sources[parts["dev"][:16]], p, rules, 3200100+worker, device)
    start = 3210000+worker*1000
    split = start+len(cal[worker])
    seeds = list(range(split, split+len(test[worker])))
    metrics = phase(args.out/"calibration", runtime, sources, refs, cal[worker], range(start, split),
                    worker, device, rules, {})
    mixes, schedules = lock(metrics, seeds, worker)
    xs.ts.save(args.out/"locked.json", dict(development=args.dev, worker=worker, fit_sha256=digest,
               torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
               hardware="cpu" if args.dev else torch.cuda.get_device_name(),
               device=device, mixes=mixes, schedules=schedules))
    phase(args.out/"test", runtime, sources, refs, test[worker], seeds, worker, device, rules, schedules)
    print("Verified branch and schedule replay", worker, flush=True)


if __name__ == "__main__":
    main()
