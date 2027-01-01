"""Prospective width selection on two independent, swapped T4 sessions."""
import gc
import hashlib
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

import optimized as o
from predict_budget import predict32
from transfer_timing import Plan

B = 32
WIDTHS = range(1, B)
RULES = ("random", "entropy", "latent", "gain")
ROUTES = {f"{r}_{k}": (r, k) for r in RULES for k in WIDTHS}
ARMS = (*o.t.EXPANDED_FIXED, *ROUTES)
CONTROLS = tuple(p for p in ARMS if not p.startswith("gain_"))
UNTRAINED = tuple(p for p in CONTROLS if not p.startswith("latent_"))


def plan(session, stage, schedules=(), rotations=1):
    if session not in (1, 2) or stage not in ("fit", "calibration", "test") or rotations < 1:
        raise ValueError("Invalid session, phase or rotation count")
    start = 3300000+(session-1)*100000+("fit", "calibration", "test").index(stage)*20000
    policies = (*ARMS, *schedules)
    n = 4096//B if stage == "fit" else len(policies)*(rotations if stage == "test" else 1)
    if n >= 10000:
        raise ValueError("Overlapping seed ranges")
    return Plan(policies, (start, start+10000), 0, n)


def fit(runtime, path, corpus, seeds):
    # Preserve original FP32 paired label collection. The timed panel uses AMP.
    x, rows = o.t.training_pairs(runtime, corpus, seeds, batch=B)
    if x.shape != (4096, 1153) or len(set(rows["hashes"])) != len(seeds):
        raise ValueError("Invalid fit rows")
    targets = []
    for branch in ("direct", "refined"):
        samples = rows[branch]
        if ([(s["seed"], s["index"]) for s in samples] != [(s,i) for s in seeds for i in range(B)]
                or any(r["scored_tokens"] <= 0 for r in samples)):
            raise ValueError("Incomplete paired labels")
        targets.append(np.array([r["nll"]/r["scored_tokens"] for r in samples]))
    y = targets[0]-targets[1]
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite training label")
    penalty = (4., 1.)[corpus]
    params = dict(gain=o.gain.fit_targets(x, y), latent=o.gain.fit_targets(
        x[:, 1:], y, latent_penalty=penalty, entropy_penalty=penalty))
    np.savez(path/"fit.npz", x=x, target=y, **params)
    o.ts.save(path/"fit.json", rows)
    return {k: torch.from_numpy(v).cuda() for k,v in params.items()}, rows["hashes"]


def lock(table, gains, scores, worker, session, rotations):
    if table.shape != (len(ARMS), len(ARMS), 2) or not np.isfinite(table).all() or table.min() <= 0:
        raise ValueError("Invalid calibration panel")
    controls = {p: table[:, ARMS.index(p)] for p in CONTROLS}
    times = {k: table[:, ARMS.index(f"gain_{k}"), 0] for k in WIDTHS}
    prediction = predict32(gains, scores, controls, times)
    counts = tuple(dict.fromkeys((prediction["best"], 24)))
    mixes = {f"schedule_{k}": prediction["curve"][k]["mix"] for k in counts}
    # Separate fixed-width hypothesis, with its own cost and no fitted competitors.
    prediction["latent_mix"] = o.t.best_fixed(
        {p: controls[p].mean(0) for p in UNTRAINED}, table[:, ARMS.index("latent_24"), 0].mean())
    if not prediction["latent_mix"]:
        raise ValueError("No feasible latent comparator")
    mixes["untrained_24"] = prediction["latent_mix"]
    test = plan(session, "test", tuple(mixes), rotations)
    seeds = test.seeds(worker)
    order = np.random.default_rng(3500000+10*session+worker).permutation(len(seeds))
    schedules = {}
    for label, mix in mixes.items():
        left, right = next(iter(mix)), next(reversed(mix))
        n = round(len(seeds)*mix[right])
        schedules[label] = {s: right if i < n else left for s,i in zip(seeds, order, strict=True)}
    return prediction, test, counts, schedules


def evaluate(table, test, counts, worker, session, prediction, setup_seconds):
    results = o.analyze(table, worker, plan=test, controls=CONTROLS, counts=counts,
                        seed=3510000+10*session, compare_to=24)
    results["latent_24"] = o.analyze(
        table, worker, plan=test, controls=UNTRAINED, counts=(24,), seed=3510000+10*session,
        selector="latent", comparator="untrained")["24"]
    k = counts[0]
    means = table.mean(0)
    menu = means[[test.policies.index(p) for p in CONTROLS]]
    selected = means[[test.policies.index(f"gain_{w}") for w in WIDTHS]]
    results["primary"] = str(k)
    results["widths"] = {}
    for j, scorer in enumerate(o.SCORERS, 1):
        costs = np.broadcast_to(menu[:, 0], (31, len(menu)))
        losses = np.broadcast_to(menu[:, j], costs.shape)
        advantage = o.fastest(losses, costs, selected[:, 0])-selected[:, j]
        if not np.isfinite(advantage).all():
            raise ValueError("Infeasible test comparison")
        best = int(advantage.argmax())+1
        margin = results[str(k)][scorer]["margin_ms"]
        results["widths"][scorer] = dict(
            advantage=advantage.tolist(), best=best, hit=best == k,
            regret=float(advantage.max()-advantage[k-1]),
            sign_correct=bool(prediction["use_selector"] == (advantage[k-1] > 0)),
            full_setup_batches=math.ceil(1000*setup_seconds/margin[0]) if margin and margin[0] > 0 else None)
    return results


@torch.inference_mode()
def main(out, worker, session, rotations):
    import transformers
    corpus = worker ^ (session-1)
    train = plan(session, "fit").seeds(worker)
    cal = plan(session, "calibration")
    out.mkdir()
    for stage in ("calibration", "test"):
        (out/stage).mkdir()
    config = o.transfer.config_path(corpus)
    meta = dict(worker=worker, corpus=o.transfer.TASKS[corpus], batch=B, session=session,
                fit_seeds=train, calibration_seeds=cal.seeds(worker), test_start=plan(session,"test").starts[worker],
                rotations=rotations, order="rotate one per batch, reverse on worker 1", rules=RULES,
                hardware=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__,
                revisions=o.ts.REVISIONS, bert=o.transfer.BERT_REVISION if corpus else None,
                pythia=o.rescore.REVISION, config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                precision="FP32 label fit and scorers, FP16 autocast generation", graphs_verified=False,
                graph_pool="shared sequential refinement v2")
    o.ts.save(out/"manifest.json", meta)
    runtime = o.transfer.load(corpus)
    o.transfer.batch(runtime, 3520000+10*session+worker, 2, verify=True)
    # Cache scorer snapshots and validate imports before the expensive phases.
    scorer = o.rescore.load("cuda")
    del scorer
    start = time.perf_counter()
    params, trained = fit(runtime, out, corpus, train)
    fit_seconds = time.perf_counter()-start
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    print(worker, meta["corpus"], "fit complete, verifying shared refinement graphs", flush=True)
    run = o.pipeline(runtime, params, True, batch=B, routes=ROUTES)
    o.verify(runtime, run, params, worker, batch=B, routes=ROUTES, start=3530000+10*session)
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    meta.update(graphs_verified=True, fit_seconds=fit_seconds, peak_generation_bytes=torch.cuda.max_memory_allocated(),
                preflight_free_bytes=free, device_bytes=total)
    o.ts.save(out/"manifest.json", meta)
    print(worker, meta["corpus"], "Verified graph replay", f"{free/2**30:.2f} GiB free", flush=True)
    start = time.perf_counter()
    path = out/"calibration"
    seconds, idx, texts, hashes = o.measure(path, runtime, run, worker, cal, {}, batch=B, routes=ROUTES)
    if not set(trained).isdisjoint(hashes):
        raise RuntimeError("Training overlap")
    table = o.score(path, texts, idx, seconds, ("gpt2",))
    values = np.load(path/"gpt2.npy", allow_pickle=False)
    if (values[:, 1] <= 0).any():
        raise ValueError("Missing calibration scores")
    losses = values[:, 0]/values[:, 1]
    gains = losses[idx[:, ARMS.index("direct")]]-losses[idx[:, ARMS.index("mean12")]]
    with np.load(path/"measurements.npz", allow_pickle=False) as saved:
        scores = saved["rankings"][:, RULES.index("gain")]
    prediction, test, counts, schedules = lock(table, gains, scores, worker, session, rotations)
    cal_seconds = time.perf_counter()-start
    np.save(path/"paired_gains.npy", gains, allow_pickle=False)
    o.ts.save(out/"locked.json", dict(prediction=prediction, assignments=schedules, hashes=hashes,
              calibration_seconds=cal_seconds, policies=test.policies, test_seeds=test.seeds(worker),
              means={p: table[:, ARMS.index(p)].mean(0).tolist() for p in CONTROLS}))
    print(worker, "Locked", counts, prediction["use_selector"], flush=True)
    for p in ARMS:
        run(o.t.initial_codes(runtime, B), p)
    path = out/"test"
    seconds, idx, texts, new = o.measure(path, runtime, run, worker, test, schedules, batch=B, routes=ROUTES)
    if not set(trained+hashes).isdisjoint(new):
        raise RuntimeError("Test overlap")
    del runtime, run
    gc.collect()
    torch.cuda.empty_cache()
    table = o.score(path, texts, idx, seconds, o.SCORERS)
    if not np.isfinite(table).all():
        raise ValueError("Incomplete scoring")
    results = evaluate(table, test, counts, worker, session, prediction, fit_seconds+cal_seconds)
    o.ts.save(out/"metrics.json", o.describe(texts, idx, table, test.policies))
    o.ts.save(out/"summary.json", results)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
