"""Time frozen NCM allocation rules, then execute calibration-only schedules."""
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

import gain
import tinystories as ts
import transfer
import transfer_timing as t
import rescore
from utils.fast_generation import CUDAGraphRunner
from evaluation.gen_ppl import generation_perplexity

sys.path.insert(0, str(ts.ROOT/"reproduction"))
from break_even import fastest


COUNTS = (12, 8)
RULES = ("random", "entropy", "latent", "gain", "tuned")
ROUTES = {f"{rule}_{k}": (rule, k) for rule in RULES
          for k in (COUNTS if rule in ("gain", "tuned") else range(1, 16))}
CONTROLS = (*t.EXPANDED_FIXED, *(p for p, (r, _) in ROUTES.items() if r not in ("gain", "tuned")))
ARMS = (*t.EXPANDED_FIXED, *ROUTES)
CAL = t.Plan(ARMS, (2200000, 2210000), 0, 168)
TEST = t.Plan((*ARMS, "schedule_12", "schedule_8"), (2220000, 2230000), 0, 1044)
SCORERS = ("gpt2", "pythia")
B = t.BATCH


def assignments(worker, table, plan=TEST):
    """Minimize calibration GPT-2 loss subject to each observed selector time."""
    metrics = {key: tuple(map(float, table[:, i, :2].mean(0))) for i, key in enumerate(ARMS)}
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError("Incomplete calibration scores")
    seeds = plan.seeds(worker)
    order = np.random.default_rng(2240000+worker).permutation(len(seeds))
    mixes, schedules = {}, {}
    for k in COUNTS:
        name = f"schedule_{k}"
        mix = t.best_fixed({p: metrics[p] for p in CONTROLS}, metrics[f"gain_{k}"][0])
        if not mix:
            raise ValueError("No feasible schedule on calibration")
        mixes[name] = mix
        cheap, expensive = next(iter(mix)), next(reversed(mix))
        count = round(len(seeds)*mix[expensive])
        schedules[name] = {s: expensive if i < count else cheap
                           for s, i in zip(seeds, order, strict=True)}
    return mixes, schedules


def pipeline(runtime, params, graphs, *, batch=B, routes=ROUTES):
    """Share shape-specific graphs across rules. Consume static outputs before reuse."""
    # A policy uses at most one refinement. Its output is copied into the
    # decoder before the next policy. Keep drafts, rankings and decode separate
    # because their outputs can still be live when another stage replays.
    updates = (torch.cuda.graph_pool_handle(), torch.cuda.Stream()) if graphs else None

    def stage(fn, shared_capture=None):
        if not graphs:
            return fn

        def amp(x, y=None):
            with torch.autocast("cuda", dtype=torch.float16):
                return fn(x, y)

        return CUDAGraphRunner(amp, shared_capture=shared_capture)

    def sample(depth, observe):
        return stage(lambda initial, unused=None: t.draft(
            runtime, initial, depth, "entropy" if observe else None))

    def rank(rule):
        def score(z, entropy=None):
            if rule == "random":
                values = torch.rand(len(z), device=z.device)
            elif rule == "entropy":
                values = entropy
            else:
                mean, scale, coef = params[rule]
                # Preserve FP32 moments and regression even under generator AMP.
                with torch.autocast(z.device.type, enabled=False):
                    x = gain.features(z.float(), entropy)
                    values = ((x-mean)/scale) @ coef
            return values, values.argsort(descending=True, stable=True)
        return stage(score)

    def update(level, count):
        def apply(z, order=None):
            selected = order[:count] if order is not None else None
            rows = z if selected is None else z.index_select(0, selected)
            new = t.refine(runtime.model, runtime.tokenizer.vqvae, runtime.eos, rows, level-1, "mean")
            return new if selected is None else z.index_copy(0, selected, new)
        return stage(apply, updates)

    drafts = {(d, obs): sample(d, obs) for d, obs in ((8, False), (8, True), (9, False), (12, False))}
    rankings = {r: rank(r) for r in dict.fromkeys(r for r, _ in routes.values())}
    subsets = {k: update(12, k) for k in range(1, batch)}
    whole = {p: update(level, batch) for p, level in t.MEAN_LEVELS.items()}
    decode = stage(lambda z, unused=None: runtime.pick_tokens(runtime.decoder(z)))

    def run(initial, name):
        rule, count = routes.get(name, (None, None))
        depth = {"sample9": 9, "sample12": 12}.get(name, 8)
        codes, z, entropy = drafts[depth, rule in ("entropy", "gain", "tuned")](initial)
        scores = selected = None
        if rule:
            scores, order = rankings[rule](z, entropy)
            if callable(count):
                # Charge the host decision and synchronization to this policy.
                count = count(scores)
            if count == batch:
                z = whole["mean12"](z)
            elif count:
                z = subsets[count](z, order)
            selected = order[:count]
        elif name in whole:
            z = whole[name](z)
        elif name not in t.EXPANDED_FIXED:
            raise ValueError(name)
        return decode(z), codes, scores, selected
    return run


def verify(runtime, run, params, worker, *, batch=B, routes=ROUTES, start=2250000):
    eager = pipeline(runtime, params, False, batch=batch, routes=routes)
    previous = {}
    policies = (*t.EXPANDED_FIXED, *routes)
    for offset in (0, 1, 0):
        seed = start+worker*2+offset
        # Exercise shared scratch in both orders before collecting timings.
        for name in (reversed(policies) if offset else policies):
            torch.manual_seed(seed)
            with torch.autocast("cuda", dtype=torch.float16):
                expected = eager(t.initial_codes(runtime, batch), name)
            torch.manual_seed(seed)
            actual = run(t.initial_codes(runtime, batch), name)
            for left, right in zip(expected, actual, strict=True):
                if left is not right and not torch.equal(left, right):
                    raise RuntimeError(f"Graph mismatch {name} seed {seed}")
            digest = t.draft_hash(actual[1])
            if name in previous and previous[name] == digest:
                raise RuntimeError("Stale graph draft")
            previous[name] = digest
    if len(set(previous.values())) != 1:
        raise RuntimeError("Mismatched preflight drafts")


def measure(out, runtime, run, worker, plan, schedules, *, batch=B, routes=ROUTES):
    """Rows are indexed by seed, canonical policy and original draft position."""
    seeds = plan.seeds(worker)
    shape = (len(seeds), len(plan.policies))
    seconds = np.empty(shape)
    rules = tuple(dict.fromkeys(r for r, _ in routes.values()))
    tokens = np.empty((*shape, batch, ts.LENGTH), dtype=np.int32)
    scores = np.empty((len(seeds), len(rules), batch), np.float32)
    widths = {name: [] for name, (_, k) in routes.items() if callable(k)}
    indices = np.empty((*shape, batch), np.int32)
    hashes, unique = [], {}
    start = time.perf_counter()
    for i, seed in enumerate(seeds):
        seen, digests = set(), set()
        for label in plan.order(worker, i):
            j = plan.policies.index(label)
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            before = time.perf_counter()
            name = schedules[label][seed] if label in schedules else label
            ids, codes, values, selected = run(t.initial_codes(runtime, batch), name)
            rows = ids.tolist()
            texts = [runtime.decode(row).strip() for row in rows]
            seconds[i, j] = time.perf_counter()-before
            digests.add(t.draft_hash(codes))
            tokens[i, j] = rows
            indices[i, j] = [unique.setdefault(s, len(unique)) for s in texts]
            if name in routes:
                rule, k = routes[name]
                r = rules.index(rule)
                ranking = values.cpu().numpy()
                if name in widths:
                    k = len(selected)
                    widths[name].append(k)
                if (not np.isfinite(ranking).all()
                        or selected.tolist() != np.argsort(-ranking, kind="stable")[:k].tolist()
                        or (r in seen and not np.array_equal(scores[i, r], ranking))):
                    raise RuntimeError(f"Inconsistent selection {seed} {label}")
                scores[i, r] = ranking
                seen.add(r)
        if len(digests) != 1 or len(seen) != len(rules):
            raise RuntimeError(f"Inconsistent draft or incomplete rankings {seed}")
        hashes.append(digests.pop())
        for label, choices in widths.items():
            rule = routes[label][0]
            k = choices[i]
            branch = "direct" if k == 0 else "mean12" if k == batch else f"{rule}_{k}"
            if not np.array_equal(tokens[i, plan.policies.index(label)],
                                  tokens[i, plan.policies.index(branch)]):
                raise RuntimeError(f"Adaptive replay mismatch {seed} {label}")
        for label, schedule in schedules.items():
            if not np.array_equal(tokens[i, plan.policies.index(label)],
                                  tokens[i, plan.policies.index(schedule[seed])]):
                raise RuntimeError(f"Schedule replay mismatch {seed} {label}")
        if (i+1) % 24 == 0 or i+1 == len(seeds):
            print(worker, out.name, i+1, "/", len(seeds), "batches", len(unique),
                  "texts", round(time.perf_counter()-start), "s", flush=True)
    if len(set(hashes)) != len(seeds) or not np.isfinite(seconds).all() or seconds.min() <= 0:
        raise ValueError("Repeated draft or invalid elapsed time")
    np.savez_compressed(out/"measurements.npz", seconds=seconds, tokens=tokens, rankings=scores,
                        indices=indices, hashes=hashes, seeds=seeds, policies=plan.policies, **widths)
    with (out/"texts.jsonl").open("w", encoding="utf8") as f:
        for text in unique:
            print(json.dumps(text, ensure_ascii=False), file=f)
    return seconds, indices, list(unique), hashes


def score(out, texts, indices, seconds, scorers):
    """Score actual decoded strings once, including width-specific changes."""
    columns = [seconds]
    for label in scorers:
        model, tokenizer = (ts.load_transformer("openai-community/gpt2", "cuda")
                            if label == "gpt2" else rescore.load("cuda"))
        model.config.use_cache = False
        limit = ts.LENGTH if label == "gpt2" else model.config.max_position_embeddings
        parts = []
        for i in range(0, len(texts), 4096):
            chunk = texts[i:i+4096]
            result = generation_perplexity(model, tokenizer, [""]*len(chunk), chunk,
                                           batch_size=16, score_only_generated=False, max_length=limit)
            parts.append(np.column_stack((result.nll_sum.numpy(), result.token_count.numpy())))
            print(out.parent.name, out.name, label, i+len(chunk), "/", len(texts), flush=True)
        del model, tokenizer
        values = np.concatenate(parts)
        np.save(out/f"{label}.npy", values, allow_pickle=False)
        if not np.isfinite(values).all() or (label == "pythia" and values[:, 1].max() >= limit-1):
            raise ValueError("Invalid scores or possible Pythia truncation")
        losses = values[:, 0].astype(float)/np.maximum(values[:, 1], 1)
        losses[values[:, 1] == 0] = np.nan
        columns.append(losses[indices].mean(-1))
    table = np.stack(columns, axis=-1)
    np.save(out/"table.npy", table, allow_pickle=False)
    return table


def describe(texts, indices, table, names):
    results = {}
    for j, name in enumerate(names):
        pairs = repeats = affected = total = 0
        unique = set()
        for idx in indices[:, j].ravel():
            words = ts.words_in(texts[idx])
            pairs += max(0, len(words)-1)
            count = sum(a == b for a, b in zip(words, words[1:]))
            repeats += count
            affected += int(count > 0)
            total += max(0, len(words)-2)
            unique.update(zip(words, words[1:], words[2:]))
        time_col = table[:, j, 0]
        results[name] = dict(mean_ms=float(1000*time_col.mean()), p95_ms=float(1000*np.quantile(time_col, .95)),
                             repeats=repeats, word_pairs=pairs, affected=affected, distinct3=len(unique)/max(1, total),
                             losses=dict(zip(SCORERS, table[:, j, 1:].mean(0).tolist(), strict=True)))
    return results


def analyze(table, worker, *, plan=TEST, controls=CONTROLS, counts=COUNTS, seed=2260000,
            compare_to=None, selector="gain", comparator="schedule"):
    """Conditional on calibration. Resample paired seed batches, including all policies."""
    if (table.shape != (plan.test, len(plan.policies), 3) or not np.isfinite(table).all()
            or table.min() <= 0):
        raise ValueError("Incomplete or invalid test panel")
    n = len(table)
    rng = np.random.default_rng(seed+worker)
    w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), 10000)])/n
    means = (w @ table.reshape(n, -1)).reshape(len(w), len(plan.policies), 3)
    menu = means[:, [plan.policies.index(p) for p in controls]]
    results, advantages = {}, {}

    def interval(values):
        if not np.isfinite(values).all():
            return None
        return [float(values[0]), *np.quantile(values[1:], [.025, .975]).tolist()]

    for k in counts:
        primary = means[:, plan.policies.index(f"{selector}_{k}")]
        schedule = means[:, plan.policies.index(f"{comparator}_{k}")]
        ratio = float(primary[0, 0]/schedule[0, 0])
        row = dict(time_ratio=ratio, passed=.98 <= ratio <= 1.02)
        for j, scorer in enumerate(SCORERS, 1):
            cost = fastest(menu[:, :, 0], menu[:, :, j], primary[:, j])
            loss = fastest(menu[:, :, j], menu[:, :, 0], primary[:, 0])
            advantages[k, scorer] = loss-primary[:, j]
            effects = dict(margin_ms=interval(1000*(cost-primary[:, 0])),
                           gain_at_time=interval(loss-primary[:, j]),
                           gain_vs_executed=interval(schedule[:, j]-primary[:, j]))
            row[scorer] = effects
            row["passed"] &= all(v is not None and v[1] > 0 for v in effects.values())
        results[str(k)] = row
    if compare_to is not None:
        results["difference"] = {
            s: interval(advantages[counts[0], s]-advantages[compare_to, s]) for s in SCORERS}
    return results


@torch.inference_mode()
def main(out, worker):
    import transformers

    out.mkdir()
    cal, test = out/"calibration", out/"test"
    cal.mkdir()
    test.mkdir()
    weights = Path(__file__).with_name(f"ranking{worker}.npz")
    with np.load(weights, allow_pickle=False) as saved:
        params = {key: torch.from_numpy(saved[key]).cuda() for key in ("latent", "gain", "tuned")}
    # Resolve both pinned scorers before spending time on the experiment.
    for loader in (lambda: ts.load_transformer("openai-community/gpt2", "cuda"), lambda: rescore.load("cuda")):
        model, tokenizer = loader()
        del model, tokenizer
    torch.cuda.empty_cache()
    runtime = transfer.load(worker)
    transfer.batch(runtime, 2270000+worker, 2, verify=True)
    run = pipeline(runtime, params, True)
    verify(runtime, run, params, worker)
    meta = dict(worker=worker, corpus=transfer.TASKS[worker], batch=B, hardware=torch.cuda.get_device_name(),
                torch=torch.__version__, transformers=transformers.__version__, revisions=ts.REVISIONS,
                bert=transfer.BERT_REVISION if worker else None, pythia=rescore.REVISION,
                config_sha256=hashlib.sha256(transfer.config_path(worker).read_bytes()).hexdigest(),
                ranking_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), rules=RULES,
                precision="fp16 autocast", graphs_verified=True, peak_generation_bytes=torch.cuda.max_memory_allocated())
    ts.save(out/"manifest.json", meta)
    print(worker, "Verified graph replay", meta, flush=True)
    seconds, indices, texts, used = measure(cal, runtime, run, worker, CAL, {})
    table = score(cal, texts, indices, seconds, ("gpt2",))
    mixes, schedules = assignments(worker, table)
    ts.save(out/"locked.json", dict(mixes=mixes, assignments=schedules))
    print(worker, "Locked", mixes, flush=True)
    # Warm all paths again after calibration scoring.
    for p in ARMS:
        run(t.initial_codes(runtime), p)
    seconds, indices, texts, hashes = measure(test, runtime, run, worker, TEST, schedules)
    if not set(hashes).isdisjoint(used):
        raise RuntimeError("Calibration overlap")
    del run, runtime
    gc.collect()
    torch.cuda.empty_cache()
    table = score(test, texts, indices, seconds, SCORERS)
    coverage = {}
    for label in SCORERS:
        counts = np.load(test/f"{label}.npy", allow_pickle=False)[:, 1]
        coverage[label] = dict(zip(TEST.policies, (counts[indices] > 0).mean((0, 2)).tolist(), strict=True))
    ts.save(out/"coverage.json", coverage)
    if not np.isfinite(table).all():
        ts.save(out/"summary.json", {"12": {"passed": False}, "reason": "Incomplete scoring. Inspect coverage."})
        return
    results = analyze(table, worker)
    ts.save(out/"metrics.json", describe(texts, indices, table, TEST.policies))
    ts.save(out/"summary.json", results)
    print(worker, results, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
