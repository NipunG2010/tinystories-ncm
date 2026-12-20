"""Audit an archived direct run or a new temperature sweep, using saved excerpts."""
import math
from pathlib import Path
import random
import sys

import torch
from huggingface_hub import hf_hub_download

from check_replay import check_case, collect, read, repeated_phrase, seeds, summarize, ts
from compare_sncm import REPO, REVISION
from replay import DIVERSITY_CASES, duplicate_filter, load_conditioned, load_editor, load_sncm, recipe


SNCM = "6-sncm-graph"
DIRECT = "8-graph-direct-fold"
REFINED = "8-graph"


def trigrams(passages):
    """Each occurrence is new, repeated locally, or a first use shared with another text."""
    seen = set()
    total = local = 0
    for words in passages:
        unique = set(zip(words, words[1:], words[2:]))
        count = max(0, len(words) - 2)
        local += count - len(unique)
        total += count
        seen.update(unique)
    shared = total - local - len(seen)
    return dict(total=total, unique=len(seen), repeated_within=local, shared=shared,
                distinct3=len(seen) / total)


def length_check(root, groups):
    # Use the same shuffled order before eligibility filtering. No cross-story triples.
    stats = read(root/"pooled.json")
    order = list(range(2048))
    random.Random(20261220).shuffle(order)
    n = min(sum(r["words"] >= 80 for r in group) for group in groups.values())
    assert n > 0
    report = {}
    for name, group in groups.items():
        assert len(group) == len(order)
        words = [ts.words_in(row["text"]) for row in group]
        assert [len(w) for w in words] == [r["words"] for r in group]
        full = trigrams(words)
        assert full["distinct3"] == stats[name]["distinct3"]
        eligible = [i for i in order if len(words[i]) >= 80]
        prefix = [words[i][:80] for i in eligible[:n]]
        first80 = trigrams(prefix)
        body = trigrams(w[20:] for w in prefix)
        assert first80["total"] == 78*n and body["total"] == 58*n
        report[name] = dict(mean_words=sum(map(len, words))/len(words), eligible=len(eligible),
                            sampled=n, full=full, first80=first80, words21_80=body,
                            repeated_six=sum(repeated_phrase(r["text"]) for r in group))
        print(name, "length, eligible, full, first 80, body, within, shared, repeated six",
              round(report[name]["mean_words"], 2), len(eligible),
              *[round(100*x["distinct3"], 2) for x in (full, first80, body)],
              *[round(100*full[k]/full["total"], 2) for k in ("repeated_within", "shared")],
              report[name]["repeated_six"], flush=True)
    ts.save(root/"length-audit.json", report)


def review(root, groups, models):
    rng = random.Random(23122026)
    selections = []
    for name in [SNCM, *models]:
        for r in rng.sample(groups[name], 10 if name == SNCM else 5):
            selections.append(dict(model=name, seed=r["seed"], index=r["index"], text=r["text"]))
    ts.save(root/"random-review.json", selections)
    return selections


def validation_diversity(root, bpe):
    # Both cards score the same 1,024 validation IDs. Draw once at the full size
    # so double-counting the archived control cannot depress its Distinct-3.
    rows = ts.validation(bpe, 2048)
    assert len({r["index"] for r in rows}) == len(rows)
    words = [ts.words_in(r["text"]) for r in rows]
    report = dict(samples=len(rows), mean_words=sum(map(len, words))/len(words),
                  full=trigrams(words), repeated_six=sum(repeated_phrase(r["text"]) for r in rows),
                  once_upon_a_time=sum(w[:4] == ["once", "upon", "a", "time"] for w in words))
    print("TinyStories validation", report)
    ts.save(root/"validation-diversity.json", report)


@torch.inference_mode()
def check_sncm(root, group, selections):
    """Check raw IDs against the archived reference decoder and independently score ten texts."""
    torch.set_num_threads(4)
    output = {}
    bpe = ts.load_hierarchy("cpu", .5, 1.)[3]
    validation_diversity(root, bpe)
    generate, _ = load_sncm("cpu")  # verifies both files and loads the hash-pinned scripts
    from scripts.train_tinystories_large import decode_story_ids, EOS_ID, PAD_ID
    assert (bpe.eos_token_id, bpe.pad_token_id) == (EOS_ID, PAD_ID)
    if "token_ids" in group[0]:
        probe = group
        output["source"] = "saved T4 token IDs"
    else:
        # The original study retained text only. This tests a separate FP32 batch.
        torch.manual_seed(42)
        probe = [dict(seed=42, index=i, token_ids=ids, **ts.decoded(ids, bpe))
                 for i, ids in enumerate(generate(16, .9).tolist())]
        output["source"] = "new CPU batch, seed 42"
    del generate
    changed = []
    for row in probe:
        ids = row["token_ids"]
        assert len(ids) == 128 and min(ids) >= 0 and max(ids) < len(bpe.vocab)
        assert all(row[k] == v for k, v in ts.decoded(ids, bpe).items())
        original = decode_story_ids(bpe, ids)
        if row["text"].strip() != original:
            changed.append(dict(seed=row["seed"], index=row["index"], reference=original))
    output.update(checked=len(probe), reference_differences=changed,
                  pads_before_eos=sum(PAD_ID in r["token_ids"][:r["native_tokens"]] for r in probe))
    # Use unpadded sequences and native causal loss instead of the batched scoring helper.
    model, tokenizer = ts.load_transformer("openai-community/gpt2", "cpu")
    def rescore(text):
        ids = tokenizer(text.strip(), return_tensors="pt").input_ids[:, :128]
        count = ids.size(1) - 1
        return count, float(model(input_ids=ids, labels=ids).loss) * count

    scores = []
    lookup = {(r["seed"], r["index"]): r for r in group}
    for sample in selections:
        if sample["model"] != SNCM:
            continue
        row = lookup[sample["seed"], sample["index"]]
        count, nll = rescore(row["text"])
        assert count == row["scored_tokens"] > 0
        scores.append(dict(seed=row["seed"], index=row["index"], tokens=count,
                           gpu_nll=row["nll"], cpu_nll=nll))
    assert len(scores) == 10
    for key in ("gpu_nll", "cpu_nll"):
        output[key.split("_")[0] + "_ppl"] = math.exp(sum(s[key] for s in scores)/sum(s["tokens"] for s in scores))
    # These four samples never passed through our sampler, tokenizer or CUDA graph.
    path = hf_hub_download(REPO, "ts_omp_showcase/stage2_ts_omp_k6_s4_results.json",
                           revision=REVISION, cache_dir=ts.ROOT/".cache/huggingface")
    source = read(Path(path))["history"][-1]
    assert source["step"] == 7500 and len(source["samples"]) == 4
    tokens, nlls = zip(*(rescore(text) for text in source["samples"]))
    output["published"] = dict(revision=REVISION, step=7500, tokens=tokens, nll=nlls,
                               ppl=math.exp(sum(nlls)/sum(tokens)))
    output["scores"] = scores
    ts.save(root/"sncm-audit.json", output)
    print("SNCM audit", {k: v for k, v in output.items() if k != "scores"})
    assert all(math.isclose(s["gpu_nll"], s["cpu_nll"], rel_tol=1e-4) for s in scores)
    assert not output.get("reference_differences")


def analyze(root):
    assert trigrams(["abcabc", "abc", "a"]) == dict(
        total=5, unique=3, repeated_within=1, shared=1, distinct3=.6)
    if (root/"worker0/amp-8-graph-flat100").exists():
        groups, times, latency = collect(root, DIVERSITY_CASES, lambda w: seeds(w, diversity=True), check_case)
        summarize(root, groups, times, latency, (REFINED, DIRECT, SNCM, "GPT-Neo"))
        stats = read(root/"pooled.json")
        # Choose by absolute diversity gap first. Include both baseline and warmed direct outputs.
        def nearest(direct):
            names = [k for k in groups if k.startswith("8-") and ("direct" in k) == direct]
            return min(names, key=lambda k: abs(stats[k]["distinct3"] - stats["GPT-Neo"]["distinct3"]))
        models = [DIRECT, nearest(True), nearest(False), "GPT-Neo"]
    else:
        models = [DIRECT, "8-graph-direct-hot-fold", REFINED, "GPT-Neo"]
        groups = {}
        for name in read(root/"pooled.json"):
            path, source = (REFINED, "ar") if name == "GPT-Neo" else (name, "ncm")
            groups[name] = [r for w in (0, 1)
                            for r in read(root/f"worker{w}/amp-{path}/{source}_scored.json")]
    samples = review(root, groups, models)
    length_check(root, groups)
    check_sncm(root, groups[SNCM], samples)


@torch.inference_mode()
def cpu_pilot(root):
    """Small, equal-count quality check while T4s are queued. No CPU speed comparison."""
    from evaluation.gen_ppl import generation_perplexity
    from analyze_repeats import summarize as repeats

    torch.set_num_threads(4)
    root.mkdir(exist_ok=False)
    parts = ts.load_hierarchy("cpu", .5, 1.)
    _, model, codec, bpe, _ = parts
    coupler = load_conditioned(model, codec)
    editor = load_editor(root.parent/"edits-v2", bpe, "cpu")
    fold = duplicate_filter(bpe, "cpu")
    reference = ts.load_transformer("openai-community/gpt2", "cpu")
    stats = {}

    def record(name, rows):
        assert len(rows) == 64
        stats[name] = dict(ts.summarize(rows), distinct3=trigrams(ts.words_in(r["text"]) for r in rows)["distinct3"],
                           space_repeats=repeats(rows)[0]["space_repeats"],
                           repeated_six=sum(repeated_phrase(r["text"]) for r in rows))
        ts.save(root/(name+".json"), rows)
        ts.save(root/"pilot.json", stats)
        print(name, stats[name], flush=True)

    record("GPT-Neo", [r for w in (0, 1) for r in
                       read(root.parent/f"replay-v2/worker{w}/amp-8-graph/ar_scored.json")[:32]])
    for label in ("", "-flat110", "-flat95", "-flat120", "-first4t115"):
        for mode in ("graph-direct" + label + "-fold", "graph" + label):
            generate, _, _, _ = recipe(parts, coupler, editor, None, 8, mode, 16, fold)
            rows = []
            for seed in range(15000, 15004):
                torch.manual_seed(seed)
                rows.extend(dict(seed=seed, index=i, **ts.decoded(ids, bpe))
                            for i, ids in enumerate(generate(16).tolist()))
            texts = [r["text"].strip() for r in rows]
            scores = generation_perplexity(*reference, [""]*len(rows), texts, device="cpu",
                                           score_only_generated=False, batch_size=4, max_length=128)
            for r, nll, count in zip(rows, scores.nll_sum, scores.token_count, strict=True):
                words = ts.words_in(r["text"])
                r.update(words=len(words), nll=float(nll), scored_tokens=int(count),
                         adjacent_repeats=sum(a == b for a, b in zip(words, words[1:])))
            record("8-" + mode, rows)


if __name__ == "__main__":
    if sys.argv[1] == "--cpu":
        cpu_pilot(Path(sys.argv[2]))
    else:
        analyze(Path(sys.argv[1]))
