"""Unconditional TinyStories generation with frozen NCM and next-token checkpoints."""
import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
# Transformers imports its own 'kernels' dependency. Keep it ahead of runtime/kernels.
sys.path.append(str(ROOT / "runtime"))
CONFIG = ROOT / "runtime/config/eval/tinystories.yaml"
REVISIONS = {
    "hazyresearch/ncm-checkpoints": "171e156fdf51d73e5013087e8eb45eb68c31fd39",
    "hazyresearch/ncm-datasets": "6580ba41a4b0a976dde876fbe84d25327617b0e6",
    "roneneldan/TinyStories-33M": "2ad0a164221b7c4d21cac7c46aec74f6f98dbfc8",
    "openai-community/gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
}
LENGTH = 128


def fetch(repo, name, *, revision=None):
    from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout

    # The pinned Kaggle Hub client leaves interrupted streams in its shared
    # cache. Reopening the same revision lets it resume under its file lock.
    for attempt in range(4):
        try:
            return Path(hf_hub_download(repo, name, revision=revision or REVISIONS[repo],
                                        repo_type="dataset" if repo.endswith("-datasets") else "model",
                                        cache_dir=ROOT / ".cache/huggingface"))
        except (ChunkedEncodingError, ConnectionError, Timeout):
            if attempt == 3:
                raise
            print(f"Interrupted download of {name}, retry {attempt + 1}/3", flush=True)
            time.sleep(2 ** attempt)


def level_temperatures(levels, start, end):
    # The first code is supplied by the checkpoint unigram.
    return dict(zip(levels[1:], np.linspace(start, end, len(levels)-1).tolist(), strict=True))


def resolve_pairs(logits, eligible, eos, margin=4.):
    """Replace the less certain member of isolated repeated word-token pairs."""
    values, ids = logits.topk(2, dim=-1)
    best, alt = ids.unbind(-1)
    gap = values[..., 0] - values[..., 1]
    pad = torch.nn.functional.pad
    same = best[:, :-1] == best[:, 1:]
    pair = same & ~pad(same[:, :-1], (1, 0)) & ~pad(same[:, 1:], (0, 1))
    left = gap[:, :-1] < gap[:, 1:]
    change = pad(pair & left, (0, 1)) | pad(pair & ~left, (1, 0))
    safe = (alt != pad(best[:, :-1], (1, 0), value=-1)) & (alt != pad(best[:, 1:], (0, 1), value=-1))
    valid = eligible[best] & eligible[alt] & (best.eq(eos).cumsum(1) == 0)
    return torch.where(change & safe & valid & (gap <= margin), alt, best)


def hierarchy_files(cfg):
    files = {key: fetch("hazyresearch/ncm-checkpoints", "tinystories/" + name)
             for key, name in cfg.checkpoints.items()}
    # The upstream BPE loader unpickles these files.
    for key, digest in {
        "bpe_merges": "0d4cab13f2e7b684b75eaa290a52e596ba87744ef13d943cf3a50a5a8e080ec1",
        "bpe_vocab": "fb176b4c68108e4b5ef61b9ff2af3731600124e3e160970a6bd78cd0a5d3ff6c",
    }.items():
        if hashlib.sha256(files[key].read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected {key} file")
    return files


def load_hierarchy(device, temperature, final_temperature):
    from models.next_concept import NextConceptTransformer
    from tokenization.vqvae_tokenizer import VQVAETokenizer

    cfg = OmegaConf.load(CONFIG)
    files = hierarchy_files(cfg)
    cfg.tokenizer.pre_tokenizer.vocab_file_path = str(files["bpe_vocab"])
    cfg.tokenizer.pre_tokenizer.merges_file_path = str(files["bpe_merges"])
    cfg.tokenizer.vqvae.checkpoint_path = str(files["tokenizer"])
    tokenizer = VQVAETokenizer.from_config(cfg.tokenizer)
    codec = tokenizer.vqvae.to(device).eval()
    class ScheduledNCM(NextConceptTransformer):
        pair_sampler = None

        def draw_initial(self, size):
            # Keep the CPU draw outside CUDA graph capture, including its transfer in timings.
            return torch.multinomial(unigram, size, replacement=True).view(size, 1).to(device)

        def _sample_level(self, logits, temperature, top_k, top_p):
            temp = self.schedule[logits.size(1)]
            if self.pair_sampler is not None:
                return self.pair_sampler(self, logits, temp, top_k, top_p)
            return super()._sample_level(logits, temp, top_k, top_p)

    model = ScheduledNCM(vqvae_local=codec, config=cfg.model).to(device).eval()
    model.schedule = level_temperatures(model.levels, temperature,
                                        temperature if final_temperature is None else final_temperature)
    if len(model.schedule) != len(model.levels)-1:
        raise ValueError("Sampling requires unique predicted level widths")
    ckpt = torch.load(files["generator"], map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model"], strict=True)
    unigram = ckpt["inference"]["level0_unigram"].float()
    bpe = tokenizer.pre_tokenizer
    if model.levels[0] != 1 or model.levels[-1] != LENGTH or cfg.model.prefix_len != 1:
        raise ValueError("Expected the unconditional TinyStories level schedule")

    def latent(size, levels=12, trajectory=False, *, initial=None):
        prefix = torch.full((size, 1), bpe.eos_token_id, device=device)
        if initial is None:
            initial = model.draw_initial(size)
        elif initial.shape != (size, 1):
            raise ValueError("Expected one initial code per sequence")
        _, z = model.generate(initial, prefix, temperature=temperature, top_k=0, top_p=1.,
                              use_kv_cache=True, return_latent=True, max_levels=levels,
                              return_trajectory=trajectory)
        return z

    info = dict(generator_parameters=sum(p.numel() for p in model.parameters()),
                codec_parameters=sum(p.numel() for p in codec.parameters()),
                levels=list(model.levels), temperatures=list(model.schedule.values()),
                layers=cfg.model.n_layer, width=cfg.model.n_embd)
    return latent, model, codec, bpe, info


def load_ncm(device, temperature=1., final_temperature=None, depth=12, repair=False, margin=4.,
             *, return_components=False, mean12_scale=None):
    if mean12_scale is not None:
        if not math.isfinite(mean12_scale) or mean12_scale <= 0:
            raise ValueError("Expected a positive finite mean pass scale")
        if return_components:
            raise ValueError("The raw trajectory excludes post-sampling refinement")
        from refinement import refine

    sample, model, codec, bpe, info = load_hierarchy(device, temperature, final_temperature)
    info.update(depth=depth, repair=repair, repair_margin=margin if repair else None)
    if mean12_scale is not None:
        info["mean12_scale"] = mean12_scale
    if repair:
        eligible = torch.tensor([bool(re.fullmatch(r" [A-Za-z]+", bpe.decode([i])))
                                 for i in range(len(bpe.vocab))], device=device)

    def latent(size, levels=depth, trajectory=False):
        return sample(size, levels, trajectory)

    def generate(size):
        z = latent(size)
        if mean12_scale is not None:
            updated = refine(model, codec, bpe.eos_token_id, z, 11, "mean")
            z = updated if mean12_scale == 1. else torch.lerp(z, updated, mean12_scale)
        logits = codec.decoder(z)
        return resolve_pairs(logits, eligible, bpe.eos_token_id, margin) if repair else logits.argmax(-1)

    if return_components:
        return latent, codec.decoder, bpe, info
    return generate, bpe, info


def load_transformer(repo, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = fetch(repo, "config.json").parent
    files = ["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]
    if repo == "openai-community/gpt2":
        files.append("model.safetensors")
    else:
        files.extend(["special_tokens_map.json", "pytorch_model.bin"])
    for name in files:
        fetch(repo, name)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True,
                                                weights_only=True).to(device).eval()
    return model, tokenizer


def load_ar(device, *, native_half=False):
    model, tokenizer = load_transformer("roneneldan/TinyStories-33M", device)
    if native_half:
        model.half()
    eos = model.config.eos_token_id
    if eos != tokenizer.eos_token_id:
        raise ValueError("Inconsistent GPT-Neo tokenizer")

    def generate(size):
        prefix = torch.full((size, 1), eos, device=device)
        ids = model.generate(prefix, attention_mask=torch.ones_like(prefix),
                             max_new_tokens=LENGTH, use_cache=True, pad_token_id=eos,
                             do_sample=True, temperature=1., top_k=0, top_p=1.)
        return ids[:, 1:]

    info = dict(generator_parameters=sum(p.numel() for p in model.parameters()),
                layers=model.config.num_layers, width=model.config.hidden_size)
    return generate, tokenizer, info


def decoded(ids, tokenizer):
    eos = tokenizer.eos_token_id
    end = ids.index(eos) if eos in ids else len(ids)
    return dict(text=tokenizer.decode(ids[:end], skip_special_tokens=True),
                native_tokens=end, eos=end < len(ids))


def validation(bpe, count):
    path = fetch("hazyresearch/ncm-datasets", "tinystories/valid_bpe_8192.bin")
    tokens = np.memmap(path, mode="r", dtype="<u2")
    ends = np.flatnonzero(tokens == bpe.eos_token_id)
    indices = np.random.default_rng(20261215).choice(len(ends), count, replace=False)
    rows = []
    for i in indices:
        start = int(ends[i-1]) + 1 if i else 0
        ids = tokens[start:min(start + LENGTH, ends[i] + 1)].tolist()
        rows.append(dict(index=int(i), **decoded(ids, bpe)))
    return rows


@torch.inference_mode()
def benchmark(generate, tokenizer, seeds, samples, batch, device, *, keep_ids=False, verbose=True):
    def one(size):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        ids = generate(size).tolist()
        rows = [decoded(row, tokenizer) for row in ids]
        seconds = time.perf_counter() - start
        if keep_ids:
            for row, tokens in zip(rows, ids, strict=True):
                row["token_ids"] = tokens
        return rows, seconds

    torch.manual_seed(12345)
    one(batch)
    rows, timings = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        for offset in range(0, samples, batch):
            group, seconds = one(min(batch, samples - offset))
            timings.append(dict(seed=seed, offset=offset, count=len(group), seconds=seconds))
            rows.extend(dict(seed=seed, index=offset+i, **row) for i, row in enumerate(group))
        if verbose:
            print(f"Seed {seed} complete. {len(rows)} samples", flush=True)
    return rows, timings


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def run(args, device):
    import transformers

    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(revisions=REVISIONS, config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
                    device=device, hardware=torch.cuda.get_device_name() if device == "cuda" else "CPU",
                    torch=torch.__version__, transformers=transformers.__version__,
                    threads=torch.get_num_threads(), seeds=args.seeds, samples_per_seed=args.samples,
                    batch=args.batch, max_native_tokens=LENGTH, temperature=1., top_k=0, top_p=1.,
                    ncm_temperature=args.ncm_temperature,
                    dtype="float32", task="unconditional", models={})
    systems = [("ncm", load_ncm), ("ar", load_ar)]
    if args.ar_first:
        systems.reverse()
    manifest["order"] = [name for name, _ in systems]
    save(out / "manifest.json", manifest)
    for name, loader in systems:
        print(f"Loading {name}", flush=True)
        generate, tokenizer, info = (loader(device, args.ncm_temperature, args.ncm_final_temperature,
                                             args.depth, args.repair, args.repair_margin,
                                             mean12_scale=args.mean12_scale)
                                     if name == "ncm" else loader(device))
        manifest["models"][name] = info
        save(out / "manifest.json", manifest)
        if name == "ncm":
            save(out / "validation.json", validation(tokenizer, len(args.seeds) * args.samples))
        rows, timings = benchmark(generate, tokenizer, args.seeds, args.samples, args.batch, device)
        save(out / f"{name}.json", rows)
        save(out / f"{name}_timings.json", timings)
        del generate, tokenizer


def summarize(rows, timings=None):
    n = len(rows)
    total = sum(row["scored_tokens"] for row in rows)
    if not total:
        raise ValueError("No scoreable text")
    words = sum(row["words"] for row in rows)
    neighbors = sum(max(0, row["words"] - 1) for row in rows)
    repeats = sum(row["adjacent_repeats"] for row in rows)
    summary = dict(samples=n, scored_tokens=total,
                   unscored=sum(row["scored_tokens"] == 0 for row in rows),
                   gen_ppl=math.exp(sum(row["nll"] for row in rows) / total),
                   words_per_sample=words / n, eos_fraction=sum(row["eos"] for row in rows) / n,
                   adjacent_repeat_fraction=repeats / neighbors if neighbors else None,
                   unique_texts=len({row["text"].strip() for row in rows}))
    if timings:
        seconds = sum(t["seconds"] for t in timings)
        if sum(t["count"] for t in timings) != n:
            raise ValueError("Timings and samples differ")
        summary.update(seconds=seconds, words_per_second=words / seconds,
                       samples_per_second=n / seconds)
    return summary


def compare(out):
    """Resample whole batches within each system. Equal seeds do not pair stories."""
    rng = np.random.default_rng(20261215)
    draws = {}
    multiple_batches = True
    for name in ("ncm", "ar"):
        rows = json.loads((out / f"{name}_scored.json").read_text(encoding="utf-8"))
        timings = json.loads((out / f"{name}_timings.json").read_text(encoding="utf-8"))
        batches = []
        start = 0
        for t in timings:
            group = rows[start:start+t["count"]]
            start += t["count"]
            if [(r["seed"], r["index"]) for r in group] != [
                    (t["seed"], t["offset"] + i) for i in range(t["count"])]:
                raise ValueError("Mismatched timing records")
            batches.append([sum(r[k] for r in group) for k in ("nll", "scored_tokens", "words")]
                           + [t["seconds"]])
        if start != len(rows):
            raise ValueError("Incomplete timing records")
        multiple_batches &= len(batches) >= 2
        data = np.array(batches)
        # The first row is the estimate on the original observations.
        weights = rng.multinomial(len(data), np.full(len(data), 1 / len(data)), size=10000)
        nll, tokens, words, seconds = np.vstack([data.sum(axis=0), weights @ data]).T
        if not tokens.all() or not words.all() or not seconds.all():
            return {"warning": "Insufficient nonempty batches for ratio intervals"}
        draws[name] = dict(gen_ppl=np.exp(nll / tokens), words_per_second=words / seconds)
    result = {}
    for metric in draws["ncm"]:
        ratio = draws["ncm"][metric] / draws["ar"][metric]
        result[metric] = dict(ncm_over_ar=float(ratio[0]))
        if multiple_batches:
            result[metric]["bootstrap_95"] = np.quantile(ratio[1:], [.025, .975]).tolist()
    return result


def words_in(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


def score_rows(rows, device, reference):
    """Attach the same per-passage GPT-2 and word statistics to each study."""
    from evaluation.gen_ppl import generation_perplexity

    model, tokenizer = reference
    # Whitespace-only passages count as samples but have no next-token observations.
    texts = [row["text"].strip() for row in rows]
    result = generation_perplexity(model, tokenizer, [""] * len(rows), texts,
                                     device=device, score_only_generated=False,
                                     batch_size=4, max_length=LENGTH)
    for row, text, nll, count in zip(rows, texts, result.nll_sum, result.token_count, strict=True):
        words = words_in(text)
        row.update(words=len(words), nll=float(nll), scored_tokens=int(count),
                   adjacent_repeats=sum(a == b for a, b in zip(words, words[1:])))


def score_gpt2(groups, device):
    """Assign identical scores to identical texts, including all skipped rows."""
    scores = {p["text"].strip(): dict(text=p["text"].strip())
              for group in groups.values() for p in group["rows"]}
    score_rows(list(scores.values()), device, load_transformer("openai-community/gpt2", device))
    for group in groups.values():
        for row in group["rows"]:
            score = scores[row["text"].strip()]
            row.update({k: score[k] for k in ("words", "adjacent_repeats", "scored_tokens", "nll")})


def score(out, device, reference=None, controls=None):
    model, tokenizer = reference or load_transformer("openai-community/gpt2", device)
    report = {}
    for name in ("ncm", "ar", "validation"):
        if controls is not None and name != "ncm":
            # Reuse scores only for byte-identical inputs. Timings can differ.
            if (out / f"{name}.json").read_bytes() != (controls / f"{name}.json").read_bytes():
                raise ValueError(f"Changed {name} control")
            rows = json.loads((controls / f"{name}_scored.json").read_text(encoding="utf-8"))
            timings = (json.loads((out / "ar_timings.json").read_text(encoding="utf-8"))
                       if name == "ar" else None)
            report[name] = summarize(rows, timings)
            save(out / f"{name}_scored.json", rows)
            continue
        rows = json.loads((out / f"{name}.json").read_text(encoding="utf-8"))
        score_rows(rows, device, (model, tokenizer))
        timings = None
        if name != "validation":
            timings = json.loads((out / f"{name}_timings.json").read_text(encoding="utf-8"))
        report[name] = summarize(rows, timings)
        save(out / f"{name}_scored.json", rows)
    save(out / "summary.json", report)
    save(out / "comparison.json", compare(out))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8, help="Samples per seed per model")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--ncm-temperature", type=float, default=1.,
                        help="Concept sampling temperature after the initial unigram draw")
    parser.add_argument("--ncm-final-temperature", type=float,
                        help="Linearly vary temperature by level to this final value")
    parser.add_argument("--depth", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--mean12-scale", type=float,
                        help="Add one final level-12 mean update after sampling. 1 uses its original strength.")
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--repair-margin", type=float, default=4.)
    parser.add_argument("--ar-first", action="store_true", help="Benchmark GPT-Neo before NCM")
    parser.add_argument("--score-only", action="store_true", help="Score previously saved samples")
    args = parser.parse_args()
    if not math.isfinite(args.repair_margin) or args.repair_margin < 0:
        parser.error("Repair margin must be finite and nonnegative")
    if args.mean12_scale is not None and (not math.isfinite(args.mean12_scale) or args.mean12_scale <= 0):
        parser.error("Mean pass scale must be finite and positive")
    if any(t is not None and (not math.isfinite(t) or t <= 0)
           for t in (args.ncm_temperature, args.ncm_final_temperature)):
        parser.error("NCM temperature must be positive and finite")
    if not 1 <= args.batch <= args.samples or len(set(args.seeds)) != len(args.seeds):
        parser.error("Require 1 <= batch <= samples and unique seeds")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if not args.score_only:
        run(args, device)
    score(args.out, device)


if __name__ == "__main__":
    main()
