"""Paired, untimed transfer pilot on the released unconditional NCM checkpoints."""
import hashlib
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

import adaptive
import tinystories as ts
from refinement import level_output, refine
from utils.generation import Generator


TASKS = ("tinystories", "lm1b-small")
CHECKPOINTS = (*TASKS, "lm1b-medium")
MEDIUM = CHECKPOINTS.index("lm1b-medium")
BERT = "google-bert/bert-base-uncased"
BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
BRANCHES = ("direct", "mean9", "mean12", "sample9", "sample12")
CHECKED_LEVELS = [9, 10, 11, 12]


def seeds(worker):
    start = 41000 + 128*worker
    return list(range(start, start+128))


def config_path(worker):
    return ts.CONFIG.with_name(CHECKPOINTS[worker]+".yaml")


def load(worker):
    cfg = OmegaConf.load(config_path(worker))
    if worker == 0:
        folder = ts.hierarchy_files(cfg)["generator"].parent
    else:
        repo = "hazyresearch/ncm-checkpoints"
        size = CHECKPOINTS[worker].removeprefix("lm1b-")
        folder = ts.fetch(repo, f"lm1b/{size}/generator.pt").parent
        ts.fetch(repo, "lm1b/tokenizer.pt")
        for filename in ("config.json", "vocab.txt", "tokenizer.json", "tokenizer_config.json"):
            path = hf_hub_download(BERT, filename, revision=BERT_REVISION,
                                   cache_dir=ts.ROOT/".cache/huggingface")
        cfg.tokenizer.pre_tokenizer.model_id = str(Path(path).parent)
    options = SimpleNamespace(kv_cache=True, resize_matmul=False, compile=False,
                              cuda_graphs=False, precision="fp32")
    runtime = Generator(cfg, folder, options, trajectory=True)
    if (runtime.eos != (101 if worker else 0) or runtime.cut_at_eos != (worker == 0)
            or runtime.model.levels[7] != 64 or len(runtime.model.levels) != 12):
        raise ValueError("Unexpected generation settings")
    runtime.initial_probabilities = runtime.initial_probabilities.cpu()
    return runtime


def trace(model, codec, eos, initial, sampling, verify=False):
    """Observe uncertainty before sampling. Later draws only supply controls."""
    prefix = torch.full_like(initial, eos)
    sample = model._sample_level
    cached = {}

    def observe(logits, temperature, top_k, top_p):
        width = logits.size(1)
        if width == 64:
            if (temperature, top_k, top_p) != (1., 0, 1.):
                raise ValueError("Expected the released sampling temperature and filters")
            cached[width] = adaptive.uncertainty(logits, temperature)
        if verify and width in model.levels[8:]:
            cached[width] = logits
        return sample(logits, temperature, top_k, top_p)

    with patch.object(model, "_sample_level", observe):
        codes, trajectory = model.generate(initial, prefix, **sampling)
    if verify:
        for level in CHECKED_LEVELS:
            index = level-1
            # Compare on the true predecessor. The experimental jump to 12
            # below deliberately uses the earlier eight-level draft instead.
            logits = level_output(model, codec, eos, trajectory[:, index-1], index)
            torch.testing.assert_close(logits, cached[model.levels[index]], atol=2e-3, rtol=2e-4)
    draft = trajectory[:, 7]
    return codes[:, :sum(model.levels[:8])], cached[64], dict(
        direct=draft, mean9=refine(model, codec, eos, draft, 8, "mean"),
        mean12=refine(model, codec, eos, draft, 11, "mean"),
        sample9=trajectory[:, 8], sample12=trajectory[:, 11])


def batch(runtime, seed, size, verify=False):
    torch.manual_seed(seed)
    initial = torch.multinomial(runtime.initial_probabilities, size, replacement=True).view(size, 1).cuda()
    codes, scores, latents = trace(runtime.model, runtime.tokenizer.vqvae, runtime.eos, initial,
                                   runtime.sampling, verify)
    rows = [dict(seed=seed, index=i, codes=c, entropy=e, margin=m)
            for i, (c, (e, m)) in enumerate(zip(codes.tolist(), scores.tolist(), strict=True))]
    for name, z in latents.items():
        tokens = runtime.pick_tokens(runtime.decoder(z)).tolist()
        for row, ids in zip(rows, tokens, strict=True):
            # Retain all 128 packed LM1B positions, including later sentences.
            row[name] = dict(ids=ids, text=runtime.decode(ids), eos=runtime.eos in ids)
    return rows


@torch.inference_mode()
def main(out, worker):
    import transformers

    out.mkdir(exist_ok=False)
    runtime = load(worker)
    batch(runtime, 40000+worker, 2, verify=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    batch(runtime, 40002+worker, adaptive.BATCH)
    seconds = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated()
    print(TASKS[worker], "warm batch seconds", seconds, "peak bytes", peak, flush=True)
    if peak > .85*torch.cuda.get_device_properties(0).total_memory:
        raise RuntimeError("Insufficient memory headroom for scoring")
    ts.save(out/"manifest.json", dict(task=TASKS[worker], worker=worker, seeds=seeds(worker),
            batch=adaptive.BATCH, hardware=torch.cuda.get_device_name(), dtype="fp32",
            config_sha256=hashlib.sha256(config_path(worker).read_bytes()).hexdigest(),
            torch=torch.__version__, transformers=transformers.__version__,
            revisions=ts.REVISIONS, bert_revision=BERT_REVISION if worker else None,
            eos=runtime.eos, cut_at_eos=runtime.cut_at_eos, checked_levels=CHECKED_LEVELS,
            peak_bytes=peak, profile_seconds=seconds))
    rows = []
    for seed in seeds(worker):
        rows.extend(batch(runtime, seed, adaptive.BATCH))
        if len(rows) % 512 == 0:
            print(worker, "paired drafts", len(rows), flush=True)
    del runtime
    reference = ts.load_transformer("openai-community/gpt2", "cuda")
    for name in BRANCHES:
        ts.score_rows([r[name] for r in rows], "cuda", reference)
        print(worker, name, "scored", flush=True)
    ts.save(out/"pairs.json", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
