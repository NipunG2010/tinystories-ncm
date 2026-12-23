"""Score the two saved gain-study branches once each, without generating text."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import torch
from huggingface_hub import snapshot_download

import tinystories as ts
from evaluation.gen_ppl import generation_perplexity


MODEL = "EleutherAI/pythia-410m"
REVISION = "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"
BRANCHES = ("direct", "mean12")


def load(device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = snapshot_download(MODEL, revision=REVISION, cache_dir=ts.ROOT/".cache/huggingface",
                               allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json",
                                               "special_tokens_map.json", "model.safetensors"])
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                                 dtype=torch.float32).to(device).eval()
    model.config.use_cache = False
    return model, tokenizer


def held_out(archive, worker, branch):
    meta = json.loads(archive.read("manifest.json"))
    start = (51000, 52000)[worker]
    if (meta["worker"] != worker or not meta["gain"] or meta["batch"] != 16 or
            meta["calibration"] != 80 or meta["seeds"] != list(range(start, start+600))):
        raise ValueError("Expected the gain-study split")
    raw = archive.read(branch+".json")
    rows = json.loads(raw)["rows"]
    if [(p["seed"], p["index"]) for p in rows] != [(s, i) for s in meta["seeds"] for i in range(16)]:
        raise ValueError("Missing or reordered gain-study rows")
    return hashlib.sha256(raw).hexdigest(), [p["text"].strip() for p in rows[80*16:]]


@torch.inference_mode()
def score(model, tokenizer, texts):
    limit = model.config.max_position_embeddings
    result = generation_perplexity(model, tokenizer, [""]*len(texts), texts, batch_size=16,
                                   score_only_generated=False, max_length=limit)
    if (not torch.isfinite(result.nll_sum).all() or result.token_count.min() < 1 or
            result.token_count.max() >= limit-1):
        raise ValueError("Unscoreable or potentially truncated passage")
    return dict(nll=result.nll_sum.tolist(), scored_tokens=result.token_count.tolist())


def score_policies(groups, cut, worker, *, device="cuda"):
    """Score each distinct held-out text once, including all possible fixed controls."""
    model, tokenizer = load(device)
    start = time.perf_counter()
    scores = {}
    for name, data in groups.items():
        texts = dict.fromkeys(p["text"].strip() for p in data["rows"][cut:])
        fresh = [text for text in texts if text not in scores]
        if fresh:
            result = score(model, tokenizer, fresh)
            scores.update(zip(fresh, zip(result["nll"], result["scored_tokens"], strict=True), strict=True))
        print(worker, name, "new Pythia scores", len(fresh), flush=True)
    return dict(worker=worker, model=MODEL, revision=REVISION, dtype=str(model.dtype),
                seconds=time.perf_counter()-start,
                scores={hashlib.sha256(text.encode()).hexdigest(): pair for text, pair in scores.items()})


def main(out, worker, inputs):
    import transformers

    archive_path, = inputs.rglob(f"worker{worker}.zip")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out.mkdir(exist_ok=False)
    model, tokenizer = load(device)
    report = dict(worker=worker, model=MODEL, revision=REVISION, torch=torch.__version__,
                  transformers=transformers.__version__, dtype=str(model.dtype),
                  hardware=torch.cuda.get_device_name() if device == "cuda" else "CPU")
    with zipfile.ZipFile(archive_path) as archive:
        for branch in BRANCHES:
            digest, texts = held_out(archive, worker, branch)
            start = time.perf_counter()
            report[branch] = dict(sha256=digest, **score(model, tokenizer, texts),
                                  seconds=time.perf_counter()-start)
            print(worker, branch, len(texts), report[branch]["seconds"], flush=True)
    ts.save(out/"scores.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("inputs", type=Path)
    main(**vars(parser.parse_args()))
