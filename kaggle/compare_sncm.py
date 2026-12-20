"""Compare the published K=6 TinyStories SNCM and our frozen editor on the same T4s."""
import hashlib
from pathlib import Path
import sys
import tarfile
import tempfile

import torch
from huggingface_hub import hf_hub_download

import tinystories as ts
from coupling import load_conditioned
from residual import benchmark_cases
from verify_edits import EDITOR_SHA256, load_editor, prepare, prepare_recipe

REPO = "skal65535/ncm-omp-xsum"
REVISION = "0b83cc42c129b6b016db8352f2847fcfe471a370"
HASHES = {
    "train_bundle.tar.gz": "2f3ed12cb8a9128328a121e285a63a4317a17f7dac4593d7ae2e0d29a6db6d30",
    "stage1_ts_omp_k6_s4.pt": "c252186d4b41fef7541a3b30eaeadb4af594d6ccb2c294423c764979eb121848",
    "stage2_ts_omp_k6_s4.pt": "98b12973e09024dd8e29588d8d3f7968c5b9d1ce20d05249934f1cabffd3d6e2",
}
CASES = [(12, "plain"), (6, "sncm"), (9, "early-edit2"), (6, "sncm-full"),
         (8, "early-edit2"), (6, "sncm-edit2"), (9, "direct-edit2")]


def seeds(worker):
    if worker not in (0, 1):
        raise ValueError("Expected two workers")
    return list(range(7000 + worker*64, 7064 + worker*64))


def verified(name):
    path = Path(hf_hub_download(REPO, "ts_omp_showcase/" + name, revision=REVISION,
                                cache_dir=ts.ROOT / ".cache/huggingface"))
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != HASHES[name]:
            raise ValueError(f"Unexpected SNCM file {name}")
    return path


def load_sncm(device):
    """Use the authors' distribution without shadowing our depth-aware Stanford runtime."""
    from utils.registry import vector_quantizers

    with tempfile.TemporaryDirectory() as folder, tarfile.open(verified("train_bundle.tar.gz")) as bundle:
        # Only read the pinned inference sources. Exclude training-only dependencies,
        # cached bytecode and the fork's incompatible NextConceptTransformer.
        root = Path(folder)
        (root/"scripts").mkdir()
        (root/"scripts/__init__.py").touch()
        for src in ("models/quant.py", "tokenization/cholesky_omp.py", "scripts/train_xsum_omp_s2.py",
                    "scripts/train_tinystories_large.py", "scripts/train_tinystories_omp_showcase.py"):
            code = bundle.extractfile(src).read().decode("utf8")
            code = code.replace("import pyarrow.parquet as pq", "").replace("from rouge_score import rouge_scorer", "")
            code = code.replace("from tokenization.cholesky_omp import", "from cholesky_omp import")
            if src.endswith("showcase.py"):
                # T4s do not support BF16. Use the same FP16 autocast as the other models.
                code = code.replace("dtype=torch.bfloat16", "dtype=torch.float16")
                code = code.replace("weights_only=False", "weights_only=True")
                # Let the common timer handle the transfer, including after any edits.
                code = code.replace("argmax(-1).cpu()", "argmax(-1)")
                # A captured sampler uses PyTorch's default CUDA generator. It
                # advances on replay and is reseeded by the common benchmark.
                rng = "g_rng = torch.Generator(device=gen_dev).manual_seed(int(seed))"
                if code.count(rng) != 1:
                    raise ValueError("Unexpected SNCM sampler")
                code = code.replace(rng, "g_rng = None if seed is None else " + rng.split(" = ")[1])
            dest = {"models/quant.py": "sncm_quant.py", "tokenization/cholesky_omp.py": "cholesky_omp.py"}
            (root/dest.get(src, src)).write_text(code, encoding="utf8")
        sys.path.insert(0, folder)
        try:
            from scripts import train_tinystories_omp_showcase as sncm
            vector_quantizers["hybrid_multiscale_quantizer"] = "sncm_quant.HybridMultiscaleQuantizer"
            codec, _ = sncm.load_ts_omp_stage1(verified("stage1_ts_omp_k6_s4.pt"), device)
            gen, meta = sncm.load_ts_omp_stage2(verified("stage2_ts_omp_k6_s4.pt"), device)
        finally:
            sys.path.remove(folder)
    if meta["steps"] != 7500 or list(gen.levels) != [1, 8, 20, 40, 76, 128] or gen.sparsity != 4:
        raise ValueError("Expected the released TinyStories showcase model")
    dictionaries = sncm.get_normalized_dicts(codec.vq)
    info = dict(depth=6, levels=list(gen.levels), steps=meta["steps"], sparsity=4,
                temperatures=[.85]*6, tail_temperature=0., coherence_thresh=.60,
                repository=REPO, revision=REVISION, sha256=HASHES,
                generator_parameters=sum(p.numel() for p in gen.parameters()),
                codec_parameters=sum(p.numel() for p in codec.parameters()))

    def generate(size, top_p, *, default_rng=False):
        # ts.benchmark sets a new seed for every batch. SNCM uses a private RNG.
        return sncm.generate_ts_omp_batch(gen, codec, dictionaries, size, torch.device(device),
                                          seed=None if default_rng else torch.initial_seed(), top_p=top_p)
    return generate, info


def comparison(components, coupler, editor, sparse, depth, mode):
    if depth == 8 or mode == "direct-edit2":
        return prepare_recipe(components, coupler, editor, depth, "early", .5, 2,
                              refinements=0 if mode == "direct-edit2" else 1)
    if depth != 6:
        return prepare(components, coupler, editor, depth, mode)
    sample, info = sparse
    passes = 2 if mode == "sncm-edit2" else 0
    top_p = 1. if mode == "sncm-full" else .9

    def generate(size):
        ids = sample(size, top_p)
        for _ in range(passes):
            ids, _ = editor.edit(ids, .60)
        return ids

    return generate, dict(info, top_p=top_p, edit_passes=passes, editor_threshold=.60 if passes else None,
                          editor_sha256=EDITOR_SHA256 if passes else None)


def main(out, worker):
    out.mkdir(exist_ok=False)
    components = ts.load_hierarchy("cuda", .5, 1.)
    _, model, codec, bpe, _ = components
    if (bpe.eos_token_id, bpe.pad_token_id) != (0, 1):
        raise ValueError("SNCM requires the official TinyStories BPE")
    root = Path("/kaggle/input")
    checkpoint, = root.rglob("coupling-v2-worker1.pt")
    coupler = load_conditioned(model, codec, checkpoint)
    editor = load_editor(root, bpe, "cuda")
    sparse = load_sncm("cuda")

    def build(depth, mode):
        return comparison(components, coupler, editor, sparse, depth, mode)

    # Measure single-request latency separately from sustained batch-16 throughput.
    for depth, mode in (reversed(CASES) if worker else CASES):
        generate, _ = build(depth, mode)
        with torch.autocast("cuda"):
            _, times = ts.benchmark(generate, bpe, [s+1000 for s in seeds(worker)[:32]], 1, 1, "cuda")
        ts.save(out/f"latency-{depth}-{mode}.json", times)
    benchmark_cases(out, worker, seeds(worker), bpe, CASES, build)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
