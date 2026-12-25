"""XSum development study with the released NCM decoder and source-only inputs."""
import argparse
import hashlib
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
from rouge_score.rouge_scorer import RougeScorer
import torch

import tinystories as ts
from utils.generation import Generator


CONFIG = ts.CONFIG.with_name("xsum.yaml")
PREFIX, LENGTH, PAD, EOS = 512, 48, 50257, 50256
DEPTHS = (6, 7, 8, 9)
DIGESTS = {
    "passages.pickle": "39b820f0a71ddd6ad178b2700eeae6d035729053b1b2f115d3a92810c6ebf4f8",
    "reference_summaries.pickle": "db624e065b6685dfea25db9106752e837f06f26b799763593759efd150fe554a",
    "generator.pt": "f152f390253de886e46303654f01b9e7a2586e609ba3d6b5e86d5969903b1fd4",
    "tokenizer.pt": "1f806ddaf8e023d1933e95efeabcaaf99f795576c0a05045f1a0f9389ab34fa7",
}


def artifact(name):
    repo = "ncm-datasets" if name.endswith(".pickle") else "ncm-checkpoints"
    path = ts.fetch(f"hazyresearch/{repo}", "xsum/"+name)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGESTS[name]:
            raise ValueError(f"Unexpected XSum file {name}")
    return path


class ListsOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("Expected lists of integers or strings only")


def corpus():
    """Drop the 48 target positions before constructing any model inputs."""
    with artifact("passages.pickle").open("rb") as f:
        items = ListsOnly(f).load()
    with artifact("reference_summaries.pickle").open("rb") as f:
        refs = ListsOnly(f).load()
    if len(items) != 11334 or len(items) != len(refs):
        raise ValueError("Unexpected released XSum test split")
    sources = np.empty((len(items), PREFIX), dtype=np.int64)
    keep, seen, targets = [], set(), set()
    for i, (item, ref) in enumerate(zip(items, refs, strict=True)):
        if len(item) != PREFIX+LENGTH or not isinstance(ref, str) or not ref.strip():
            raise ValueError(f"Malformed XSum row {i}")
        src = item[:PREFIX]
        if min(src) < 0 or max(src) > PAD or (PAD in src and any(t != PAD for t in src[src.index(PAD):])):
            raise ValueError(f"Invalid source or padding at {i}")
        sources[i] = src
        key = sources[i].tobytes()
        target = " ".join(ref.casefold().split())
        if min(src) >= EOS or key in seen or target in targets:
            continue
        keep.append(i)
        seen.add(key)
        targets.add(target)
    ids = np.random.default_rng(20261225).permutation(keep)
    if len(ids) < 11168:
        raise ValueError("Insufficient distinct articles")
    parts = np.split(ids, [128, 4224, 5120, 11168])
    return sources, refs, dict(zip(("dev", "fit", "calibration", "test", "unused"), parts, strict=True))


def load(device):
    cfg = OmegaConf.load(CONFIG)
    folder = artifact("generator.pt").parent
    if artifact("tokenizer.pt").parent != folder:
        raise ValueError("Checkpoint directory mismatch")
    for name in ("config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json"):
        path = ts.fetch("openai-community/gpt2", name)
    cfg.tokenizer.pre_tokenizer.model_id = str(path.parent)
    options = SimpleNamespace(kv_cache=True, resize_matmul=False, compile=False,
                              cuda_graphs=False, precision="fp32")
    runtime = Generator(cfg, folder, options, device=device)
    if ((runtime.eos, runtime.pad, runtime.model.prefix_len) != (EOS, PAD, PREFIX)
            or not runtime.sampling["soft_decisions"] or len(runtime.model.levels) != 9
            or runtime.model.levels[-1] != LENGTH):
        raise ValueError("Unexpected XSum inference settings")
    return runtime


@torch.inference_mode()
def development(batch=4):
    sources, refs, parts = corpus()
    runtime = load("cpu")
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    ids = parts["dev"]
    if batch < 1 or len(ids) % batch:
        raise ValueError("Expected complete development batches")
    scores = {k: [] for k in DEPTHS}
    identical = {k: 0 for k in DEPTHS}
    for i in range(0, len(ids), batch):
        idx = ids[i:i+batch]
        prefix = torch.from_numpy(sources[idx])
        codes, path = runtime.model.generate(None, prefix, **dict(runtime.sampling, return_trajectory=True))
        full = runtime.pick_tokens(runtime.decoder(path[:, -1]))
        if i == 0:
            # Compare to the normal no-trajectory decoder and independent early exits.
            torch.testing.assert_close(full, runtime.generate_tokens(prefix), rtol=0, atol=0)
            for k in DEPTHS[:-1]:
                short, latent = runtime.model.generate(None, prefix, max_levels=k, **runtime.sampling)
                torch.testing.assert_close(short, codes[:, :sum(runtime.model.levels[:k])], rtol=0, atol=0)
                torch.testing.assert_close(latent, path[:, k-1], rtol=0, atol=0)
        final = [runtime.decode(x) for x in full.tolist()]
        for k in DEPTHS:
            decoded = final if k == DEPTHS[-1] else [
                runtime.decode(x) for x in runtime.pick_tokens(runtime.decoder(path[:, k-1])).tolist()]
            for j, hypothesis, text in zip(idx, decoded, final, strict=True):
                r = scorer.score(refs[j], hypothesis)
                scores[k].append([r[m].fmeasure for m in ("rouge1", "rouge2", "rougeL")]
                                 + [len(hypothesis.split())])
                identical[k] += int(hypothesis == text)
        if i == 0 or (i+batch) % 32 == 0:
            print("Verified development summaries", i+batch, flush=True)
    summary = {}
    for k, rows in scores.items():
        r1, r2, rl, words = np.mean(rows, axis=0)
        delta = np.array(scores[9])[:, 2]-np.array(rows)[:, 2]
        summary[k] = dict(rouge1=r1, rouge2=r2, rougeL=rl, words=words, identical=identical[k],
                          improved=int((delta > 0).sum()), worsened=int((delta < 0).sum()),
                          tied=int((delta == 0).sum()))
    return dict(device="cpu", dtype="fp32", batch=batch, verified_exits=batch,
                split_sizes={k: len(v) for k, v in parts.items()},
                split_sha256={k: hashlib.sha256(v.astype("<i8").tobytes()).hexdigest() for k, v in parts.items()},
                depths=summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20261225)
    result = development()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ts.save(args.out, result)
    print(result)
