"""CPU paired TinyStories decoder experiment with fresh seeds."""
import argparse
import json
from statistics import median
from types import SimpleNamespace
import time

import numpy as np
import torch

from check_tinystories import ts
from analyze_repeats import counts
from omegaconf import OmegaConf
from tokenization.bpe_tokenizer import BPETokenizer
import context_decode
import gain
import transfer_timing as timing


ROOT = ts.ROOT / "results/tinystories/reader-decoder"
SEEDS = {"dev": range(821000, 821004), "test": range(822000, 822016),
         "pilot": range(823000, 823006)}
TRAIN = ts.ROOT / ".cache/story-train-16MiB.bin"
WEIGHT = 1.


def full_splits():
    return {f"full/{s}": range(s, s+20) for s in range(824000, 825000, 20)}


def full():
    (ROOT/"full").mkdir(exist_ok=True, parents=True)
    missing = {name: seeds for name, seeds in full_splits().items() if not (ROOT/f"{name}.npz").exists()}
    if missing:
        generate(missing)


@torch.inference_mode()
def generate(splits=SEEDS):
    """Log top candidates only. Both decoders get identical logits, routes and contexts."""
    torch.set_num_threads(3)
    _, model, codec, bpe, _ = ts.load_hierarchy("cpu", 1., 1.)
    runtime = SimpleNamespace(model=model, eos=bpe.eos_token_id, sampling=dict(
        temperature=1., top_k=0, top_p=1., use_kv_cache=True, return_latent=True))
    predictor = gain.Predictor(torch.from_numpy(timing.reader_params()))
    assert runtime.eos == 0 and len(bpe.vocab) == 8192
    ROOT.mkdir(parents=True, exist_ok=True)
    for split, seeds in splits.items():
        target = ROOT / f"{split}.npz"
        if target.exists():
            raise FileExistsError(target)
        scores, choices, selected, drafts = [], [], [], []
        start = time.perf_counter()
        for seed in seeds:
            torch.manual_seed(seed)
            codes, z, entropy = timing.draft(runtime, model.draw_initial(16), 8, "entropy")
            drafts.append(timing.draft_hash(codes))
            order = predictor(z, entropy).argsort(descending=True, stable=True)[:8]
            updated = timing.refine(model, codec, runtime.eos, z[order], 11, "mean")
            z[order] = updated
            selected.append(torch.zeros(16, dtype=torch.bool).scatter_(0, order, True))
            values, ids = [], []
            for chunk in z.split(4):
                logits = codec.decoder(chunk)
                v, i = logits.topk(8, dim=-1)
                assert torch.isfinite(v).all() and torch.equal(i[..., 0], logits.argmax(-1))
                values.append(v)
                ids.append(i)
            scores.append(torch.cat(values))
            choices.append(torch.cat(ids))
            print(split, seed, round(time.perf_counter()-start, 2), flush=True)
        with target.open("xb") as f:
            np.savez(f, logits=torch.cat(scores).numpy(), ids=torch.cat(choices).numpy(),
                     selected=torch.cat(selected).numpy(), drafts=drafts, seeds=list(seeds))


def tokenizer():
    cfg = OmegaConf.load(ts.CONFIG)
    paths = ts.hierarchy_files(cfg)
    spec = cfg.tokenizer.pre_tokenizer
    spec.vocab_file_path = str(paths["bpe_vocab"])
    spec.merges_file_path = str(paths["bpe_merges"])
    return BPETokenizer.from_config(spec)


def objective(values, ids, output, table):
    match = ids.eq(output[..., None])
    assert match.sum(-1).eq(1).all()
    unary = values[match].reshape_as(output)
    edges = table[output[:, :-1], output[:, 1:]].float()
    return unary.double().sum(1) + WEIGHT*edges.sum(1)/24


@torch.inference_mode()
def texts(split, table, *, seeds=None, bpe=None):
    if seeds is None:
        seeds = SEEDS[split]
    with np.load(ROOT/f"{split}.npz", allow_pickle=False) as data:
        assert data["seeds"].tolist() == list(seeds)
        n = 16*len(seeds)
        route = data["selected"]
        assert route.dtype == bool and route.shape == (n,) and (route.reshape(-1, 16).sum(1) == 8).all()
        v, i = map(torch.from_numpy, (data["logits"], data["ids"]))
        assert v.shape == i.shape == (n, 128, 8) and torch.isfinite(v).all()
        assert (v[..., :-1] >= v[..., 1:]).all() and i.min() >= 0 and i.max() < 8192
        drafts = data["drafts"].tolist()
    a = i[..., 0]
    b = context_decode.choose(v, i, table, WEIGHT)
    assert torch.equal(a, context_decode.choose(v, i, table, 0))
    assert torch.equal(a.le(1), b.le(1)) and torch.equal(a.eq(0), b.eq(0))
    assert not ((a.eq(0).cumsum(1) > 0) & (a != b)).any()
    assert (objective(v, i, b, table) >= objective(v, i, a, table)-1e-5).all()
    if bpe is None:
        bpe = tokenizer()
    groups = [[ts.decoded(row, bpe) for row in matrix.tolist()] for matrix in (a, b)]
    return groups, route, drafts, (a != b).sum(1).numpy()


@torch.inference_mode()
def benchmark(table):
    # Include top-k search over a full-size vocabulary tensor. Exclude the NCM.
    logits = torch.randn(4, 128, 8192, generator=torch.Generator().manual_seed(822017))
    samples = {0: [], WEIGHT: []}
    for k in range(12):
        for w in ([0, WEIGHT] if k % 2 else [WEIGHT, 0]):
            start = time.perf_counter()
            output = context_decode.decode(logits, table, w)
            seconds = time.perf_counter() - start
            if k >= 2:
                samples[w].append(1000*seconds)
            if not w:
                assert torch.equal(output, logits.argmax(-1))
            else:
                assert torch.equal(output, context_decode.choose(*logits.topk(8, dim=-1), table, w))
    return [median(v) for v in samples.values()]


def evaluate():
    torch.set_num_threads(3)
    table = context_decode.fit(TRAIN)
    timing_ms = benchmark(table)
    groups, route, drafts, changes = texts("test", table)
    assert len(set(drafts)) == 16
    del table
    print("Decoder median ms for four rows", timing_ms, "Scoring GPT-2", flush=True)
    ref = ts.load_transformer("openai-community/gpt2", "cpu")
    unique = {p["text"]: p.copy() for rows in groups for p in rows}
    rows = list(unique.values())
    for j in range(0, len(rows), 32):
        ts.score_rows(rows[j:j+32], "cpu", ref)
        print("Scored", min(j+32, len(rows)), "of", len(rows), flush=True)
    groups = [[unique[p["text"]] for p in rows] for rows in groups]
    assert all(p["scored_tokens"] > 0 for rows in groups for p in rows)
    common = [j for j,pair in enumerate(zip(*groups, strict=True)) if min(p["words"] for p in pair) >= 80]
    report = dict(decoder_ms_4=timing_ms, train_sha256=context_decode.TRAIN_SHA256,
                  weight=WEIGHT, test_seeds=list(SEEDS["test"]), passages=len(route),
                  changed_tokens=int(changes.sum()), changed_passages=int((changes > 0).sum()),
                  common80=len(common), selector=timing.READER_FIT)
    losses = []
    for name, rows in zip(("original", "context"), groups):
        triples = []
        for j in common:
            words = ts.words_in(rows[j]["text"])[:80]
            triples.extend(zip(words, words[1:], words[2:]))
        repeats = np.array([counts(p["text"])[1] for p in rows])
        loss = np.array([p["nll"]/p["scored_tokens"] for p in rows])
        losses.append(loss)
        report[name] = dict(gpt2=float(loss.mean()), space_repeats=int(repeats.sum()),
                            affected=int((repeats > 0).sum()), distinct3_80=len(set(triples))/len(triples),
                            words=sum(p["words"] for p in rows), eos=sum(p["eos"] for p in rows))
    delta = losses[0] - losses[1]
    batches = delta.reshape(-1, 16).mean(1)
    draws = np.random.default_rng(822016).choice(batches, (10000, len(batches))).mean(1)
    report.update(gpt2_reduction=float(delta.mean()), ci95=np.quantile(draws, [.025, .975]).tolist(),
                  improved=int((delta > 0).sum()), worsened=int((delta < 0).sum()),
                  refined_gain=float(delta[route].mean()), direct_gain=float(delta[~route].mean()))
    ts.save(ROOT/"scores.json", groups)
    ts.save(ROOT/"analysis.json", report)
    print(json.dumps(report, indent=2))


@torch.inference_mode()
def check(split="test", seeds=SEEDS["test"]):
    """Replay the first batch through the actual routing path, without cached logits."""
    torch.set_num_threads(3)
    table = context_decode.fit(TRAIN)
    _, model, codec, bpe, _ = ts.load_hierarchy("cpu", 1., 1.)
    runtime = SimpleNamespace(model=model, eos=bpe.eos_token_id,
                              tokenizer=SimpleNamespace(vqvae=codec), decoder=codec.decoder,
                              sampling=dict(temperature=1., top_k=0, top_p=1.,
                                            use_kv_cache=True, return_latent=True))
    predictor = gain.Predictor(torch.from_numpy(timing.reader_params()))
    runtime.pick_tokens = lambda logits: context_decode.decode(logits, table, WEIGHT)
    torch.manual_seed(seeds[0])
    ids, codes, order, _ = timing.generate(runtime, model.draw_initial(16), "gain12_8", predictor)
    with np.load(ROOT/f"{split}.npz", allow_pickle=False) as data:
        assert data["seeds"].tolist() == list(seeds)
        assert timing.draft_hash(codes) == data["drafts"][0]
        assert set(order.tolist()) == set(np.flatnonzero(data["selected"][:16]))
        expected = context_decode.choose(torch.from_numpy(data["logits"][:16]),
                                         torch.from_numpy(data["ids"][:16]), table, WEIGHT)
        assert torch.equal(expected, ids)
    print("Live decoder and cached comparison agree on all 2,048 positions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["generate", "evaluate", "check", "full"])
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    {"generate": generate, "evaluate": evaluate, "check": check, "full": full}[parser.parse_args().step]()
