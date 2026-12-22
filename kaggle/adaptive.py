"""Measure whether uncertainty predicts the benefit of one final mean pass."""
import hashlib
from pathlib import Path
import sys

import torch

import tinystories as ts
from refinement import refine


BATCH = 16
DEPTH = 8
BRANCHES = ("direct", "refined")


def seeds(worker):
    if worker not in (0, 1):
        raise ValueError("Expected development or confirmation worker")
    start = 25000 + worker*128
    return list(range(start, start+128))


def entropy(logp):
    return -(logp.exp()*logp).sum(-1).mean(-1)


def margin(logp):
    first, second = logp.topk(2, dim=-1).values.unbind(-1)
    return (second-first).mean(-1)


def uncertainty(logits, temperature):
    """Higher scores mean less confidence. No reference or sampled code is used."""
    logp = (logits.float()/temperature).log_softmax(-1)
    return torch.stack((entropy(logp), margin(logp)), dim=1)


def prepare(parts, coupler, editor, fold):
    import replay

    sample, model, codec, bpe, _ = parts
    _, _, _, cfg = replay.recipe(parts, coupler, editor, None, DEPTH,
                                 replay.calibration.DIRECT, BATCH, fold)
    if model.levels[DEPTH-1] != 64 or len(model.levels) != 12:
        raise ValueError("Expected the eight-level TinyStories draft")
    sampler = model.pair_sampler

    def decode(z):
        ids = codec.decoder(z).argmax(-1)
        for _ in range(cfg["edit_passes"]):
            ids, _ = editor.edit(ids, cfg["editor_threshold"])
        return fold(ids)

    def pair(size):
        codes = [model.draw_initial(size)]
        scores = []

        def observe(net, logits, temp, top_k, top_p):
            if logits.size(1) == 64:
                if top_k or top_p != 1.:
                    raise ValueError("Uncertainty assumes untruncated sampling")
                scores.append(uncertainty(logits, temp))
            ids = sampler(net, logits, temp, top_k, top_p)
            codes.append(ids)
            return ids

        model.pair_sampler = observe
        try:
            z = sample(size, DEPTH, initial=codes[0])
        finally:
            model.pair_sampler = sampler
        if [c.size(1) for c in codes] != list(model.levels[:DEPTH]) or len(scores) != 1:
            raise RuntimeError("Incomplete draft trace")
        direct = decode(z)
        refined = decode(refine(model, codec, bpe.eos_token_id, z, 11, "mean"))
        return torch.cat(codes, dim=1), scores[0], direct, refined

    cfg["final_pass"] = dict(direct="plain", refined="mean")
    return pair, cfg


@torch.inference_mode()
def main(out, worker):
    import replay
    import transformers

    batch_seeds = seeds(worker)
    out.mkdir(exist_ok=False)
    root = Path("/kaggle/input")
    checkpoint, = root.rglob("coupling-v2-worker1.pt")
    parts = ts.load_hierarchy("cuda", .5, 1.)
    _, model, codec, bpe, _ = parts
    coupler = replay.load_conditioned(model, codec, checkpoint)
    editor = replay.load_editor(root, bpe, "cuda")
    pair, settings = prepare(parts, coupler, editor, replay.duplicate_filter(bpe, "cuda"))
    ts.save(out/"manifest.json", dict(worker=worker, seeds=batch_seeds, batch=BATCH,
            split=("development", "confirmation")[worker], settings=settings,
            config_sha256=hashlib.sha256(ts.CONFIG.read_bytes()).hexdigest(),
            revisions=ts.REVISIONS, hardware=torch.cuda.get_device_name(), dtype="amp",
            torch=torch.__version__, transformers=transformers.__version__))
    rows = []
    for seed in batch_seeds:
        torch.manual_seed(seed)
        with torch.autocast("cuda"):
            outputs = pair(BATCH)
        for i, (codes, scores, direct, refined) in enumerate(zip(*(v.tolist() for v in outputs), strict=True)):
            rows.append(dict(seed=seed, index=i, codes=codes, entropy=scores[0], margin=scores[1],
                             direct=ts.decoded(direct, bpe), refined=ts.decoded(refined, bpe)))
        if len(rows) % 512 == 0:
            print(worker, "paired drafts", len(rows), flush=True)
    reference = ts.load_transformer("openai-community/gpt2", "cuda")
    for branch in BRANCHES:
        passages = [row[branch] for row in rows]
        ts.score_rows(passages, "cuda", reference)
        print(worker, branch, "scored", len(passages), flush=True)
    ts.save(out/"pairs.json", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
