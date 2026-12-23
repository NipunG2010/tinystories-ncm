"""Separate TinyStories reconstruction errors from errors in sampled concepts."""
import numpy as np
import torch

from check_tinystories import ts
from analyze_repeats import counts
from refinement import refine
from semantics import validation_records


@torch.inference_mode()
def check():
    torch.set_num_threads(3)
    sample, model, codec, bpe, _ = ts.load_hierarchy("cpu", 1., 1.)
    windows = [validation_records(bpe, worker, count=64)[1] for worker in (0, 1)]
    assert len(np.unique(np.concatenate(windows), axis=0)) == 128
    calibration, test = map(torch.from_numpy, windows)

    def reconstruct(tokens):
        _, latents = codec.vq.z_to_idx(codec.encode_z(tokens), return_zhats=True)
        draft = latents[7]
        mean = refine(model, codec, bpe.eos_token_id, draft, 11, "mean")
        return draft, mean, latents[-1]

    # Does skipping three levels just make the final update too small?
    # Fit a single least-squares step toward the full reconstruction on separate rows.
    dot = norm = 0.
    for tokens in calibration.split(8):
        draft, mean, full = reconstruct(tokens)
        update = (mean-draft).double()
        dot += (update*(full-draft)).sum().item()
        norm += update.square().sum().item()
    scale = dot/norm
    assert np.isfinite(scale)
    print("Calibration scale", scale, flush=True)
    predictions = {name: [] for name in ("direct", "mean12", "scaled", "full")}
    for tokens in test.split(8):
        draft, mean, full = reconstruct(tokens)
        for name, z in zip(predictions, (draft, mean, torch.lerp(draft, mean, scale), full), strict=True):
            logits = codec.decoder(z)
            assert torch.isfinite(logits).all()
            predictions[name].append(logits.argmax(-1))

    def spaces(ids):
        return sum(counts(ts.decoded(row, bpe)["text"])[1] for row in ids.tolist())

    report = dict(calibration=len(calibration), test=len(test), positions=test.numel(),
                  scale=scale, source_repeats=spaces(test), revisions=ts.REVISIONS, results={})
    direct_errors = torch.cat(predictions["direct"]).ne(test)
    for name, batches in predictions.items():
        ids = torch.cat(batches)
        wrong = ids.ne(test)
        report["results"][name] = dict(errors=int(wrong.sum()), space_repeats=spaces(ids),
                                       corrected=int((direct_errors & ~wrong).sum()),
                                       introduced=int((~direct_errors & wrong).sum()),
                                       with_eos=int(ids.eq(bpe.eos_token_id).any(1).sum()))
        print(name, report["results"][name], flush=True)
    out = ts.ROOT/"results/tinystories/codec-cpu"
    out.mkdir(parents=True, exist_ok=True)
    ts.save(out/"reconstruction.json", report)

    # Keep the same scale on unconditioned drafts. Compare every row to avoid
    # confounding refinement strength with which selector requested the pass.
    seeds = list(range(612100, 612108))
    groups = {"mean12": [], "scaled": []}
    for seed in seeds:
        torch.manual_seed(seed)
        draft = sample(8, 8)
        mean = refine(model, codec, bpe.eos_token_id, draft, 11, "mean")
        for name, z in (("mean12", mean), ("scaled", torch.lerp(draft, mean, scale))):
            ids = codec.decoder(z).argmax(-1).tolist()
            groups[name].extend(ts.decoded(row, bpe) for row in ids)
    reference = ts.load_transformer("openai-community/gpt2", "cpu")
    generated = dict(scale=scale, seeds=seeds, batch=8, revisions=ts.REVISIONS)
    losses = {}
    for name, rows in groups.items():
        ts.score_rows(rows, "cpu", reference)
        assert all(p["scored_tokens"] > 0 for p in rows)
        losses[name] = np.array([p["nll"]/p["scored_tokens"] for p in rows])
        generated[name] = dict(loss=float(losses[name].mean()), words=sum(p["words"] for p in rows),
                               space_repeats=sum(counts(p["text"])[1] for p in rows))
    delta = losses["mean12"] - losses["scaled"]
    batches = delta.reshape(len(seeds), 8).mean(1)
    draws = np.random.default_rng(612108).choice(batches, (10000, len(seeds)))
    generated.update(gain=float(delta.mean()), improved=int((delta > 0).sum()),
                     worsened=int((delta < 0).sum()), interval=np.quantile(draws.mean(1), [.025, .975]).tolist())
    print(generated)
    ts.save(out/"generation.json", generated)


if __name__ == "__main__":
    check()
