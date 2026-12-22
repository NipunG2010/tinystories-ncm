"""Measure the TinyStories codec, stochastic suffix and full-resolution refinement."""
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import tinystories as ts


def level_output(model, codec, eos, z, index):
    """Apply one absolute level to a full-size latent, without changing z.

    Both released models use one unpadded prefix, RoPE and block-diagonal
    attention. Thus no previous level's K/V is required for a new pass.
    """
    if (model.prefix_len != 1 or eos == model.prefix_pad_id or
            model.config.attn_pattern != "block_diagonal" or not model.raw_token_prefix
            or not model.use_rope or not model.config.use_level_encoding
            or model.use_ctx_encoder or model.contextual_prefix
            or not 1 <= index < len(model.levels)):
        raise ValueError("Expected a noninitial level with an unconditional prefix")
    prefix = torch.full((len(z), 1), eos, device=z.device)
    prefix_emb = model.transformer.wte(codec.encoder.wte(prefix))
    width = model.levels[index]
    x = z if width == z.size(1) else F.interpolate(
        z.transpose(1, 2), size=width, mode="area").transpose(1, 2)
    # The LM1B level-zero query occupies slot zero even with a supplied initial code.
    head = index - model._lvl_first
    if model.use_post_upsample_conv:
        x = model._apply_post_upsample_conv_single(x, head)
    h = model.transformer.wte(x) + model.transformer.wle.weight[head]
    return model._decode_level_logits(h, prefix_emb, index - 1, hidx=head)


def refine(model, codec, eos, z, index, choice):
    logits = level_output(model, codec, eos, z, index)
    if choice == "mean":
        q = model._soft_code_embedding(logits, index, 1.)
    elif choice == "sample":
        ids = model._sample_level(logits, 1., 0, 1.)
        q = codec.vq.embeddings[index](ids)
    elif choice == "greedy":
        q = codec.vq.embeddings[index](logits.argmax(-1))
    else:
        raise ValueError(choice)
    return codec.vq.get_next_autoregressive_input(index, z.clone(), q)[0]


@torch.inference_mode()
def diagnose(sample, model, codec, eos, device, seed, count=192):
    """Compare real code reconstructions with two independent suffixes per draft."""
    path = ts.fetch("hazyresearch/ncm-datasets", "tinystories/valid_bpe_8192.bin")
    stream = np.memmap(path, mode="r", dtype="<u2")
    ends = np.flatnonzero(stream == eos)
    starts = np.r_[0, ends[:-1] + 1]
    starts = np.random.default_rng(seed).choice(starts[ends - starts >= ts.LENGTH],
                                                count, replace=False)
    real = torch.tensor(np.stack([stream[i:i+ts.LENGTH] for i in starts]).astype("int64"),
                        device=device)
    rows = []
    torch.manual_seed(seed)
    for tokens in real.split(16):
        _, zs = codec.vq.z_to_idx(codec.encode_z(tokens), return_zhats=True)
        traj = sample(len(tokens), 12, True)
        draft = traj[:, 9]
        other11 = refine(model, codec, eos, draft, 10, "sample")
        other12 = refine(model, codec, eos, other11, 11, "sample")
        decode = lambda z: codec.decoder(z).argmax(-1)
        final = decode(traj[:, -1])
        errors = {"two_suffixes": decode(other12) != final}
        for d in (9, 10, 11, 12):
            errors[f"real_{d}"] = decode(zs[d - 1]) != tokens
            if d < 12:
                errors[f"generated_{d}"] = decode(traj[:, d - 1]) != final
        # All 128 positions count, including any generated text after EOS.
        rows.extend(dict(zip(errors, values, strict=True)) for values in
                    torch.stack([v.sum(1) for v in errors.values()], 1).tolist())
    return dict(seed=seed, starts=starts.tolist(), positions=ts.LENGTH, errors=rows,
                error_fraction={k: sum(r[k] for r in rows)/(count * ts.LENGTH) for k in rows[0]})


def fastest_ar(out, worker, seeds):
    """Select by end-to-end throughput on each card, before any quality scoring."""
    trials = {}
    modes = ["fp32", "amp", "fp16"]
    for mode in (modes if worker == 0 else reversed(modes)):
        ar, tokenizer, info = ts.load_ar("cuda", native_half=mode == "fp16")
        with torch.autocast("cuda", dtype=torch.float16, enabled=mode == "amp"):
            rows, times = ts.benchmark(ar, tokenizer, seeds, 16, 16, "cuda")
        words = sum(len(ts.words_in(r["text"])) for r in rows)
        trials[mode] = dict(rows=rows, times=times,
                            words_per_second=words/sum(t["seconds"] for t in times))
        del ar, tokenizer
    ts.save(out / "ar_trials.json", trials)
    mode = max(trials, key=lambda m: trials[m]["words_per_second"])
    return trials[mode]["rows"], trials[mode]["times"], dict(info, dtype=mode)


def main(out, worker, confirm=False):
    import transformers

    out.mkdir(exist_ok=False)
    sample, model, codec, bpe, info = ts.load_hierarchy("cuda", .5, 1.)
    start = (100 if confirm else 60) + 12*worker
    seeds = list(range(start, start + 12))
    # One batch per seed keeps the prefix identical across different exit depths.
    validation = ts.validation(bpe, 192)
    if not confirm:
        diagnostic = diagnose(sample, model, codec, bpe.eos_token_id, "cuda", 12000 + worker)
        ts.save(out/"diagnostic.json", diagnostic)
        print(diagnostic["error_fraction"], flush=True)
        ar, tokenizer, ar_info = ts.load_ar("cuda")
    reference = ts.load_transformer("openai-community/gpt2", "cuda")
    if confirm:
        cases = [(12, None), (10, "mean"), (9, "mean"), (10, "twice"), (9, "twice")]
        precisions = ["amp"]
    else:
        cases = [(12, None), (10, None), (11, "greedy"), (11, "mean"),
                 (10, "mean"), (9, "mean")]
        precisions = ["fp32", "amp"]
    for precision in (precisions if worker == 0 else reversed(precisions)):
        def measure(generate, tok):
            with torch.autocast("cuda", dtype=torch.float16) if precision == "amp" else nullcontext():
                return ts.benchmark(generate, tok, seeds, 16, 16, "cuda")

        # Reverse model order and variant order across devices. Keep the
        # external scorer FP32 and out of the throughput measurements.
        variants = cases if precision == "amp" else cases[:2]
        if worker == 0:
            if confirm:
                ar_rows, ar_times, ar_info = fastest_ar(out, worker, seeds)
            else:
                ar_rows, ar_times = measure(ar, tokenizer)
        folders = []
        for depth, choice in (variants if worker == 0 else reversed(variants)):
            folder = out / f"{precision}-{depth}-{choice or 'plain'}"
            folder.mkdir()

            def generate(size):
                z = sample(size, depth)
                if choice == "twice":
                    for _ in range(2):
                        z = refine(model, codec, bpe.eos_token_id, z, 11, "mean")
                elif choice:
                    z = refine(model, codec, bpe.eos_token_id, z, 11, choice)
                return codec.decoder(z).argmax(-1)

            rows, timings = measure(generate, bpe)
            meta = dict(models=dict(ncm=dict(info, depth=depth, final_pass=choice)),
                        seeds=seeds, samples_per_seed=16, batch=16, max_native_tokens=ts.LENGTH,
                        ncm_temperature=.5, dtype=precision, worker=worker, ar_first=worker == 0,
                        torch=torch.__version__, transformers=transformers.__version__,
                        hardware=torch.cuda.get_device_name(), revisions=ts.REVISIONS)
            ts.save(folder/"ncm.json", rows)
            ts.save(folder/"ncm_timings.json", timings)
            folders.append((folder, meta))
        if worker == 1:
            if confirm:
                ar_rows, ar_times, ar_info = fastest_ar(out, worker, seeds)
            else:
                ar_rows, ar_times = measure(ar, tokenizer)
        for folder, meta in folders:
            meta["models"]["ar"] = ar_info
            ts.save(folder/"manifest.json", meta)
            ts.save(folder/"ar.json", ar_rows)
            ts.save(folder/"ar_timings.json", ar_times)
            ts.save(folder/"validation.json", validation)
            ts.score(folder, "cuda", reference, None if folder == folders[0][0] else folders[0][0])


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), bool(int(sys.argv[3])))
