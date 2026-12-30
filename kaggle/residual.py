"""Train a continuous final NCM pass on clean or partially generated drafts."""
import copy
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import tinystories as ts
from refinement import fastest_ar, level_output, refine


def story_starts(tokens, eos):
    ends = np.flatnonzero(tokens == eos)
    starts = np.r_[0, ends[:-1]+1]
    return starts[ends-starts >= ts.LENGTH]


def training_data(eos, *, exclude=()):
    """Deduplicate full first windows and exclude every complete validation window."""
    def stream(split):
        path = ts.fetch("hazyresearch/ncm-datasets", f"tinystories/{split}_bpe_8192.bin")
        return np.memmap(path, mode="r", dtype="<u2")

    train, valid = stream("train"), stream("valid")
    def fingerprint(row):
        return hashlib.blake2b(row, digest_size=16).digest()

    seen = {fingerprint(valid[i:i+ts.LENGTH]) for i in story_starts(valid, eos)}
    seen.update(fingerprint(np.asarray(row, dtype="<u2")) for row in exclude)
    starts = []
    for i in story_starts(train, eos):
        key = fingerprint(train[i:i+ts.LENGTH])
        if key not in seen:
            starts.append(i)
            seen.add(key)
    order = np.random.default_rng(39551).permutation(starts)
    if len(order) < 10000:
        raise ValueError("Unexpected training split")
    return train, order[:512], order[512:]


def make_pass(model, codec, *, anchored=True):
    """Fork only the final pass. The sampler and token decoder stay frozen."""
    model.requires_grad_(False)
    codec.requires_grad_(False)
    # Share frozen modules and buffers. Clone the blocks we update.
    blocks = model.transformer.blocks
    memo = {id(codec): codec}
    for module in [*blocks[:-4], *model.lm_heads[:-1], model.transformer.wte, model.transformer.wle]:
        memo[id(module)] = module
    net = copy.deepcopy(model, memo)
    net.transformer.blocks[-4:].requires_grad_(True)
    net.transformer.ln_f.requires_grad_(True)
    projection = nn.Linear(model.config.n_embd, codec.embed_dim, bias=False)
    nn.init.zeros_(projection.weight)
    projection = projection.to(next(model.parameters()).device)
    if anchored:
        # Expose the final hidden states to both projections in one pass.
        net.mean_head = model.lm_heads[-1]
        net.delta = projection
        net.lm_heads[-1] = nn.Identity()
    else:
        net.lm_heads[-1] = projection
    return net.eval()  # no dropout, including in the four trainable blocks


def corrected(net, codec, eos, z):
    h = level_output(net, codec, eos, z, 11)
    if not hasattr(net, "mean_head"):  # direct projection used by the first pilot
        return z + h.float()
    q = net._soft_code_embedding(net.mean_head(h), 11, 1.)
    # get_next_autoregressive_input is inference-only and mutates the draft.
    mean = z + codec.vq._apply_quant_resi(q, 11)
    return mean + net.delta(h).float()


def updated_weights(net):
    return {k: p.detach().cpu() for k, p in net.named_parameters() if p.requires_grad}


def restore(net, path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if weights.keys() != {k for k, p in net.named_parameters() if p.requires_grad}:
        raise ValueError("Unexpected residual checkpoint")
    net.load_state_dict(weights, strict=False)


@torch.no_grad()
def draft(model, codec, eos, tokens, depth, rollout):
    # The first learned downsampler and VQ distances need FP32.
    with torch.autocast(tokens.device.type, enabled=False):
        _, zs = codec.vq.z_to_idx(codec.encode_z(tokens), return_zhats=True)
    z = zs[depth - rollout - 1]
    for index in range(depth - rollout, depth):
        z = refine(model, codec, eos, z, index, "sample")
    return z, zs[-1]


def objective(net, codec, eos, z, target, tokens):
    latent = corrected(net, codec, eos, z)
    logits = codec.decoder(latent)
    ce = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
    mse = F.mse_loss(latent, target)
    return ce + mse, logits.detach().argmax(-1), ce.detach(), mse.detach()


def train(out, worker, model, codec, eos, net, pilot, deadline):
    train, dev, order = training_data(eos)
    batch = 192
    steps = 20 if pilot else len(order) // batch
    print(f"{len(order)} unique training stories. {len(dev)} dev stories.", flush=True)

    def read(indices):
        ids = train[indices[:, None] + np.arange(ts.LENGTH)]
        return torch.tensor(ids.astype("int64"), device="cuda")

    # Hold the same clean and sampled evaluation drafts fixed on both cards.
    torch.manual_seed(76081)
    validation = []
    with torch.autocast("cuda"):
        for j, indices in enumerate(np.split(dev, 8)):
            tokens = read(indices)
            z, target = draft(model, codec, eos, tokens, 9, 2 if j % 2 else 0)
            validation.append((z, target, tokens))

    @torch.no_grad()
    def evaluate():
        metrics = []
        with torch.autocast("cuda"):
            for z, target, tokens in validation:
                _, ids, ce, mse = objective(net, codec, eos, z, target, tokens)
                metrics.append(torch.stack([ce, mse, (ids == tokens).float().mean()]))
        return torch.stack(metrics).view(4, 2, 3).mean(0).tolist()

    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=.01, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    initial = evaluate()
    history = dict(worker=worker, batch=batch, anchored=True, requested_steps=steps, train_size=len(order),
                   dev_starts=dev.tolist(), order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                   trainable=sum(p.numel() for p in params), initial=initial, evaluations=[])
    ts.save(out/"history.json", history)
    rng = np.random.default_rng(39552)
    torch.manual_seed(76082)
    best = math.inf
    start = time.monotonic()
    for step in range(1, steps + 1):
        tokens = read(order[(step-1)*batch:step*batch])
        depth = int(rng.choice([8, 9, 9, 10]))
        # Draw on both arms to keep data and depth aligned.
        rollout = worker * int(rng.choice([0, 0, 1, 2]))
        lr = 1e-4 * min(1., step / 300) * (.55 + .45*math.cos(math.pi*step/steps))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            z, target = draft(model, codec, eos, tokens, depth, rollout)
            loss, _, ce, mse = objective(net, codec, eos, z, target, tokens)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.)
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 250 == 0:
            print(f"Worker {worker} step {step} loss {loss.item():.5f} scale {scaler.get_scale()} "
                  f"peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)
        stop = step == steps or time.monotonic() >= deadline
        if step in (10, 250) or step % 1000 == 0 or stop:
            clean, sampled = evaluate()
            score = (clean[0] + sampled[0])/2
            if not math.isfinite(score) or scaler.get_scale() < 1e-5:
                raise RuntimeError("Residual optimization diverged")
            snapshot = dict(step=step, clean=clean, sampled=sampled, train_ce=ce.item(),
                            train_mse=mse.item(), lr=lr, peak_bytes=torch.cuda.max_memory_allocated(),
                            seconds=time.monotonic()-start)
            print(worker, snapshot, flush=True)
            history["evaluations"].append(snapshot)
            if score < best:
                torch.save(updated_weights(net), out/"best.pt")
                history["best_step"], best = step, score
            ts.save(out/"history.json", history)
        if stop:
            break
    restore(net, out/"best.pt")


@torch.inference_mode()
def name_probe(out, model, codec, bpe, net):
    """Revisit the same edits with seven real levels and two matched draws per text."""
    from semantics import rename, validation_records

    ids = np.concatenate([validation_records(bpe, i)[1] for i in range(2)])
    pairs = []
    for row in ids.tolist():
        edit, meta = rename(bpe, row)
        if meta:
            pairs.append((row, edit))
    metrics = measure_edits(pairs, model, codec, bpe.eos_token_id, net)
    ts.save(out/"edits.json", metrics)
    print("Paired name edits", metrics, flush=True)


@torch.inference_mode()
def measure_edits(pairs, model, codec, eos, net):
    device = next(model.parameters()).device
    metrics = {}
    for j in range(0, len(pairs), 16):
        tokens = torch.tensor(pairs[j:j+16], device=device)
        outputs = []
        for version in (0, 1):
            torch.manual_seed(85000+j)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                z, _ = draft(model, codec, eos, tokens[:, version], 9, 2)
                variants = [z, refine(model, codec, eos, z, 11, "mean"), corrected(net, codec, eos, z)]
                outputs.append(torch.stack([codec.decoder(x).argmax(-1) for x in variants]))
        edit = tokens[:, 0] != tokens[:, 1]
        for name, a, b in zip(("draft", "mean", "residual"), *outputs, strict=True):
            a_ok = a.eq(tokens[:, 0]) & a.eq(eos).cumsum(1).eq(0)
            b_ok = b.eq(tokens[:, 1]) & b.eq(eos).cumsum(1).eq(0)
            both = ((a_ok & b_ok) | ~edit).all(1)
            clean = both & ((a == b) | edit).all(1)
            totals = metrics.setdefault(name, dict(pairs=0, both=0, clean=0, token_errors=0))
            totals["pairs"] += len(a)
            totals["both"] += both.sum().item()
            totals["clean"] += clean.sum().item()
            totals["token_errors"] += (torch.stack([a, b], 1) != tokens).sum().item()
    return metrics


def benchmark(out, worker, sample, model, codec, bpe, info, net, pilot):
    # Same seeds on both workers for paired training-arm comparisons.
    seeds = list(range(160, 162)) if pilot else list(range(200, 224))
    cases = [(12, "plain"), (10, "mean"), (9, "mean"),
             (9, "residual"), (8, "residual"), (10, "residual")]
    def prepare(depth, mode):
        def generate(size):
            z = sample(size, depth)
            if mode == "mean":
                z = refine(model, codec, bpe.eos_token_id, z, 11, "mean")
            if mode == "residual":
                z = corrected(net, codec, bpe.eos_token_id, z)
            return codec.decoder(z).argmax(-1)
        return generate, dict(info, depth=depth, final_pass=mode)

    benchmark_cases(out, worker, seeds, bpe, cases, prepare)


def benchmark_cases(out, worker, seeds, bpe, cases, prepare):
    """Time each variant and reuse the same baseline and reference scores per card."""
    import transformers

    if not worker:
        ar, timings, ar_info = fastest_ar(out, worker, seeds)
    paths = []
    for depth, mode in (reversed(cases) if worker else cases):
        generate, settings = prepare(depth, mode)
        folder = out/f"amp-{depth}-{mode}"
        folder.mkdir()
        with torch.autocast("cuda"):
            rows, times = ts.benchmark(generate, bpe, seeds, 16, 16, "cuda",
                                       keep_ids=mode == "sncm-graph")
        ts.save(folder/"ncm.json", rows)
        ts.save(folder/"ncm_timings.json", times)
        paths.append((folder, settings))
    if worker:
        ar, timings, ar_info = fastest_ar(out, worker, seeds)
    reference = ts.load_transformer("openai-community/gpt2", "cuda")
    validation = ts.validation(bpe, len(ar))
    for folder, ncm in paths:
        meta = dict(models=dict(ncm=ncm, ar=ar_info), seeds=seeds, samples_per_seed=16, batch=16,
                    max_native_tokens=ts.LENGTH, ncm_temperature=ncm["temperatures"][0], dtype="amp", worker=worker,
                    ar_first=worker == 0, torch=torch.__version__, transformers=transformers.__version__,
                    hardware=torch.cuda.get_device_name(), revisions=ts.REVISIONS)
        ts.save(folder/"manifest.json", meta)
        ts.save(folder/"ar.json", ar)
        ts.save(folder/"ar_timings.json", timings)
        ts.save(folder/"validation.json", validation)
        ts.score(folder, "cuda", reference, None if folder == paths[0][0] else paths[0][0])


def main(out, worker, pilot):
    deadline = time.monotonic() + (1200 if pilot else 19200)
    out.mkdir(exist_ok=False)
    sample, model, codec, bpe, info = ts.load_hierarchy("cuda", .5, 1.)
    net = make_pass(model, codec)
    train(out, worker, model, codec, bpe.eos_token_id, net, pilot, deadline)
    benchmark(out, worker, sample, model, codec, bpe, info, net, pilot)
    if not pilot:
        name_probe(out, model, codec, bpe, net)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), bool(int(sys.argv[3])))
