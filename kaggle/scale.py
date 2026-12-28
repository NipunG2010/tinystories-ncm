"""Train dense TinyStories generators across two T4s on identical first windows."""
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from omegaconf import OmegaConf

import tinystories as ts
from residual import story_starts, training_data
from models.next_concept import NextConceptTransformer
from models.vqvae import VQVAE


# Layers, width, parameter count excluding the frozen codec.
SIZES = {"1b": (35, 1536, 998707083), "2b": (40, 2048, 2023801867)}
STEPS, BATCH, MICRO = 512, 8, 4
SEED = 151000


class SplitNCM(NextConceptTransformer):
    """Keep the original state dict, embeddings, attention mask and output heads."""
    def partition(self, first, last):
        self.to(last)
        self.cut = (len(self.transformer.blocks) + 1) // 2
        self.transformer.blocks[:self.cut].to(first)
        return self

    def _run_blocks(self, x, attn_mask, rope):
        # Each stage uses the full, unchanged block-diagonal mask. Only the
        # boundary activations cross devices, never a full parameter gather.
        blocks = self.transformer.blocks
        for start, end in ((0, self.cut), (self.cut, len(blocks))):
            device = next(blocks[start].parameters()).device
            x = x.to(device)
            mask = attn_mask.to(device)
            rotation = tuple(r.to(device) for r in rope)
            for i in range(start, end):
                if self.training:
                    x = checkpoint(blocks[i], x, mask, rotation, use_reentrant=False)
                else:
                    x = blocks[i](x, mask, rotation)
        return x


def normalize(g, row, col, mean):
    return g * torch.rsqrt((row / mean) * col + 1e-30)


# Compile the broadcast and inverse RMS together. No dense second-moment
# matrix is written by this kernel. Use the eager expression as the oracle.
CUDA = """
template <typename T> T ncm_normalize(T g, T row, T col, T mean) {
    return g * rsqrtf((row / mean) * col + 1.0e-30f);
}
"""


def benchmark(device, width):
    from torch.cuda import jiterator

    with torch.cuda.device(device):
        g = torch.randn(4*width, width, device=device) * 1e-5
        g[0].zero_()
        row, col = g.square().mean(1, True), g.square().mean(0, True)
        args = (g, row, col, row.mean())
        fused = jiterator._create_jit_fn(CUDA)
        torch.testing.assert_close(fused(*args), normalize(*args), rtol=2e-5, atol=1e-6)

        def timed(fn):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(20):
                fn(*args)
            end.record()
            end.synchronize()
            return start.elapsed_time(end) / 20

        runs = {fn: [] for fn in (normalize, fused)}
        for i in range(6):
            for fn in (list(runs) if i % 2 == 0 else list(reversed(runs))):
                runs[fn].append(timed(fn))
        base, low = (statistics.median(times) for times in runs.values())
        return (fused if low < base else normalize), dict(eager_ms=base, cuda_ms=low, fused=low < base)


class FactoredRMS(torch.optim.Optimizer):
    """Adafactor-style second moments, unit RMS update clipping, absolute LR."""
    def __init__(self, params, kernels):
        super().__init__(params, dict(lr=1e-4))
        self.kernels = kernels

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            group["updates"] = group.get("updates", 0) + 1
            t = group["updates"]
            lr = group["lr"] * min(t/32, 1.)
            for p in group["params"]:
                g = p.grad
                if g is None or g.dtype != torch.float32:
                    raise ValueError("Expected a dense FP32 gradient for every generator parameter")
                state = self.state[p]

                def update(key, stat):
                    if key not in state:
                        state[key] = stat
                    else:
                        state[key].lerp_(stat, t**-.8)
                    return state[key]

                square = g.square()
                if g.ndim == 2:
                    row = update("row", square.mean(1, True))
                    col = update("col", square.mean(0, True))
                    direction = self.kernels[p.device](g, row, col, row.mean().clamp_min(1e-30))
                else:
                    direction = g * torch.rsqrt(update("second", square) + 1e-30)
                clip = (direction.norm() / math.sqrt(p.numel())).clamp_min(1).reciprocal()
                p.addcmul_(direction, clip, value=-lr)
        return True


def load_codec():
    cfg = OmegaConf.load(ts.CONFIG)
    codec = VQVAE(**cfg.tokenizer.vqvae)
    path = ts.fetch("hazyresearch/ncm-checkpoints", "tinystories/tokenizer.pt")
    codec.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
    return codec.eval().requires_grad_(False)


@torch.no_grad()
def encode(codec, tokens):
    # The null prefix is the released raw EOS embedding. Level zero is given,
    # never a target. Each remaining target sees only coarser concept codes.
    x, y = codec.get_ncm_inputs(tokens)
    prefix = codec.encoder.wte(torch.zeros_like(tokens[:, :1]))
    if y.shape != (len(tokens), 640) or x.shape != (*y.shape, 384):
        raise ValueError("Unexpected TinyStories hierarchy")
    return torch.cat((prefix, x), 1), y


def get_windows(steps=STEPS):
    train, _, order = training_data(0)
    path = ts.fetch("hazyresearch/ncm-datasets", "tinystories/valid_bpe_8192.bin")
    valid = np.memmap(path, mode="r", dtype="<u2")
    val = np.random.default_rng(SEED).choice(story_starts(valid, 0), 128, replace=False)
    def take(data, ids):
        return data[ids[:, None] + np.arange(ts.LENGTH)].copy()
    a, b = take(train, order[:steps*BATCH]), take(valid, val)
    if len(a) != steps*BATCH or max(a.max(), b.max()) >= 8192 or set(map(bytes, a)) & set(map(bytes, b)):
        raise ValueError("Invalid vocabulary or split collision")
    return a, b


def predict(model, x):
    with torch.autocast("cuda", enabled=x.is_cuda, cache_enabled=False):
        return model(x).float()


def objective(model, x, y):
    return F.cross_entropy(predict(model, x).flatten(0, 1), y.flatten())


def update_batch(model, codec, opt, scaler, ids, loss_fn=objective):
    if len(ids) != BATCH:
        raise ValueError("Expected one full training batch")
    for attempt in range(9):
        opt.zero_grad(set_to_none=True)
        losses = []
        for v in ids.split(MICRO):
            loss = loss_fn(model, *encode(codec, v))
            scaler.scale(loss * (MICRO/BATCH)).backward()
            losses.append(loss.detach())
        updated = scaler.step(opt)
        scaler.update()
        if updated:
            opt.zero_grad(set_to_none=True)
            return torch.stack(losses).mean(), attempt
    raise ArithmeticError("Repeated nonfinite gradients")


def check_partition(codec, ids, first, last):
    """Require matching FP32 forward and backward on the actual inter-device path."""
    cfg = OmegaConf.load(ts.CONFIG).model
    cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.dropout = 3, 2, 128, 0.
    single = NextConceptTransformer(codec, cfg).to(last)
    split = SplitNCM(codec, cfg).partition(first, last)
    split.load_state_dict(single.state_dict())
    x, y = encode(codec, ids)
    outputs = []
    for model in (single, split):
        logits = model(x)
        F.cross_entropy(logits.flatten(0, 1), y.flatten()).backward()
        outputs.append(logits.detach())
    torch.testing.assert_close(*outputs, atol=1e-5, rtol=1e-4)
    for p, q in zip(single.parameters(), split.parameters(), strict=True):
        if p.grad is None or q.grad is None:
            raise ValueError("Disconnected generator parameter")
        torch.testing.assert_close(p.grad, q.grad.to(last), atol=1e-5, rtol=1e-4)


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    losses = torch.stack([objective(model, x, y) for x, y in batches])
    model.train()
    if not losses.isfinite().all():
        raise ArithmeticError("Nonfinite held-out loss")
    return losses.mean().item()


def sync():
    for i in range(2):
        torch.cuda.synchronize(i)


def write_report(out, report):
    tmp = out / "metrics.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(out / "metrics.json")


def save_checkpoint(out, model, opt, scaler, done, report):
    tmp = out / "checkpoint.tmp"
    torch.save(dict(model=model.state_dict(), config=OmegaConf.to_container(model.config),
                    optimizer=opt.state_dict(), scaler=scaler.state_dict(), updates=done,
                    rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                    windows_sha256=report["windows_sha256"]), tmp)
    tmp.replace(out / "checkpoint.pt")
    report["checkpoint_bytes"] = (out / "checkpoint.pt").stat().st_size


def train(size, out, codec, windows, deadline):
    layers, width, count = SIZES[size]
    devices = [torch.device("cuda", i) for i in range(2)]
    kernels, timings = {}, []
    torch.manual_seed(SEED+1)
    for device in devices:
        try:
            kernel, info = benchmark(device, width)
        except (ImportError, AttributeError, RuntimeError, AssertionError) as error:
            kernel, info = normalize, dict(fused=False, fallback=type(error).__name__)
        kernels[device] = kernel
        timings.append(info)
    torch.manual_seed(SEED+2)
    cfg = OmegaConf.load(ts.CONFIG).model
    cfg.n_layer, cfg.n_embd, cfg.n_head = layers, width, width//64
    model = SplitNCM(codec, cfg).partition(devices[1], devices[0])
    torch.cuda.empty_cache()
    split = [sum(p.numel() for p in model.parameters() if p.device == d) for d in devices]
    if sum(split) != count or min(split) < .45*count:
        raise ValueError("Incorrect model size or partition")
    opt = FactoredRMS(model.parameters(), kernels)
    scaler = torch.amp.GradScaler("cuda", init_scale=128.)
    train_ids, valid_ids = (torch.tensor(a.astype(np.int64), device=devices[0]) for a in windows)
    valid = [encode(codec, v) for v in valid_ids.split(MICRO)]
    report = dict(size=size, generator=count, partition=split, kernel=timings, partition_check=True,
                  torch=str(torch.__version__), devices=[torch.cuda.get_device_name(d) for d in devices],
                  seed=SEED, revisions=ts.REVISIONS, batch=BATCH, microbatch=MICRO,
                  windows_sha256=[hashlib.sha256(a).hexdigest() for a in windows],
                  validation=[], updates=[], skipped=0, status="training")
    for d in devices:
        torch.cuda.reset_peak_memory_stats(d)

    def measure(step):
        loss = evaluate(model, valid)
        report["validation"].append([step, loss])
        report["peak_allocated"] = [torch.cuda.max_memory_allocated(d) for d in devices]
        report["peak_reserved"] = [torch.cuda.max_memory_reserved(d) for d in devices]
        report["optimizer_bytes"] = [sum(x.nbytes for p, state in opt.state.items()
                                         if p.device == d for x in state.values()) for d in devices]
        write_report(out, report)
        print(size, step, "validation", loss, "peak", report["peak_allocated"], flush=True)

    print(size, "partition", split, "normalization", timings, flush=True)
    measure(0)
    for step, ids in enumerate(train_ids.split(BATCH), 1):
        if time.monotonic() >= deadline:
            break
        sync()
        start = time.monotonic()
        loss, skipped = update_batch(model, codec, opt, scaler, ids)
        report["skipped"] += skipped
        sync()
        seconds = time.monotonic()-start
        ce = loss.item()
        if not math.isfinite(ce):
            raise ArithmeticError("Nonfinite training loss")
        report["updates"].append([step, ce, seconds, scaler.get_scale()])
        if step in (1, 8, 32) or step % 64 == 0:
            measure(step)
    done = len(report["updates"])
    if not done:
        raise TimeoutError("No training time remaining")
    if report["validation"][-1][0] != done:
        measure(done)
    times = [u[2] for u in report["updates"][8:]]
    if times:
        report["text_tokens_per_second"] = len(times)*BATCH*ts.LENGTH / sum(times)
        report["concept_targets_per_second"] = len(times)*BATCH*640 / sum(times)
    # The on-disk state keeps FP32 weights, optimizer, RNG and the next batch index.
    if shutil.disk_usage(out).free >= count*4 + 512*1024**2:
        save_checkpoint(out, model, opt, scaler, done, report)
    report["status"] = "complete" if done == STEPS else "time_limit"
    write_report(out, report)
    print(size, done, report["status"], "text tokens/s", report.get("text_tokens_per_second"), flush=True)


def main():
    # Leave room for setup, final checkpoint writes and Kaggle output collection.
    start = time.monotonic()
    if torch.cuda.device_count() != 2 or any("T4" not in torch.cuda.get_device_name(i) for i in range(2)):
        raise RuntimeError("Two T4s required")
    windows = get_windows()
    codec = load_codec().to("cuda:0")
    torch.manual_seed(SEED)
    check_partition(codec, torch.tensor(windows[1][:1].astype(np.int64), device="cuda:0"),
                    "cuda:1", "cuda:0")
    print("Verified split logits and gradients on two T4s", flush=True)
    for size, budget in (("1b", 5400), ("2b", 12300)):
        out = Path("/kaggle/working") / size
        out.mkdir(exist_ok=False)
        try:
            train(size, out, codec, windows, start+budget)
        except torch.cuda.OutOfMemoryError:
            if size == "1b":
                raise
            # Preserve the smaller checkpoint and flag the larger run as failed.
            (out/"oom.txt").write_text("2B allocation failed. Do not count as a completed run.")
            print("2B out of memory", flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
