"""Predict odd concept IDs given even IDs at levels 2 through 7 of TinyStories."""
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
from refinement import level_output, refine
from residual import benchmark_cases, training_data
from semantics import rename, validation_records


CHECKPOINT = ts.ROOT / "results/tinystories/coupling-v2/worker1/best.pt"
CHECKPOINT_SHA256 = "25cabaac308075b59ae902bdcd46c3008c86c02dd25775d4e98630ab7e940020"
# Levels are numbered from one, including the initial unigram.
EARLY_CASES = [(depth, prefix + mode)
               for depth, prefix in [(12, ""), (10, "twice-")]
               for mode in ("plain", "split", "half", "early")] + [(10, "twice-coupled")]


def early_seeds(worker):
    if worker not in (0, 1):
        raise ValueError("Expected two workers")
    start = 4000 + 64 * worker
    return list(range(start, start + 64))


class Coupler(nn.Module):
    def __init__(self, model, codec, conditioned):
        super().__init__()
        self.conditioned = conditioned
        self.index = {w: i for i, w in enumerate(model.levels[1:7], 1)}
        if list(self.index) != [8, 16, 24, 32, 40, 52]:
            raise ValueError("Unexpected TinyStories levels")
        # Don't register the frozen generator or save the codebooks in the checkpoint.
        books = torch.stack([codec.vq.embeddings[i].weight.detach() for i in self.index.values()])
        self.register_buffer("books", F.normalize(books, dim=-1), persistent=False)
        d = codec.embed_dim
        self.project = nn.Linear(3*d, 256)
        self.level = nn.Embedding(6, 256)
        self.local = nn.Conv1d(256, 256, 3, padding=1)
        self.mix = nn.TransformerEncoderLayer(256, 4, dim_feedforward=512, dropout=0.,
                                              activation="gelu", norm_first=True)
        self.readout = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, d, bias=False))
        nn.init.zeros_(self.readout[-1].weight)

    def pair_features(self, logits, even):
        i = self.index[logits.size(1)] - 1
        book = self.books[i]
        mean = logits.float().softmax(-1) @ book
        innovation = F.embedding(even, book) - mean[:, ::2]
        if not self.conditioned:
            innovation = torch.zeros_like(innovation)
        x = torch.cat([mean[:, ::2], mean[:, 1::2], innovation], -1)
        h = self.project(x * math.sqrt(book.size(1))) + self.level.weight[i]
        h = h + F.gelu(self.local(h.transpose(1, 2)).transpose(1, 2))
        return h, book

    def forward(self, logits, even):
        h, book = self.pair_features(logits, even)
        h = self.mix(h.transpose(0, 1)).transpose(0, 1)
        return self.readout(h) @ book.T


def split_sampler(net, strength, *, early_only=False, log_bias=None, late_delta=None):
    """Always use the same two random draws, including at strength zero."""
    def sample(model, logits, temp, top_k, top_p):
        if getattr(model, "_cfg", None) is not None:
            raise ValueError("Only unconditional sampling is supported")
        draw = model._sample_level_raw
        if logits.size(1) not in net.index:
            return draw(logits, temp, top_k, top_p)
        # Bias the sampling distribution without changing the coupler's input logits.
        # The raw sampler divides by temperature before softmax.
        adjusted = logits
        if log_bias and logits.size(1) in log_bias:
            adjusted = torch.add(logits, log_bias[logits.size(1)].to(logits.dtype), alpha=temp)
        even = draw(adjusted[:, ::2], temp, top_k, top_p)
        odd = adjusted[:, 1::2]
        # Even uncorrected levels must consume the same two draws as the control.
        if strength and (not early_only or net.index[logits.size(1)] in (1, 2)):
            odd = odd + strength * net(logits, even).to(odd.dtype)
        elif late_delta is not None:
            odd = odd + late_delta(logits, even).to(odd.dtype)
        return torch.stack([even, draw(odd, temp, top_k, top_p)], -1).flatten(1)
    return sample


def losses(net, model, codec, eos, tokens):
    # Encode complete stories once. Only earlier reconstructions and same-level
    # even IDs are visible to the predictor. All odd IDs are targets only.
    with torch.no_grad(), torch.autocast(tokens.device.type, enabled=False):
        codes, zs = codec.vq.z_to_idx(codec.encode_z(tokens), return_zhats=True)
        targets = codes.split(list(model.levels), dim=1)
    per_level = []
    for i in net.index.values():
        with torch.no_grad():
            logits = level_output(model, codec, eos, zs[i-1], i)
        delta = net(logits, targets[i][:, ::2])
        scores = logits[:, 1::2].float() + delta.float()
        per_level.append(F.cross_entropy(scores.flatten(0, 1), targets[i][:, 1::2].reshape(-1)))
    return torch.stack(per_level)


def train(out, model, codec, eos, net, pilot, deadline):
    stream, dev, order = training_data(eos)
    batch = 192
    steps = 64 if pilot else min(12000, len(order) // batch)
    worker = int(net.conditioned)

    def read(offsets):
        ids = stream[offsets[:, None] + np.arange(ts.LENGTH)]
        return torch.tensor(ids.astype("int64"), device="cuda")

    @torch.no_grad()
    def evaluate():
        net.eval()
        with torch.autocast("cuda"):
            values = [losses(net, model, codec, eos, net_tokens) for net_tokens in validation]
        net.train()
        return torch.stack(values).mean(0).tolist()

    validation = [read(chunk) for chunk in np.split(dev, 4)]
    opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=.01, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    initial = evaluate()
    history = dict(worker=worker, batch=batch, requested_steps=steps, train_size=len(order),
                   dev_starts=dev.tolist(), order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                   trainable=sum(p.numel() for p in net.parameters()), initial=initial, evaluations=[])
    print("Starting", worker, initial, history["trainable"], flush=True)
    best = math.inf
    start = time.monotonic()
    for step in range(1, steps + 1):
        tokens = read(order[(step-1)*batch:step*batch])
        lr = 4e-4 * min(1., step/100) * (.55 + .45 * math.cos(math.pi*step/steps))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            loss = losses(net, model, codec, eos, tokens).mean()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scaler.step(opt)
        scaler.update()
        stop = step == steps or time.monotonic() >= deadline
        if step in (10, 250) or step % 500 == 0 or stop:
            levels = evaluate()
            score = sum(levels)/len(levels)
            if not math.isfinite(score) or scaler.get_scale() < 1e-5:
                raise RuntimeError("Coupling optimization diverged")
            snapshot = dict(step=step, dev=levels, train_ce=loss.item(), lr=lr,
                            peak_bytes=torch.cuda.max_memory_allocated(), seconds=time.monotonic()-start)
            print(worker, snapshot, flush=True)
            history["evaluations"].append(snapshot)
            if score < best:
                torch.save(net.state_dict(), out/"best.pt")
                history["best_step"], best = step, score
            ts.save(out/"history.json", history)
        if stop:
            break
    net.load_state_dict(torch.load(out/"best.pt", map_location="cpu", weights_only=True))
    net.eval()


@torch.inference_mode()
def name_probe(model, codec, bpe, net, pilot):
    device = next(net.parameters()).device
    pairs = []
    for worker in range(2):
        for row in validation_records(bpe, worker)[1].tolist():
            other, meta = rename(bpe, row)
            if meta:
                pairs.append((row, other))
    if pilot:
        pairs = pairs[:16]
    metrics = {}
    for mode, strength in (("split", 0.), ("coupled", 1.)):
        model.pair_sampler = split_sampler(net, strength)
        counts = dict(pairs=len(pairs), both=0, clean=0, token_errors=0)
        for j in range(0, len(pairs), 16):
            ids = torch.tensor(pairs[j:j+16], device=device)
            outputs = []
            for version in (0, 1):
                torch.manual_seed(98000+j)
                _, zs = codec.vq.z_to_idx(codec.encode_z(ids[:, version]), return_zhats=True)
                z = zs[4]
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    for i in range(5, len(model.levels)):
                        z = refine(model, codec, bpe.eos_token_id, z, i, "sample")
                    outputs.append(codec.decoder(z).argmax(-1))
            generated = torch.stack(outputs, 1)
            edit = ids[:, 0] != ids[:, 1]
            valid = generated.eq(ids) & generated.eq(bpe.eos_token_id).cumsum(-1).eq(0)
            both = (valid.all(1) | ~edit).all(1)
            counts["both"] += both.sum().item()
            counts["clean"] += (both & (outputs[0].eq(outputs[1]) | edit).all(1)).sum().item()
            counts["token_errors"] += generated.ne(ids).sum().item()
        metrics[mode] = counts
    model.pair_sampler = None
    return metrics


def load_conditioned(model, codec, checkpoint=CHECKPOINT):
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Expected the step-12000 conditioned checkpoint from coupling v2")
    net = Coupler(model, codec, True)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return net.to(next(model.parameters()).device).eval()


def prepare_case(sample, model, codec, bpe, info, net, depth, mode, *, refinements=None):
    label = mode.removeprefix("twice-")
    strength = {"plain": None, "split": 0., "half": .5, "early": .5, "coupled": 1.}[label]
    passes = 2 if mode.startswith("twice-") else int(depth in (9, 10))
    if refinements is not None:
        passes = refinements
    early = label == "early"
    model.pair_sampler = None if strength is None else split_sampler(net, strength, early_only=early)

    def generate(size):
        z = sample(size, depth)
        for _ in range(passes):
            z = refine(model, codec, bpe.eos_token_id, z, 11, "mean")
        return codec.decoder(z).argmax(-1)

    return generate, dict(info, depth=depth, final_pass=("plain", "mean", "twice")[passes],
                          conditioned=net.conditioned, strength=strength,
                          corrected_levels=list(range(2, 4 if early else 8)) if strength else [])


def main(out, worker, pilot, *, early=False):
    deadline = time.monotonic() + (1200 if pilot else 19200)
    out.mkdir(exist_ok=False)
    sample, model, codec, bpe, info = ts.load_hierarchy("cuda", .5, 1.)
    model.requires_grad_(False)
    codec.requires_grad_(False)
    torch.manual_seed(93812)
    if early:
        checkpoint, = Path("/kaggle/input").rglob("coupling-v2-worker1.pt")
        net = load_conditioned(model, codec, checkpoint)
        info["checkpoint_sha256"] = CHECKPOINT_SHA256
        cases, seeds = EARLY_CASES, early_seeds(worker)
        print("Early coupling", worker, seeds[0], seeds[-1], CHECKPOINT_SHA256, flush=True)
    else:
        net = Coupler(model, codec, bool(worker)).to("cuda")
        train(out, model, codec, bpe.eos_token_id, net, pilot, deadline)
        seeds = list(range(260, 262) if pilot else range(300, 324))
        cases = [(12, mode) for mode in ("plain", "split", "half", "coupled")]
        cases.extend([(10, "split"), (10, "coupled")])
        if not pilot:
            cases.extend([(10, "twice-split"), (10, "twice-coupled")])

    def prepare(depth, mode):
        return prepare_case(sample, model, codec, bpe, info, net, depth, mode)

    benchmark_cases(out, worker, seeds, bpe, cases, prepare)
    # The edit probe freezes levels 1–5, bypassing both early corrections.
    if not early:
        ts.save(out/"edits.json", name_probe(model, codec, bpe, net, pilot))


if __name__ == "__main__":
    early = sys.argv[3] == "early"
    main(Path(sys.argv[1]), int(sys.argv[2]), False if early else bool(int(sys.argv[3])), early=early)
