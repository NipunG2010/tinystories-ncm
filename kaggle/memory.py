"""Test whether carrying entity slots across NCM levels improves parallel generation."""
import copy
import hashlib
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import replay
import roles
import tinystories as ts
from coupling import Coupler, load_conditioned, split_sampler
from refinement import level_output, refine
from residual import benchmark_cases, training_data
from semantics import validation_records
from verify_edits import load_editor


WIDTHS = (24, 32, 40, 52)
ARMS = ("reset", "carry")
BATCH = 128
STEPS = 7200
DIRECT = replay.calibration.DIRECT
CASES = [(8, DIRECT), (8, "direct-warm")]
CASES += [(8, arm + suffix) for suffix in ("", "-full", "-warm") for arm in ARMS]


def seeds(worker):
    if worker not in (0, 1):
        raise ValueError("Expected two T4 workers")
    start = 21000 + 64*worker
    return list(range(start, start+64))


class StoryMemory(Coupler):
    """Four slots share attention with the current even-code observations.

    The name classifier provides training supervision only. During sampling,
    the next level receives the continuous slots, never the reference tokens.
    """
    def __init__(self, model, codec):
        super().__init__(model, codec, True)
        self.slots = nn.Parameter(torch.randn(4, 256)*.1)
        self.position = nn.Parameter(torch.randn(26, 256)*.1)
        self.normalize = nn.LayerNorm(256)
        self.names = nn.Linear(256, len(roles.NAMES)+1)

    def forward(self, logits, even, previous):
        h, book = self.pair_features(logits, even)
        h = h + self.position[:h.size(1)]
        slots = self.slots.expand(len(h), -1, -1)
        if previous is not None:
            slots = slots + previous
        x = torch.cat([slots, h], 1)
        mixed = self.mix(x.transpose(0, 1)).transpose(0, 1)
        state = self.normalize(mixed[:, :4])
        return self.readout(mixed[:, 4:]) @ book.T, state


@torch.no_grad()
def observations(model, codec, eos, tokens):
    """Use the same prior reconstruction and even IDs available at sampling time."""
    with torch.autocast(tokens.device.type, enabled=False):
        codes, zs = codec.vq.z_to_idx(codec.encode_z(tokens), return_zhats=True)
    levels = codes.split(list(model.levels), 1)
    if tuple(model.levels[3:7]) != WIDTHS:
        raise ValueError("Unexpected TinyStories hierarchy")
    return [(level_output(model, codec, eos, zs[i-1], i), levels[i]) for i in range(3, 7)]


def losses(net, inputs, mentions, transfer, carry):
    n = len(mentions)
    state = None
    per_level = []
    for logits, ids in inputs:
        delta, state = net(logits, ids[:, ::2], state if carry else None)
        odd = logits[:n, 1::2].float() + delta[:n].float()
        code = F.cross_entropy(odd.flatten(0, 1), ids[:n, 1::2].reshape(-1))
        scores = net.names(state).float()
        names = F.cross_entropy(scores[:n, :2].flatten(0, 1), mentions.flatten())
        event = F.cross_entropy(scores[n:, 2:].flatten(0, 1), transfer.flatten())
        per_level.append(torch.stack([code, names, event]))
    return torch.stack(per_level)


def train(out, worker, model, codec, bpe, nets, targets, deadline):
    stream, dev, order = training_data(bpe.eos_token_id)
    # The workers see different windows. Within a worker, both arms get the
    # identical frozen features, labels, initial weights and update budget.
    starts = order[worker::2][:STEPS*BATCH]
    if len(starts) != STEPS*BATCH:
        raise ValueError("Insufficient distinct training windows")
    rng = np.random.default_rng(89100+worker)

    def read(offsets, generator):
        ids = stream[offsets[:, None] + np.arange(ts.LENGTH)]
        tokens = torch.tensor(ids.astype("int64"), device="cuda")
        return targets.batch(tokens, generator, BATCH//8)

    def compute(batch):
        tokens, names, event = batch
        inputs = observations(model, codec, bpe.eos_token_id, tokens)
        return torch.stack([losses(net, inputs, names, event, arm == "carry")
                            for arm, net in nets.items()])

    dev_rng = np.random.default_rng(89102)
    validation = [read(chunk, dev_rng) for chunk in np.split(dev, 4)]

    @torch.no_grad()
    def evaluate():
        with torch.autocast("cuda"):
            return torch.stack([compute(batch) for batch in validation]).mean(0).cpu()

    # Dropout is zero. Clip each arm separately so one never rescales the other.
    params = [p for net in nets.values() for p in net.parameters()]
    opt = torch.optim.AdamW(params, lr=4e-4, weight_decay=.01, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    start = time.monotonic()
    history = dict(worker=worker, batch=BATCH, requested_steps=STEPS, dev_starts=dev.tolist(),
                   trainable_per_arm=sum(p.numel() for p in nets["carry"].parameters()),
                   starts_sha256=hashlib.sha256(starts.tobytes()).hexdigest(), arms=ARMS,
                   metrics=["odd_code_ce", "mention_ce", "transfer_ce"], widths=WIDTHS,
                   initial=evaluate().tolist(), evaluations=[])
    print("Memory training", worker, history["initial"], flush=True)
    best = math.inf
    for step in range(1, STEPS+1):
        lr = 4e-4 * min(1., step/100) * (.55 + .45*math.cos(math.pi*step/STEPS))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            metrics = compute(read(starts[(step-1)*BATCH:step*BATCH], rng))
            objective = metrics.mean(1).sum(0)
            loss = objective[0] + .1*(objective[1] + objective[2])
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        for net in nets.values():
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scaler.step(opt)
        scaler.update()
        stop = step == STEPS or time.monotonic() >= deadline
        if step in (1, 10, 100) or step % 400 == 0 or stop:
            scores = evaluate()
            if not torch.isfinite(scores).all() or scaler.get_scale() < 1e-5:
                raise RuntimeError("Nonfinite memory training")
            snapshot = dict(step=step, dev=scores.tolist(), seconds=time.monotonic()-start,
                            peak_bytes=torch.cuda.max_memory_allocated(), scale=scaler.get_scale())
            history["evaluations"].append(snapshot)
            # A common checkpoint prevents comparing different amounts of training.
            score = scores[:, :, 0].double().mean().item()
            if score < best:
                torch.save({k: v.state_dict() for k, v in nets.items()}, out/"best.pt")
                history["best_step"], best = step, score
            ts.save(out/"history.json", history)
            print("Memory", worker, step, scores.mean(1).tolist(), snapshot["seconds"], flush=True)
        if stop:
            break
    weights = torch.load(out/"best.pt", map_location="cpu", weights_only=True)
    for arm, net in nets.items():
        net.load_state_dict(weights[arm])
        net.eval()


def memory_sampler(coupler, net, carry, strength, *, initial_state=None):
    """State lasts only between widths 24 and 52 of a single generation."""
    state = initial_state

    def late(logits, even):
        nonlocal state
        width = logits.size(1)
        if width == WIDTHS[0] or not carry:
            state = None
        delta, state = net(logits, even, state)
        if width == WIDTHS[-1]:
            state = None
        return strength * delta

    return split_sampler(coupler, .5, early_only=True, late_delta=late)


def recipe(components, coupler, editor, fold, nets, mode, size):
    if (8, mode) not in CASES:
        raise ValueError(mode)
    eager, fixed, refresh, cfg = replay.recipe(components, coupler, editor, None, 8, DIRECT, size, fold)
    if mode == DIRECT:
        return eager, fixed, refresh, cfg
    arm, _, variant = mode.partition("-")
    model = components[1]
    strength = 1. if variant == "full" else .5
    if arm in nets:
        model.pair_sampler = memory_sampler(coupler, nets[arm], arm == "carry", strength)
        cfg.update(memory=arm, memory_strength=strength, memory_widths=WIDTHS,
                   memory_parameters=sum(p.numel() for p in nets[arm].parameters()))
    if variant == "warm":
        model.schedule.update({24: 1., 32: 1.})
    cfg.update(temperatures=list(model.schedule.values()))
    return eager, fixed, refresh, cfg


@torch.inference_mode()
def natural_probe(components, nets, targets, worker):
    """Exact recall on real stories, with null labels reported separately."""
    _, model, codec, bpe, _ = components
    starts, rows = validation_records(bpe, worker)
    device = next(model.parameters()).device
    predicted = {arm: [] for arm in ARMS}
    tokens = torch.tensor(rows, device=device)
    gold = targets.mentions(tokens).cpu()
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        for batch in tokens.split(32):
            inputs = observations(model, codec, bpe.eos_token_id, batch)
            for arm, net in nets.items():
                state, guesses = None, []
                for logits, ids in inputs:
                    _, state = net(logits, ids[:, ::2], state if arm == "carry" else None)
                    guesses.append(net.names(state[:, :2]).argmax(-1))
                predicted[arm].append(torch.stack(guesses, 1).cpu())
    return dict(starts=starts.tolist(), gold=gold.tolist(), widths=WIDTHS,
                predicted={k: torch.cat(v).tolist() for k, v in predicted.items()})


@torch.inference_mode()
def probe(components, coupler, editor, fold, nets, targets, count=64):
    """Separate reading a transfer from preserving it in a sampled completion."""
    _, model, codec, bpe, _ = components
    device = next(model.parameters()).device
    scenes, (a, b) = roles.transfers(bpe, count)
    logits_by_arm = {arm: [] for arm in ARMS}
    outputs = {mode: [] for mode in (DIRECT, *ARMS)}
    for j, batch in enumerate(scenes.split(2)):
        ids = batch.flatten(0, 2).to(device)
        codes, zs = codec.vq.z_to_idx(codec.encode_z(ids), return_zhats=True)
        levels = codes.split(list(model.levels), 1)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            inputs = [(level_output(model, codec, bpe.eos_token_id, zs[i-1], i), levels[i])
                      for i in range(3, 7)]
            prefix = {}
            for arm, net in nets.items():
                state, readouts = None, []
                for logits, level in inputs:
                    _, state = net(logits, level[:, ::2], state if arm == "carry" else None)
                    if logits.size(1) == 32:
                        prefix[arm] = state
                    readouts.append(net.names(state[:, 2:]).float())
                logits_by_arm[arm].append(torch.stack(readouts, 1).cpu())
            for mode in outputs:
                recipe(components, coupler, editor, fold, nets, DIRECT, len(ids))
                # Prime the exact same sampler used by generation. Only real levels
                # 1-5 are available. Predictions at levels 6-8 see no reference codes.
                if mode in nets:
                    model.pair_sampler = memory_sampler(coupler, nets[mode], mode == "carry", .5,
                                                        initial_state=prefix[mode])
                torch.manual_seed(730000+j)
                z = zs[4]
                for i in range(5, 8):
                    z = refine(model, codec, bpe.eos_token_id, z, i, "sample")
                result = codec.decoder(z).argmax(-1)
                for _ in range(2):
                    result, _ = editor.edit(result, .60)
                outputs[mode].append(fold(result).cpu())
    model.pair_sampler = None
    # Form zero puts the giver first. The last two forms reverse surface order.
    gold = targets.names.cpu()[scenes[:, 0, :, :][:, :, [a, b]]]
    report = dict(scenes=count, forms=roles.FORMS, readout={}, completion={})
    for arm, batches in logits_by_arm.items():
        scores = torch.cat(batches).reshape(count, 4, 2, 4, 2, -1)
        labels = gold[:, None, :, None, :].expand(*scores.shape[:-1])
        correct = scores.argmax(-1).eq(labels).all(-1)
        margin = (scores.gather(-1, labels.unsqueeze(-1)) -
                  scores.gather(-1, labels.flip(-1).unsqueeze(-1))).squeeze(-1).sum(-1)
        report["readout"][arm] = dict(
            exact_both=correct.sum((0, 2)).tolist(),
            forced_choice=((margin > 1e-6).float() + .5*(margin.abs() <= 1e-6)).sum((0, 2)).tolist(),
            retrieval=[roles.retrieval(scores[:, :, :, i].softmax(-1)) for i in range(4)])
    for mode, batches in outputs.items():
        result = torch.cat(batches).reshape_as(scenes)
        # Accept all four equivalent phrasings at the fixed span, provided they
        # are visible before EOS. Also report exact surface recovery separately.
        active = result[:, :, :, :b+2].ne(bpe.eos_token_id).all(-1)
        matches = result[:, :, None, :, a:b+2].eq(scenes[:, None, :, :, a:b+2]).all(-1)
        recovered = matches.any(2) & active
        reversed_roles = (result[:, :, None, :, a:b+2] ==
                          scenes.flip(2)[:, None, :, :, a:b+2]).all(-1).any(2) & active
        report["completion"][mode] = dict(
            equivalent=recovered.sum((0, 2)).tolist(), reversed=reversed_roles.sum((0, 2)).tolist(),
            exact=((result[..., a:b+2] == scenes[..., a:b+2]).all(-1) & active).sum((0, 2)).tolist(),
            recovered_by_scene=recovered.sum((1, 2)).tolist())
    return report


def main(out, worker):
    deadline = time.monotonic() + 16200
    out.mkdir(exist_ok=False)
    components = ts.load_hierarchy("cuda", .5, 1.)
    _, model, codec, bpe, _ = components
    model.requires_grad_(False)
    codec.requires_grad_(False)
    root = Path("/kaggle/input")
    checkpoint, = root.rglob("coupling-v2-worker1.pt")
    coupler = load_conditioned(model, codec, checkpoint).requires_grad_(False)
    editor = load_editor(root, bpe, "cuda").requires_grad_(False)
    fold = replay.duplicate_filter(bpe, "cuda")
    targets = roles.RoleTargets(bpe, "cuda")
    torch.manual_seed(90100+worker)
    net = StoryMemory(model, codec).to("cuda")
    nets = {"reset": net, "carry": copy.deepcopy(net)}
    train(out, worker, model, codec, bpe, nets, targets, deadline)
    ts.save(out/"mentions.json", natural_probe(components, nets, targets, worker))
    ts.save(out/"roles.json", probe(components, coupler, editor, fold, nets, targets))

    def build(depth, mode, size=16):
        eager, run, refresh, cfg = recipe(components, coupler, editor, fold, nets, mode, size)
        generate = replay.capture(run, refresh, size)
        replay.verify(eager, generate, size)
        print("Verified graph", worker, mode, size, flush=True)
        return generate, dict(cfg, cuda_graph=True)

    batch_seeds = seeds(worker)
    for depth, mode in (reversed(CASES) if worker else CASES):
        generate, _ = build(depth, mode, 1)
        _, timings = ts.benchmark(generate, bpe, [s+1000 for s in batch_seeds[:32]], 1, 1, "cuda")
        ts.save(out/f"latency-{depth}-{mode}.json", timings)
        del generate
    benchmark_cases(out, worker, batch_seeds, bpe, CASES, build)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
