"""One parallel edit pass after frozen TinyStories generation."""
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
from coupling import CHECKPOINT_SHA256, load_conditioned, prepare_case
from residual import benchmark_cases, training_data
from semantics import SWAP


KEEP, REPLACE, DELETE, INSERT = range(4)
WIDTH = 512
BATCH = 192
CASES = [(12, "plain"), (10, "twice-early"), (10, "twice-early-edit"),
         (10, "twice-early-strict"), (10, "twice-coupled"), (10, "twice-coupled-edit"),
         (9, "early"), (9, "early-edit")]


def pack(first, second, keep_first, keep_second, fill):
    """Interleave two slots per position, compact, and cap at the input length."""
    values = torch.stack((first, second), -1).flatten(1)
    present = torch.stack((keep_first, keep_second), -1).flatten(1)
    # Invalid slots sort after all valid slots. No collisions in scatter writes.
    order = (~present).int().argsort(dim=1, stable=True)[:, :first.size(1)]
    return values.gather(1, order).masked_fill(~present.gather(1, order), fill)


def name_table(bpe, device):
    table = torch.arange(8192, device=device)
    for old, new in SWAP.items():
        for prefix in ("", " "):
            a, b = bpe.encode(prefix+old), bpe.encode(prefix+new)
            if len(a) == len(b) == 1:
                table[a[0]] = b[0]
    return table


def corrupt(clean, pad, names, targeted, rng):
    """Create known edit targets without shifting the alignment of later labels."""
    batch, length = clean.shape
    def rand(*size):
        return torch.rand(size, device=clean.device, generator=rng)

    # Clean rows teach restraint. Don't omit a token that also owns an edit.
    rate = rand(batch, 1)
    mark = rand(batch, length) < torch.where(rate < .125, 0., .025 + .14*rate)
    mark = mark & ~F.pad(mark[:, :-1], (1, 0))
    kind, source = rand(batch, length), rand(batch, length)
    omit = mark & (kind < .30)
    omit[:, -1] = False
    extra = mark & (kind >= .30) & (kind < .60)
    replace = mark & (kind >= .60)
    index = torch.randint(length, clean.shape, device=clean.device, generator=rng)
    random = clean.roll(1, 0).gather(1, index)
    # The control uses tokens from other stories. The second arm also sees
    # duplicate words, nearby confusions and swaps of single-token names.
    if targeted:
        local = clean.gather(1, index)
        alt = torch.where(source < .55, local, random)
        alt = torch.where((names[clean] != clean) & (source < .8), names[clean], alt)
        added = torch.where(source < .5, clean, torch.where(source < .75, local, random))
    else:
        alt = added = random
    replace = replace & alt.ne(clean)
    keep = ~omit.roll(1, 1)
    noisy = pack(torch.where(replace, alt, clean), added, keep, extra, pad)
    actions = torch.where(omit, INSERT, torch.where(replace, REPLACE, KEEP))
    targets = torch.where(omit, clean.roll(-1, 1), clean)
    labels = pack(actions, torch.full_like(clean, DELETE), keep, extra, -100)
    words = pack(targets, clean, keep, extra, pad)
    return noisy, labels, words


def apply_edits(ids, action, words, pad):
    first = torch.where(action == REPLACE, words, ids)
    return pack(first, words, action != DELETE, action == INSERT, pad)


class Editor(nn.Module):
    """Predict one action per token and a word for each insert or replacement."""
    def __init__(self, eos, pad):
        super().__init__()
        self.eos, self.pad = eos, pad
        self.token = nn.Embedding(8192, WIDTH, padding_idx=pad)
        nn.init.normal_(self.token.weight, std=.02)
        self.position = nn.Parameter(torch.randn(ts.LENGTH, WIDTH) * .1)
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(WIDTH, 8, 4*WIDTH, dropout=.1, activation="gelu",
                                       norm_first=True) for _ in range(6)])
        self.norm = nn.LayerNorm(WIDTH)
        self.action = nn.Linear(WIDTH, 4)
        self.operation = nn.Embedding(4, WIDTH)
        self.head = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.LayerNorm(WIDTH))

    def forward(self, ids):
        x = self.token(ids) * math.sqrt(WIDTH) + self.position[:ids.size(1)]
        h = self.norm(self.blocks(x.transpose(0, 1)).transpose(0, 1))
        return h, self.action(h)

    def predict_words(self, h, op):
        return F.linear(self.head(h + self.operation(op)), self.token.weight)

    def loss(self, noisy, labels, words):
        h, logits = self(noisy)
        positions = (labels == INSERT) | (labels == REPLACE)
        scores = self.predict_words(h[positions], labels[positions])
        tag = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum")
        word = F.cross_entropy(scores, words[positions], reduction="sum")
        return (tag + word) / labels.ne(-100).sum().clamp_min(1)

    def edit(self, ids, threshold):
        active = ids.eq(self.eos).cumsum(1).eq(0) & ids.ne(self.pad)
        h, logits = self(ids.masked_fill(~active, self.pad))
        confidence, actions = logits.float().softmax(-1).max(-1)
        actions = actions.masked_fill(~active | (confidence < threshold), KEEP)
        # Bound the vocabulary projection to 12 candidate edits per passage.
        priority = confidence.masked_fill(actions == KEEP, -1.)
        indices = priority.topk(min(12, ids.size(1)), dim=1).indices
        candidates = actions.gather(1, indices)
        features = h.gather(1, indices.unsqueeze(-1).expand(-1, -1, WIDTH))
        scores = self.predict_words(features, candidates).float()
        prob, words = scores.softmax(-1).max(-1)
        safe = (prob >= .30) & words.ne(self.eos) & words.ne(self.pad)
        candidates = candidates.masked_fill((candidates != DELETE) & ~safe, KEEP)
        actions = torch.zeros_like(ids).scatter_(1, indices, candidates)
        replacements = torch.zeros_like(ids).scatter_(1, indices, words)
        return apply_edits(ids, actions, replacements, self.pad), actions


def train(out, net, bpe, worker, deadline, pilot):
    stream, dev, order = training_data(net.eos)
    names = name_table(bpe, "cuda")
    per_epoch = len(order) // BATCH
    steps = 12 if pilot else 6*per_epoch
    rng = torch.Generator(device="cuda").manual_seed(79012)
    validation_rng = torch.Generator(device="cuda").manual_seed(79013)
    shuffle = np.random.default_rng(79014)

    def read(offsets):
        data = stream[offsets[:, None] + np.arange(ts.LENGTH)]
        return torch.tensor(data.astype("int64"), device="cuda")

    # Identical validation mixtures on both cards, isolated from training RNG.
    dev_batches = []
    for j, chunk in enumerate(np.split(dev, 4)):
        clean = read(chunk)
        dev_batches.append((clean, corrupt(clean, net.pad, names, j % 2, validation_rng)))

    @torch.inference_mode()
    def evaluate():
        net.eval()
        with torch.autocast("cuda"):
            ce = torch.stack([net.loss(*batch) for _, batch in dev_batches]).mean()
            changed = torch.stack([net.edit(clean, .60)[1].ne(KEEP).float().mean()
                                   for clean, _ in dev_batches]).mean()
        net.train()
        return ce.item(), changed.item()

    history = dict(worker=worker, targeted=bool(worker), batch=BATCH, requested_steps=steps,
                   train_size=len(order), dev_starts=dev.tolist(), steps_per_epoch=per_epoch,
                   order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                   trainable=sum(p.numel() for p in net.parameters()), evaluations=[])
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-4, betas=(.9, .98), weight_decay=.01, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    best = math.inf
    start = time.monotonic()
    print("Training editor", worker, history["trainable"], len(order), steps, flush=True)
    for step in range(1, steps+1):
        offset = (step-1) % per_epoch * BATCH
        if offset == 0 and step > 1:
            shuffle.shuffle(order)
        batch = corrupt(read(order[offset:offset+BATCH]), net.pad, names, worker, rng)
        lr = 3e-4 * min(1., step / (5 if pilot else 750)) * (.55 + .45*math.cos(math.pi*step/steps))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            loss = net.loss(*batch)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scaler.step(optimizer)
        scaler.update()
        stop = step == steps or time.monotonic() >= deadline
        if step in (1, 10, 200) or step % 1000 == 0 or stop:
            ce, change = evaluate()
            if not math.isfinite(ce) or not math.isfinite(loss.item()) or scaler.get_scale() < 1e-5:
                raise RuntimeError("Editor optimization diverged")
            event = dict(step=step, dev_ce=ce, clean_edit_rate=change, train_ce=loss.item(), lr=lr,
                         peak_bytes=torch.cuda.max_memory_allocated(), seconds=time.monotonic()-start)
            print("Editor", worker, event, flush=True)
            history["evaluations"].append(event)
            if ce < best:
                torch.save(net.state_dict(), out/"best.pt")
                best, history["best_step"] = ce, step
            ts.save(out/"history.json", history)
        if stop:
            break
    net.load_state_dict(torch.load(out/"best.pt", map_location="cpu", weights_only=True))
    net.eval()
    return history["best_step"]


def main(out, worker, pilot):
    deadline = time.monotonic() + (900 if pilot else 29400)
    out.mkdir(exist_ok=False)
    sample, model, codec, bpe, info = ts.load_hierarchy("cuda", .5, 1.)
    checkpoint, = Path("/kaggle/input").rglob("coupling-v2-worker1.pt")
    coupler = load_conditioned(model, codec, checkpoint)
    torch.manual_seed(79011)
    editor = Editor(bpe.eos_token_id, bpe.pad_token_id).cuda()
    best = train(out, editor, bpe, worker, deadline, pilot)
    info["checkpoint_sha256"] = CHECKPOINT_SHA256
    seeds = list(range(5000, 5002) if pilot else range(5100, 5228))

    def prepare(depth, mode):
        label = mode.removesuffix("-edit").removesuffix("-strict")
        draft, settings = prepare_case(sample, model, codec, bpe, info, coupler, depth, label)
        threshold = .85 if mode.endswith("-strict") else .60 if mode.endswith("-edit") else None
        settings.update(editor_threshold=threshold, editor_step=best, targeted=bool(worker))
        if threshold is None:
            return draft, settings
        return lambda size: editor.edit(draft(size), threshold)[0], settings

    benchmark_cases(out, worker, seeds, bpe, CASES, prepare)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), bool(int(sys.argv[3])))
