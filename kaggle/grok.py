"""Delayed generalization test for a parallel top-four token selector."""
import copy
import math
import sys
import time
from itertools import count as steps_from
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import tinystories as ts


class Corrector(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(8192, 32)
        self.norm = nn.LayerNorm(384)
        self.net = nn.Sequential(nn.Conv1d(516, 192, 3, padding=1), nn.GELU(),
                                 nn.Conv1d(192, 192, 3, padding=1), nn.GELU(),
                                 nn.Conv1d(192, 4, 1))

    def forward(self, z, ids, gaps):
        features = torch.cat((self.norm(z), self.emb(ids).flatten(2), gaps.clamp(min=-20)/5), -1)
        return self.net(features.transpose(1, 2)).transpose(1, 2)


def candidates(logits):
    scores, ids = logits.topk(4, dim=-1)
    return ids, scores - scores[..., :1]


@torch.no_grad()
def dataset(latent, decoder, seed, count):
    torch.manual_seed(seed)
    batches = []
    for _ in range(count // 16):
        trajectory = latent(16, 12, True)
        z = trajectory[:, 9].contiguous().clone()
        ids, gaps = candidates(decoder(z))
        target = decoder(trajectory[:, -1]).argmax(-1)
        match = ids.eq(target.unsqueeze(-1))
        labels = match.long().argmax(-1).masked_fill(~match.any(-1), -100)
        batches.append((z, ids, gaps, labels))
    return tuple(torch.cat(parts) for parts in zip(*batches))


@torch.no_grad()
def evaluate(net, data):
    z, ids, gaps, labels = data
    scores = torch.cat([net(*batch) for batch in zip(z.split(32), ids.split(32), gaps.split(32))])
    loss = F.cross_entropy(scores.flatten(0, 1), labels.flatten()).item()
    accuracy = {str(w): (scores + w*gaps).argmax(-1).eq(labels).float().mean().item()
                for w in (0., .1, .25, .5, 1.)}
    return dict(loss=loss, accuracy=accuracy, plain=labels.eq(0).float().mean().item(),
                ceiling=labels.ne(-100).float().mean().item())


def train(root, latent, decoder, decay, count, steps, deadline=None):
    train_data = dataset(latent, decoder, 10001, count)
    valid = dataset(latent, decoder, 10002, 128)
    torch.manual_seed(10003)
    net = Corrector().cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=decay)
    history = []
    best = -1
    snapshots = {}
    start = time.monotonic()
    for step in steps_from():
        finished = step == steps if deadline is None else step >= 8000 and time.monotonic() >= deadline
        interval = 500 if step <= 100000 else 5000
        if finished or step in (0, 50, 100, 250) or step % interval == 0:
            tr, val = evaluate(net, train_data), evaluate(net, valid)
            if not all(math.isfinite(x['loss']) for x in (tr, val)):
                raise ArithmeticError(f'Nonfinite loss at step {step}')
            history.append(dict(step=step, seconds=time.monotonic()-start, train=tr, valid=val))
            ts.save(root/'history.json', history)
            print(step, tr['accuracy']['0.0'], val['accuracy']['0.0'], flush=True)
            if step:
                weight = max(val['accuracy'], key=val['accuracy'].get)
                snapshot = (step, float(weight), copy.deepcopy(net.state_dict()))
                if step == 250:
                    snapshots['early'] = snapshot
                if step == 8000:
                    snapshots['original'] = snapshot
                if val['accuracy'][weight] > best:
                    best = val['accuracy'][weight]
                    snapshots['best'] = snapshot
                snapshots['last'] = snapshot
                if finished or step % 5000 == 0:
                    path = root / 'progress.tmp'
                    torch.save(dict(step=step, count=count, decay=decay, snapshots=snapshots,
                                    optimizer=optimizer.state_dict(), rng=torch.cuda.get_rng_state(),
                                    history=history), path)
                    path.replace(root / 'progress.pt')
        if finished:
            break
        ix = torch.randint(count, (16,), device='cuda')
        z, ids, gaps, labels = (x[ix] for x in train_data)
        loss = F.cross_entropy(net(z, ids, gaps).flatten(0, 1), labels.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return net, snapshots


def main(root, decay, count=512, steps=8000, seconds=0):
    deadline = time.monotonic() + seconds if seconds else None
    if count < 16 or count % 16 or steps < 8000 or steps % 500:
        raise ValueError("Require whole batches and a final evaluation step")
    root.mkdir(exist_ok=False)
    latent, decoder, bpe, info = ts.load_ncm('cuda', .5, 1., 10, return_components=True)
    net, snapshots = train(root, latent, decoder, decay, count, steps, deadline)
    steps = snapshots['last'][0]
    first_seed = 50 if seconds else (36 if steps > 8000 else 30)
    seeds = list(range(first_seed, first_seed + 6))
    ar, tokenizer, ar_info = ts.load_ar('cuda')
    ar_rows, ar_time = ts.benchmark(ar, tokenizer, seeds, 32, 16, 'cuda')
    del ar, tokenizer
    reference = ts.load_transformer('openai-community/gpt2', 'cuda')
    validation = ts.validation(bpe, 192)
    for name in ('plain', 'full', 'early', 'last', 'best', 'original'):
        folder = root/name
        folder.mkdir()
        depth = 12 if name == 'full' else 10
        step = weight = None
        if name in snapshots:
            step, weight, state = snapshots[name]
            net.load_state_dict(state)
            net.eval()
            torch.save(state, folder/'corrector.pt')

        def generate(size):
            z = latent(size, depth)
            logits = decoder(z)
            if step is None:
                return logits.argmax(-1)
            ids, gaps = candidates(logits)
            rank = (net(z, ids, gaps) + weight*gaps).argmax(-1, keepdim=True)
            return ids.gather(-1, rank).squeeze(-1)

        rows, timings = ts.benchmark(generate, bpe, seeds, 32, 16, 'cuda')
        manifest = dict(models=dict(ncm=dict(info, depth=depth), ar=ar_info),
                        seeds=seeds, samples_per_seed=32, batch=16, max_native_tokens=128,
                        ncm_temperature=.5, weight_decay=decay, step=step, gap_weight=weight,
                        training_count=count, training_steps=steps,
                        parameters=sum(p.numel() for p in net.parameters()) if step else 0,
                        hardware=torch.cuda.get_device_name(), revisions=ts.REVISIONS)
        for key, value in dict(manifest=manifest, ncm=rows, ncm_timings=timings,
                               ar=ar_rows, ar_timings=ar_time, validation=validation).items():
            ts.save(folder/(key+'.json'), value)
        ts.score(folder, 'cuda', reference)


if __name__ == '__main__':
    main(Path(sys.argv[1]), float(sys.argv[2]), *map(int, sys.argv[3:]))
