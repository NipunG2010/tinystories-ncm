"""Paired decoder adaptation on two T4s. Each card runs both objectives."""
import copy
import hashlib
import math
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

import depth
import replay
import tinystories as ts
from refinement import fastest_ar
from residual import draft, story_starts, training_data
from semantics import SWAP, rename, validation_records


BATCH = 96
PAIRS = 1024
ARMS = ("frozen", "uniform", "identity")
DEPTHS = (6, 5, 7)
NAME = re.compile(r"\b(?:" + "|".join(SWAP) + r")\b")
PRONOUN = re.compile(r"\b(?:he|she|him|her|his|hers|they|them|their)\b", re.I)


def alternatives(bpe, device):
    """Same spacing and case. Exclude pieces inside longer words."""
    groups = [list(SWAP), ["he", "she", "they"], ["He", "She", "They"],
              ["him", "her", "his", "hers", "them", "their"]]
    vocab = len(bpe.vocab)
    choices = torch.full((vocab, max(map(len, groups))), -1, dtype=torch.long)
    for group in groups:
        ids = [x[0] for word in group if len(x := bpe.encode(" " + word)) == 1]
        if len(ids) < 2 or len(set(ids)) != len(ids):
            raise ValueError("Unexpected contrast vocabulary")
        choices[ids, :len(ids)] = torch.tensor(ids)
    boundary = torch.tensor([not bpe.decode([i])[:1].isalpha() for i in range(vocab)])
    return choices.to(device), boundary.to(device)


def objective(logits, tokens, table, weight):
    """CE plus within-class CE, normalized by the full token count."""
    base = F.cross_entropy(logits.flatten(0, 1), tokens.flatten())
    choices, boundary = table
    # A truncated last token has no observed right boundary.
    options = choices[tokens[:, :-1]]
    active = (options[..., 0] >= 0) & boundary[tokens[:, 1:]]
    values = logits[:, :-1].gather(2, options.clamp_min(0)).float()
    values = values.masked_fill(options < 0, -1e9)
    gold = logits[:, :-1].gather(2, tokens[:, :-1, None]).squeeze(-1).float()
    extra = (values.logsumexp(-1) - gold).masked_fill(~active, 0.).sum() / tokens.numel()
    return base + weight * extra


def test_pairs(bpe, count=PAIRS):
    """Exclude the two earlier semantics shards and duplicates in either direction."""
    data = np.memmap(ts.fetch("hazyresearch/ncm-datasets", "tinystories/valid_bpe_8192.bin"),
                     dtype="<u2", mode="r")
    seen = set()
    for worker in (0, 1):
        for row in validation_records(bpe, worker)[1].tolist():
            seen.update((tuple(row), tuple(rename(bpe, row)[0])))
    pairs, starts = [], []
    for start in np.random.default_rng(321017).permutation(story_starts(data, bpe.eos_token_id)):
        ids = data[start:start+ts.LENGTH].tolist()
        if tuple(ids) in seen:
            continue
        changed, edit = rename(bpe, ids)
        if edit is None or tuple(changed) in seen:
            continue
        pairs.append([ids, changed])
        starts.append(int(start))
        seen.update((tuple(ids), tuple(changed)))
        if len(pairs) == count:
            return np.asarray(starts), np.asarray(pairs)
    raise RuntimeError("Insufficient distinct rename pairs")


def adapt(folder, worker, model, codec, bpe, pairs, deadline):
    train, _, order = training_data(bpe.eos_token_id, exclude=pairs[:, 1])
    history = dict(worker=worker, train_windows=len(order), batch=BATCH, snapshots=[],
                   split_sha256=hashlib.sha256(order.tobytes()).hexdigest())
    rng = np.random.default_rng(321100 + worker)
    torch.manual_seed(321200 + worker)
    table = alternatives(bpe, "cuda")
    # Eval mode disables dropout. Both arms start from identical weights,
    # train on the same sampled latent, and skip overflows together.
    copies = [copy.deepcopy(codec.decoder).requires_grad_(True).eval() for _ in range(2)]
    optimizer = torch.optim.AdamW([{"params": net.parameters()} for net in copies],
                                  lr=3e-5, weight_decay=.01, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=512)
    begin = time.monotonic()
    if deadline - begin < 1800:
        raise RuntimeError("Insufficient time after setup")
    step = skipped = 0
    epoch_steps = len(order) // BATCH
    while True:
        offset = step % epoch_steps * BATCH
        if offset == 0:
            rng.shuffle(order)
        rows = train[order[offset:offset+BATCH, None] + np.arange(ts.LENGTH)]
        tokens = torch.as_tensor(rows.astype("int64"), device="cuda")
        # Mix undamaged encodings and sampled suffixes. Same mixture on both arms.
        cut = (9, 7, 6, 5)[step % 4]
        with torch.autocast("cuda"):
            z, _ = draft(model, codec, bpe.eos_token_id, tokens, 9, 9-cut)
        step += 1
        fraction = min(1., (time.monotonic()-begin) / (deadline-begin))
        lr = 3e-5 * min(1., step/300) * (.55 + .45*math.cos(math.pi*fraction))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for net, weight in zip(copies, (0., 4.), strict=True):
            with torch.autocast("cuda"):
                loss = objective(net(z), tokens, table, weight)
            scaler.scale(loss).backward()
            losses.append(loss.detach())
        scaler.unscale_(optimizer)
        for net in copies:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped += int(scaler.get_scale() < scale)
        stop = time.monotonic() >= deadline
        if step in (1, 20) or step % 500 == 0 or stop:
            values = torch.stack(losses).tolist()
            if not all(map(math.isfinite, values)) or scaler.get_scale() < 1e-5:
                raise RuntimeError("Unstable optimization")
            event = dict(step=step, skipped=skipped, lr=lr, seconds=time.monotonic()-begin,
                         peak_bytes=torch.cuda.max_memory_allocated(), cut=cut, losses=values)
            print("Training", worker, event, flush=True)
            history["snapshots"].append(event)
            state = {k: net.state_dict() for k, net in zip(ARMS[1:], copies, strict=True)}
            temp = folder/"next.pt"
            torch.save(dict(step=step, weights=state), temp)
            temp.replace(folder/"decoders.pt")
            ts.save(folder/"history.json", history)
        if stop:
            break
    if step - skipped < 500:
        raise RuntimeError("Too few updates to analyze")
    return dict(zip(ARMS, [codec.decoder, *copies], strict=True))


def sequences(bpe, rows, pattern):
    return [pattern.findall(ts.decoded(row, bpe)["text"]) for row in rows.tolist()]


def paired_interval(delta):
    values, counts = np.unique(delta, return_counts=True)
    n = len(delta)
    draws = np.random.default_rng(321411).multinomial(n, counts/n, size=10000) @ values / n
    return dict(delta=float(np.mean(delta)), interval95=np.quantile(draws, [.025, .975]).tolist(),
                wins=int((delta > 0).sum()), losses=int((delta < 0).sum()), pairs=n)


def retention(bpe, inputs, outputs):
    result = {}
    for label, pattern in (("names", NAME), ("pronouns", PRONOUN)):
        gold = sequences(bpe, inputs.reshape(-1, ts.LENGTH), pattern)
        include = np.array([bool(gold[i]) and bool(gold[i+1]) for i in range(0, len(gold), 2)])
        if not include.any():
            continue
        flags = {}
        for arm, rows in outputs.items():
            observed = sequences(bpe, rows.reshape(-1, ts.LENGTH), pattern)
            exact = np.array([x == y for x, y in zip(gold, observed, strict=True)])
            flags[arm] = exact.reshape(-1, 2).all(1)[include].astype(int)
        result[label] = dict(successes={k: int(v.sum()) for k, v in flags.items()},
                             versus_uniform=paired_interval(flags["identity"]-flags["uniform"]),
                             versus_frozen=paired_interval(flags["identity"]-flags["frozen"]))
    return result


@torch.inference_mode()
def controlled(parts, nets, editor, fold, worker, inputs, cut, device="cuda"):
    _, model, codec, bpe, _ = parts
    rows = {arm: [] for arm in nets}
    with torch.autocast(device, enabled=device == "cuda"):
        for i, batch in enumerate(torch.as_tensor(inputs, device=device).split(16)):
            sides = []
            for version in batch.unbind(1):
                torch.manual_seed(11000000 + worker*10000 + cut*1000 + i)
                z, _ = draft(model, codec, bpe.eos_token_id, version, 9, 9-cut)
                sides.append(z)
            z = torch.stack(sides, dim=1).flatten(0, 1)
            for arm, net in nets.items():
                raw = net(z).argmax(-1)
                final = fold(editor.edit(editor.edit(raw, .60)[0], .60)[0])
                rows[arm].append(torch.stack((raw, final), 1).cpu().numpy().astype(np.uint16))
    return {k: np.concatenate(v).reshape(len(inputs), 2, 2, ts.LENGTH) for k, v in rows.items()}


def block_comparison(records):
    """Resample complete timing blocks on this card, preserving arm alignment."""
    n = depth.TEST_BLOCKS
    rng = np.random.default_rng(321412)
    weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=10000)]) / n
    metrics = {}
    for arm, data in records.items():
        rows, times = data["rows"], data["times"]
        if len(times) != n*depth.BLOCK or len(rows) != len(times)*depth.BATCH:
            raise ValueError("Incomplete panel")
        totals = [depth.block_totals(rows[j*depth.BATCH:(j+depth.BLOCK)*depth.BATCH],
                                     times[j:j+depth.BLOCK]) for j in range(0, len(times), depth.BLOCK)]
        metrics[arm] = depth.metrics(weights @ np.array(totals))
    results = {}
    for control in ("neo", "frozen", "uniform"):
        results[control] = {}
        for key in ("wps", "ppl", "diversity", "repeat", "length"):
            a, b = metrics["identity"][key], metrics[control][key]
            diff = key in ("repeat", "diversity")
            x = a-b if diff else a/b
            results[control][key] = dict(estimate=float(x[0]), kind="difference" if diff else "ratio",
                                         interval95=np.quantile(x[1:], [.025, .975]).tolist())
    return results


def benchmark(folder, worker, parts, coupler, editor, fold, nets):
    """Rotate order inside each timed block. Hold the generator and its draws fixed."""
    start = 12000000 + worker*10000
    _, _, mode = fastest_ar(folder, worker, list(range(start, start+8)))
    neo, neo_bpe, _ = ts.load_ar("cuda", native_half=mode["dtype"] == "fp16")
    graphs = {"neo": neo}
    for arm, decoder in nets.items():
        # Each graph owns a separate live decoder. Only construction needs
        # this binding, the replayed graph has fixed parameter addresses.
        parts[2].decoder = decoder
        eager, fn, refresh, _ = replay.recipe(parts, coupler, editor, None, 9,
                                              replay.calibration.DIRECT, 16, fold)
        graph = replay.capture(fn, refresh, 16)
        replay.verify(eager, graph, 16)
        graphs[arm] = graph
    parts[2].decoder = nets["frozen"]
    records = {arm: dict(rows=[], times=[]) for arm in graphs}
    arms = list(graphs)
    if worker:
        arms.reverse()
    for block in range(depth.TEST_BLOCKS):
        first = start+100+depth.BLOCK*block
        seeds = list(range(first, first+depth.BLOCK))
        for arm in arms:
            with torch.autocast("cuda", enabled=arm != "neo" or mode["dtype"] == "amp"):
                rows, times = ts.benchmark(graphs[arm], neo_bpe if arm == "neo" else parts[3],
                                           seeds, 16, 16, "cuda", verbose=False)
            records[arm]["rows"].extend(rows)
            records[arm]["times"].extend(times)
        arms = arms[1:] + arms[:1]
        print("Timing", worker, block+1, flush=True)
    graphs.clear()
    ts.score_gpt2(records, "cuda")
    summary = {}
    for arm, data in records.items():
        rows = data["rows"]
        scores = ts.summarize(rows, data["times"])
        triples = []
        for row in rows:
            words = ts.words_in(row["text"])
            triples.extend(zip(words, words[1:], words[2:]))
        scores["distinct3"] = len(set(triples))/len(triples)
        summary[arm] = scores
        ts.save(folder/f"{arm}.json", data)
    for scores in summary.values():
        scores["speed_vs_neo"] = scores["words_per_second"]/summary["neo"]["words_per_second"]
    return dict(neo_dtype=mode["dtype"], metrics=summary, identity_vs=block_comparison(records))


def run(folder, worker, deadline, weights):
    if worker not in (0, 1) or torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected one isolated T4 per worker")
    folder.mkdir()
    parts = ts.load_hierarchy("cuda", .5, 1.)
    _, model, codec, bpe, _ = parts
    model.requires_grad_(False)
    codec.requires_grad_(False)
    coupler = replay.load_conditioned(model, codec, weights/"coupling-v2-worker1.pt")
    editor = replay.load_editor(weights, bpe, "cuda")
    fold = replay.duplicate_filter(bpe, "cuda", long_runs=True)
    eager, fn, refresh, config = replay.recipe(parts, coupler, editor, None, 9,
                                               replay.calibration.DIRECT, 16, fold)
    starts, pairs = test_pairs(bpe)
    ts.save(folder/"manifest.json", dict(worker=worker, config=config, long_runs=True,
            revisions=ts.REVISIONS, hardware=torch.cuda.get_device_name(), torch=torch.__version__,
            starts=starts.tolist(), arms=ARMS, depth=9, cuts=DEPTHS, weight=4,
            trainable=sum(p.numel() for p in codec.decoder.parameters())))
    # Check capture, both external models and scoring before the long fit.
    graph = replay.capture(fn, refresh, 16)
    replay.verify(eager, graph, 16)
    del graph
    neo, tokenizer, _ = ts.load_ar("cuda")
    examples, _ = ts.benchmark(neo, tokenizer, [321800 + worker], 2, 2, "cuda", verbose=False)
    del neo
    ts.score_rows(examples, "cuda", ts.load_transformer("openai-community/gpt2", "cuda"))
    ts.save(folder/"preflight.json", examples)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    nets = adapt(folder, worker, model, codec, bpe, pairs, deadline)
    for net in nets.values():
        net.requires_grad_(False)
    torch.cuda.empty_cache()
    report = {}
    for cut in DEPTHS:
        outputs = controlled(parts, nets, editor, fold, worker, pairs, cut)
        np.savez_compressed(folder/f"cut{cut}.npz", inputs=pairs, starts=starts, **outputs)
        for stage, name in enumerate(("raw", "final")):
            report[f"cut{cut}_{name}"] = retention(bpe, pairs, {k: v[:, :, stage] for k, v in outputs.items()})
        ts.save(folder/"retention.json", report)
    report["free"] = benchmark(folder, worker, parts, coupler, editor, fold, nets)
    ts.save(folder/"summary.json", report)
    print("Complete", worker, report["cut6_final"]["names"], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4]))
