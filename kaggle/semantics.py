"""Resample the NCM hierarchy after each frozen prefix of concept levels."""
import re
import sys
from pathlib import Path

import numpy as np
import torch

import tinystories as ts
from refinement import level_output, refine


COUNT = 512  # per worker
BATCH = 16
PAIRS = [("Lily", "Lucy"), ("Tim", "Tom"), ("Sue", "Amy"), ("Sam", "Ben"),
         ("Max", "Bob"), ("Anna", "Sara"), ("Mia", "Emma"), ("Jack", "John")]
SWAP = {a: b for x, y in PAIRS for a, b in [(x, y), (y, x)]}


def validation_records(bpe, worker, count=COUNT):
    path = ts.fetch("hazyresearch/ncm-datasets", "tinystories/valid_bpe_8192.bin")
    stream = np.memmap(path, mode="r", dtype="<u2")
    ends = np.flatnonzero(stream == bpe.eos_token_id)
    starts = np.r_[0, ends[:-1] + 1]
    pool = starts[ends - starts >= ts.LENGTH]
    # Exclude the earlier refinement diagnostics and the benchmark reference texts.
    used = [starts[np.random.default_rng(20261215).choice(len(ends), 192, replace=False)]]
    for seed in (12000, 12001):
        used.append(np.random.default_rng(seed).choice(pool, 192, replace=False))
    pool = np.setdiff1d(pool, np.concatenate(used))
    selected = np.random.default_rng(34710).choice(pool, 2*count, replace=False)[worker::2]
    tokens = np.stack([stream[i:i+ts.LENGTH] for i in selected]).astype("int64")
    return selected, tokens


def rename(bpe, ids):
    """Change one recurring name only if all occurrences are whole BPE tokens."""
    text = bpe.decode(ids)
    names = re.findall(r"\b(?:" + "|".join(SWAP) + r")\b", text)
    for old in dict.fromkeys(names):
        new = SWAP[old]
        if names.count(old) < 2 or new in names:
            continue
        target = re.sub(r"\b" + old + r"\b", new, text)
        changed = bpe.encode(target)
        if len(changed) != len(ids):
            continue
        positions = [i for i, (a, b) in enumerate(zip(ids, changed)) if a != b]
        if len(positions) == names.count(old) and all(
                bpe.decode([ids[i]]).strip() == old and bpe.decode([changed[i]]).strip() == new
                for i in positions):
            return changed, dict(old=old, new=new, positions=positions)
    return ids, None


def code_stats(model, codec, eos, real, generated, codes, temperatures):
    """Teacher-forced next-code loss at unit and sampling temperatures."""
    rows = []
    targets = codes.split(list(model.levels), dim=1)
    for i, temp in enumerate(temperatures, 1):
        target = targets[i].unsqueeze(-1)
        logits = level_output(model, codec, eos, real[i-1], i)
        free = level_output(model, codec, eos, generated[i-1], i)
        p = (logits / temp).log_softmax(-1)
        q = (free / temp).log_softmax(-1)
        rows.append(torch.stack([
            -logits.log_softmax(-1).gather(-1, target).mean(),
            -p.gather(-1, target).mean(),
            -(p.exp()*p).sum(-1).mean(),
            -(q.exp()*q).sum(-1).mean(),
            (logits.argmax(-1, keepdim=True) == target).float().mean(),
        ]))
    return torch.stack(rows).cpu().numpy()


def branch(model, codec, eos, levels, seed):
    """Couple original and edited draws with the same RNG stream at each cut."""
    outputs = []
    for depth, z in enumerate(levels, 1):
        torch.manual_seed(seed + depth)
        for i in range(depth, len(levels)):
            z = refine(model, codec, eos, z, i, "sample")
        outputs.append(codec.decoder(z).argmax(-1))
    return torch.stack(outputs, 1).cpu().numpy().astype("uint16")


@torch.inference_mode()
def run(out, worker, device="cuda", count=COUNT, batch=BATCH):
    out.mkdir(exist_ok=False)
    sample, model, codec, bpe, info = ts.load_hierarchy(device, .5, 1.)
    starts, ids = validation_records(bpe, worker, count)
    edited, edits = zip(*(rename(bpe, row) for row in ids.tolist()))
    eos = bpe.eos_token_id
    data = {key: [] for key in ("real", "edited", "generated", "stats", "same_prefix")}
    for offset in range(0, count, batch):
        seed = 400000 + 100000*worker + 100*offset
        def encode(rows):
            tokens = torch.tensor(rows[offset:offset+batch], device=device)
            return codec.vq.z_to_idx(codec.encode_z(tokens), return_zhats=True)

        codes, real = encode(ids)
        other_codes, other = encode(edited)
        same = (codes == other_codes).int().cumprod(1)
        data["same_prefix"].append(same[:, np.cumsum(info["levels"])-1].bool().cpu().numpy())
        torch.manual_seed(seed)
        generated = sample(len(codes), 12, True).unbind(1)
        data["stats"].append(code_stats(model, codec, eos, real, generated, codes, info["temperatures"]))
        data["real"].append(branch(model, codec, eos, real, seed))
        data["edited"].append(branch(model, codec, eos, other, seed))
        data["generated"].append(branch(model, codec, eos, generated, seed + 20))
        print(f"Worker {worker} finished {offset + len(codes)} examples", flush=True)
    np.savez_compressed(out/"branches.npz", starts=starts, ids=ids, renamed=edited,
                        **{k: np.stack(v) if k == "stats" else np.concatenate(v) for k, v in data.items()})
    ts.save(out/"manifest.json", dict(worker=worker, batch=batch, count=count, model=info,
                                    dtype="fp32", torch=torch.__version__, revisions=ts.REVISIONS,
                                    hardware=torch.cuda.get_device_name() if device == "cuda" else device,
                                    edits=edits))


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
