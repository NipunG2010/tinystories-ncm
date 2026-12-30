"""Trace names through matched nine- and twelve-level drafts and frozen edits."""
from pathlib import Path
import sys

import numpy as np
import torch

import replay
import tinystories as ts
from refinement import refine
from semantics import rename, validation_records


BATCH = 16
FREE_BATCHES = 512
CUTS = (5, 7, 9)
DEPTHS = (9, 12)
STAGES = ("raw", "edit1", "edit2", "cleanup")


def seed(worker, cut, batch):
    return 9600000 + worker * 100000 + cut * 1000 + batch


def stages(codec, editor, fold, z):
    raw = codec.decoder(z).argmax(-1)
    once = editor.edit(raw, .60)[0]
    twice = editor.edit(once, .60)[0]
    return torch.stack((raw, once, twice, fold(twice)), dim=1)


@torch.inference_mode()
def run(out, worker, parts, coupler, editor, *, batches=FREE_BATCHES):
    if worker not in (0, 1) or not 1 <= batches <= FREE_BATCHES:
        raise ValueError("Invalid shard")
    out.mkdir(exist_ok=False)
    sample, model, codec, bpe, _ = parts
    device = next(model.parameters()).device
    fold = replay.duplicate_filter(bpe, device, long_runs=True)
    # Use the systems-v2 schedule and neighbor correction, holding cleanup
    # constant at both depths so the depth contrast isolates the suffix.
    refs, configs = {}, {}
    for depth in DEPTHS:
        refs[depth], _, _, configs[depth] = replay.recipe(
            parts, coupler, editor, None, depth, replay.calibration.DIRECT, BATCH, fold)

    def decode(levels):
        ids = torch.stack([stages(codec, editor, fold, z) for z in levels], dim=1)
        return ids.cpu().numpy().astype(np.uint16)

    def free(i):
        key = seed(worker, 0, i)
        torch.manual_seed(key)
        trajectory = sample(BATCH, 12, trajectory=True)
        rows = decode([trajectory[:, d-1] for d in DEPTHS])
        if i == 0:
            for j, depth in enumerate(DEPTHS):
                torch.manual_seed(key)
                expected = refs[depth](BATCH).cpu().numpy()
                if not np.array_equal(expected, rows[:, j, -1]):
                    raise RuntimeError(f"Depth {depth} disagrees with the frozen recipe")
        return rows

    def branch(tokens, i):
        # Each member of a rename pair has its own encoded prefix. Use
        # identical random draws across versions and keep the same path to 9.
        with torch.autocast(device.type, enabled=False):
            _, zs = codec.vq.z_to_idx(codec.encode_z(tokens), return_zhats=True)
        rows = []
        for cut in CUTS:
            torch.manual_seed(seed(worker, cut, i))
            z = zs[cut-1]
            levels = []
            for depth in range(cut, 13):
                if depth in DEPTHS:
                    levels.append(z)
                if depth < 12:
                    z = refine(model, codec, bpe.eos_token_id, z, depth, "sample")
            rows.append(decode(levels))
        return np.stack(rows, axis=1)

    starts, ids = validation_records(bpe, worker)
    pairs = [(s, row, changed) for s, row in zip(starts, ids.tolist(), strict=True)
             for changed, edit in [rename(bpe, row)] if edit is not None]
    selected, original, renamed = zip(*pairs)
    inputs = torch.tensor([original, renamed], device=device)
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        free_rows = [free(0)]
        paired = [np.concatenate([branch(batch, i) for i, batch in enumerate(version.split(BATCH))])
                  for version in inputs]
        np.savez_compressed(out/"controlled.npz", starts=selected, inputs=inputs.cpu().numpy(),
                            outputs=np.stack(paired))
        print(worker, "rename pairs", len(pairs), flush=True)
        for i in range(1, batches):
            free_rows.append(free(i))
            if (i+1) % 64 == 0:
                print(worker, "free batches", i+1, flush=True)
    np.savez_compressed(out/"free.npz", outputs=np.concatenate(free_rows))
    ts.save(out/"manifest.json", dict(worker=worker, cuts=CUTS, depths=DEPTHS, stages=STAGES,
            batch=BATCH, batches=batches, torch=torch.__version__, revisions=ts.REVISIONS,
            configs=configs, long_runs=True, free_seed=seed(worker, 0, 0),
            hardware=torch.cuda.get_device_name() if device.type == "cuda" else "cpu"))


if __name__ == "__main__":
    parts = ts.load_hierarchy("cuda", .5, 1.)
    root = Path("/kaggle/input")
    checkpoint, = root.rglob("coupling-v2-worker1.pt")
    coupler = replay.load_conditioned(parts[1], parts[2], checkpoint)
    editor = replay.load_editor(root, parts[3], "cuda")
    run(Path(sys.argv[1]), int(sys.argv[2]), parts, coupler, editor)
