"""Export only ordered calibration gains and pooled rank permutations."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"reproduction"))
from predict_budget import archive, b, ordered_gains


def panel(root, worker, task, budgets, selection):
    folder = root/"budgets-v1"/f"worker{worker}"
    start = (120000, 122000)[worker]
    seeds = list(range(start, start+b.CAL))
    batches, losses = {}, {}
    for p in ("direct", "mean12", "gain12_8"):
        data = json.loads((folder/f"{p}.json").read_bytes())
        batches[p] = data["timings"][:b.CAL]
        rows = data["rows"][:16*b.CAL]
        if ([(r["seed"], r["index"]) for r in rows] != [(s, i) for s in seeds for i in range(16)]
                or [t["seed"] for t in batches[p]] != seeds):
            raise ValueError("Unexpected calibration split")
        if p in ("direct", "mean12"):
            x = np.array([r["nll"]/r["scored_tokens"] for r in rows]).reshape(-1, 16)
            np.testing.assert_allclose(x.mean(1), budgets[f"{task}/{p}"][:b.CAL, 1], atol=1e-12, rtol=0)
            losses[p] = x
    hashes = {tuple(t["draft_sha256"] for t in group) for group in batches.values()}
    if len(hashes) != 1 or len(set(hashes.pop())) != b.CAL:
        raise ValueError("Repeated or unpaired calibration drafts")
    scores = np.array([t["ranking"] for t in batches["gain12_8"]])
    ordered = ordered_gains(losses["direct"]-losses["mean12"], scores)

    path = root/"gain-repeat-v1"/f"worker{worker}"/"gain12_8.json"
    records = json.loads(path.read_bytes())["timings"][80:]
    start = (55080, 56080)[worker]
    if [t["seed"] for t in records] != list(range(start, start+520)):
        raise ValueError("Unexpected historical batches")
    scores = np.array([t["ranking"] for t in records])
    if scores.shape != (520, 16) or not np.isfinite(scores).all():
        raise ValueError("Invalid historical scores")
    ranks = np.argsort(-scores, kind="stable").argsort(axis=1)
    np.testing.assert_array_equal(ranks, selection[f"gain-repeat-v1/{task}/local"])
    order = np.argsort(-scores.reshape(-1, 32), kind="stable")
    return {task+"/ordered": ordered, task+"/pooled": order.astype(np.uint8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    budgets, selection = archive("budgets"), archive("selection")
    arrays = {}
    for worker, task in enumerate(b.TASKS):
        arrays.update(panel(args.root, worker, task, budgets, selection))
    with args.output.open("xb") as f:
        np.savez_compressed(f, **arrays)
    print(hashlib.sha256(args.output.read_bytes()).hexdigest())
