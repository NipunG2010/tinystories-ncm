"""Audit both gain studies and export only ranks and paired loss reductions."""
import argparse
from pathlib import Path

import numpy as np

from check_rescore import CUT, STUDY, frozen_mixture, prediction_ranks, read_scores
from check_transfer_timing import audit, check_gain, pythia_groups
from check_adaptive import ranks
from analyze_refinement import read
from check_routing import losses
import gain
import transfer
import transfer_timing as timing


def pool(x):
    """Remove channel identity from each latent statistic, retaining entropy."""
    blocks = x[:, 1:].reshape(len(x), 3, 384)
    return np.column_stack((x[:, 0], blocks.mean(axis=2)))


def fits(folder):
    train = read(folder/"training.json")
    x = np.load(folder/"training.npy", allow_pickle=False)
    pooled = gain.fit(pool(x), train["direct"], train["refined"])
    return np.asarray(train["params"], dtype=np.float32), pooled


def measurements(folder, worker, models, repeat, score_root, seen):
    groups = audit(folder, worker, gain=True, repeat=repeat)
    check_gain(folder, worker, groups, repeat=repeat)
    train = read(folder/"training.json")
    keys = train["seeds"] + train["hashes"]
    for batch in groups["direct"]["timings"]:
        keys.extend((batch["seed"], batch["draft_sha256"]))
    assert len(keys) == len(set(keys)) and seen.isdisjoint(keys)
    seen.update(keys)

    x = np.load(folder/"features.npy", allow_pickle=False)[CUT:]
    local, pooled = models[worker]
    source, other_pooled = models[1-worker]
    small = pool(x)
    orders = dict(local=prediction_ranks(x, local), entropy=ranks(x[:, 0]),
                  transferred=prediction_ranks(x, source),
                  rescaled=prediction_ranks(x, (local[0], local[1], source[2])),
                  pooled_local=prediction_ranks(small, pooled),
                  pooled_transfer=prediction_ranks(small, other_pooled))
    direct, refined = (losses(groups[k])[CUT:] for k in ("direct", "mean12"))
    for key, name in (("local", "gain12_8"), ("entropy", "entropy12_8")):
        rows = groups[name]["rows"][CUT:]
        assert not any(p["mismatch"] for p in rows)
        selected = orders[key] < timing.BATCH//2
        np.testing.assert_array_equal(selected, [p["refined"] for p in rows])
        # GPT-2 scored identical texts in separate batches for the timed policies.
        np.testing.assert_allclose(np.where(selected, refined, direct), losses(groups[name])[CUT:],
                                   rtol=0, atol=2e-6)

    mix = frozen_mixture(groups)
    record = read(folder.parent/"analysis.json")[transfer.TASKS[worker]]
    assert mix == record["learned"]["calibration"]["mixture"]
    if repeat:
        scored = pythia_groups(groups, read(folder/"pythia.json"), worker, CUT)
        pythia = (losses(scored["direct"]) - losses(scored["mean12"]))[CUT:]
    else:
        scores, _ = read_scores(score_root, worker, folder)
        pythia = scores["direct"] - scores["mean12"]
    gpt2 = direct - refined
    shape = (STUDY.test, timing.BATCH)
    return dict(q=mix["mean12"], gpt2=gpt2.reshape(shape), pythia=pythia.reshape(shape),
                **{k: v.reshape(shape).astype(np.uint8) for k, v in orders.items()})


def export(root, output):
    arrays, seen = {}, set()
    for repeat, run in ((False, "transfer-gain-v1"), (True, "gain-repeat-v1")):
        folders = [root/run/f"worker{i}" for i in range(2)]
        models = [fits(f) for f in folders]
        for i, task in enumerate(transfer.TASKS):
            data = measurements(folders[i], i, models, repeat, root/"rescore-v1", seen)
            arrays.update({f"{run}/{task}/{k}": v for k, v in data.items()})
            print(run, task, data["gpt2"].size, "drafts verified", flush=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.root, args.output)
