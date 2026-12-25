"""Rebuild the draft difficulty comparison from the original audited worker folders."""
import argparse
from pathlib import Path

import numpy as np

from check_medium import unique
from check_rescore import read_scores, select
from check_routing import losses
from check_transfer import check_manifest, read
from check_transfer_timing import audit, audit_groups, check_gain, pythia_groups
import gain
import medium
import transfer
import transfer_timing as timing


def batch_means(direct, refined, benefit, hard):
    """Save branch means on the whole batch and on each selected half."""
    n = timing.BATCH
    assert np.isfinite([direct, refined]).all()
    columns = [x.reshape(-1, n).mean(1) for x in (direct, refined)]
    for selected in (benefit, hard):
        assert (selected.reshape(-1, n).sum(1) == n//2).all()
        before, after = (x[selected].reshape(-1, n//2).mean(1) for x in (direct, refined))
        columns.extend((before, after))
        routed = np.where(selected, refined, direct).reshape(-1, n).mean(1)
        np.testing.assert_allclose(routed, columns[0] + (after-before)/2, rtol=0, atol=1e-12)
    return np.column_stack(columns)


def measure(root, run, worker, seen):
    folder = root/run/f"worker{worker}"
    repeat = run == "gain-repeat-v1"
    if run == "medium-v1":
        study = medium.PLAN
        meta = check_manifest(folder, worker, study.seeds(worker), corpus=transfer.MEDIUM)
        assert meta["gain"] and not meta["repeat"] and meta["small_fit"] == medium.SMALL_FIT
        groups = audit_groups(folder, worker, study, transfer.MEDIUM, meta)
        check_gain(folder, transfer.MEDIUM, groups, seeds=medium.fit_seeds(worker))
    else:
        study = timing.plan(repeat=repeat, gain=True)
        groups = audit(folder, worker, repeat=repeat, gain=True)
        check_gain(folder, worker, groups, repeat=repeat)
    cut = study.calibration*timing.BATCH
    train = read(folder/"training.json")
    unique(train["hashes"], seen)
    unique([t["draft_sha256"] for t in groups["direct"]["timings"]], seen)
    x = np.load(folder/"training.npy", allow_pickle=False)
    y = losses(dict(rows=train["direct"]))
    assert np.isfinite(y).all() and np.isfinite(losses(dict(rows=train["refined"]))).all()
    # Change only the regression target. Never use a test loss to rank a draft.
    difficulty = gain.fit_targets(x, y)
    np.testing.assert_allclose(difficulty[:2], train["params"][:2], rtol=1e-5, atol=1e-6)
    features = np.load(folder/"features.npy", allow_pickle=False)[cut:]
    hard = select(features, difficulty)
    benefit = select(features, train["params"])
    rows = groups["gain12_8"]["rows"][cut:]
    assert not any(p["mismatch"] for p in rows)
    np.testing.assert_array_equal(benefit, [p["refined"] for p in rows])

    def branches(data):
        return losses(data["direct"])[cut:], losses(data["mean12"])[cut:]

    if run == "transfer-gain-v1":
        scores, _ = read_scores(root/"rescore-v1", worker, folder)
        pythia = scores["direct"], scores["mean12"]
    else:
        pythia = branches(pythia_groups(groups, read(folder/"pythia.json"), worker, cut))
    values = np.stack([batch_means(*pair, benefit, hard)
                       for pair in (branches(groups), pythia)], axis=1)
    changed = np.count_nonzero((hard != benefit).reshape(-1, timing.BATCH), axis=1)
    return values, changed


def export(root, output):
    arrays, seen = {}, set()
    for run in ("transfer-gain-v1", "gain-repeat-v1", "medium-v1"):
        for w in range(2):
            key = f"{run}/worker{w}"
            arrays[key], arrays[key+"/changed"] = measure(root, run, w, seen)
            print(key, len(arrays[key])*timing.BATCH, "drafts audited", flush=True)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.root, args.output)
