"""Rebuild the two TinyStories allocation fits and replay the unit-strength archives."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_repeats import summarize as repeats
from check_compact import minimum_total
from check_rescore import CUT, read_scores, select
from check_routing import losses
from check_transfer_timing import audit, check_gain, pythia_groups, read, ts
import gain
import transfer_timing as timing


def fit(root, export=None):
    features, targets, development = [], [], []
    seen = set()
    for study, repeat in (("gain-repeat-v1", True), ("transfer-gain-v1", False)):
        folder = root/study/"worker0"
        groups = audit(folder, 0, gain=True, repeat=repeat)
        check_gain(folder, 0, groups, repeat=repeat)
        train = read(folder/"training.json")
        for key in (*train["hashes"], *train["seeds"],
                    *(m["draft_sha256"] for m in groups["direct"]["timings"]),
                    *(m["seed"] for m in groups["direct"]["timings"])):
            assert key not in seen
            seen.add(key)
        features.append(np.load(folder/"training.npy", allow_pickle=False))
        targets.append(benefit(train["direct"], train["refined"]))
        if repeat:
            other = pythia_groups(groups, read(folder/"pythia.json"), 0, CUT)
            pythia = losses(other["direct"])[CUT:] - losses(other["mean12"])[CUT:]
        else:
            other, _ = read_scores(root/"rescore-v1", 0, folder)
            pythia = other["direct"] - other["mean12"]
        development.append((study, np.load(folder/"features.npy", allow_pickle=False)[CUT:],
                            groups["direct"]["rows"][CUT:], groups["mean12"]["rows"][CUT:], pythia))

    x = np.concatenate(features)
    loss, saved = np.concatenate(targets).T
    assert x.shape == (20480, 1153) and np.isfinite(loss).all()
    params = dict(original=timing.reader_params(), expanded=gain.fit_targets(x, loss),
                  balanced=gain.fit_targets(x, loss + .05*saved))
    np.testing.assert_allclose(params["original"], gain.fit_targets(features[0], targets[0][:, 0]),
                               atol=1e-6, rtol=1e-5)
    if export:
        export.mkdir(exist_ok=True)
        for name in ("expanded", "balanced"):
            raw = json.dumps(params[name].tolist(), separators=(",", ":")).encode()+b"\n"
            with (export/f"selector_{name}.json").open("xb") as f:
                f.write(raw)
            print(name, hashlib.sha256(raw).hexdigest(), flush=True)
    else:
        from strength import allocation_params
        for name, frozen in allocation_params().items():
            np.testing.assert_allclose(params[name], frozen, atol=1e-6, rtol=1e-5)
        params = allocation_params()
    return {study: replay(params, *data) for study, *data in development}


def benefit(direct, refined):
    def values(rows):
        return np.column_stack((losses(dict(rows=rows)), repeats(rows)[1][:, 1]))
    return values(direct) - values(refined)


def replay(params, x, direct, refined, pythia):
    loss, _ = benefit(direct, refined).T
    a, b = (repeats(rows)[1][:, 1] for rows in (direct, refined))
    assert np.isfinite([loss, pythia]).all()
    result = dict(drafts=len(x), minimum_pairs=int(minimum_total(a, b)))
    base = select(x, params["original"])
    for name, fit in params.items():
        mask = select(x, fit)
        delta = mask.astype(int) - base
        counts = np.where(mask, b, a)
        result[name] = dict(space_repeats=int(counts.sum()), affected=int((counts > 0).sum()),
                            changed=int((mask != base).sum()), gpt2_gain=float((loss*delta).mean()),
                            pythia_gain=float((pythia*delta).mean()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--export", type=Path, help="Write new selector files without overwriting existing fits")
    args = parser.parse_args()
    result = fit(args.root, args.export)
    print(json.dumps(result, indent=2))
    if not args.export:
        ts.save(args.root/"gain-repeat-v1"/"allocation.json", result)
