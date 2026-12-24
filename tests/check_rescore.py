"""Replay both frozen selectors on both gain-study targets and audit Pythia scores."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from check_transfer_timing import audit, check_gain
from check_transfer import read, ts
from check_adaptive import ranks
from check_routing import best_fixed, losses, totals
import gain
import rescore
import transfer
import transfer_timing as t


STUDY = t.plan(gain=True)
CUT = STUDY.calibration*t.BATCH
N = STUDY.test*t.BATCH
CONTROLS = ("random", "entropy", "mixture")


def read_scores(root, worker, folder):
    with zipfile.ZipFile(root/f"worker{worker}.zip") as archive:
        item, = archive.infolist()
        assert item.filename == "scores.json" and 0 < item.file_size < 2_000_000
        report = json.loads(archive.read(item))
    assert report["worker"] == worker and report["dtype"] == "torch.float32"
    assert report["model"] == rescore.MODEL and report["revision"] == rescore.REVISION
    info = {k: v for k, v in report.items() if k not in rescore.BRANCHES}
    scores = {}
    for name in rescore.BRANCHES:
        data = report[name]
        digest = hashlib.sha256((folder/f"{name}.json").read_bytes()).hexdigest()
        assert data["sha256"] == digest and 0 < data["seconds"] < np.inf
        nll, count = np.asarray(data["nll"]), np.asarray(data["scored_tokens"])
        assert nll.shape == count.shape == (N,) and np.isfinite(nll).all() and (nll > 0).all()
        assert count.dtype.kind in "iu" and 0 < count.min() <= count.max() < 2047
        scores[name] = nll/count
        info[name] = dict(sha256=digest, tokens=int(count.sum()), seconds=data["seconds"])
    return scores, info


def prediction_ranks(features, params):
    # Use only the supplied training statistics, never the test split.
    mean, scale, coef = np.asarray(params, dtype=np.float32)
    assert np.isfinite(params).all() and (scale > 0).all()
    prediction = (features-mean)/scale @ coef
    assert np.isfinite(prediction).all()
    return ranks(prediction)


def select(features, params):
    return prediction_ranks(features, params) < t.BATCH//2


def policies(groups, features, local, other):
    masks = {}
    for policy, name in (("gain12_8", "local"), ("random12_8", "random"), ("entropy12_8", "entropy")):
        rows = groups[policy]["rows"][CUT:]
        assert not any(p["mismatch"] for p in rows)
        masks[name] = np.array([p["refined"] for p in rows], dtype=bool)
    np.testing.assert_array_equal(select(features, local), masks["local"])
    masks["transferred"] = select(features, other)
    # Exploratory after transfer failed on GPT-2. Replace only normalization,
    # using the destination training split, and retain the source slopes.
    masks["rescaled"] = select(features, (local[0], local[1], other[2]))
    for mask in masks.values():
        assert mask.shape == (N,) and (mask.reshape(-1, t.BATCH).sum(1) == 8).all()
    return masks


def frozen_mixture(groups):
    def seconds(name):
        return float(totals(groups[name])[:STUDY.calibration, 1].mean())

    calibration = {k: (seconds(k), float(losses(groups[k])[:CUT].mean())) for k in t.EXPANDED_FIXED}
    mixture = best_fixed(calibration, seconds("gain12_8"))
    assert set(mixture) == set(rescore.BRANCHES)
    return mixture


def evaluate(scores, masks, mixture, draws):
    direct, refined = scores["direct"], scores["mean12"]
    assert direct.shape == refined.shape == (N,) and np.isfinite([direct, refined]).all()
    loss = {k: np.where(mask, refined, direct) for k, mask in masks.items()}
    loss["mixture"] = sum(p*scores[k] for k, p in mixture.items())

    def comparison(selector, control):
        delta = loss[control]-loss[selector]
        batch = delta.reshape(-1, t.BATCH).mean(1)
        interval = np.quantile(draws @ batch / STUDY.test, [.025, .975])
        return dict(gain=float(delta.mean()), interval=interval.tolist())

    result = dict(mean_loss={k: float(v.mean()) for k, v in {**scores, **loss}.items()})
    for selector in ("local", "transferred"):
        vs = {k: comparison(selector, k) for k in CONTROLS}
        result[selector] = dict(vs=vs, passed=all(c["interval"][0] > 0 for c in vs.values()))
    result["transferred"]["vs"]["local"] = comparison("transferred", "local")
    result["exploratory_rescaled_vs"] = {
        k: comparison("rescaled", k) for k in ("transferred", "mixture")}
    return result


def learning_curve(folder, features, metrics, result):
    """Disjoint fits within each size, all evaluated on the same held-out drafts."""
    train = read(folder/"training.json")
    x = np.load(folder/"training.npy", allow_pickle=False)
    assert len(x) == len(train["direct"]) == len(train["refined"]) == 16384
    for size in (256, 1024, 4096):
        masks = []
        for start in range(0, len(x), size):
            block = slice(start, start+size)
            fit = gain.fit(x[block], train["direct"][block], train["refined"][block])
            masks.append(select(features, fit))
        for name, scores in metrics.items():
            loss = np.where(masks, scores["mean12"], scores["direct"]).mean(axis=1)
            baseline = result[name]["mean_loss"]
            gains = baseline["mixture"]-loss
            best_control = min(baseline[k] for k in CONTROLS)
            curve = result[name].setdefault("exploratory_training_pairs", {})
            curve[str(size)] = dict(fits=len(masks), mean_gain_vs_mixture=float(gains.mean()),
                                    range_vs_mixture=[float(gains.min()), float(gains.max())],
                                    mean_gain_vs_entropy=float(baseline["entropy"]-loss.mean()),
                                    beat_all=int((loss < best_control).sum()))


def analyze(gain_root, score_root=None):
    folders = [gain_root/f"worker{i}" for i in range(2)]
    params = [read(folder/"training.json")["params"] for folder in folders]
    original = read(gain_root/"analysis.json")
    report = {}
    for i, task in enumerate(transfer.TASKS):
        folder = folders[i]
        groups = audit(folder, i, gain=True)
        check_gain(folder, i, groups)
        x = np.load(folder/"features.npy", allow_pickle=False)[CUT:]
        masks = policies(groups, x, params[i], params[1-i])
        mixture = frozen_mixture(groups)
        assert mixture == original[task]["learned"]["calibration"]["mixture"]
        rng = np.random.default_rng(20261222+i)
        draws = rng.multinomial(STUDY.test, np.full(STUDY.test, 1/STUDY.test), 10000).astype(float)
        metrics = {"gpt2": {k: losses(groups[k])[CUT:] for k in rescore.BRANCHES}}
        result = report[task] = dict(
            source=transfer.TASKS[1-i], paired=N, mixture=mixture,
            changed_from_local=int((masks["local"] != masks["transferred"]).sum()),
            changed_by_rescaling=int((masks["transferred"] != masks["rescaled"]).sum()))
        if score_root is not None:
            metrics["pythia"], result["scoring"] = read_scores(score_root, i, folder)
        for metric, scores in metrics.items():
            result[metric] = evaluate(scores, masks, mixture, draws)
            print(task, metric, "local", result[metric]["local"]["passed"],
                  "transferred", result[metric]["transferred"]["passed"], flush=True)
        learning_curve(folder, x, metrics, result)
    if score_root is not None:
        report["independent_passed"] = all(report[k]["pythia"]["local"]["passed"] for k in transfer.TASKS)
        report["transfer_passed"] = all(report[k][m]["transferred"]["passed"]
                                        for k in transfer.TASKS for m in ("gpt2", "pythia"))
        ts.save(score_root/"analysis.json", report)
    else:
        ts.save(gain_root/"replay.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gain_root", type=Path)
    parser.add_argument("score_root", type=Path, nargs="?", help="Omit to replay GPT-2 alone")
    analyze(**vars(parser.parse_args()))
