"""Check generation and sample eligibility before collecting any reader judgments."""
import argparse
from pathlib import Path

import numpy as np

from check_transfer_timing import audit, evaluate, t, ts
from check_routing import time_matched
from analyze_repeats import summarize


def verify_rankings(features, groups):
    mean, scale, coef = t.reader_params()
    scores = np.array([m["ranking"] for m in groups["gain12_8"]["timings"]])
    entropy = np.array([m["ranking"] for m in groups["entropy12_8"]["timings"]])
    assert features.dtype == np.float32 and features.shape == (scores.size, 1153)
    assert np.isfinite(features).all() and (features[:, 385:] >= 0).all()
    np.testing.assert_array_equal(features[:, 0], entropy.ravel())
    predicted = ((features-mean)/scale @ coef).reshape(scores.shape)
    np.testing.assert_allclose(predicted, scores, atol=1e-5, rtol=1e-5)


def sample(worker, differs):
    """Choose one row before filtering each batch. Return private test offsets only."""
    plan = t.reader_plan()
    assert differs.shape == (plan.test, t.BATCH) and differs.dtype == np.bool_
    rng = np.random.default_rng(20261229+worker)
    offsets = np.arange(plan.test)*t.BATCH + rng.integers(t.BATCH, size=plan.test)
    pool = offsets[differs.ravel()[offsets]]
    selected = rng.choice(pool, 280, replace=False) if len(pool) >= 280 else None
    return len(pool), selected


def repeat_batches(arms, result):
    """Count pairs and affected excerpts in the actual timed outputs, before sampling."""
    blocks = []
    for name, rows in zip(("gain12_8", "random12_8"), arms, strict=True):
        stats, counts = summarize(rows)
        if stats != result["policies"][name]["repeats"]:
            raise ValueError("Repeat totals disagree with the generation audit")
        pairs = counts[:, 1].reshape(-1, t.BATCH)
        blocks.extend((pairs.sum(1), (pairs > 0).sum(1)))
    return np.column_stack(blocks)


def analyze(root, repeat_output=None):
    study = t.reader_plan()
    start = study.calibration*t.BATCH
    seen = set()
    report = {}
    batches = []
    for worker in (0, 1):
        folder = root/f"worker{worker}"
        groups = audit(folder, worker, readers=True)
        hashes = {m["draft_sha256"] for m in groups["direct"]["timings"]}
        assert seen.isdisjoint(hashes)
        seen.update(hashes)
        verify_rankings(np.load(folder/"features.npy", allow_pickle=False), groups)
        a, b = (groups[name]["rows"][start:] for name in ("gain12_8", "random12_8"))
        different = np.array([x["text"].strip() != y["text"].strip()
                              for x, y in zip(a, b, strict=True)]).reshape(study.test, t.BATCH)
        pool_size, selected = sample(worker, different)
        result = evaluate(groups, worker, readers=True)
        if repeat_output:
            batches.append(repeat_batches((a, b), result))
        random = result["learned"]["gain_vs"]["random12_8"]
        result["screen"] = dict(total=different.size, differing=int(different.sum()),
                                candidates=pool_size, sufficient=selected is not None,
                                matched=time_matched(random))
        print(worker, result["screen"], "time ratio", random["time_ratio"])
        report[f"worker{worker}"] = result
        del groups
    report["matched_and_sufficient"] = all(r["screen"]["matched"] and r["screen"]["sufficient"]
                                           for r in report.values())
    if repeat_output:
        if not report["matched_and_sufficient"]:
            raise ValueError("Preparation audit failed")
        with repeat_output.open("xb") as out:
            np.savez_compressed(out, counts=np.stack(batches))
    else:
        ts.save(root/"analysis.json", report)


def check():
    study = t.reader_plan()
    assert study.seeds(0) == list(range(57000, 57720))
    assert study.seeds(1) == list(range(58000, 58720))
    assert study.calibration == 80 and study.test == 640 and t.BATCH == 16
    t.reader_params()
    all_rows = np.ones((study.test, t.BATCH), bool)
    for worker in (0, 1):
        for split in (range(80), range(80, 720)):
            orders = [study.order(worker, i) for i in split]
            for column in zip(*orders, strict=True):
                assert all(column.count(k) == len(split)//10 for k in t.GAIN)
        assert sample(worker, ~all_rows) == (0, None)
        partially = all_rows.copy()
        partially[:360] = False
        n, selected = sample(worker, partially)
        assert n == 280 and set(selected//16) == set(range(360, 640))
        np.testing.assert_array_equal(selected, sample(worker, partially)[1])
        partially[360] = False
        assert sample(worker, partially) == (279, None)
    assert not np.array_equal(sample(0, all_rows)[1], sample(1, all_rows)[1])
    print("Frozen fit, both device schedules, batch sampling and shortage checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", help="Extracted readers v1 workers")
    parser.add_argument("--repeat-batches", type=Path, help="Export generated batch counts only")
    args = parser.parse_args()
    if args.repeat_batches and (not args.root or not __debug__):
        parser.error("--repeat-batches requires a worker directory and enabled audit assertions")
    check()
    if args.root:
        analyze(args.root, args.repeat_batches)
