"""Audit the calibration, executed schedules and separate decoder comparison."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from check_transfer import check_manifest, read, ts
from check_transfer_timing import audit_records, pythia_groups, repeats, trigrams
from check_routing import losses
import budgets
import schedules as s
import transfer
import transfer_timing as t


def check_design():
    used = set(range(138000, 138006))
    for w in (0, 1):
        used.update(budgets.PLAN.seeds(w))
    for w in (0, 1):
        assert budgets.params(w).shape == (3, 1153)
        for plan in (s.CAL, s.TEST[w]):
            seeds = plan.seeds(w)
            assert used.isdisjoint(seeds) and len(set(seeds)) == plan.test
            used.update(seeds)
            for col in zip(*(plan.order(w, i) for i in range(plan.test)), strict=True):
                assert all(col.count(k) == plan.test//len(plan.policies) for k in plan.policies)

    def fake(seconds, loss):
        return dict(timings=[dict(seconds=seconds)], rows=[dict(nll=loss, scored_tokens=1)])

    cal = {name: fake(5, 5) for name in s.CAL.policies}
    cal.update(direct=fake(1, 4), mean12=fake(5, 2), entropy12_12=fake(5, 1.5),
               gain12_8=fake(4, 2), gain12_12=fake(5, 1))
    mixes = s.calibrate(cal)
    for w in (0, 1):
        paths = s.assignments(w, mixes)
        for k, branch in zip(s.MIXES, (s.TWELVE, "mean12", "entropy12_12"), strict=True):
            assert mixes[k] == {"direct": .25, branch: .75}
            assert Counter(paths[k].values()) == {"direct": 420, branch: 1260}
            assert paths[k].keys() == set(s.TEST[w].seeds(w))
        assert all(len({paths[k][seed] == "direct" for k in s.MIXES}) == 1
                   for seed in s.TEST[w].seeds(w))
    cal[s.EIGHT] = fake(6, 1)
    try:
        s.calibrate(cal)
    except ValueError:
        pass
    else:
        raise AssertionError("Out-of-range budget accepted")


def verify(folder, worker, plan, schedules):
    seeds = plan.seeds(worker)
    meta = check_manifest(folder, worker, seeds)
    assert meta["frozen_fit"] == budgets.FITS[worker]
    if "context" in plan.policies:
        ctx = meta["context"]
        assert ctx["train_sha256"] == s.context_decode.TRAIN_SHA256
        assert ctx["weight"] == 1 and 0 < ctx["setup_seconds"] < np.inf
    groups = audit_records(folder, worker, plan, meta)
    x = np.load(folder/"features.npy", allow_pickle=False)
    assert x.dtype == np.float32 and x.shape == (len(seeds)*t.BATCH, 1153)
    assert np.isfinite(x).all() and (x[:, 385:] >= 0).all()
    assert 0 <= x[:, 0].min() and x[:, 0].max() <= np.log(8192 if worker else 4096)+1e-5
    mean, scale, coef = budgets.params(worker)
    predicted = ((x-mean)/scale @ coef).reshape(-1, t.BATCH)
    ranking = np.asarray([m["ranking"] for m in groups[s.EIGHT]["timings"]])
    np.testing.assert_allclose(ranking, predicted, rtol=1e-5, atol=1e-5)
    for name, d in groups.items():
        assert all(p["scored_tokens"] > 0 and p["nll"] > 0 for p in d["rows"])
        for i, m in enumerate(d["timings"]):
            sl = slice(i*t.BATCH, (i+1)*t.BATCH)
            rows = d["rows"][sl]
            if name in schedules:
                action = schedules[name][seeds[i]]
                assert m["executed"] == action
            else:
                action = s.EIGHT if name == "context" else name
                assert "executed" not in m
            flags = np.array([p["refined"] for p in rows])
            if action in t.EXPANDED_FIXED:
                assert "ranking" not in m and (flags == int(action in t.MEAN_LEVELS)).all()
            else:
                rule, level, count = t.ROUTES[action]
                scores = np.asarray(m["ranking"])
                assert level == 12 and scores.shape == (t.BATCH,) and np.isfinite(scores).all()
                if rule == "gain":
                    np.testing.assert_array_equal(scores, ranking[i])
                elif rule == "entropy":
                    np.testing.assert_array_equal(scores, x[sl, 0])
                else:
                    assert rule == "random" and 0 <= scores.min() and scores.max() < 1
                selected = np.argsort(-scores, kind="stable")[:count]
                assert set(np.flatnonzero(flags)) == set(selected)
            if name == "context":
                original = groups[s.EIGHT]["rows"][sl]
                assert m["original"] == [p["text"] for p in original]
                assert [p["refined"] for p in original] == flags.tolist()
                assert len(m["edits"]) == t.BATCH
                for old, new, n in zip(original, rows, m["edits"], strict=True):
                    assert type(n) is int and 0 <= n <= ts.LENGTH
                    assert old["eos"] == new["eos"] and (n or old["text"] == new["text"])
            elif action in t.ROUTES or action in ("direct", "mean12"):
                for j, p in enumerate(rows, sl.start):
                    path = "mean12" if p["refined"] else "direct"
                    p["mismatch"] = p["text"] != groups[path]["rows"][j]["text"]
    return groups


def compare(data, strata, worker):
    """Condition on the realized joint action counts. Resample paired batches."""
    n = len(strata)
    if any(a.shape != (n, 3) or not np.isfinite(a).all() or a.min() <= 0 for a in data.values()):
        raise ValueError("Invalid time or passage losses")
    rng = np.random.default_rng(139002+worker)
    cells = {}
    for i, label in enumerate(strata):
        cells.setdefault(label, []).append(i)
    pairs = [("variable", k) for k in (s.EIGHT, "fixed", "expanded", "direct", s.TWELVE)]
    if "context" in data:
        pairs.append(("context", s.EIGHT))
    delta = np.column_stack([data[b][:, 1:]-data[a][:, 1:] for a, b in pairs])
    draws = np.zeros((10000, delta.shape[1]))
    for idx in cells.values():
        size = len(idx)
        draws += rng.multinomial(size, np.full(size, 1/size), len(draws)) @ delta[idx]
    intervals = np.quantile(draws/n, [.025, .975], axis=0)
    results = {}
    for i, (name, control) in enumerate(pairs):
        a, b = (data[k][:, 0] for k in (name, control))
        ratio = float(a.mean()/b.mean())
        tail = float(np.quantile(a, .95)/np.quantile(b, .95))
        gains = {k: [float(delta[:, j].mean()), *intervals[:, j].tolist()]
                 for j, k in enumerate(("gpt2", "pythia"), 2*i)}
        results[f"{name}_vs_{control}"] = dict(mean_ratio=ratio, p95_ratio=tail, gains=gains,
            both_positive=all(v[1] > 0 for v in gains.values()), matched=.98 <= ratio <= 1.02)
    primary = [results["variable_vs_"+k] for k in (s.EIGHT, "fixed", "expanded")]
    passed = all(r["matched"] and r["both_positive"] for r in primary) and primary[0]["p95_ratio"] <= 1.12
    return dict(comparisons=results, passed=passed)


def audit(folder, worker):
    cal = verify(folder/"calibration", worker, s.CAL, {})
    mixes = s.calibrate(cal)
    assert mixes == read(folder/"mixtures.json")
    schedules = s.assignments(worker, mixes)
    groups = verify(folder, worker, s.TEST[worker], schedules)
    hashes = {m["draft_sha256"] for m in cal["direct"]["timings"]}
    assert hashes.isdisjoint(m["draft_sha256"] for m in groups["direct"]["timings"])
    other = pythia_groups(groups, read(folder/"pythia.json"), worker, 0)
    strata = list(zip(*(d.values() for d in schedules.values()), strict=True))
    data, stats, repeat_counts = {}, {}, {}
    common = [i for i, rows in enumerate(zip(*(d["rows"] for d in groups.values()), strict=True))
              if all(p["words"] >= 80 for p in rows)]
    for k, d in groups.items():
        rows, times = d["rows"], d["timings"]
        seconds = np.array([m["seconds"] for m in times])
        data[k] = np.column_stack([seconds, *(losses(v).reshape(-1, t.BATCH).mean(1)
                                              for v in (d, other[k]))])
        checked = [p["mismatch"] for p in rows if "mismatch" in p]
        repeat_summary, counts = repeats(rows)
        if "context" in groups and k in (s.EIGHT, "context"):
            repeat_counts[k] = counts[:, :2].reshape(-1, t.BATCH, 2).sum(1)
        stats[k] = dict(**ts.summarize(rows, times), peak_bytes=max(m["peak_bytes"] for m in times),
                        latency_ms=np.quantile(seconds*1000, [.5, .95, .99]).tolist(),
                        mean_seconds_gpt2_pythia=data[k].mean(0).tolist(), checked=len(checked),
                        mismatches=sum(checked), repeats=repeat_summary,
                        distinct3_80=trigrams(ts.words_in(rows[i]["text"])[:80] for i in common
                                              )["distinct3"] if common else None)
    result = dict(**compare(data, strata, worker), mixes=mixes, eligible80=len(common), policies=stats,
                  counts={k: dict(Counter(m.values())) for k, m in schedules.items()})
    if "context" in groups:
        r = result["comparisons"]["context_vs_"+s.EIGHT]
        old, new = stats[s.EIGHT], stats["context"]
        result["context_passed"] = (r["both_positive"] and r["mean_ratio"] <= 1.05
            and new["repeats"]["space_pct"] < old["repeats"]["space_pct"])
        changed = np.array([a["text"] != b["text"] for a, b in
            zip(groups[s.EIGHT]["rows"], groups["context"]["rows"], strict=True)])
        result["changed_texts"] = int(changed.sum())
        data["decoder_counts"] = np.column_stack((repeat_counts[s.EIGHT], repeat_counts["context"],
                                                  changed.reshape(-1, t.BATCH).sum(1)))
    for name, group in cal.items():
        data["calibration/"+name] = np.column_stack((
            [m["seconds"] for m in group["timings"]], losses(group).reshape(-1, t.BATCH).mean(1)))
    data["actions"] = np.array(strata)
    return result, data


def check_decisions():
    data = {k: np.tile([1., 3., 3.], (16, 1)) for k in s.BASE}
    data["variable"][:, 1:] = 2.
    strata = ["direct", "routed"]*8
    assert compare(data, strata, 0)["passed"]
    for col, value in ((1, 3.), (2, 3.), (0, 1.03)):
        changed = {k: v.copy() for k, v in data.items()}
        changed["variable"][:, col] = value
        assert not compare(changed, strata, 0)["passed"]
    data["variable"][::2, 0], data["variable"][1::2, 0] = .84, 1.16
    assert not compare(data, strata, 0)["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    check_design()
    check_decisions()
    print("Verified selectors, splits, assignments, loss and timing gates", flush=True)
    if args.root:
        report, arrays = {}, {}
        for w, task in enumerate(transfer.TASKS):
            report[task], data = audit(args.root/f"worker{w}", w)
            arrays.update({f"{task}/{k}": v for k, v in data.items()})
        report["passed"] = all(report[k]["passed"] for k in transfer.TASKS)
        ts.save(args.root/"analysis.json", report)
        np.savez_compressed(args.root/"batches.npz", **arrays)
        print("Schedules", report["passed"], "decoder", report["tinystories"]["context_passed"])
