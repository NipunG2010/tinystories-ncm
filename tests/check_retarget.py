"""Check the paired selector design and audit the private two-worker return."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from check_transfer import check_manifest, check_score, read, ts
from check_transfer_timing import audit_records, check_gain, pythia_groups, repeats, trigrams
from check_routing import losses
import gain
import retarget as r
import schedules as s
import transfer_timing as t


def check_design():
    assert (len(r.CAL.policies), len(r.TEST.policies), r.TEST.test) == (15, 12, 960)
    used = set(range(150000, 150009))
    for w in (0, 1):
        seeds = r.fit_seeds(w)
        assert len(seeds) == 1024
        for plan in (r.CAL, r.TEST):
            seeds += plan.seeds(w)
            for col in zip(*(plan.order(w, i) for i in range(plan.test)), strict=True):
                assert all(col.count(k) == plan.test//len(plan.policies) for k in plan.policies)
        assert min(seeds) >= 140000 and len(set(seeds)) == len(seeds) and used.isdisjoint(seeds)
        used.update(seeds)
        mixes = {k: {"direct": .25, "mean12": .75} for k in s.MIXES}
        paths = s.assignments(w, mixes, plan=r.TEST, permutation=r.PERMUTATION)
        for path in paths.values():
            assert list(path) == r.TEST.seeds(w) and list(path.values()).count("direct") == 240

    # Check paired labels on the same logits and unchanged single-picker behavior.
    z = torch.arange(16.).view(16, 1, 1).expand(-1, 2, 384)
    model = SimpleNamespace(model=None, eos=0, tokenizer=SimpleNamespace(vqvae=None),
                            decoder=lambda a: a[:, 0, 0], pick_tokens=lambda a: a+2, decode=str)
    with patch.object(t, "draft", return_value=(z, z, z[:, 0, 0])), patch.object(t, "initial_codes"), \
            patch.object(t, "refine", return_value=z+1), patch.object(ts, "score_rows"):
        x, pairs = t.training_pairs(model, 0, [42], (), alternate_picker=lambda a: a+3)
        y, base = t.training_pairs(model, 0, [42], ())
    np.testing.assert_array_equal(x, y)
    assert base == {k: pairs[k] for k in ("seeds", "hashes", "direct", "refined")}
    for k, offset in (("direct", 2), ("refined", 3), ("alternate_direct", 3), ("alternate_refined", 4)):
        assert [float(p["text"]) for p in pairs[k]] == list(range(offset, offset+16))


def verify(folder, worker, plan, params, paths, seen):
    seeds = plan.seeds(worker)
    meta = check_manifest(folder, worker, seeds, corpus=0)
    assert meta["reader_fit"] == t.READER_FIT and meta["weight"] == 1.
    assert meta["train_sha256"] == r.context_decode.TRAIN_SHA256
    groups = audit_records(folder, worker, plan, meta)
    hashes = [m["draft_sha256"] for m in groups["direct"]["timings"]]
    assert seen.isdisjoint(hashes)
    seen.update(hashes)
    x = np.load(folder/"features.npy", allow_pickle=False)
    assert x.dtype == np.float32 and x.shape == (len(seeds)*t.BATCH, 1153) and np.isfinite(x).all()
    predictions = {name: ((x-mu)/sd @ coef).reshape(-1, t.BATCH)
                   for name, (mu, sd, coef) in params.items()}
    for name, group in groups.items():
        assert all(p["scored_tokens"] > 0 and p["nll"] > 0 for p in group["rows"])
        for i, m in enumerate(group["timings"]):
            sl = slice(i*t.BATCH, (i+1)*t.BATCH)
            rows = group["rows"][sl]
            flags = np.array([p["refined"] for p in rows])
            if name in paths:
                action = paths[name][seeds[i]]
                assert m["executed"] == action
            else:
                action = s.EIGHT if name in r.ALTERNATES else name
                assert "executed" not in m
            if name != "ordinary":
                assert len(m["edits"]) == t.BATCH and all(type(v) is int and 0 <= v <= ts.LENGTH for v in m["edits"])
            if action in t.EXPANDED_FIXED:
                assert "ranking" not in m and (flags == int(action in t.MEAN_LEVELS)).all()
                continue
            rule, level, count = t.ROUTES[action]
            score = np.asarray(m["ranking"])
            assert level == 12 and score.shape == (t.BATCH,) and np.isfinite(score).all()
            if rule == "gain":
                expected = predictions.get(name, predictions[s.EIGHT])[i]
                np.testing.assert_allclose(score, expected, rtol=1e-5, atol=1e-5)
            elif rule == "entropy":
                np.testing.assert_array_equal(score, x[sl, 0])
            else:
                assert rule == "random" and 0 <= score.min() and score.max() < 1
            assert set(np.argsort(-score, kind="stable")[:count]) == set(np.flatnonzero(flags))
            if name in r.DECODERS:
                assert m["ranking"] == groups[s.EIGHT]["timings"][i]["ranking"]
            else:
                for j, row in enumerate(rows, sl.start):
                    branch = "mean12" if row["refined"] else "direct"
                    row["mismatch"] = row["text"] != groups[branch]["rows"][j]["text"]
            if paths and name in (s.EIGHT, "penalty"):
                plain = groups["ordinary"]["rows"][sl]
                assert m["original"] == [p["text"] for p in plain]
                for a, b, n in zip(plain, rows, m["edits"], strict=True):
                    assert a["eos"] == b["eos"] and (n or a["text"] == b["text"])
    return groups


def worker_data(folder, w, seen):
    training = read(folder/"training.json")
    params = {key: np.asarray(training[key], np.float32) for key in ("params", "plainfit")}
    params[s.EIGHT] = params.pop("params")
    params["frozen"] = t.reader_params()
    assert seen.isdisjoint(training["hashes"])
    seen.update(training["hashes"])
    for branch in ("direct", "refined"):
        for a, b in zip(training[branch], training["alternate_"+branch], strict=True):
            check_score(b)
            assert a["scored_tokens"] and b["scored_tokens"]
            assert (a["seed"], a["index"]) == (b["seed"], b["index"])
    x = np.load(folder/"training.npy", allow_pickle=False)
    expected = gain.fit(x, training["alternate_direct"], training["alternate_refined"])
    np.testing.assert_allclose(params["plainfit"], expected, rtol=1e-5, atol=1e-6)
    cal = verify(folder/"calibration", w, r.CAL, params, {}, seen)
    mixes = s.calibrate(cal)
    assert mixes == read(folder/"mixtures.json")
    paths = s.assignments(w, mixes, plan=r.TEST, permutation=r.PERMUTATION)
    groups = verify(folder, w, r.TEST, params, paths, seen)
    check_gain(folder, 0, groups, seeds=r.fit_seeds(w))
    other = pythia_groups(groups, read(folder/"pythia.json"), w, 0)
    strata = list(zip(*(d.values() for d in paths.values()), strict=True))
    data, stats = {}, {}
    for k, group in groups.items():
        times = np.array([m["seconds"] for m in group["timings"]])
        data[k] = np.column_stack([times, *(losses(g).reshape(-1, t.BATCH).mean(1)
                                            for g in (group, other[k]))])
        rows = group["rows"]
        stats[k] = dict(seconds_gpt2_pythia=data[k].mean(0).tolist(), p95=float(np.quantile(times, .95)),
                        mismatches=sum(p.get("mismatch", False) for p in rows),
                        checked=sum("mismatch" in p for p in rows), repeats=repeats(rows)[0])
    changed = sum(p["refined"] != q["refined"] for p, q in
                  zip(groups[s.EIGHT]["rows"], groups["plainfit"]["rows"], strict=True))
    texts = {k: groups[k]["rows"] for k in (*r.DECODERS, s.EIGHT)}
    return data, strata, texts, dict(mixes=mixes, policies=stats, changed_routes=changed)


def decisions(workers, diversity, rates):
    controls = ("plainfit", "frozen", "random12_8", "entropy12_8", "fixed", "expanded")
    rng = np.random.default_rng(150008)
    results = {}
    draws = np.zeros((10000, 2*(len(controls)+2)))
    effects, ratios = [], []
    for data, strata, *_ in workers:
        full, plain, penalty = (data[k] for k in (s.EIGHT, "ordinary", "penalty"))
        assert all(a.shape == (len(strata), 3) and np.isfinite(a).all() and a.min() > 0 for a in data.values())
        delta = np.column_stack([*(data[k][:, 1:] - full[:, 1:] for k in controls),
                                 plain[:, 1:] - full[:, 1:],
                                 .2*plain[:, 1:] + .8*full[:, 1:] - penalty[:, 1:]])
        effects.append(delta.mean(0))
        ratios.append([*(full[:, 0].mean()/data[k][:, 0].mean() for k in controls),
                       full[:, 0].mean()/plain[:, 0].mean(), penalty[:, 0].mean()/plain[:, 0].mean()])
        cells = {}
        for i, branch in enumerate(strata):
            cells.setdefault(branch, []).append(i)
        for idx in cells.values():
            n = len(idx)
            weights = rng.multinomial(n, np.full(n, 1/n), len(draws))
            draws += (weights @ delta[idx])/(len(strata)*len(workers))
    estimates = np.vstack([np.mean(effects, axis=0), np.quantile(draws, [.025, .975], axis=0)])
    for i, key in enumerate((*controls, "ordinary_minus_full", "retention")):
        times = np.asarray(ratios)[:, i]
        results[key] = dict(gpt2=estimates[:, 2*i].tolist(), pythia=estimates[:, 2*i+1].tolist(),
                            positive=bool((estimates[1, 2*i:2*i+2] > 0).all()), time_ratios=times.tolist(),
                            matched=bool(((.98 <= times) & (times <= 1.02)).all()))
    passed = {k: results[k]["matched"] and results[k]["positive"] for k in controls}
    decoder = (results["ordinary_minus_full"]["positive"] and results["retention"]["positive"]
               and max(results["retention"]["time_ratios"]) <= 1.05
               and diversity["penalty"] > diversity[s.EIGHT] and rates["penalty"] <= .4*rates["ordinary"])
    return dict(comparisons=results, selector_passed=passed["plainfit"],
                controls_passed=all(passed[k] for k in controls[1:]), decoder_passed=decoder)


def check_decisions():
    data = {k: np.tile([1., 3., 3.], (4, 1)) for k in r.TEST.policies}
    data[s.EIGHT][:, 1:] = 2.
    data["penalty"][:, 1:] = 2.1
    diversity, rates = {s.EIGHT: .30, "penalty": .31}, {"ordinary": 3., "penalty": 1.}
    workers = [(data, [0, 1, 0, 1])]*2
    good = decisions(workers, diversity, rates)
    assert good["selector_passed"] and good["controls_passed"] and good["decoder_passed"]
    data["penalty"][:, 2] = 2.3
    data["plainfit"][:, 1] = 2.
    data["fixed"][:, 0] = .95
    bad = decisions(workers, diversity, rates)
    assert not (bad["selector_passed"] or bad["controls_passed"] or bad["decoder_passed"])


def audit(root):
    seen = set()
    workers = [worker_data(root/f"worker{w}", w, seen) for w in (0, 1)]
    rows = {k: [p for _, _, texts, _ in workers for p in texts[k]] for k in workers[0][2]}
    common = [j for j, group in enumerate(zip(*rows.values(), strict=True)) if min(p["words"] for p in group) >= 80]
    assert common
    diversity = {k: trigrams(ts.words_in(v[i]["text"])[:80] for i in common)["distinct3"] for k, v in rows.items()}
    rates = {k: repeats(v)[0]["space_pct"] for k, v in rows.items()}
    result = decisions(workers, diversity, rates)
    result.update(eligible80=len(common), distinct3=diversity, space_pct=rates, workers=[w[3] for w in workers])
    ts.save(root/"analysis.json", result)
    print({k: v for k, v in result.items() if k.endswith("_passed")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?")
    args = parser.parse_args()
    check_design()
    check_decisions()
    print("Verified shared logits, independent splits, orders, schedule counts and decision rules")
    if args.root:
        audit(args.root)
