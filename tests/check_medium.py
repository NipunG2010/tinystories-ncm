"""Audit the LM1B size transfer study. Run without arguments to check the design."""
from pathlib import Path
import re
import sys

import numpy as np

from check_transfer import check_manifest, check_score, read, ts
from check_transfer_timing import audit_groups, check_gain, evaluate, pythia_groups
from check_routing import losses, time_matched
from check_rescore import select
import gain
import medium as m
import transfer
from transfer_timing import BATCH


CUT = m.PLAN.calibration*BATCH


def check_design():
    assert m.small_params().shape == (3, 1153)
    assert len(m.PLAN.policies) == len(set(m.PLAN.policies)) == 11
    assert (m.PLAN.calibration, m.PLAN.test, BATCH) == (44, 220, 16)
    used = set(range(79000, 79006))
    for w in (0, 1):
        assert len(m.fit_seeds(w)) == 256
        seeds = m.fit_seeds(w)+m.PLAN.seeds(w)
        for i in range(10000//m.BLOCK):
            seeds.extend(m.extra_seeds(w, i))
        assert len(seeds) == len(set(seeds)) and used.isdisjoint(seeds)
        used.update(seeds)
        for split in (range(44), range(44, 264)):
            for col in zip(*(m.PLAN.order(w, i) for i in split), strict=True):
                assert all(col.count(k) == len(split)//11 for k in m.PLAN.policies)
    assert m.PLAN.order(0, 0) == m.PLAN.order(1, 0)[::-1]


def contrasts(groups, mix, cut=CUT):
    scores = {k: losses(d)[cut:] for k, d in groups.items()}
    common = np.isfinite(list(scores.values())).all(0)
    gain = scores["direct"]-scores["mean12"]
    gain[~common] = np.nan

    def ranking(name):
        return (np.array([r["refined"] for r in groups[name]["rows"][cut:]])-.5)*gain

    small, local = ranking("small12_8"), ranking("gain12_8")
    result = dict(small_vs_random=small, medium_minus_small=local-small)
    if mix:
        actual = sum(p*scores[k] for k, p in mix.items())-scores["gain12_8"]
        actual[~common] = np.nan
        result["medium_vs_mixture"] = actual
    return result, gain


def pooled(parts, weights):
    """Keep the two fits fixed and resample test batches within each T4."""
    result = {}
    for k in sorted(parts[0].keys() & parts[1].keys()):
        values = np.concatenate([p[k] for p in parts]).reshape(-1, BATCH)
        n = weights @ np.isfinite(values).sum(1)
        assert n.min() > 0
        draws = (weights @ np.nansum(values, axis=1))/n
        result[k] = dict(gain=float(np.nanmean(values)),
                         by_device=[float(np.nanmean(p[k])) for p in parts],
                         interval=np.quantile(draws, [.025, .975]).tolist())
    return result


def check_contrasts():
    # A good ranking can still lose on the actual partial-batch decoder.
    groups = {k: dict(rows=[]) for k in ("direct", "mean12", "small12_8", "gain12_8")}
    for i in range(BATCH):
        for name, loss, selected in (("direct", 4, False), ("mean12", 2 if i < 8 else 4, True),
                                     ("small12_8", 4, i >= 8), ("gain12_8", 4, i < 8)):
            groups[name]["rows"].append(dict(nll=loss, scored_tokens=1, refined=selected))
    effects, _ = contrasts(groups, {"direct": .5, "mean12": .5}, cut=0)
    result = pooled([effects, effects], np.ones((2, 2)))
    assert result["small_vs_random"]["gain"] == -.5
    assert result["medium_minus_small"]["interval"] == [1., 1.]
    assert result["medium_vs_mixture"]["gain"] == -.5
    assert "medium_vs_mixture" not in contrasts(groups, None, cut=0)[0]


def unique(hashes, seen):
    assert len(set(hashes)) == len(hashes) and seen.isdisjoint(hashes)
    assert all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
    seen.update(hashes)


def learning_curve(root, w, seen, gains):
    folder, extra = root/f"worker{w}", root/f"extra{w}"
    train = read(folder/"training.json")
    x = [np.load(folder/"training.npy", allow_pickle=False)]
    features = np.load(folder/"features.npy", allow_pickle=False)[CUT:]
    curve, changes = {}, {}
    blocks = len(list(extra.glob("*.json")))
    assert blocks == len(list(extra.glob("*.npy"))) <= 10000//m.BLOCK
    for i in range(blocks+1):
        if i:
            pairs = read(extra/f"{i-1}.json")
            seeds = m.extra_seeds(w, i-1)
            assert pairs["seeds"] == seeds and len(pairs["hashes"]) == len(seeds)
            unique(pairs["hashes"], seen)
            a = np.load(extra/f"{i-1}.npy", allow_pickle=False)
            assert a.shape == (len(seeds)*BATCH, 1153) and a.dtype == np.float32
            assert np.isfinite(a).all() and (a[:, 385:] >= 0).all()
            x.append(a)
            for branch in ("direct", "refined"):
                assert [(p["seed"], p["index"]) for p in pairs[branch]] == [
                    (s, j) for s in seeds for j in range(BATCH)]
                for p in pairs[branch]:
                    check_score(p)
                train[branch].extend(pairs[branch])
        n = len(train["direct"])
        if n & (n-1) and i != blocks:
            continue
        params = gain.fit(np.concatenate(x), train["direct"], train["refined"])
        mask = select(features, params)
        estimates = {k: (mask-.5)*g for k, g in gains.items()}
        curve[n] = {k: float(np.nanmean(v)) for k, v in estimates.items()}
        if i == 0:
            base = estimates
        else:
            changes.update({f"{k}_{n}": v-base[k] for k, v in estimates.items()})
    return curve, changes


def analyze(root):
    report, seen = {}, set()
    parts = dict(gpt2=[], pythia=[])
    timed = True
    secondary, curves = [], []
    for w in (0, 1):
        folder = root/f"worker{w}"
        meta = check_manifest(folder, w, m.PLAN.seeds(w), corpus=transfer.MEDIUM)
        assert meta["small_fit"] == m.SMALL_FIT and meta["gain"] and not meta["repeat"]
        assert 0 < meta["profile_peak_bytes"] <= .85*meta["device_bytes"]
        groups = audit_groups(folder, w, m.PLAN, transfer.MEDIUM, meta)
        worker = report[f"worker{w}"] = dict(profile_peak_bytes=meta["profile_peak_bytes"])
        worker["training"] = check_gain(folder, transfer.MEDIUM, groups, seeds=m.fit_seeds(w))
        unique(read(folder/"training.json")["hashes"], seen)
        unique([t["draft_sha256"] for t in groups["direct"]["timings"]], seen)
        features = np.load(folder/"features.npy", allow_pickle=False)
        mean, scale, coef = m.small_params()
        expected = (features-mean)/scale @ coef
        recorded = [t["ranking"] for t in groups["small12_8"]["timings"]]
        np.testing.assert_allclose(expected.reshape(-1, BATCH), recorded, rtol=1e-5, atol=1e-5)
        scores = read(folder/"pythia.json")
        independent = pythia_groups(groups, scores, w, CUT)
        worker["pythia_seconds"] = scores["seconds"]
        gains, extra = {}, {}
        for name, data in (("gpt2", groups), ("pythia", independent)):
            result = worker[name] = evaluate(data, w, gain=True, study=m.PLAN)
            for selector in ("small", "learned"):
                assert result[selector]["calibration"] == worker["gpt2"][selector]["calibration"]
            fit = result["learned"]
            effects, gains[name] = contrasts(data, fit["calibration"]["mixture"])
            if fit["fixed_mixture"]:
                np.testing.assert_allclose(np.nanmean(effects["medium_vs_mixture"]),
                                           fit["fixed_mixture"]["gain"]["value"], atol=1e-12)
                timed &= time_matched(fit["fixed_mixture"])
            else:
                timed = False
            parts[name].append(effects)
            # Secondary comparison uses the transferred selector's own budget.
            small = result["small"]
            if small["fixed_mixture"]:
                mix = small["calibration"]["mixture"]
                delta = sum(p*losses(data[k])[CUT:] for k, p in mix.items())-losses(data["small12_8"])[CUT:]
                delta[~np.isfinite(gains[name])] = np.nan
                np.testing.assert_allclose(np.nanmean(delta), small["fixed_mixture"]["gain"]["value"], atol=1e-12)
                extra[name] = delta
        secondary.append(extra)
        worker["exploratory_training_pairs"], changes = learning_curve(root, w, seen, gains)
        curves.append(changes)
    rng = np.random.default_rng(20261225)
    n = m.PLAN.test
    weights = np.hstack([rng.multinomial(n, np.full(n, 1/n), 10000) for _ in range(2)])
    primary = report["primary"] = {k: pooled(v, weights) for k, v in parts.items()}
    report["time_matched"] = timed
    report["passed"] = timed and all(len(e) == 3 and all(r["interval"][0] > 0 for r in e.values())
                                     for e in primary.values())
    report["secondary_small_vs_mixture"] = pooled(secondary, weights)
    report["exploratory_change_from_4096"] = pooled(curves, weights)
    ts.save(root/"analysis.json", report)
    print(primary, "joint pass", report["passed"])


if __name__ == "__main__":
    check_design()
    check_contrasts()
    if len(sys.argv) == 2:
        analyze(Path(sys.argv[1]))
    else:
        print("Verified small selector, disjoint seeds, balanced policy order and contrasts.")
