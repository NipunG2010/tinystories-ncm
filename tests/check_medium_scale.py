"""Check the nested LM1B medium study and replay optional source corrections."""
import argparse
from pathlib import Path

import numpy as np

from check_medium import pooled, unique
from check_rescore import select
from check_routing import losses, totals
from check_transfer import check_manifest, read, ts
from check_transfer_timing import audit_groups, check_gain, evaluate, pythia_groups
import gain
import medium as m
import transfer
from transfer_timing import BATCH, EXPANDED_FIXED


FULL, PREFIX, SMALL = "gain12_8", "local4k12_8", "small12_8"
CONTROLS = (PREFIX, SMALL, "random12_8", "entropy12_8", "mixture")


def corrections(x, y, source):
    """Fit a residual around the frozen small selector, with fixed or fitted weight."""
    # In target-standardized coordinates the source slope is b * std_target/std_source.
    # The intercept cancels in a within-batch ranking.
    x = x.astype(np.float64)
    mean, scale = x.mean(0), x.std(0).clip(min=1e-6)
    z = (x-mean)/scale
    slope = source[2]*scale/source[1]
    src = z @ slope
    y = y-y.mean()
    gram = z.T @ z
    gram.flat[::len(gram)+1] += len(z)
    gram[0, 0] -= .999*len(z)
    local, projected = np.linalg.solve(gram, z.T @ np.column_stack((y, src))).T
    residual = slope-projected
    denom = src @ (z @ residual)
    if denom <= 0 or not np.isfinite(denom):
        raise ValueError("Source weight is unidentified")
    alpha = (src @ (y-z @ local))/denom
    return float(alpha), {k: np.stack([mean, scale, local+a*residual])
                          for k, a in (("fixed", 1.), ("fitted", alpha))}


def check_design():
    study = m.SCALE
    assert len(set(study.policies)) == len(study.policies) == 12
    assert (study.calibration, study.test, BATCH) == (48, 480, 16)
    used = set(range(116000, 116006))
    for w in (0, 1):
        fit = m.scale_seeds(w)
        seeds = fit+study.seeds(w)
        assert len(fit) == 1024 and min(seeds) >= 100000
        assert len(set(seeds)) == len(seeds) and used.isdisjoint(seeds)
        used.update(seeds)
        for part in (range(48), range(48, 528)):
            for col in zip(*(study.order(w, i) for i in part), strict=True):
                assert all(col.count(k) == len(part)//12 for k in study.policies)
    assert study.order(0, 0) == study.order(1, 0)[::-1]
    rng = np.random.default_rng(42)
    x = rng.normal(size=(64, 9))
    y = rng.normal(size=64)
    source = np.stack((np.ones(9), np.arange(1, 10), rng.normal(size=9)))
    alpha, params = corrections(x, y, source)
    src = (x-source[0])/source[1] @ source[2]
    for name, a in (("fixed", 1.), ("fitted", alpha)):
        mean, scale, coef = params[name]
        scores = (x-mean)/scale @ coef
        u, s, b = gain.fit_targets(x, y-a*src)
        expected = (x-u)/s @ b + a*(src-src.mean())
        np.testing.assert_allclose(scores, expected, atol=1e-6)
        if name == "fitted":
            np.testing.assert_allclose((src-src.mean()) @ (y-scores), 0., atol=1e-10)


def contrasts(groups, cut, mix):
    """Compare actual timed outputs, preserving any partial-batch discrepancies."""
    scores = {k: losses(d)[cut:] for k, d in groups.items()}
    if not np.isfinite(list(scores.values())).all():
        raise ValueError("Unscoreable test row. Report exclusions before interpreting the study.")
    times = {k: totals(d)[cut//BATCH:, 1].mean() for k, d in groups.items()}
    if mix:
        scores["mixture"] = sum(p*scores[k] for k, p in mix.items())
        times["mixture"] = sum(p*times[k] for k, p in mix.items())
    effects = {k: scores[k]-scores[FULL] for k in CONTROLS if k in scores}
    ratios = {k: float(times[FULL]/times[k]) for k in effects}
    dominant = [k for k in EXPANDED_FIXED if times[k] <= times[FULL]
                and scores[k].mean() <= scores[FULL].mean()]
    return effects, ratios, dominant


def passed(primary, checks):
    return (set(primary) == {"gpt2", "pythia"} and len(checks) == 4
            and all(set(result) == set(CONTROLS) and all(c["interval"][0] > 0 for c in result.values())
                for result in primary.values())
            and all(set(ratios) == set(CONTROLS) and not dominant and all(.98 <= t <= 1.02 for t in ratios.values())
                    for ratios, dominant in checks))


def check_contrasts():
    groups = {k: dict(rows=[dict(nll=1. if k == FULL else 2., scored_tokens=1, words=1) for _ in range(BATCH)],
                      timings=[dict(seconds=1.)]) for k in m.SCALE.policies}

    def decision(mix):
        delta, ratios, dominant = contrasts(groups, 0, mix)
        interval = pooled([delta, delta], np.ones((2, 2)))
        return passed(dict(gpt2=interval, pythia=interval), [(ratios, dominant)]*4)

    assert decision({"direct": .5, "mean12": .5}) and not decision(None)
    groups[PREFIX]["timings"][0]["seconds"] = 1.1
    assert not decision({"direct": 1.})
    groups[PREFIX]["timings"][0]["seconds"] = 1.
    for row in groups[SMALL]["rows"]:
        row["nll"] = 1.
    assert not decision({"direct": 1.})
    for row in groups[SMALL]["rows"]:
        row["nll"] = 2.
    for row in groups["mean10"]["rows"]:
        row["nll"] = 1.
    assert not decision({"direct": 1.})


def analyze(root, pilot):
    study = m.PLAN if pilot else m.SCALE
    cut = study.calibration*BATCH
    report, seen, checks = {}, set(), []
    primary, replay = (dict(gpt2=[], pythia=[]) for _ in range(2))
    for w in (0, 1):
        folder = root/f"worker{w}"
        meta = check_manifest(folder, w, study.seeds(w), corpus=transfer.MEDIUM)
        assert meta["small_fit"] == m.SMALL_FIT and meta["gain"] and not meta["repeat"]
        assert 0 < meta["profile_peak_bytes"] <= .85*meta["device_bytes"]
        groups = audit_groups(folder, w, study, transfer.MEDIUM, meta)
        worker = report[f"worker{w}"] = {}
        seeds = m.fit_seeds(w) if pilot else m.scale_seeds(w)
        worker["training"] = check_gain(folder, transfer.MEDIUM, groups, seeds=seeds)
        train = read(folder/"training.json")
        unique(train["hashes"], seen)
        unique([t["draft_sha256"] for t in groups["direct"]["timings"]], seen)
        x = np.load(folder/"training.npy", allow_pickle=False)[:4096]
        test = np.load(folder/"features.npy", allow_pickle=False)
        y = [losses(dict(rows=train[k][:4096])) for k in ("direct", "refined")]
        assert np.isfinite(y).all()
        local = gain.fit_targets(x, y[0]-y[1])
        np.testing.assert_allclose(local, train["params" if pilot else "local4k"], atol=1e-6, rtol=1e-5)
        for k, (mean, scale, coef) in ((SMALL, m.small_params()), (FULL if pilot else PREFIX, local)):
            expected = ((test-mean)/scale @ coef).reshape(-1, BATCH)
            np.testing.assert_allclose(expected, [t["ranking"] for t in groups[k]["timings"]],
                                       rtol=1e-5, atol=1e-5)
        if not pilot:
            assert worker["training"]["paired"] == 16384
            assert set(train["fit_seconds"]) == {FULL, PREFIX}
            assert min(*train["fit_seconds"].values(), train["pair_seconds"]) > 0
            np.testing.assert_allclose(train["seconds"], train["pair_seconds"]+sum(train["fit_seconds"].values()))
            worker["training"].update(pair_seconds=train["pair_seconds"], fit_seconds=train["fit_seconds"])
        alpha, params = corrections(x, y[0]-y[1], m.small_params())
        worker["source_weight"] = alpha
        base = select(test[cut:], local)
        np.testing.assert_array_equal(base, [p["refined"] for p in groups[FULL if pilot else PREFIX]["rows"][cut:]])
        masks = {k: select(test[cut:], p) for k, p in params.items()}
        independent = pythia_groups(groups, read(folder/"pythia.json"), w, cut)
        for name, data in (("gpt2", groups), ("pythia", independent)):
            benefit = losses(data["direct"])[cut:]-losses(data["mean12"])[cut:]
            assert np.isfinite(benefit).all()
            replay[name].append({k: (mask.astype(int)-base)*benefit for k, mask in masks.items()})
            if pilot:
                continue
            result = worker[name] = evaluate(data, w, gain=True, study=study)
            calibration = result["learned"]["calibration"]
            assert calibration == worker["gpt2"]["learned"]["calibration"]
            effects, ratios, dominant = contrasts(data, cut, calibration["mixture"])
            result.update(time_ratios=ratios, dominant=dominant)
            primary[name].append(effects)
            checks.append((ratios, dominant))
    rng = np.random.default_rng(20261226)
    n = study.test
    weights = np.hstack([rng.multinomial(n, np.full(n, 1/n), 10000) for _ in range(2)])
    report["correction_vs_4k"] = {k: pooled(v, weights) for k, v in replay.items()}
    if not pilot:
        report["primary"] = {k: pooled(v, weights) for k, v in primary.items()}
        report["passed"] = passed(report["primary"], checks)
        print(report["primary"], "joint pass", report["passed"])
    print("Offline correction", report["correction_vs_4k"])
    ts.save(root/("correction.json" if pilot else "analysis.json"), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--pilot", action="store_true", help="Replay on original medium v1 archives")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions for the audit")
    check_design()
    check_contrasts()
    print("Checked seed separation, policy order, source corrections and matched-time criteria.", flush=True)
    if args.root:
        analyze(args.root, args.pilot)
