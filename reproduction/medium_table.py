"""Recompute LM1B medium transfer from batch means using NumPy only."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from main_table import FIXED, SIZE, mixture


HERE = Path(__file__).resolve().parent
SMALL, LOCAL = "small12_8", "gain12_8"
POLICIES = (*FIXED, SMALL, LOCAL, "random12_8", "entropy12_8")
CAL, TEST = 44, 220
SCALE_CAL, SCALE_TEST = 48, 480
PREFIX = "local4k12_8"
SCORERS = ("gpt2", "pythia")


def export(root, path, *, scale=False):
    """Export actual losses. Only the original ranking replay needs exact branches."""
    cal, test, starts = (SCALE_CAL, SCALE_TEST, (114000, 115000)) if scale else (CAL, TEST, (77000, 78000))
    policies = (*POLICIES, PREFIX) if scale else POLICIES
    data = {k: np.full((2, cal+test, 3), np.nan) for k in policies}
    for w, start in enumerate(starts):
        with ZipFile(root/f"worker{w}.zip") as z:
            def read(name):
                return json.loads(z.read(name+".json"))

            meta = read("manifest")
            seeds = list(range(start, start+cal+test))
            if (meta["task"], meta["worker"], meta["seeds"], meta["calibration"], meta["batch"]) != (
                    "lm1b-medium", w, seeds, cal, SIZE):
                raise ValueError("Unexpected medium manifest")
            scores = read("pythia")["scores"]
            shared, branches = {}, {}
            for k in policies:
                policy = read(k)
                rows = policy["rows"]
                if len(rows) != len(seeds)*SIZE:
                    raise ValueError("Invalid row count")
                if not scale and k in ("direct", "mean12"):
                    branches[k] = rows
                for i, (seed, t) in enumerate(zip(seeds, policy["timings"], strict=True)):
                    block = rows[i*SIZE:(i+1)*SIZE]
                    if (t["seed"] != seed or shared.setdefault(seed, t["draft_sha256"]) != t["draft_sha256"]
                            or any((r["seed"], r["index"]) != (seed, j) for j, r in enumerate(block))):
                        raise ValueError("Unpaired drafts")
                    if k not in FIXED and sum(r["refined"] for r in block) != SIZE//2:
                        raise ValueError("Unexpected number of refinements")
                    if not scale and k in (SMALL, LOCAL):
                        matches = [r["text"] == branches["mean12" if r["refined"] else "direct"][i*SIZE+j]["text"]
                                   for j, r in enumerate(block)]
                        if not all(matches):
                            raise ValueError("Cannot infer ranking gain from actual routed losses")
                    out = data[k][w, i]
                    out[0] = t["seconds"]
                    out[1] = np.mean([r["nll"]/r["scored_tokens"] for r in block])
                    if i >= cal:
                        keys = [hashlib.sha256(r["text"].strip().encode()).hexdigest() for r in block]
                        out[2] = np.mean([nll/n for nll, n in (scores[key] for key in keys)])
    with path.open("xb") as f:
        np.savez_compressed(f, **data)


def validate(data, policies, cal, test):
    if set(data) != set(policies):
        raise ValueError("Missing or extra policy")
    for x in data.values():
        if x.shape != (2, cal+test, 3) or not np.isnan(x[:, :cal, 2]).all():
            raise ValueError("Unexpected design")
        for block in (x[:, :, :2], x[:, cal:, 2]):
            if not np.isfinite(block).all() or (block <= 0).any():
                raise ValueError("Invalid time or score")


def analyze(data):
    validate(data, POLICIES, CAL, TEST)
    test = {k: x[:, CAL:] for k, x in data.items()}
    estimates = {}
    times = {}
    # Half of each full branch is the exact expectation under uniform selection.
    random = (test["direct"] + test["mean12"])/2
    effects = {"small_vs_random": random-test[SMALL],
               "medium_minus_small": test[SMALL]-test[LOCAL]}
    for k, label in ((LOCAL, "medium"), (SMALL, "small")):
        fixed = []
        for w in (0, 1):
            mix = mixture({name: x[w, :CAL] for name, x in data.items()}, k)
            fixed.append(sum(p*test[name][w] for name, p in mix.items()))
        fixed = np.stack(fixed)
        times[label] = test[k][:, :, 0].mean(1)/fixed[:, :, 0].mean(1)
        effects[label+"_vs_mixture"] = fixed-test[k]
    rng = np.random.default_rng(20261225)
    counts = np.stack([rng.multinomial(TEST, np.full(TEST, 1/TEST), 10000) for _ in range(2)])
    for name, diff in effects.items():
        scores = diff[:, :, 1:]
        draws = (counts @ scores).sum(0)/(2*TEST)
        estimates[name] = np.vstack((scores.mean((0, 1)), np.quantile(draws, [.025, .975], axis=0)))
    passed = (all(.98 <= r <= 1.02 for r in times["medium"]) and
              all((v[1] > 0).all() for k, v in estimates.items() if k != "small_vs_mixture"))
    return estimates, times, passed


def check(path, estimates, times, passed):
    if hashlib.sha256(path.read_bytes()).hexdigest() != (HERE/"medium.sha256").read_text().strip():
        raise ValueError("Different input file")
    audit = json.loads((HERE.parent/"results/tinystories/medium-v1/analysis.json").read_bytes())
    if passed != audit["passed"]:
        raise ValueError("Joint decision changed")
    for j, scorer in enumerate(SCORERS):
        comparisons = dict(audit["primary"][scorer], small_vs_mixture=audit["secondary_small_vs_mixture"][scorer])
        for name, result in comparisons.items():
            np.testing.assert_allclose(estimates[name][:, j], [result["gain"], *result["interval"]],
                                       atol=1e-11, rtol=0)
        for selector, label in (("learned", "medium"), ("small", "small")):
            for w in (0, 1):
                fixed = audit[f"worker{w}"][scorer][selector]["fixed_mixture"]
                np.testing.assert_allclose(times[label][w], fixed["time_ratio"]["value"], atol=1e-11, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE/"medium.npz")
    parser.add_argument("--export", type=Path, help="Create --input from the audited worker ZIPs")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.export:
        export(args.export, args.input)
        print(hashlib.sha256(args.input.read_bytes()).hexdigest())
    with np.load(args.input, allow_pickle=False) as archive:
        estimates, times, passed = analyze(dict(archive))
    if args.check:
        check(args.input, estimates, times, passed)
    for name, rows in estimates.items():
        print(name, *(f"{s} {m:.5f} ({lo:.5f}, {hi:.5f})" for s, (m, lo, hi) in zip(SCORERS, rows.T)))
    print("Time ratios", times, "joint pass", passed)
