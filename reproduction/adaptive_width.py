"""Replay both T4 decisions and diagnose routing and schedule variation."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from latent_quality import checked
from optimized_table import envelope, interval, show
from timing_sensitivity import weights


FILE = Path(__file__).with_suffix(".npz")
SOURCE = "bf12afaa9ebfd8cf76e7390929fb14931de963d52c559c2396cc59890a87ce53"
TESTS = (("adaptive_8", "static_8", 56), ("latent_12", "untrained_12", 37))
SCORERS = ("gpt2", "pythia")


def export(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Expected the audited adaptive-v1 archive")
    data = {}
    with zipfile.ZipFile(path) as z:
        for w in range(2):
            prefix = f"card{w}/worker{w}/"
            def read(name):
                return json.loads(z.read(prefix + name + ".json"))
            lock, metrics = read("locked"), read("metrics")
            with np.load(io.BytesIO(z.read(prefix+"test/measurements.npz"))) as f:
                names = f["policies"].tolist()
                data[f"widths{w}"] = f["adaptive_8"]
            data[f"names{w}"] = names
            data[f"table{w}"] = np.load(io.BytesIO(z.read(prefix+"test/table.npy")))
            data[f"schedule{w}"] = [[names.index(lock["assignments"][label][str(seed)])
                                     for seed in lock["seeds"]] for _, label, _ in TESTS]
            data[f"quality{w}"] = [[metrics[p][k] for k in ("distinct3", "affected", "repeats")]
                                   for a, b, _ in TESTS for p in (a, b)]
            data[f"report{w}"] = json.dumps(read("summary"))
    np.savez_compressed(FILE, **data)
    FILE.with_suffix(".sha256").write_text(hashlib.sha256(FILE.read_bytes()).hexdigest()
                                          + "  " + FILE.name + "\n", encoding="ascii")


def replay(data, w):
    names = data[f"names{w}"].tolist()
    table, widths = data[f"table{w}"], data[f"widths{w}"]
    report = json.loads(str(data[f"report{w}"]))
    n = len(table)
    if table.shape != (531, 59, 3) or not np.isfinite(table).all() or (table <= 0).any():
        raise ValueError("Incomplete measurements")
    rows = np.arange(n)
    choices = ["direct", *(f"latent_{k}" for k in range(1, 16)), "mean12"]
    if widths.shape != (n,) or widths.min() < 0 or widths.max() > 16:
        raise ValueError("Invalid width")
    paths = table[rows, [names.index(choices[k]) for k in widths]]
    gate = table[:, names.index("adaptive_8")]
    np.testing.assert_array_equal(paths[:, 1:], gate[:, 1:])
    boot = weights(np.random.default_rng(4070000+w), n)
    means = (boot @ table.reshape(n, -1)).reshape(len(boot), len(names), 3)
    print("Width histogram", np.bincount(widths, minlength=17), "mean", widths.mean())
    show("Adaptive minus same path (ms)", interval(1000*(boot @ (gate[:, 0]-paths[:, 0]))))
    # Randomly reassign the observed counts across batches, keeping the latent
    # ranking within each batch. Average over all permutations analytically.
    cols = [names.index(p) for p in choices]
    shares = boot @ np.eye(17)[widths]
    shuffled = np.einsum("ij,ijk->ik", shares, means[:, cols])
    show("Shuffled minus adaptive time (ms)", interval(1000*(shuffled[:, 0]-boot @ gate[:, 0])))
    decisions = []
    for i, (policy, label, size) in enumerate(TESTS):
        menu = [j for j, p in enumerate(names[:56])
                if size == 56 or not p.startswith(("latent_", "gain_", "tuned_"))]
        if len(menu) != size:
            raise ValueError("Unexpected menu")
        a, b = names.index(policy), names.index(label)
        schedule = data[f"schedule{w}"][i]
        if not np.isin(schedule, menu).all():
            raise ValueError("Schedule outside menu")
        np.testing.assert_array_equal(table[rows, schedule, 1:], table[:, b, 1:])
        selected, control = means[:, a], means[:, b]
        ratio = selected[0, 0]/control[0, 0]
        np.testing.assert_allclose(ratio, report[policy]["time_ratio"], atol=1e-10, rtol=0)
        passed = .98 <= ratio <= 1.02
        print(policy, "time ratio", ratio)
        for k, j in enumerate((a, b)):
            times = 1000*table[:, j, 0]
            print(names[j], "mean/p95", times.mean(), np.quantile(times, .95),
                  "Distinct-3, affected, pairs", data[f"quality{w}"][2*i+k])
        rng = np.random.default_rng(4080000+2*w+i)
        fixed = 0
        for j in np.unique(schedule):
            diff = (table[:, b, 1:]-table[:, a, 1:])[schedule == j]
            print(names[j], len(diff), "mean gains", diff.mean(0))
            fixed += len(diff)/n * (weights(rng, len(diff)) @ diff)
        np.testing.assert_allclose(fixed[0], control[0, 1:]-selected[0, 1:], atol=1e-12)
        for j, scorer in enumerate(SCORERS, 1):
            x, y = means[:, menu, 0], means[:, menu, j]
            baseline = envelope(x, y, selected[:, 0])
            if policy == "adaptive_8":
                show(scorer+" width assignment gain", interval(shuffled[:, j]-selected[:, j]))
                show(scorer+" shuffled loss minus matched frontier", interval(shuffled[:, j]-baseline))
            for key, values in (
                ("gain_vs_executed", control[:, j]-selected[:, j]),
                ("gain_at_time", baseline-selected[:, j]),
                ("margin_ms", 1000*(envelope(y, x, selected[:, j])-selected[:, 0])),
            ):
                ci = interval(values)
                np.testing.assert_allclose(ci, report[policy][scorer][key], atol=1e-10, rtol=0)
                show(scorer+" "+key, ci)
                passed = passed and ci[1] > 0
            show(scorer+" fixed counts", interval(fixed[:, j-1]))
        if passed != report[policy]["passed"]:
            raise ValueError("Decision mismatch")
        decisions.append(passed)
    return decisions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path)
    source = parser.parse_args().build
    if source:
        export(source)
    with checked(FILE) as saved:
        results = []
        for worker, task in enumerate(("TinyStories", "LM1B small")):
            print(task)
            results.append(replay(saved, worker))
    print("Joint decisions (adaptive, latent)", np.all(results, axis=0))
