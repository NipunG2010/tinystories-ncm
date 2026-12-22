"""Audit the private preference replay using the original gain-repeat archives."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from check_transfer_timing import judge_labels, read, ts
from check_rescore import select
import gain
import preference
import transfer
import transfer_timing as timing


def choices(report, worker, design, prompts):
    a, b = judge_labels(report, worker, design, prompts)
    soft = preference.targets(report)
    # Pairs shown in both orders. Stable A then B favors the first branch.
    stable = np.full_like(soft, .5)
    positions = np.asarray(design["positions"])
    stable[positions[(a == 0) & (b == 1)]] = 1
    stable[positions[(a == 1) & (b == 0)]] = 0
    return stable, soft, np.array(["ABT"[i]+"ABT"[j] for i, j in zip(a, b, strict=True)])


def compare(left, right, stable, soft, benefits, weights):
    diff = left.astype(int)-right.astype(int)

    def estimate(values):
        batches = values.reshape(-1, timing.BATCH).mean(1)
        draws = weights @ batches / len(batches)
        return dict(value=float(values.mean()), interval=np.quantile(draws, [.025, .975]).tolist())

    return dict(changed=int(np.count_nonzero(diff)), preference=estimate(.5+diff*(stable-.5)),
                soft_preference=estimate(.5+diff*(soft-.5)),
                **{name: estimate(diff*x) for name, x in benefits.items()})


def replay(archive, report, worker, pilot):
    design, prompts = preference.sample(archive, worker, pilot)
    stable, soft, orders = choices(report, worker, design, prompts)
    del prompts
    cut = len(design["train"])*timing.BATCH
    n = len(design["test"])
    end = cut+n*timing.BATCH
    positions = np.asarray(design["positions"])
    assert n == 440 and cut == 4096 and len(stable) == end+len(pilot)
    orders = Counter(orders[(positions >= cut) & (positions < end)].tolist())

    x = np.load(io.BytesIO(archive.read("training.npy")), allow_pickle=False)
    params = gain.fit_targets(x, soft[:cut])
    np.testing.assert_allclose(params, report["params"], atol=1e-6, rtol=1e-5)
    test = set(design["test"])
    seeds = timing.plan(repeat=True, gain=True).seeds(worker)
    mask = np.repeat([s in test for s in seeds], timing.BATCH)
    features = np.load(io.BytesIO(archive.read("features.npy")), allow_pickle=False)[mask]
    policies = {"preference": select(features, report["params"])}
    for name, policy in (("gpt2", "gain12_8"), ("entropy", "entropy12_8"), ("random", "random12_8")):
        flags = np.array([p["refined"] for p in json.loads(archive.read(policy+".json"))["rows"]])
        policies[name] = flags[mask].astype(bool)
    for flags in policies.values():
        assert (flags.reshape(n, timing.BATCH).sum(1) == 8).all()
    original = json.loads(archive.read("training.json"))["params"]
    np.testing.assert_array_equal(select(features, original), policies["gpt2"])

    scores = json.loads(archive.read("pythia.json"))["scores"]

    def losses(branch):
        rows = json.loads(archive.read(branch+".json"))["rows"]
        rows = [p for p in rows if p["seed"] in test]
        pythia = [scores[hashlib.sha256(p["text"].strip().encode()).hexdigest()] for p in rows]
        return np.array([[p["nll"]/p["scored_tokens"] for p in rows], [x/y for x, y in pythia]])

    benefits = dict(zip(("gpt2_gain", "pythia_gain"), losses("direct")-losses("mean12"), strict=True))
    weights = np.random.default_rng(20261227+worker).multinomial(n, np.full(n, 1/n), 10000).astype(float)
    vs = {}
    for left in ("preference", "gpt2"):
        for right in ("gpt2", "entropy", "random"):
            if left != right:
                vs[left+"_vs_"+right] = compare(policies[left], policies[right], stable[cut:end],
                                                soft[cut:end], benefits, weights)
    return dict(comparisons=vs, held_out=n*timing.BATCH, order_counts=orders,
                identical=n*timing.BATCH-sum(orders.values()), seconds=report["seconds"],
                setup_seconds=report["setup_seconds"], prompt_sha256=design["prompt_sha256"],
                passed=vs["preference_vs_gpt2"]["preference"]["interval"][0] > .5), stable[end:]


def human_check(pilot, stable, returns):
    """Compare only strict Qwen decisions to the three-reader mean on the original pilot."""
    import reader_pilot as rp

    answers = rp.responses(returns)
    assert len(answers) == 144
    human = np.zeros(len(pilot))
    for reader, pairs, _ in rp.packets(rp.held_out()):
        seen = set()
        for i, pair in enumerate(pairs, 1):
            y = answers[reader, i]
            assert y in ("Tie", "A", "B")
            j = pilot.index(sorted([pair["A"].strip(), pair["B"].strip()]))
            seen.add(j)
            if y != "Tie":
                human[j] += 1 if pair[y].strip() == pilot[j][0] else -1
        assert len(seen) == 48
    sign = np.sign(human)*np.sign(stable-.5)
    return dict(stable_choices=int(sum(stable != .5)), abstentions=int(sum(stable == .5)),
                reader_neutral=int(sum(human == 0)), agreed=int(sum(sign > 0)), opposed=int(sum(sign < 0)))


def analyze(source, root, returns=None):
    blank = read(ts.ROOT/"results/tinystories/routing-v1/reader-pilot/reader-1.json")
    pilot = sorted(sorted((p["A"].strip(), p["B"].strip())) for p in blank)
    result = {}
    for worker, task in enumerate(transfer.TASKS):
        name = f"worker{worker}.zip"
        assert hashlib.sha256((source/name).read_bytes()).hexdigest() == preference.ARCHIVES[worker]
        with ZipFile(root/name) as output:
            item, = output.infolist()
            assert item.filename == "preference.json" and 0 < item.file_size < 8_000_000
            report = json.loads(output.read(item))
        with ZipFile(source/name) as archive:
            result[task], stable = replay(archive, report, worker, [] if worker else pilot)
        if worker == 0 and returns:
            result[task]["pilot"] = human_check(pilot, stable, returns)
        print(task, result[task]["comparisons"]["preference_vs_gpt2"])
    result["passed"] = all(result[k]["passed"] for k in transfer.TASKS)
    ts.save(root/"analysis.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original gain-repeat v1 archives")
    parser.add_argument("root", type=Path, help="Preference v1 archives")
    parser.add_argument("--returns", type=Path, help="Private pilot responses for local agreement checks")
    analyze(**vars(parser.parse_args()))
