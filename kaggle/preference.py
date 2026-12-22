"""Compare the two saved branches, excluding every batch in the first Qwen test."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

import gain
import judge
import tinystories as ts
import transfer_timing as timing


# These are the exact gain-repeat v1 archives, including features and both branches.
ARCHIVES = ("c48dfd897f2ae58c433e3161ab7fd77fc648d932bfa587a1d388729613f88637",
            "5fe71dfb24dd784f450206da3732ba0da2e95f8f350df30f94f1a6c2e334d356")


def splits(worker):
    study = timing.plan(repeat=True, gain=True)
    excluded = set(judge.sampled_batches(study, worker))
    held = study.seeds(worker)[study.calibration:]
    return gain.training_seeds(worker, True), [s for i, s in enumerate(held) if i not in excluded]


def sample(archive, worker, pilot):
    """Show refined first and second. Record positions of any identical texts as implicit ties."""
    train, test = splits(worker)
    data = json.loads(archive.read("training.json"))
    full = json.loads(archive.read("mean12.json"))["rows"]
    direct = json.loads(archive.read("direct.json"))["rows"]
    test_seeds = set(test)
    positions, prompts = [], []

    def add(i, a, b):
        a, b = a.strip(), b.strip()
        if a != b:
            positions.append(i)
            prompts.extend((judge.messages(worker, a, b), judge.messages(worker, b, a)))

    offset = 0
    for seeds, a, b in ((train, data["refined"], data["direct"]),
                        (test, [r for r in full if r["seed"] in test_seeds],
                         [r for r in direct if r["seed"] in test_seeds])):
        ids = [(seed, i) for seed in seeds for i in range(timing.BATCH)]
        for i, (expected, left, right) in enumerate(zip(ids, a, b, strict=True)):
            if any((r["seed"], r["index"]) != expected for r in (left, right)):
                raise ValueError("Branch rows do not match the frozen split")
            add(offset+i, left["text"], right["text"])
        offset += len(ids)
    if len(pilot) != (0 if worker else 48):
        raise ValueError("Unexpected number of pilot pairs")
    for i, (a, b) in enumerate(pilot):
        add(offset+i, a, b)
    digest = hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest()
    return dict(archive_sha256=ARCHIVES[worker], train=train, test=test, pilot=len(pilot),
                positions=positions, prompt_sha256=digest), prompts


def targets(report):
    """Average both orders' soft win probabilities, giving half credit to ties."""
    design = report["design"]
    n = (len(design["train"])+len(design["test"]))*timing.BATCH + design["pilot"]
    positions = design["positions"]
    logits = np.asarray(report["logits"], dtype=float)
    if logits.shape != (2*len(positions), 3) or not np.isfinite(logits).all():
        raise ValueError("Invalid Qwen logit pairs")
    p = np.exp(logits-logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    difference = p[:, 0]-p[:, 1]
    scores = np.full(n, .5)
    scores[positions] += (difference[::2]-difference[1::2])/4
    return scores


def main(out, worker, inputs):
    path, = inputs.rglob(f"worker{worker}.zip")
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVES[worker]:
        raise ValueError("Expected original gain-repeat v1 worker archive")
    pilot = [] if worker else json.loads(Path(__file__).with_name("pilot.json").read_bytes())
    out.mkdir(exist_ok=False)
    with ZipFile(path) as archive:
        design, prompts = sample(archive, worker, pilot)
        x = np.load(io.BytesIO(archive.read("training.npy")), allow_pickle=False)
    report = judge.evaluate(worker, design, prompts)
    cut = len(design["train"])*timing.BATCH
    report["params"] = gain.fit_targets(x, targets(report)[:cut]).tolist()
    ts.save(out/"preference.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("worker", type=int, choices=(0, 1))
    parser.add_argument("inputs", type=Path)
    main(**vars(parser.parse_args()))
