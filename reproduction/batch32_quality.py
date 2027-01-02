"""Stress-test latent 24 against its executed schedule on paired batch-32 outputs."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from latent_quality import checked, repeat_positions
from optimized_table import interval, show
from timing_sensitivity import weights


ROOT = Path(__file__).resolve().parent
SOURCES = {
    1: "1314ab63c6e819e74bc96e8b445ceab3463987452e499f9808358186a41b8239",
    2: "d6a95beced46192eba00fee030f9eb18992021261a22c19b0f6f96c2109a3fcb",
}
ARMS = ("latent_24", "untrained_24")
SCORERS = ("gpt2", "pythia")
FILES = {1: ROOT / "batch32_quality.npz", 2: ROOT / "batch32_quality_s2.npz"}


def summarize(counts, losses):
    """Inputs are batch × arm × draft × (two definitions or two scorers)."""
    selected, scheduled = counts.transpose(1, 0, 2, 3)
    increased = selected > scheduled
    flagged = np.concatenate((increased, increased.any(axis=-1, keepdims=True)), axis=-1)
    gain = losses[:, 1] - losses[:, 0]
    # Retain every loss increase, including those on flagged drafts.
    removed = flagged.transpose(0, 2, 1) @ np.maximum(gain, 0) / gain.shape[1]
    return np.column_stack((
        ((selected > 0).sum(1) - (scheduled > 0).sum(1)),
        (selected - scheduled).sum(1), flagged.sum(1), gain.mean(1),
        (gain * flagged[:, :, 2:]).mean(1), removed.reshape(len(gain), 6)))


def paired_panel(z, folder, arms, *, extra=()):
    """Recover paired loss and repeat counts for any audited FP16 test panel."""
    prefix = folder + "test/"
    def array(name):
        return np.load(io.BytesIO(z.read(prefix + name)), allow_pickle=False)
    metrics = json.loads(z.read(folder + "metrics.json"))
    texts = [json.loads(line) for line in z.read(prefix + "texts.jsonl").splitlines()]
    with array("measurements.npz") as panel:
        names = panel["policies"].tolist()
        columns = [names.index(a) for a in (*arms, *extra)]
        indices = panel["indices"]
        ids = indices[:, columns]
    unique, inverse = np.unique(ids.ravel(), return_inverse=True)
    pairs = np.array([[len(v) for v in repeat_positions(texts[i])[1:]] for i in unique])
    counts = pairs[inverse].reshape(*ids.shape, 2)
    for j, arm in enumerate(arms):
        n = counts[:, j, :, 0]
        np.testing.assert_array_equal([n.sum(), np.count_nonzero(n)],
                                      [metrics[arm]["repeats"], metrics[arm]["affected"]])
    losses = []
    for scorer in SCORERS:
        nll, tokens = array(scorer + ".npy").astype(float).T
        losses.append((nll / tokens)[ids])
    losses = np.stack(losses, axis=-1)
    np.testing.assert_allclose(losses.mean(2), array("table.npy")[:, columns, 1:], atol=1e-12, rtol=0)
    return counts, losses, names, indices


def export_worker(z, worker):
    folder = f"worker{worker}/"
    counts, losses, names, indices = paired_panel(z, folder, ARMS)
    lock = json.loads(z.read(folder+"locked.json"))
    choices = lock["assignments"][ARMS[1]]
    labels = [choices[str(seed)] for seed in lock["test_seeds"]]
    np.testing.assert_array_equal(indices[:, names.index(ARMS[1])],
                                  indices[np.arange(len(indices)), [names.index(p) for p in labels]])
    report = json.loads(z.read(f"worker{worker}/summary.json"))[ARMS[0]]
    np.testing.assert_allclose((losses[:, 1]-losses[:, 0]).mean(axis=(0, 1)),
                               [report[s]["gain_vs_executed"][0] for s in SCORERS], atol=1e-12, rtol=0)
    return summarize(counts, losses), labels


def build(path):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest not in SOURCES.values():
        raise ValueError("Expected an audited batch-32 archive")
    with zipfile.ZipFile(path) as z:
        session = json.loads(z.read("worker0/manifest.json"))["session"]
        if digest != SOURCES[session]:
            raise ValueError("Wrong session")
        data, labels = zip(*(export_worker(z, w) for w in range(2)))
    output = FILES[session]
    np.savez_compressed(output, batches=np.stack(data), schedule=np.array(labels))
    output.with_suffix(".sha256").write_text(hashlib.sha256(output.read_bytes()).hexdigest()
                                             + "  " + output.name + "\n")


def schedule_sensitivity(panel, labels, seed):
    """Post hoc only. Keep each component's observed batch count fixed."""
    gain = panel[:, 7:9]
    values = np.column_stack((gain, gain - panel[:, 15:17]))
    rng = np.random.default_rng(seed)
    within = np.zeros(2)
    fixed = 0
    for label in np.unique(labels):
        group = values[labels == label]
        share = len(group) / len(values)
        print(label, len(group), "batch gains", group[:, :2].mean(0))
        within += share * group[:, :2].var(0)
        fixed += share * (weights(rng, len(group)) @ group)
    np.testing.assert_allclose(fixed[0], values.mean(0), atol=1e-12)
    print("Between-component variance fraction", 1 - within / gain.var(0))
    for j, scorer in enumerate(SCORERS):
        show(scorer + " fixed counts", interval(fixed[:, j]))
        show(scorer + " fixed counts, no credit either", interval(fixed[:, 2+j]))


def evaluate(data, schedule, session):
    if data.shape != (2, 268, 17) or schedule.shape != data.shape[:2] or not np.isfinite(data).all():
        raise ValueError("Incomplete batch panel")
    for corpus, task in enumerate(("TinyStories", "LM1B small")):
        w = corpus ^ (session - 1)
        panel = data[w]
        incidence, flagged, union = panel[:, :2], panel[:, 4:6], panel[:, 6]
        removed = panel[:, 11:].reshape(len(panel), 3, 2)
        if (np.any(panel[:, :7] != np.floor(panel[:, :7])) or np.any(abs(incidence) > 32)
                or np.any(flagged < 0) or np.any(incidence > flagged) or np.any(union > 32)
                or np.any(union < flagged.max(1)) or np.any(union > flagged.sum(1))
                or np.any(removed < 0) or np.any(removed[:, 2] < removed[:, :2].max(1) - 1e-12)
                or np.any(removed[:, 2] > removed[:, :2].sum(1) + 1e-12)
                or np.any(removed[:, 2] < panel[:, 9:11] - 1e-12)):
            raise ValueError("Invalid paired summaries")
        print("Session", session, task, "flagged drafts (original, spaces/tabs, either)",
              panel[:, 4:7].sum(0), "/", 32 * len(panel))
        seed = 3510000 + 10 * session + w
        means = weights(np.random.default_rng(seed), len(panel)) @ panel
        for j, label in enumerate(("affected, original", "affected, spaces/tabs",
                                   "pairs, original", "pairs, spaces/tabs")):
            show(label + " per 100 passages", interval(100 * means[:, j] / 32))
        for j, scorer in enumerate(SCORERS):
            baseline = means[:, 7 + j]
            show(scorer + " executed gain", interval(baseline))
            show(scorer + " net contribution from union", interval(means[:, 9 + j]))
            for k, label in enumerate(("original", "spaces/tabs", "either")):
                show(scorer + " no credit, " + label, interval(baseline - means[:, 11 + 2*k + j]))
        schedule_sensitivity(panel, schedule[w], seed + 1000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, nargs="+", help="Export aggregates from audited private ZIPs")
    for path in parser.parse_args().build or []:
        build(path)
    for session, output in FILES.items():
        with checked(output) as archive:
            evaluate(archive["batches"], archive["schedule"], session)
