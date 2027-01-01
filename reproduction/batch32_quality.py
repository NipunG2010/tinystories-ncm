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
SOURCE = "1314ab63c6e819e74bc96e8b445ceab3463987452e499f9808358186a41b8239"
ARMS = ("latent_24", "untrained_24")
SCORERS = ("gpt2", "pythia")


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


def export_worker(z, worker):
    prefix = f"worker{worker}/test/"
    def array(name):
        return np.load(io.BytesIO(z.read(prefix + name)), allow_pickle=False)
    metrics = json.loads(z.read(f"worker{worker}/metrics.json"))
    texts = [json.loads(line) for line in z.read(prefix + "texts.jsonl").splitlines()]
    with array("measurements.npz") as panel:
        columns = [panel["policies"].tolist().index(a) for a in ARMS]
        ids = panel["indices"][:, columns]
    unique, inverse = np.unique(ids.ravel(), return_inverse=True)
    pairs = np.array([[len(v) for v in repeat_positions(texts[i])[1:]] for i in unique])
    counts = pairs[inverse].reshape(*ids.shape, 2)
    for j, arm in enumerate(ARMS):
        n = counts[:, j, :, 0]
        np.testing.assert_array_equal([n.sum(), np.count_nonzero(n)],
                                      [metrics[arm]["repeats"], metrics[arm]["affected"]])
    losses = []
    for scorer in SCORERS:
        nll, tokens = array(scorer + ".npy").astype(float).T
        losses.append((nll / tokens)[ids])
    losses = np.stack(losses, axis=-1)
    np.testing.assert_allclose(losses.mean(2), array("table.npy")[:, columns, 1:], atol=1e-12, rtol=0)
    return summarize(counts, losses)


def build(path, output):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SOURCE:
            raise ValueError("Expected the audited batch-32 session 1 archive")
    with zipfile.ZipFile(path) as z:
        data = np.stack([export_worker(z, w) for w in range(2)])
    np.savez_compressed(output, batches=data)
    output.with_suffix(".sha256").write_text(hashlib.sha256(output.read_bytes()).hexdigest()
                                             + "  " + output.name + "\n")


def evaluate(data):
    if data.shape != (2, 268, 17) or not np.isfinite(data).all():
        raise ValueError("Incomplete batch panel")
    for w, task in enumerate(("TinyStories", "LM1B small")):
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
        print(task, "flagged drafts (original, spaces/tabs, either)", panel[:, 4:7].sum(0), "/", 32 * len(panel))
        means = weights(np.random.default_rng(3510010 + w), len(panel)) @ panel
        for j, label in enumerate(("affected, original", "affected, spaces/tabs",
                                   "pairs, original", "pairs, spaces/tabs")):
            show(label + " per 100 passages", interval(100 * means[:, j] / 32))
        for j, scorer in enumerate(SCORERS):
            baseline = means[:, 7 + j]
            show(scorer + " executed gain", interval(baseline))
            show(scorer + " net contribution from union", interval(means[:, 9 + j]))
            for k, label in enumerate(("original", "spaces/tabs", "either")):
                show(scorer + " no credit, " + label, interval(baseline - means[:, 11 + 2*k + j]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, help="Export aggregates from the audited private ZIP")
    path = parser.parse_args().build
    output = ROOT / "batch32_quality.npz"
    if path:
        build(path, output)
    with checked(output) as archive:
        evaluate(archive["batches"])
