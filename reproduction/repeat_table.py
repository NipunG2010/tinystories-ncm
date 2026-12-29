"""Compare repeat counts and incidence on the drafts used for the continuity study."""
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SIZE = 16


def load():
    path = HERE / "repeats.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("Unexpected batch archive")
    with np.load(path, allow_pickle=False) as archive:
        data = archive["counts"]
    if data.shape != (2, 640, 4) or data.dtype.kind != "i" or np.any(data < 0):
        raise ValueError("Invalid repeat counts")
    pairs, affected = data[:, :, ::2], data[:, :, 1::2]
    if np.any(affected > SIZE) or np.any(affected > pairs) or np.any((pairs > 0) != (affected > 0)):
        raise ValueError("Impossible number of affected passages")
    ref = json.loads((HERE.parent / "results/tinystories/readers-v1/analysis.json").read_bytes())
    for worker, blocks in enumerate(data):
        policies = ref[f"worker{worker}"]["policies"]
        expected = [policies[name]["repeats"][field] for name in ("gain12_8", "random12_8")
                    for field in ("space_repeats", "affected")]
        np.testing.assert_array_equal(blocks.sum(0), expected)
    return data


def effects(totals, n):
    """Learned minus random. The first repeat costs one and each extra costs lambda."""
    pairs, affected = np.moveaxis(totals[..., :2] - totals[..., 2:], -1, 0)
    extra = pairs - affected
    if np.any(extra == 0):
        raise ValueError("Equal extra-repeat totals leave no unique crossing")
    return np.stack((pairs/n, 100*affected/n, -affected/extra), axis=-1)


def main():
    data = load()
    totals = data.sum(axis=(0, 1))
    n = data.shape[0]*data.shape[1]*SIZE
    print(f"{n:,} passages per policy. Repeated pairs and affected passages")
    for name, (pairs, affected) in zip(("Learned", "Random"), totals.reshape(2, 2), strict=True):
        print(f"{name:8} {pairs:,} ({pairs/n:.4f} per passage)  {affected:,} ({100*affected/n:.3f}%)")
    rng = np.random.default_rng(20261229)
    draws = sum(rng.multinomial(len(b), np.full(len(b), 1/len(b)), 10000) @ b for b in data)
    bounds = np.quantile(effects(draws, n), [.025, .975], axis=0)
    for label, (estimate, lo, hi) in zip(
            ("Pairs per passage", "Affected (percentage points)", "Break-even cost of an extra repeat"),
            np.vstack((effects(totals, n), bounds)).T, strict=True):
        print(f"{label}  {estimate:.5f} [{lo:.5f}, {hi:.5f}]")


if __name__ == "__main__":
    main()
