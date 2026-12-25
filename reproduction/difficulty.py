"""Compare predicting direct loss with predicting loss reduction on archived drafts."""
import argparse
import hashlib
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
# Archive, checkpoint, workers, number of batches per worker, bootstrap seed.
STUDIES = (
    ("transfer-gain-v1", "tinystories", (0,), 520, 20261238),
    ("transfer-gain-v1", "lm1b-small", (1,), 520, 20261239),
    ("gain-repeat-v1", "tinystories", (0,), 520, 20261240),
    ("gain-repeat-v1", "lm1b-small", (1,), 520, 20261241),
    ("medium-v1", "lm1b-medium", (0, 1), 220, 20261225),
)


def effects(values):
    """Positive ranking gains mean lower routed loss than uniform half selection."""
    direct, refined, gain_d, gain_r, hard_d, hard_r = np.moveaxis(values, -1, 0)
    random_reduction = (direct-refined)/2
    gain = (gain_d-gain_r)/2 - random_reduction
    hard = (hard_d-hard_r)/2 - random_reduction
    # Choosing the complementary eight reverses the ranking gain exactly.
    return {"gain vs random": gain, "hard vs random": hard,
            "gain vs hard": gain-hard, "gain vs easy": gain+hard,
            "hard D vs all": hard_d-direct, "hard R vs all": hard_r-refined}


def check_reference(run, task, gain):
    """Independently recover the original selector's effect on every test batch."""
    if run == "medium-v1":
        with np.load(HERE/"medium.npz", allow_pickle=False) as ref:
            expected = ((ref["direct"]+ref["mean12"])/2-ref["gain12_8"])[:, 44:, 1:]
    else:
        with np.load(HERE/"selection.npz", allow_pickle=False) as ref:
            prefix = f"{run}/{task}/"
            selected = ref[prefix+"local"] < 8
            expected = np.stack([((selected-.5)*ref[prefix+s]).mean(1)
                                 for s in ("gpt2", "pythia")], axis=1)[None]
    np.testing.assert_allclose(gain, expected, rtol=0, atol=1e-12)


def report(data, run, task, workers, batches, seed, check):
    keys = [f"{run}/worker{w}" for w in workers]
    values = np.stack([data[k] for k in keys])
    changed = np.stack([data[k+"/changed"] for k in keys])
    if values.shape != (len(workers), batches, 2, 6) or not np.isfinite(values).all() or values.min() <= 0:
        raise ValueError("Invalid branch means")
    if (changed.shape != values.shape[:2] or changed.dtype.kind not in "iu" or
            changed.min() < 0 or changed.max() > 16 or (changed % 2).any()):
        raise ValueError("Invalid number of changed assignments")
    contrasts = effects(values)
    if check:
        check_reference(run, task, contrasts["gain vs random"])
    print(f"{run} {task}, {changed.sum()}/{16*changed.size} decisions changed")
    rng = np.random.default_rng(seed)
    # Draw whole batches within each worker. Reuse draws across contrasts and scorers.
    weights = np.hstack([rng.multinomial(batches, np.full(batches, 1/batches), 10000)
                         for _ in workers]).astype(float)
    columns = np.stack(list(contrasts.values()), axis=-1).reshape(changed.size, -1)
    intervals = np.quantile(weights @ columns / changed.size, [.025, .975], axis=0)
    stats = np.vstack((columns.mean(0), intervals)).reshape(3, 2, -1)
    for i, name in enumerate(contrasts):
        print(f"  {name:16}", *(f"{s} {v:+.5f} [{lo:+.5f}, {hi:+.5f}]"
                                for s, (v, lo, hi) in zip(("GPT-2", "Pythia"), stats[:, :, i].T)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE/"difficulty.npz")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        digest = hashlib.sha256(args.input.read_bytes()).hexdigest()
        if digest != (HERE/"difficulty.sha256").read_text().strip():
            raise ValueError("Different difficulty measurements")
    with np.load(args.input, allow_pickle=False) as archive:
        for study in STUDIES:
            report(archive, *study, args.check)
