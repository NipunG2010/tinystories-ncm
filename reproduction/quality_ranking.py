"""Exploratory CPU replay on the FP32 fitting pairs from the two batch-32 sessions."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from batch32_quality import SOURCES
from latent_quality import WORD, checked, repeat_positions
from optimized_table import interval, show
from timing_sensitivity import weights

OUTPUT = Path(__file__).with_suffix(".npz")
TASKS = ("tinystories", "lm1b-small")
OBJECTIVES = ("incidence", "guarded count")
PRICES = np.array([1., .1])[:, None] * np.array([0., .025, .05, .1, .2, .4, .8])
B, K = 32, 24


def select(scores):
    """Stable top 24 in each original batch, independently for each price."""
    order = np.argsort(-scores.reshape(-1, B, scores.shape[-1]), axis=1, kind="stable")
    return np.argsort(order, axis=1) < K


def choose(cv, objective):
    # Each column is a benefit relative to uniform selection at the same width.
    means = cv.mean(0)
    loss = means[:, 0]
    if loss[0] <= 0:
        return 0
    feasible = loss >= .9 * loss[0]
    if objective == 1:
        feasible &= (means[:, 1:] >= means[0, 1:]).all(1)
    start = 1 + 2*objective
    repairs = means[:, start:start+2].mean(1)
    return int(np.argmax(np.where(feasible, repairs, -np.inf)))


def load_pairs(z, session, corpus):
    worker = corpus ^ (session - 1)
    prefix = f"worker{worker}/"
    meta = json.loads(z.read(prefix + "manifest.json"))
    fit = json.loads(z.read(prefix + "fit.json"))
    if (meta["session"], meta["corpus"], meta["batch"], meta["fit_seeds"]) != (
            session, TASKS[corpus], B, fit["seeds"]):
        raise ValueError("Incorrect fitting panel")
    with np.load(io.BytesIO(z.read(prefix + "fit.npz")), allow_pickle=False) as stored:
        x, target, original = stored["x"][:, 1:], stored["target"], stored["latent"]
    if x.shape != (4096, 1152) or not np.isfinite(x).all() or len(set(fit["hashes"])) != 128:
        raise ValueError("Incomplete fitting data")
    values, texts = [], []
    for branch in ("direct", "refined"):
        rows = fit[branch]
        if [(r["seed"], r["index"]) for r in rows] != [(s, i) for s in fit["seeds"] for i in range(B)]:
            raise ValueError("Unpaired fitting labels")
        stats = []
        for row in rows:
            n, hits, strict = repeat_positions(row["text"])
            if (n, len(hits)) != (row["words"], row["adjacent_repeats"]):
                raise ValueError("Word or repeat count changed")
            stats.append((row["nll"]/row["scored_tokens"], bool(hits), bool(strict), len(hits), len(strict)))
        values.append(np.array(stats))
        texts.append([r["text"] for r in rows])
    benefit = values[0] - values[1]
    np.testing.assert_array_equal(benefit[:, 0], target)
    return x, benefit, original, texts, set(fit["hashes"])


def diversity(texts, mask):
    """Distinct-3 per batch, without crossing passage boundaries."""
    result = []
    for b, batch in enumerate(mask):
        triples, total = set(), 0
        for i, refine in enumerate(batch):
            words = WORD.findall(texts[int(refine)][B*b+i].lower())
            triples.update(zip(words, words[1:], words[2:]))
            total += max(0, len(words)-2)
        result.append(len(triples)/total)
    return np.array(result)


def replay(train, test, corpus):
    from gain import fit_targets
    x, benefit, original, _, hashes = load_pairs(train, 1, corpus)
    alpha = (4., 1.)[corpus]
    labels = np.column_stack((benefit[:, 0], benefit[:, 1:3].mean(1), benefit[:, 3:5].mean(1)))

    def predict(keep, query):
        # Ridge is linear in its response. One deployed vector per price.
        models = [fit_targets(x[keep], y[keep], latent_penalty=alpha, entropy_penalty=alpha)
                  for y in labels.T]
        mean, scale, coef = models[0]
        if keep.all():
            np.testing.assert_allclose(models[0], original, rtol=1e-5, atol=1e-6)
        standard = (query - mean)/scale
        return np.stack([select(standard @ (coef[:, None] + model[2][:, None] * grid.astype(np.float32)))
                         for model, grid in zip(models[1:], PRICES, strict=True)])

    folds = np.arange(128) % 4
    cv = np.empty((len(OBJECTIVES), 128, PRICES.shape[1], 5))
    for fold in range(4):
        held = np.repeat(folds == fold, B)
        masks = predict(~held, x[held])
        cv[:, folds == fold] = (masks.swapaxes(2, 3) - K/B) @ benefit[held].reshape(-1, B, 5) / B
    winners = [choose(panel, j) for j, panel in enumerate(cv)]
    query, observed, _, texts, other = load_pairs(test, 2, corpus)
    if hashes & other:
        raise ValueError("Reused fitting batches")
    masks = predict(np.ones(len(x), bool), query)
    np.testing.assert_array_equal(masks.sum(2), K)
    base = masks[0, :, :, 0]
    chosen = np.stack([base, *(masks[j, :, :, k] for j, k in enumerate(winners))], axis=1)
    # Exact expected branch outcome of a uniform top-k draw for additive metrics.
    gains = ((chosen - K/B)[..., None] * observed.reshape(-1, 1, B, 5)).mean(axis=2)
    distinct = np.stack([diversity(texts, m) for m in chosen.swapaxes(0, 1)], axis=1)
    return cv, winners, gains, distinct, (chosen[:, 1:] & ~base[:, None]).sum(2)


def build(paths):
    for i, path in enumerate(paths, 1):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != SOURCES[i]:
                raise ValueError(f"Expected audited batch-32 session {i}")
    sys.path.insert(0, str(OUTPUT.parents[1] / "kaggle"))
    with zipfile.ZipFile(paths[0]) as train, zipfile.ZipFile(paths[1]) as test:
        panels = [replay(train, test, c) for c in range(2)]
    np.savez_compressed(OUTPUT, prices=PRICES, **dict(zip(
        ("cv", "winner", "gains", "distinct", "swaps"), map(np.stack, zip(*panels)))))
    OUTPUT.with_suffix(".sha256").write_text(hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
                                            + "  " + OUTPUT.name + "\n")


def report(corpus, objective, cv, winner, gains, distinct, swaps):
    if (cv.shape != (128, PRICES.shape[1], 5) or gains.shape != (128, 2, 5)
            or distinct.shape != (128, 2) or swaps.shape != (128,)
            or not all(np.isfinite(a).all() for a in (cv, gains, distinct, swaps))
            or np.any((distinct < 0) | (distinct > 1)) or np.any((swaps < 0) | (swaps > B-K))
            or choose(cv, objective) != winner):
        raise ValueError("Invalid calibration or evaluation panel")
    unchanged = swaps == 0
    np.testing.assert_array_equal(gains[unchanged, 0], gains[unchanged, 1])
    np.testing.assert_array_equal(distinct[unchanged, 0], distinct[unchanged, 1])
    if winner == 0 and swaps.any():
        raise ValueError("Zero price must reproduce the latent ranking")
    print(TASKS[corpus], OBJECTIVES[objective], "session 1 price, loss, incidence and pair gains")
    print(np.column_stack((PRICES[objective], cv.mean(0))))
    print("Chosen price", PRICES[objective, winner], "session 2 swaps", swaps.sum())
    w = weights(np.random.default_rng(3651000+corpus), len(gains))
    for name, panel in (("latent vs uniform", gains[:, 0]), ("chosen vs uniform", gains[:, 1]),
                        ("chosen vs latent", gains[:, 1]-gains[:, 0])):
        means = w @ panel
        show(name + " GPT-2 gain", interval(means[:, 0]))
        for j, metric in enumerate(("incidence", "strict incidence", "pairs", "strict pairs"), 1):
            show(name + " fewer " + metric + " per 100", interval(100*means[:, j]))
    show("chosen vs latent batch Distinct-3 (pp)", interval(100*(w @ (distinct[:, 1]-distinct[:, 0]))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", nargs=2, type=Path, metavar=("SESSION1", "SESSION2"))
    paths = parser.parse_args().build
    if paths:
        build(paths)
    with checked(OUTPUT) as a:
        np.testing.assert_array_equal(a["prices"], PRICES)
        for i in range(2):
            for j in range(len(OBJECTIVES)):
                report(i, j, a["cv"][i, j], a["winner"][i, j], a["gains"][i][:, [0, j+1]],
                       a["distinct"][i][:, [0, j+1]], a["swaps"][i, :, j])
