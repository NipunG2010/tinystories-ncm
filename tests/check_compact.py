"""Compare the same 4,096-pair fits on both archived sets of generation drafts."""
import argparse
from pathlib import Path

import numpy as np

from analyze_refinement import read
from analyze_repeats import counts, summarize as repeats
from check_diversity import trigrams
from check_rescore import CUT, N, STUDY, read_scores, select
from check_routing import losses
from check_transfer_timing import audit, check_gain, pythia_groups, ts
import gain
import rescore
import transfer
import transfer_timing as timing


def fits(folder, train):
    x = np.load(folder/"training.npy", allow_pickle=False)
    assert x.shape == (4096, 1153)
    params = {"original": np.asarray(train["params"], dtype=np.float32)}
    # Change one factor at a time and then both. No test labels enter the fit.
    for label, width, penalty in (("moments_only", 769, 1.), ("penalty_only", 1153, 4.),
                                  ("compact", 769, 4.)):
        params[label] = gain.fit(x[:, :width], train["direct"], train["refined"], latent_penalty=penalty)
    return params


def minimum_total(direct, refined):
    """Hindsight bound for one metric, constrained to eight refinements in every batch."""
    savings = (direct-refined).reshape(-1, timing.BATCH)
    return direct.sum() - np.sort(savings, axis=1)[:, timing.BATCH//2:].sum()


def evaluate(folder, worker, params, seen, score_root=None):
    repeat = score_root is None
    groups = audit(folder, worker, gain=True, repeat=repeat)
    check_gain(folder, worker, groups, repeat=repeat)
    for m in groups["direct"]["timings"]:
        assert m["seed"] not in seen and m["draft_sha256"] not in seen
        seen.update((m["seed"], m["draft_sha256"]))
    test = np.load(folder/"features.npy", allow_pickle=False)[CUT:]
    assert test.shape == (N, 1153)
    masks = {k: select(test[:, :p.shape[1]], p) for k, p in params.items()}
    if repeat:
        original = groups["gain12_8"]["rows"][CUT:]
        assert not any(p["mismatch"] for p in original)
        np.testing.assert_array_equal(masks["original"], [p["refined"] for p in original])
        rescored = pythia_groups(groups, read(folder/"pythia.json"), worker, CUT)
        pythia = {k: losses(rescored[k])[CUT:] for k in rescore.BRANCHES}
    else:
        pythia, _ = read_scores(score_root, worker, folder)
    gpt2 = {k: losses(groups[k])[CUT:] for k in rescore.BRANCHES}
    rng = np.random.default_rng((20261231 if repeat else 20261233) + worker)
    draws = rng.multinomial(STUDY.test, np.full(STUDY.test, 1/STUDY.test), 10000).astype(float)
    report = {k: dict(changed=int((v != masks["original"]).sum())) for k, v in masks.items()}
    for scorer, data in (("gpt2", gpt2), ("pythia", pythia)):
        direct, refined = data["direct"], data["mean12"]
        assert np.isfinite([direct, refined]).all()
        baseline = np.where(masks["original"], refined, direct)
        random_loss = (direct.mean()+refined.mean())/2
        report[scorer+"_ceiling"] = float(random_loss - minimum_total(direct, refined)/N)
        for label, mask in masks.items():
            selected = np.where(mask, refined, direct)
            delta = baseline - selected
            batches = delta.reshape(STUDY.test, -1).mean(1)
            interval = np.quantile(draws @ batches / STUDY.test, [.025, .975])
            report[label][scorer] = dict(gain=float(delta.mean()), interval=interval.tolist(),
                                         vs_expected_random=float(random_loss - selected.mean()))

    # Use exactly the same draft indices in both diversity estimates.
    direct, refined = (groups[name]["rows"][CUT:] for name in ("direct", "mean12"))
    a, b = (np.array([counts(p["text"])[1] for p in rows]) for rows in (direct, refined))
    report["space_repeats"] = dict(direct=int(a.sum()), refined=int(b.sum()),
                                   minimum_at_half=int(minimum_total(a, b)))
    chosen = {k: [b if flag else a for flag, a, b in zip(masks[k], direct, refined, strict=True)]
              for k in ("original", "compact")}
    eligible = [i for i in range(N) if all(rows[i]["words"] >= 80 for rows in chosen.values())]
    for label, rows in chosen.items():
        report[label]["repeats"] = repeats(rows)[0]
        assert report[label]["repeats"]["space_repeats"] >= report["space_repeats"]["minimum_at_half"]
        report[label]["first80"] = trigrams(ts.words_in(rows[i]["text"])[:80] for i in eligible)
        report[label]["first80"]["passages"] = len(eligible)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="TinyStories results with gain-repeat-v1, transfer-gain-v1 and rescore-v1")
    root = parser.parse_args().root
    results = {}
    for worker, corpus in enumerate(transfer.TASKS):
        source = root/"gain-repeat-v1"/f"worker{worker}"
        train = read(source/"training.json")
        seen = set(train["seeds"] + train["hashes"])
        params = fits(source, train)
        results[corpus] = {}
        for run in ("gain-repeat-v1", "transfer-gain-v1"):
            scores = root/"rescore-v1" if run == "transfer-gain-v1" else None
            result = evaluate(root/run/f"worker{worker}", worker, params, seen, scores)
            results[corpus][run] = result
            print(corpus, run, result["compact"]["gpt2"], result["compact"]["pythia"], flush=True)
    ts.save(root/"gain-repeat-v1"/"compact.json", results)
