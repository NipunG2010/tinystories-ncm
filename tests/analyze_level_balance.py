"""Recompute the prespecified paired contrasts from the two private worker folders.

This analysis uses scored texts, logs and per-window losses. Verify the saved
model states separately before reporting a result. No raw passages are printed.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np


WIDTHS = [8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128]
PARENT = Path(__file__).resolve().parents[1] / "results/tinystories/scale-v1"


def batches(rows):
    totals = []
    for i in range(0, len(rows), 16):
        triples = []
        loss = scored = count = neighbors = repeats = 0
        for row in rows[i:i+16]:
            words = re.findall(r"[a-z]+(?:'[a-z]+)?", row["text"].lower())
            triples.extend(zip(words, words[1:], words[2:]))
            collisions = sum(a == b for a, b in zip(words, words[1:]))
            if (row["words"] != len(words) or row["adjacent_repeats"] != collisions
                    or not 0 <= row["scored_tokens"] <= 127 or not np.isfinite(row["nll"])
                    or row["nll"] < 0 or (not row["scored_tokens"] and row["nll"] != 0)):
                raise ValueError("Invalid passage statistics")
            count += len(words)
            neighbors += max(len(words)-1, 0)
            repeats += collisions
            loss += row["nll"]
            scored += row["scored_tokens"]
        if not (scored and neighbors and triples):
            raise ValueError("Degenerate batch, inspect before inference")
        totals.append([loss, scored, repeats, neighbors, len(set(triples))/len(triples), count])
    return np.array(totals)


def text_metrics(table):
    loss, scored, repeat, neighbors, distinct, words = np.moveaxis(table, -1, 0)
    return dict(gpt2=loss/scored, repeats=repeat/neighbors, distinct3=distinct, words=words/16)


def contrast(control, level):
    rng = np.random.default_rng(152099)

    def draws(table):
        n = len(table)
        return rng.multinomial(n, np.full(n, 1/n), size=10000) / n

    def interval(values):
        return np.quantile(values, [.025, .975]).tolist()

    a, b = control["early"], level["early"]
    ci = dict(early=interval(draws(a) @ (b-a)))
    w = draws(control["batches"])
    left, right = [text_metrics(w @ x["batches"]) for x in (control, level)]
    for metric in ("gpt2", "repeats", "distinct3"):
        ci[metric] = interval(right[metric] - left[metric])
    delta = {key: level[key] - control[key] for key in ci if key != "early"}
    delta["early"] = float((b-a).mean())
    ratio = float(level["words"]/control["words"])
    checks = dict(early=ci["early"][1] < 0, gpt2=ci["gpt2"][1] < 0,
                  diversity=ci["distinct3"][0] > -.01, repetition=ci["repeats"][1] < .005,
                  coverage=min(control["coverage"], level["coverage"]) >= .99,
                  length=.95 <= ratio <= 1.05)
    return dict(level_minus_code=delta, bootstrap_95=ci, mean_length_ratio=ratio,
                criteria=checks, passes_screen=all(checks.values()))


def replay(path):
    arms = []
    with np.load(path, allow_pickle=False) as data:
        for name in ("code", "level"):
            table = data[name+"_batches"]
            early = data[name+"_early"]
            coverage = float(data[name+"_coverage"])
            if (table.shape != (64, 6) or early.shape != (256,) or not 0 <= coverage <= 1
                    or not np.isfinite(table).all() or not np.isfinite(early).all()
                    or np.any(table[:, [1, 3, 5]] <= 0)):
                raise ValueError("Invalid paired measurements")
            arms.append(dict(**text_metrics(table.mean(0)), batches=table, early=early, coverage=coverage))
    return contrast(*arms)


def analyze(root, export=None):
    logs = [json.loads((root / arm / "metrics.json").read_bytes()) for arm in ("code", "level")]
    parent = json.loads((PARENT / "1b/metrics.json").read_bytes())
    digest = json.loads((PARENT / "audit.json").read_bytes())["1b"]["checkpoint_sha256"]
    for arm, log in zip(("code", "level"), logs, strict=True):
        if (log["arm"] != arm or log["status"] != "complete" or log["seed"] != 152100
                or log["parent_sha256"] != digest or log["parent_windows"] != parent["windows_sha256"]
                or log["widths"] != WIDTHS or log["revisions"] != parent["revisions"]
                or log["test_sha256"] != "211910c3363e43020b6a610b826d1a06ebbbe16d701ff43d7b68c5f160c79ef6"
                or log["windows_sha256"] != [log["planned_train_sha256"], log["parent_windows"][1]]
                or [u[0] for u in log["updates"]] != list(range(513, 2561))
                or [v[0] for v in log["validation"]] != [513, *range(640, 2561, 128)]
                or not np.isfinite(log["updates"]).all() or not np.isfinite(log["validation"]).all()
                or not np.isclose(log["1b_rechecked"], parent["validation"][-1][1], atol=2e-4, rtol=0)):
            raise ValueError(f"Unverified or incomplete {arm} run")
    for key in ("windows_sha256", "gpu", "torch"):
        if logs[0][key] != logs[1][key]:
            raise ValueError(f"Mismatched {key}")
    if logs[0]["kernel"]["fused"] != logs[1]["kernel"]["fused"]:
        raise ValueError("Different optimizer implementations")
    larger = json.loads((PARENT / "2b/metrics.json").read_bytes())
    if not np.isclose(logs[1]["2b_rechecked"], larger["validation"][-1][1], atol=2e-4, rtol=0):
        raise ValueError("Unverified 2B restart")

    models = {}
    roots = None
    for name in ("code", "level", "1b", "2b", "released", "neo", "stories"):
        folder = root / ("level" if name in ("level", "2b") else "code")
        rows = json.loads((folder / (name + ".json")).read_bytes())
        if len(rows) != 1024:
            raise ValueError("Incomplete generation")
        table = batches(rows)
        item = dict(**text_metrics(table.mean(0)), coverage=sum(r["scored_tokens"] > 0 for r in rows)/1024)
        models[name] = item
        if name == "stories":
            continue
        if any((r["seed"], r["index"]) != (152101+i//16, i%16) for i, r in enumerate(rows)):
            raise ValueError("Mismatched story order")
        if name == "neo":
            continue
        codes = [r["root"] for r in rows]
        if roots is not None and codes != roots:
            raise ValueError("Mismatched NCM roots")
        roots = codes
        loss = np.load(folder / (name + ".npy"), allow_pickle=False).astype(np.float64)
        if loss.shape != (1024, 2, 11) or not np.isfinite(loss).all() or loss.min() < 0:
            raise ValueError("Invalid per-window losses")
        early = np.average(loss[:, 0, :4], axis=1, weights=WIDTHS[:4])
        item.update(per_level=loss[:, 0].mean(0).tolist(), rotated=loss[:, 1].mean(0).tolist(),
                    per_code=float(np.average(loss[:, 0].mean(0), weights=WIDTHS)),
                    first_80=float(early.mean()))
        if name in ("code", "level"):
            item.update(batches=table, early=early.reshape(-1, 4).mean(1))
    result = contrast(models["code"], models["level"])
    if export:
        with export.open("xb") as out:
            np.savez_compressed(out, **{arm+"_"+k: models[arm][k] for arm in ("code", "level")
                                       for k in ("early", "batches", "coverage")})
    for arm in ("code", "level"):
        del models[arm]["batches"], models[arm]["early"]
    return dict(requires_separate_checkpoint_audit=True, models=models, comparison=result,
                skipped_attempts={r["arm"]: r["skipped"] for r in logs})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Private worker directory or public paired.npz")
    parser.add_argument("--export", type=Path, help="Save paired aggregate inputs from private workers")
    args = parser.parse_args()
    if args.source.is_file():
        if args.export:
            parser.error("Export requires a worker directory")
        report = replay(args.source)
    else:
        report = analyze(args.source, args.export)
    print(json.dumps(report, indent=2, allow_nan=False))
