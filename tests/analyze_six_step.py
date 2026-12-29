"""Audit the paired 4B trial on CPU. Optionally score all four generation cells."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

from analyze_level_balance import WIDTHS
from analyze_repeats import counts

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"kaggle"))
import tinystories as ts

ARMS = ("control", "recode")
PATHS = {"full": list(range(1, 12)), "six": [1, 3, 5, 7, 9, 11]}
CELLS = [arm+"-"+path for arm in ARMS for path in PATHS]
SEEDS = list(range(155012, 155000+12*129, 12))


def read(path):
    return json.loads(path.read_bytes())


def array(path, shape):
    a = np.load(path, allow_pickle=False)
    assert a.shape == shape and np.isfinite(a).all() and a.min() >= 0, path
    return a


def per_window(a, path):
    cols = np.subtract([1,2,3,4,5,6,7,11] if path == "eight" else PATHS[path], 1)
    return np.average(a[:, cols], axis=1, weights=np.array(WIDTHS)[cols])


def interval(values):
    return dict(estimate=float(values[0]), ci95=np.quantile(values[1:], [.025, .975]).tolist())


def draws(n):
    rng = np.random.default_rng(155001)
    return np.vstack((np.ones(n), rng.multinomial(n, np.full(n, 1/n), 10000)))/n


def training(root, r, verify_data):
    if "eight" in r["paths"]:
        assert r["paths"] == {"full": PATHS["full"], "eight": [1,2,3,4,5,6,7,11]}
        assert r["training"] == "mixed" and (r["seed"], r["init_seed"]) == (165000, 154000)
    else:
        assert r["paths"] == PATHS and (r["seed"], r["init_seed"]) == (155000, 154000)
    assert r["params_each"] == 4076863488 and r["revisions"] == ts.REVISIONS
    assert any(tag in r["hardware"].lower() for tag in ("v5e", "v5 lite"))
    assert r["source"] == dict(generator_parameters=88605707, codec_parameters=36434816,
                               levels=[1, *WIDTHS], temperatures=[1.]*11, layers=12, width=768)
    assert r["hashes"][1:] == [
        "b13ac9812cfdc6dfd776c4e06719264cdfc522c31ddaaa2d337768b005a09ca5",
        "211910c3363e43020b6a610b826d1a06ebbbe16d701ff43d7b68c5f160c79ef6"]
    assert re.fullmatch("[a-f0-9]{64}", r["hashes"][0])
    if verify_data:
        from scale import get_windows
        from level_balance import held_out
        train, valid = get_windows(32768)
        assert r["hashes"] == [hashlib.sha256(a).hexdigest()
                               for a in (train, valid, held_out(train, valid))]
    assert 0 <= r["bf16_mae"]["control"] == r["bf16_mae"]["recode"] <= .04
    assert r["batch"] in (2, 4, 8) and r["steps"]*r["batch"] == 262144
    last = r["history"][-1]["step"]
    assert 0 < last <= r["steps"]
    assert r["status"] == ("complete" if last == r["steps"] else "time_limit")
    updates = array(root/"updates.npy", (last, 2, 2))
    assert (updates[:, :, 1] > 0).all()
    checkpoints = sorted({0, 1, last, *range(1024, last+1, 1024),
                          *(i for i in (128, 512, 2560) if i <= last)})
    assert [x["step"] for x in r["history"]] == checkpoints
    elapsed = np.array([x["seconds"] for x in r["history"]])
    assert np.isfinite(elapsed).all() and elapsed[0] >= 0 and (np.diff(elapsed) > 0).all()
    for row in r["history"]:
        assert len(row["memory"]) == 8
        for path in r["paths"]:
            for arm in ARMS:
                a = array(root/f"dev-{arm}-{path}-{row['step']}.npy", (128, 11))
                np.testing.assert_allclose(per_window(a, path).mean(), row[arm+"_"+path], atol=2e-6)
                if arm == "control":
                    control = a
                elif row["step"] == 0:
                    np.testing.assert_array_equal(a, control)
    peak = []
    for m in r["history"][-1]["memory"]:
        if "peak_bytes_in_use" in m and "bytes_limit" in m:
            assert 0 < m["peak_bytes_in_use"] <= m["bytes_limit"]
            peak.append(m["peak_bytes_in_use"]/m["bytes_limit"])
    assert set(r["weights"]) == set(ARMS)
    checked = []
    for arm in ARMS:
        digest = r["weights"][arm]
        assert re.fullmatch("[a-f0-9]{64}", digest)
        file = root/(arm+".npyseq")
        if file.exists():
            with file.open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
            checked.append(arm)
    return dict(updates=last, windows_each=last*r["batch"], status=r["status"],
                peak_fraction_by_chip=peak if len(peak) == 8 else None,
                training_hash_verified=verify_data, weight_hashes_verified=checked)


def panel(root, r):
    output = {}
    w = draws(1024)
    for path in r["paths"]:
        errors = array(root/f"errors-{path}.npy", (1024,))
        assert errors.dtype.kind in "iu" and errors.max() <= 128
        values = {}
        for arm in (*ARMS, "released"):
            a = array(root/f"panel-{arm}-{path}.npy", (1024, 11))
            values[arm] = per_window(a, path)
            np.testing.assert_allclose(values[arm].mean(), r["panel"][arm+"_"+path], atol=2e-6)
        output[path] = dict(reconstruction_errors=int(errors.sum()),
                            loss={k: float(v.mean()) for k, v in values.items()},
                            recode_minus_control=interval(w @ (values["recode"]-values["control"])))
    return output


def generations(root, dual=False):
    times = read(root/"times.json")
    seeds = [s+10000 for s in SEEDS] if dual else SEEDS
    cells = [c.replace("six", "eight") for c in CELLS] if dual else CELLS
    order = [(seed, cell) for i, seed in enumerate(seeds)
             for cell in cells[i%4:]+cells[:i%4]]
    assert [(t["seed"], t["arm"]+"-"+t["path"]) for t in times] == order
    seconds = {cell: [] for cell in cells}
    for (_, cell), t in zip(order, times, strict=True):
        assert 0 < t["seconds"] < np.inf
        seconds[cell].append(t["seconds"])
    groups = {}
    for cell in cells:
        rows = read(root/(cell+".json"))
        assert [(x["seed"], x["index"]) for x in rows] == [(s, i) for s in seeds for i in range(8)]
        assert all(0 <= x["native_tokens"] <= 128 and x["eos"] == (x["native_tokens"] < 128)
                   and isinstance(x["text"], str) and 0 <= x["root"] < 4096 for x in rows)
        if groups:
            assert [x["root"] for x in rows] == roots
        else:
            roots = [x["root"] for x in rows]
        groups[cell] = rows
    if dual:
        for arm in ARMS:
            for x, y in zip(groups[arm+"-full"], groups[arm+"-eight"], strict=True):
                assert re.fullmatch("[a-f0-9]{64}", x["prefix"]) and x["prefix"] == y["prefix"]
                assert 0 < x["risk"] == y["risk"] < np.inf
    return groups, seconds


def route(groups, scores):
    """Offline only. Give four of eight rows the long suffix."""
    a, b = groups["recode-eight"], groups["recode-full"]
    risk = np.array([x["risk"] for x in a]).reshape(-1, 8)
    chosen = (-risk).argsort(axis=1, kind="stable").argsort(axis=1) < 4
    result = {}
    for model in ("gpt2", "pythia"):
        def losses(rows):
            totals = np.array([scores[x["text"].strip()][model] for x in rows])
            return totals.reshape(-1, 8, 2)
        short, full = losses(a), losses(b)
        valid = ((short[..., 1] > 0) & (full[..., 1] > 0)).all(axis=1)
        result[model] = dict(complete_batches=int(valid.sum()))
        if valid.sum() < 2:
            continue
        def mean_loss(x):
            return x[valid, :, 0] / x[valid, :, 1]
        gain = mean_loss(short) - mean_loss(full)
        advantage = ((chosen[valid]-.5)*gain).mean(1)
        result[model]["advantage_vs_expected_random"] = interval(draws(len(advantage)) @ advantage)
    return result


def score(groups, device):
    import rescore
    scores = {}
    for rows in groups.values():
        for row in rows:
            text = row["text"].strip()
            scores.setdefault(text, dict(text=text))
    # Both reference models see at most 128 of their own tokens per excerpt.
    texts = [x for x in scores.values() if x["text"]]
    assert texts, "No nonempty generated text"
    for name in ("gpt2", "pythia"):
        ref = ts.load_transformer("openai-community/gpt2", device) if name == "gpt2" else rescore.load(device)
        ts.score_rows(texts, device, ref)
        del ref
        for text, item in scores.items():
            item[name] = (item["nll"], item["scored_tokens"]) if text else (0., 0)
    return scores


def generated_metrics(groups, seconds, scores):
    w = draws(len(SEEDS))
    estimates = {}
    for cell, rows in groups.items():
        blocks = []
        for i, elapsed in enumerate(seconds[cell]):
            batch = rows[8*i:8*i+8]
            texts = [x["text"].strip() for x in batch]
            words = [ts.words_in(t) for t in texts]
            triples = [tri for v in words for tri in zip(v, v[1:], v[2:])]
            pairs, repeats, _ = np.sum([counts(t) for t in texts], axis=0)
            assert pairs and triples
            block = [elapsed, sum(map(len, words)), repeats, pairs, len(set(triples))/len(triples)]
            for model in ("gpt2", "pythia"):
                loss, tokens = np.array([scores[t][model] for t in texts]).T
                assert np.isfinite(loss).all() and min(loss) >= 0 and 0 <= min(tokens) <= max(tokens) < 128
                assert tokens.sum() > 0
                block.extend([loss.sum(), tokens.sum(), (tokens > 0).sum()])
            blocks.append(block)
        sec, length, rep, pairs, distinct, g, ng, cg, p, npy, cp = (w @ blocks).T
        estimates[cell] = dict(batch_seconds=sec, words=length/8, repeats=rep/pairs, distinct3=distinct,
                               gpt2=g/ng, pythia=p/npy, gpt2_coverage=cg/8, pythia_coverage=cp/8)
    comparisons = {}
    key = "eight" if "recode-eight" in estimates else "six"
    short = estimates["recode-"+key]
    for baseline in ("control-"+key, "control-full", "recode-full"):
        ref = estimates[baseline]
        comparisons[baseline] = {k: interval(v-ref[k]) for k, v in short.items()}
        comparisons[baseline]["speed_ratio"] = interval(ref["batch_seconds"]/short["batch_seconds"])
    return dict(cells={k: {name: float(a[0]) for name, a in v.items()} for k, v in estimates.items()},
                **{"recode_"+key+"_minus_baseline": comparisons})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Audit requires assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verify-data", action="store_true", help="Rebuild windows from the pinned dataset")
    parser.add_argument("--score", choices=("cpu", "cuda"), help="Score texts with GPT-2 and Pythia")
    args = parser.parse_args()
    meta = read(args.root/"metrics.json")
    result = dict(training=training(args.root, meta, args.verify_data), panel=panel(args.root, meta))
    dual = "eight" in meta["paths"]
    groups, seconds = generations(args.root, dual)
    if args.score:
        scores = score(groups, args.score)
        result["generation"] = generated_metrics(groups, seconds, scores)
        if dual:
            result["routing"] = route(groups, scores)
    print(json.dumps(result, indent=2, allow_nan=False))
