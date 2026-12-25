"""Audit private XSum outputs locally. With no directory, test the design offline."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np
from rouge_score.rouge_scorer import RougeScorer
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"kaggle"), str(ROOT/"reproduction")]
import xsum as xs
import xsum_timing as study
import xsum_table as table
from tokenization.hf_tokenizer import HFTokenizer


WORD = re.compile(r"[^\W\d_]+(?:['-][^\W\d_]+)*")
NUMBER = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
EXCLUDE = set("the a an this that these those it its they he she his her their in on at as "
              "after before more two three four five one new former police people".split())


def mentions(text, *, summary):
    """Distinct lexical candidates. Preserve name boundaries and the decimal part."""
    text = unicodedata.normalize("NFKC", text).replace("’", "'")
    names = set()
    for word in WORD.findall(text):
        token = word.casefold().removesuffix("'s")
        if not summary or (word[0].isupper() and len(token) > 1 and token not in EXCLUDE):
            names.add(token)
    return names, {v.replace(",", "") for v in NUMBER.findall(text)}


def support(text, source):
    names, numbers = mentions(text, summary=True)
    return [bool(names-source[0]), bool(numbers-source[1]), bool(names), bool(numbers)]


def score(texts, refs, sources, scorer):
    rows = []
    for text, ref, src in zip(texts, refs, sources, strict=True):
        r = scorer.score(ref, text)
        rows.append([r[k].fmeasure for k in ("rougeL", "rouge1", "rouge2")]
                    + [len(text.split()), *support(text, src)])
    return np.asarray(rows, dtype=float)


def top(scores):
    values = np.asarray(scores)
    if values.shape != (xs.BATCH,) or not np.isfinite(values).all():
        raise ValueError("Invalid XSum ranking")
    return np.argsort(-values, kind="stable")[:xs.BATCH//2]


def replay(scores, selected, difficulty):
    direct, full = scores["7"], scores["9"]

    def choose(rows):
        out = direct.copy()
        out[rows] = full[rows]
        return out

    hard = top(difficulty)
    return dict(gain_replay=choose(selected), hardest=choose(hard),
                easiest=choose(np.setdiff1d(np.arange(xs.BATCH), hard)),
                expected_random=(direct+full)/2, oracle=choose(top(full[:, 0]-direct[:, 0])))


def check_ranks(rows, x, rules, seed, dev):
    assert x.shape == (xs.BATCH, 1153) and np.isfinite(x).all()
    np.testing.assert_allclose(rows["entropy"]["scores"], x[:, 0], rtol=0, atol=1e-6)
    for k in ("gain", "difficulty"):
        p = rules[k]
        expected = ((torch.from_numpy(x)-p.mean)/p.scale) @ p.coef
        key = "scores" if k == "gain" else k
        np.testing.assert_allclose(rows["gain"][key], expected.numpy(), rtol=1e-4, atol=1e-5)
    for k in xs.ROUTES:
        np.testing.assert_array_equal(rows[k]["selected"], top(rows[k]["scores"]))
    draws = rows["random"]["scores"]
    assert all(0 <= v < 1 for v in draws)
    if dev:
        np.testing.assert_array_equal(draws, torch.rand(16, generator=torch.Generator().manual_seed(seed)))


def verify_batch(batch, worker, i, ids, tokens, x, rules, dev):
    seed = study.PLAN.starts[worker]+i
    assert batch["seed"] == seed and batch["ids"] == ids.tolist()
    assert tuple(r["policy"] for r in batch["timings"]) == study.PLAN.order(worker, i)
    rows = {str(r["policy"]): r for r in batch["timings"]}
    assert len({r["draft_sha256"] for k, r in rows.items() if k != "6"}) == 1
    assert all(re.fullmatch("[0-9a-f]{64}", r["draft_sha256"]) for r in rows.values())
    assert all((r["peak_bytes"] == 0 if dev else r["peak_bytes"] > 0) for r in rows.values())
    assert tokens.shape == (7, 16, 48) and np.issubdtype(tokens.dtype, np.integer)
    assert 0 <= tokens.min() and tokens.max() < 50304
    check_ranks(rows, x, rules, seed, dev)
    return rows


def compare_branches(tokens, texts, rows):
    result = {}
    for k in xs.ROUTES:
        selected = np.asarray(rows[k]["selected"])
        target = tokens["7"].copy()
        target[selected] = tokens["9"][selected]
        changes = tokens[k] != target
        expected = np.array(texts["7"], dtype=object)
        expected[selected] = np.array(texts["9"])[selected]
        result[k] = [int(changes.sum()), int(changes.any(1).sum()), int((expected != texts[k]).sum())]
    return result


def audit(root, dev):
    sources, references, parts = xs.corpus()
    fit, calibration, test = study.partitions(parts, dev)
    rules, digest, pair_seconds = study.shared_fit(root, fit, "cpu")
    tokenizer = HFTokenizer(xs.tokenizer_path(), pad_token="<|pad|>", eos_token="<|endoftext|>")
    assert (tokenizer.eos_token_id, tokenizer.pad_token_id) == (xs.EOS, xs.PAD)
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    def decode(row):
        ids = row.tolist()
        if xs.EOS in ids:
            ids = ids[:ids.index(xs.EOS)]
        return tokenizer.decode([t for t in ids if t != xs.PAD], skip_special_tokens=True)

    batches = np.concatenate((calibration, test), axis=1)
    n = calibration.shape[1]
    data = {k: np.empty((*batches.shape[:2], len(table.METRICS))) for k in (*table.TIMED, *table.REPLAYS)}
    mismatches = {phase: {k: np.zeros(3, dtype=int) for k in xs.ROUTES}
                  for phase in ("calibration", "comparison")}
    reference_flags, profiles = [], []
    # The private bundle may have been built from a Windows or a Unix checkout.
    config = xs.CONFIG.read_bytes().replace(b"\r\n", b"\n")
    config_hashes = {hashlib.sha256(b).hexdigest() for b in (config, config.replace(b"\n", b"\r\n"))}
    fit_hashes = set()
    for w in range(2):
        folder = root/f"worker{w}"
        meta = json.loads((folder/"timings.json").read_bytes())
        assert meta["worker"] == w and meta["development"] is dev
        assert meta["config_sha256"] in config_hashes and meta["pair_seconds"] == pair_seconds
        assert re.fullmatch("[0-9a-f]{64}", meta["fit_sha256"])
        fit_hashes.add(meta["fit_sha256"])
        # Both workers must agree exactly. Different BLAS builds can round the
        # local refit differently, so check its predictions on every row above.
        assert len(fit_hashes) == 1
        if dev:
            assert meta["fit_sha256"] == digest and meta["hardware"] == "cpu"
        assert all(v > 0 and np.isfinite(v) for v in [*pair_seconds, meta["fit_seconds"]])
        if not dev:
            assert "T4" in meta["hardware"]
            preflight = json.loads((folder/"preflight.json").read_bytes())
            assert preflight["device"] == "cuda" and preflight["dtype"] == "fp32"
            assert [(r["batch"], r["policy"]) for r in preflight["rows"]] == [
                (b, k) for b in range(2) for k in xs.ROUTES]
            assert all(r["token_mismatches"] == r["row_mismatches"] == 0 for r in preflight["rows"])
        with np.load(folder/"outputs.npz", allow_pickle=False) as saved:
            outputs, features = saved["tokens"], saved["x"]
        peak = 0
        blocks = zip(batches[w], meta["batches"], outputs, features, strict=True)
        for i, (ids, batch, tokens, x) in enumerate(blocks):
            rows = verify_batch(batch, w, i, ids, tokens, x, rules, dev)
            peak = max(peak, *(r["peak_bytes"] for r in rows.values()))
            tokens = dict(zip(table.TIMED, tokens, strict=True))
            texts = {k: [decode(row) for row in v] for k, v in tokens.items()}
            assert all(study.text_hash(texts[k]) == r["text_sha256"] for k, r in rows.items())
            phase = "calibration" if i < n else "comparison"
            for k, counts in compare_branches(tokens, texts, rows).items():
                mismatches[phase][k] += counts
            refs = [references[j] for j in ids]
            visible = [mentions(tokenizer.decode([int(t) for t in sources[j] if t < xs.EOS],
                                                 skip_special_tokens=True), summary=False) for j in ids]
            if i >= n:
                reference_flags.extend(support(ref, src) for ref, src in zip(refs, visible, strict=True))
            scores = {k: score(v, refs, visible, scorer) for k, v in texts.items()}
            scores.update(replay(scores, rows["gain"]["selected"], rows["gain"]["difficulty"]))
            for k, values in scores.items():
                seconds = rows[k]["seconds"] if k in rows else 0.
                data[k][w, i] = [seconds, *values.mean(axis=0)]
        profiles.append(dict(peak_bytes=peak, hardware=meta["hardware"], torch=meta["torch"],
                             fit_seconds=meta["fit_seconds"], pair_seconds=pair_seconds[w]))
    result = table.evaluate(data, dev=dev)
    result.update(fit=fit.size, calibration=calibration.size, comparison=test.size,
                  reference_flags=dict(zip(table.METRICS[5:], np.mean(reference_flags, axis=0).tolist())),
                  mismatches={phase: {k: v.tolist() for k, v in section.items()}
                              for phase, section in mismatches.items()})
    if not dev:
        result["profiles"] = profiles
        result["refit_bitwise_equal"] = digest in fit_hashes
    np.savez(root/"batches.npz", **data)
    xs.ts.save(root/"analysis.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))


def offline():
    """Exercise the complete statistical design on known paired outcomes."""
    plan = study.PLAN
    assert tuple(map(str, plan.policies)) == table.TIMED
    assert (plan.calibration, plan.test) == (table.CAL, table.TEST) == (28, 189)
    assert set(plan.seeds(0)).isdisjoint(plan.seeds(1))
    for worker in range(2):
        for block in (range(28), range(28, 217)):
            for position in zip(*(plan.order(worker, i) for i in block), strict=True):
                assert all(position.count(k) == len(block)//7 for k in plan.policies)
    assert plan.order(0, 0) == plan.order(1, 0)[::-1]
    src = mentions("Smith’s firm in Leeds sold 12,500 shares at 2.5% in 2025.", summary=False)
    assert support("The firm sold shares.", src) == [False]*4
    assert support("SMITH in Leeds sold 12500 at 2.5%.", src) == [False, False, True, True]
    assert support("Lee sold 25 shares.", src) == [True]*4
    assert support("Smith sold 2 shares.", src) == [False, True, True, True]
    assert support("York sold 12,500 shares.", src) == [True, False, True, True]
    assert support("", src) == [False]*4
    # Keep token differences after EOS separate from differences a reader sees.
    tokens = {k: np.zeros((16, 48), dtype=int) for k in table.TIMED}
    tokens["9"][:, 0] = 1
    texts = {"7": ["a"]*16, "9": ["b"]*16}
    indices = {k: {"selected": list(range(8))} for k in xs.ROUTES}
    for k in xs.ROUTES:
        tokens[k][:8, 0] = 1
        texts[k] = ["b"]*8 + ["a"]*8
    tokens["entropy"][2, -2:] = 1
    tokens["random"][12, 0] = 1
    texts["random"][12] = "b"
    assert compare_branches(tokens, texts, indices) == {
        "random": [1, 1, 1], "entropy": [2, 1, 0], "gain": [0, 0, 0]}
    direct = np.zeros((16, 8))
    full = np.arange(16)[:, None]/16 + direct
    rows = replay({"7": direct, "9": full}, list(range(8)), np.zeros(16))
    np.testing.assert_array_equal(rows["gain_replay"], rows["hardest"])
    np.testing.assert_array_equal(rows["easiest"], rows["oracle"])
    np.testing.assert_array_equal(rows["easiest"]+rows["hardest"], direct+full)
    np.testing.assert_array_equal(rows["expected_random"], (direct+full)/2)
    with np.testing.assert_raises(ValueError):
        top([np.nan]*16)

    def fake(seconds, f1):
        return np.tile([seconds, f1, .4, .1, 17, .03, .02, .6, .3], (2, 217, 1))

    data = {"6": fake(1, .15), "7": fake(2, .3), "8": fake(3, .31), "9": fake(4, .4),
            "random": fake(3, .35), "entropy": fake(3, .36), "gain": fake(3, .37),
            "hardest": fake(0, .34), "easiest": fake(0, .36), "gain_replay": fake(0, .37),
            "expected_random": fake(0, .35), "oracle": fake(0, .45)}
    # Device 1 has a slower final exit. Its optimal interpolation is different.
    data["9"][1, :, 0] = 6
    result = table.evaluate(data)
    assert result["weights"] == [{"7": .5, "9": .5}, {"7": .75, "9": .25}]
    assert result["primary_passed"] and result["secondary_passed"]
    assert set(result["timing"]["mixture"]) == {"mean", "words_per_second"}
    assert result["timing"]["9"]["p95"] == [4, 6]
    np.testing.assert_allclose(result["primary"]["mixture"]["rougeL"], [.0325]*3)
    # Fail each criterion alone on just one device. The calibration rows
    # and the other endpoint must be unaffected by the changed test rows.
    for policy, metric, value in (("8", "rougeL", .45), ("entropy", "rougeL", .40),
                                  ("gain", "seconds", 3.09), ("gain", "unsupported_name", .06),
                                  ("gain", "unsupported_number", .05), ("gain_replay", "rougeL", .34)):
        changed = data[policy].copy()
        changed[1, 28:, table.METRICS.index(metric)] = value
        bad = table.evaluate({**data, policy: changed})
        assert bad["weights"] == result["weights"]
        assert bad["primary_passed"] == (policy == "gain_replay")
        assert bad["secondary_passed"] == (policy != "gain_replay")
        assert bad["dominant"] == (["8"] if policy == "8" else [])
    data["gain"][0, :28, 0] = .9
    assert table.calibrate(data, 28)[1] == [False, True]
    data["entropy"][1, 28, 0] = np.nan
    with np.testing.assert_raises(ValueError):
        table.evaluate(data)
    # A constant between-device difference must vanish in every stratified draw.
    delta = np.stack([np.ones(189), -np.ones(189)])
    np.testing.assert_allclose(table.interval(delta, table.draws(189)), 0, atol=1e-14)
    print("Verified balanced timing, lexical checks, ties, branch replays, calibration, "
          "stratified intervals and decision rules")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run the audit with assertions enabled")
    if args.root:
        audit(args.root, args.dev)
    else:
        offline()
