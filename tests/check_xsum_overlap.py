"""Screen released XSum inputs for lexical overlap and replay frozen test contrasts."""
from collections import Counter
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np
from scipy.sparse import csr_matrix, triu

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"kaggle"), str(ROOT/"reproduction")]
import xsum as xs
import xsum_timing as study
import xsum_table as table
from timing_sensitivity import archive, weights
from tokenization.hf_tokenizer import HFTokenizer


def shingles(text, width):
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())
    if not words:
        raise ValueError("Empty normalized article or reference")
    return {" ".join(words[i:i+width]) for i in range(max(1, len(words)-width+1))}


def overlaps(texts, width):
    """Exact set intersections. Only return pairs meeting the lowest Jaccard cutoff."""
    vocab, indices, offsets = {}, [], [0]
    for text in texts:
        for key in shingles(text, width):
            indices.append(vocab.setdefault(key, len(vocab)))
        offsets.append(len(indices))
    matrix = csr_matrix((np.ones(len(indices), dtype=np.int32), indices, offsets),
                        shape=(len(offsets)-1, len(vocab)))
    del vocab, indices
    counts = np.diff(offsets)
    pairs = triu(matrix @ matrix.T, k=1, format="coo")
    union = counts[pairs.row]+counts[pairs.col]-pairs.data
    keep = 10*pairs.data >= 3*union
    return {(int(i), int(j)): float(v) for i, j, v in
            zip(pairs.row[keep], pairs.col[keep], pairs.data[keep]/union[keep], strict=True)}


def sensitivity(data, test, excluded):
    """Keep the original fits and mixtures. Preserve equal weighting of the two T4s."""
    mixes, feasible = table.calibrate(data, table.CAL)
    if not all(feasible):
        raise ValueError("Infeasible original schedule")
    estimates = []
    for w, mix in enumerate(mixes):
        mask = ~np.isin(test[w], list(excluded)).any(1)
        print("T4", w, "retained batches", mask.sum(), "/", len(mask))
        if not mask.any():
            raise ValueError("No retained test batches")
        scores = {k: data[k][w, table.CAL:, 1][mask] for k in table.TIMED}
        scores["mixture"] = sum(p*scores[k] for k, p in mix.items())
        deltas = np.column_stack([scores["gain"]-scores[k] for k in ("random", "entropy", "mixture")])
        estimates.append(weights(np.random.default_rng(2026123110+w), int(mask.sum())) @ deltas)
    pooled = 100*np.mean(estimates, axis=0)
    for k, v in zip(("random", "entropy", "mixture"), pooled.T, strict=True):
        lo, hi = np.quantile(v[1:], [.025, .975])
        print(k, f"{v[0]:.4f} [{lo:.4f}, {hi:.4f}]")


def audit():
    sources, refs, parts = xs.corpus()
    _, _, test = study.partitions(parts, False)
    labels = [k for k in ("dev", "fit", "calibration", "test") for _ in parts[k]]
    ids = np.concatenate([parts[k] for k in ("dev", "fit", "calibration", "test")])
    tok = HFTokenizer(xs.tokenizer_path(), pad_token="<|pad|>", eos_token="<|endoftext|>")
    if (tok.eos_token_id, tok.pad_token_id) != (xs.EOS, xs.PAD):
        raise ValueError("Wrong XSum tokenizer")
    articles = (tok.decode([int(t) for t in sources[i] if t < xs.EOS], skip_special_tokens=True)
                for i in ids)
    pairs = {"source": overlaps(articles, 5), "reference": overlaps((refs[i] for i in ids), 3)}
    data = archive("xsum")
    table.validate(data, False)
    for cutoff in (.5, .3):
        flagged = set()
        for field, values in pairs.items():
            hits = {p for p, v in values.items() if v >= cutoff}
            print(cutoff, field, len(hits), Counter((labels[i], labels[j]) for i, j in hits))
            flagged.update(hits)
        cross = {ids[j] for i, j in flagged if labels[i] != "test" and labels[j] == "test"}
        affected = {ids[i] for pair in flagged for i in pair if labels[i] == "test"}
        print("test articles linked to earlier splits", len(cross), "all affected", len(affected))
        sensitivity(data, test, affected)


if __name__ == "__main__":
    example = ["Ａ b c d a b c d", "a B c d", "c d e f", "x", "X", "a b c e"]
    for size in (3, 5):
        sets = [shingles(s, size) for s in example]
        expected = {(i, j): len(a & b)/len(a | b) for i, a in enumerate(sets)
                    for j, b in enumerate(sets) if i < j and len(a & b)/len(a | b) >= .3}
        if overlaps(example, size) != expected:
            raise ValueError("Incorrect sparse overlap calculation")
    audit()
