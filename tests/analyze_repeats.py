"""Audit repeats in saved TinyStories texts without changing the original scores."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def counts(text):
    text = text.lower()
    words = list(WORD.finditer(text))
    repeats = Counter()
    for left, right in zip(words, words[1:]):
        if left.group() == right.group():
            gap = text[left.end():right.start()]
            repeats["spaces" if re.fullmatch(r"[ \t]+", gap) else "other"] += 1
    return max(0, len(words)-1), repeats["spaces"], repeats["other"]


def summarize(rows):
    data = np.array([counts(row["text"]) for row in rows])
    for (pairs, spaces, other), row in zip(data, rows, strict=True):
        assert pairs == max(0, row["words"]-1)
        assert spaces + other == row["adjacent_repeats"]
    pairs, spaces, other = map(int, data.sum(0))
    return dict(samples=len(rows), word_pairs=pairs, all_repeats=spaces+other,
                space_repeats=spaces, other_repeats=other, space_pct=100*spaces/pairs,
                affected=int((data[:, 1]>0).sum())), data


def analyze(root):
    def read(path):
        return json.loads(path.read_text(encoding="utf8"))

    workers = [root / f"worker{i}" for i in (0, 1)]
    controls = [w/"amp-12-plain" for w in workers]
    runs = [read(p/"manifest.json")["seeds"] for p in controls]
    pooled = set(runs[0]).isdisjoint(runs[1])
    assert pooled or runs[0] == runs[1]
    groups = {}
    for i, folder in enumerate(workers):
        for path in sorted(folder.glob("amp-*")):
            key = path.name if pooled else f"worker{i}/{path.name}"
            groups.setdefault(key, []).extend(read(path/"ncm_scored.json"))
        key = "GPT-Neo" if pooled else f"worker{i}/GPT-Neo"
        groups.setdefault(key, []).extend(read(controls[i]/"ar_scored.json"))
    groups["validation"] = read(controls[0]/"validation_scored.json")
    assert groups["validation"] == read(controls[1]/"validation_scored.json")

    output, arrays = {}, {}
    for label, rows in groups.items():
        stats, arrays[label] = summarize(rows)
        output[label] = stats
        print(label, stats)
    if pooled:
        rng = np.random.default_rng(20261219)
        weights = np.hstack([rng.multinomial(len(s), [1/len(s)]*len(s), 10000) for s in runs])

        def draws(label):
            rows = groups[label]
            assert [(r["seed"], r["index"]) for r in rows] == [
                (seed, i) for run in runs for seed in run for i in range(16)]
            pairs, repeats, _ = (weights @ arrays[label].reshape(-1, 16, 3).sum(1)).T
            return 100 * repeats / pairs

        base = draws("amp-12-plain")
        for label in groups:
            if label.startswith("amp-"):
                delta = draws(label)-base
                ci = np.quantile(delta, [.025, .975]).tolist()
                output[label]["change_vs_full_pp_95"] = ci
                print(label, "change vs full, percentage points", ci)
    (root/"repeat_audit.json").write_text(json.dumps(output, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    assert counts("Tim. Tim went") == (2, 0, 1)
    assert counts("Mom said, 'Go GO go!'") == (4, 2, 0)
    assert counts("I'm I'm here.\nHere!") == (3, 1, 1)
    assert counts("") == (0, 0, 0)
    for folder in sys.argv[1:]:
        analyze(Path(folder))
