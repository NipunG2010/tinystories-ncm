"""Recover TinyStories batch-level trigram counts without releasing any text."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"reproduction"))
from timing_sensitivity import archive, b

sys.path.insert(0, str(b.HERE.parent/"kaggle"))
from tinystories import words_in


def export(root, path):
    audit = json.loads((root/"analysis.json").read_bytes())["tinystories"]
    panel = archive("budgets")
    if audit["eligible80"] != b.TEST*16:
        raise ValueError("Incomplete common prefix coverage")
    counts, hashes = {}, None
    for p in b.POLICIES:
        data = json.loads((root/"worker0"/(p+".json")).read_bytes())
        batches, rows = data["timings"][b.CAL:], data["rows"][16*b.CAL:]
        ids = list(range(120000+b.CAL, 120000+b.CAL+b.TEST))
        current = [a["draft_sha256"] for a in batches]
        if (len(set(current)) != b.TEST or hashes is not None and hashes != current
                or [a["seed"] for a in batches] != ids
                or [(r["seed"], r["index"]) for r in rows] != [(s,i) for s in ids for i in range(16)]):
            raise ValueError("Unpaired batches")
        hashes = current
        losses = np.array([r["nll"]/r["scored_tokens"] for r in rows]).reshape(-1, 16)
        np.testing.assert_allclose(np.column_stack(([a["seconds"] for a in batches], losses.mean(1))),
                                   panel["tinystories/"+p][b.CAL:, :2], atol=1e-12, rtol=0)
        pooled, values = set(), []
        for start in range(0, len(rows), 16):
            triples = set()
            for row in rows[start:start+16]:
                words = words_in(row["text"])[:80]
                if len(words) != 80:
                    raise ValueError("Short prefix")
                triples.update(zip(words, words[1:], words[2:]))
            pooled.update(triples)
            values.append(len(triples))
        np.testing.assert_allclose(len(pooled)/(b.TEST*16*78), audit["policies"][p]["distinct3_80"],
                                   atol=1e-12, rtol=0)
        counts[p] = np.array(values, dtype=np.uint16)
        print(p, np.mean(values)/1248)
    with path.open("xb") as f:
        np.savez_compressed(f, **counts)
    print(hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
