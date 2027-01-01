"""Recover text-free, per-batch ROUGE-L curves from the original private XSum files."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_xsum_timing as audit
from timing_sensitivity import archive


def recover(root):
    xs, study, table = audit.xs, audit.study, audit.table
    _, refs, parts = xs.corpus()
    fit, _, test = study.partitions(parts, False)
    rules, _, _ = study.shared_fit(root, fit, "cpu")
    tok = audit.HFTokenizer(xs.tokenizer_path(), pad_token="<|pad|>", eos_token="<|endoftext|>")
    scorer = audit.RougeScorer(["rougeL"], use_stemmer=True)
    original = archive("xsum")
    curves = {k: np.empty((2, table.TEST, 17)) for k in
              ("gain", "entropy", "low_entropy", "hardest", "easiest", "oracle", "expected_random")}
    for w in (0, 1):
        folder = root/f"worker{w}"
        meta = json.loads((folder/"timings.json").read_bytes())
        assert meta["worker"] == w and meta["development"] is False
        with np.load(folder/"outputs.npz", allow_pickle=False) as f:
            tokens, features = f["tokens"], f["x"]
        for b, ids in enumerate(test[w]):
            i = b + table.CAL
            rows = audit.verify_batch(meta["batches"][i], w, i, ids, tokens[i], features[i], rules, False)
            exits = dict(zip(table.TIMED, tokens[i], strict=True))
            scores = {}
            for k in ("7", "9"):
                texts = []
                for row in exits[k].tolist():
                    if xs.EOS in row:
                        row = row[:row.index(xs.EOS)]
                    texts.append(tok.decode([t for t in row if t != xs.PAD], skip_special_tokens=True))
                assert study.text_hash(texts) == rows[k]["text_sha256"]
                scores[k] = np.array([scorer.score(refs[j], s)["rougeL"].fmeasure
                                      for j,s in zip(ids, texts, strict=True)])
            for policy in xs.ROUTES:
                chosen = rows[policy]["selected"]
                expected = exits["7"].copy()
                expected[chosen] = exits["9"][chosen]
                np.testing.assert_array_equal(expected, exits[policy])
            base = scores["7"].mean()
            diff = scores["9"] - scores["7"]
            for key, values in (("gain", rows["gain"]["scores"]), ("entropy", rows["entropy"]["scores"]),
                                ("hardest", rows["gain"]["difficulty"]), ("oracle", diff)):
                order = np.argsort(-np.asarray(values), kind="stable")
                curves[key][w,b] = base + np.r_[0., diff[order].cumsum()]/16
                if key in ("entropy", "hardest"):
                    rev = "low_entropy" if key == "entropy" else "easiest"
                    curves[rev][w,b] = base + np.r_[0., diff[order[::-1]].cumsum()]/16
            curves["expected_random"][w,b] = np.linspace(base, scores["9"].mean(), 17)
        print("Reconstructed", test[w].size, "articles on worker", w, flush=True)
    for name in curves.keys() - {"low_entropy"}:
        np.testing.assert_allclose(curves[name][:,:,8], original[name][:,table.CAL:,1], rtol=0, atol=1e-12)
    return curves


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required for the private audit")
    path = audit.ROOT/"reproduction/xsum_widths.npz"
    np.savez_compressed(path, **recover(args.root))
    path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest()+"\n", encoding="ascii")
