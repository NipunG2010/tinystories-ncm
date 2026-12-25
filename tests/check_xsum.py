"""Check the released XSum source boundary, split manifest and development counts."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"kaggle"))
import xsum


def check(report):
    with xsum.artifact("passages.pickle").open("rb") as f:
        raw = xsum.ListsOnly(f).load()
    sources, refs, parts = xsum.corpus()
    assert sources.shape == (11334, 512) and sources.dtype == np.int64
    assert all(len(row) == 560 for row in raw)
    np.testing.assert_array_equal(sources, [row[:512] for row in raw])
    assert all(50256 in row[512:] for row in raw)
    assert dict(dev=128, fit=4096, calibration=896, test=6048) == {
        k: len(v) for k, v in parts.items() if k != "unused"}
    ids = np.concatenate(list(parts.values()))
    assert len(ids) == len(set(ids)) and min(ids) >= 0 and max(ids) < len(refs)
    assert len({sources[i].tobytes() for i in ids}) == len(ids)
    assert len({" ".join(refs[i].casefold().split()) for i in ids}) == len(ids)
    assert (sources[ids].min(1) < 50256).all()
    for k, v in parts.items():
        assert len(v) == report["split_sizes"][k]
        assert hashlib.sha256(v.astype("<i8").tobytes()).hexdigest() == report["split_sha256"][k]
    assert report["device"] == "cpu" and report["dtype"] == "fp32"
    assert report["batch"] == report["verified_exits"] == 4
    assert set(report["depths"]) == {"6", "7", "8", "9"}
    for k, d in report["depths"].items():
        assert all(0 <= d[m] <= 1 for m in ("rouge1", "rouge2", "rougeL"))
        assert 0 < d["words"] and np.isfinite(d["words"])
        assert 0 <= d["identical"] <= d["tied"] <= 128
        assert d["improved"] >= 0 and d["worsened"] >= 0
        assert d["improved"] + d["worsened"] + d["tied"] == 128
        if k == "9":
            assert d["identical"] == 128
    print("Verified 512-token source boundary and disjoint splits", report["split_sizes"])


if __name__ == "__main__":
    check(json.loads(Path(sys.argv[1]).read_bytes()))
