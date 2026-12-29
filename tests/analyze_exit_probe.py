"""Audit a single-accelerator Colab exit-probe ZIP without extracting it."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from analyze_six_step import ARMS, PATHS, draws, interval, ts


def audit(file):
    with ZipFile(file) as z:
        assert all(f.file_size <= 65536 for f in z.infolist())
        report = json.loads(z.read("metrics.json"))
        assert report["revisions"] == ts.REVISIONS and report["batch"] == 4
        assert report["paths"] == {"full": PATHS["full"], "eight": [1,2,3,4,5,6,7,11]}
        assert report["hashes"] == [
            "3454469d0e8eac060f36cbdd4024238dbb82ecaa39c0bd5f7cfef068bfd70dfd",
            "b13ac9812cfdc6dfd776c4e06719264cdfc522c31ddaaa2d337768b005a09ca5"]
        last = report["history"][-1]["step"]
        assert 0 < last <= 2048
        assert report["status"] == ("complete" if last == 2048 else "time_limit")
        steps = sorted({last} | {t for t in (0, 1, 128, 512, 1024, 1536, 2048) if t <= last})
        assert [r["step"] for r in report["history"]] == steps
        names = [a+"_"+p for a in ARMS for p in report["paths"]]
        expected = [f"{name}_{t}.npy" for t in steps for name in names]
        assert sorted(z.namelist()) == sorted(["metrics.json", "updates.npy", *expected])

        def load(name, shape):
            with z.open(name) as f:
                a = np.load(f, allow_pickle=False)
            assert a.dtype == np.float32 and a.shape == shape, name
            assert np.isfinite(a).all() and a.min() >= 0, name
            return a.astype(np.float64)

        updates = load("updates.npy", (last, 2, 2))
        assert (updates[:, :, 1] > 0).all()
        for row in report["history"]:
            losses = {}
            for name in names:
                a = load(f"{name}_{row['step']}.npy", (128,))
                np.testing.assert_allclose(a.mean(), row[name], rtol=2e-7)
                losses[name] = a
            if row["step"] == 0:
                for path in report["paths"]:
                    np.testing.assert_array_equal(losses["control_"+path], losses["recode_"+path])

    result = dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                  hardware=report["hardware"], status=report["status"], paired_updates=last)
    w = draws(128)
    for path in report["paths"]:
        control, mixed = (losses[arm+"_"+path] for arm in ARMS)
        result[path] = dict(control=float(control.mean()), mixed=float(mixed.mean()),
                            mixed_lower=int((mixed < control).sum()),
                            difference=interval(w @ (mixed-control)),
                            percent_change=interval(100*((w @ mixed)/(w @ control)-1)))
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Audit requires assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(audit(parser.parse_args().archive), indent=2, allow_nan=False))
