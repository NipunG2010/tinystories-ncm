"""Audit training curves, validation-only selection and held-out timing."""
import json
import math
import sys
from pathlib import Path

import torch
from check_tinystories import audit
from grok import Corrector


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(root):
    extended = (root / "train512").exists()
    runs = ("train512", "train4096") if extended else ("wd0.0", "wd0.5")
    for label in runs:
        run = root / label
        decay = .5 if extended else float(label[2:])
        history = read(run / "history.json")
        last = history[-1]["step"]
        assert last >= 100000 if extended else last == 8000
        schedule = [0, 50, 100, 250, *range(500, min(last, 100000)+1, 500),
                    *range(105000, last+1, 5000)]
        if last > schedule[-1]:
            schedule.append(last)
        assert [r["step"] for r in history] == schedule
        for row in history:
            for split in ("train", "valid"):
                data = row[split]
                assert math.isfinite(data["loss"])
                assert 0 <= data["plain"] <= data["ceiling"] <= 1
                assert all(0 <= a <= data["ceiling"] for a in data["accuracy"].values())
        best = max(history[1:], key=lambda r: max(r["valid"]["accuracy"].values()))
        print(run, "validation plain and ceiling", data["plain"], data["ceiling"])
        for row in history:
            if row["step"] in (250, 1000, 4000, 8000, 100000, last, best["step"]):
                print(row["step"], *(round(row[k]["accuracy"]["0.0"], 5) for k in ("train", "valid")),
                      "tuned", round(max(row["valid"]["accuracy"].values()), 5))
        checks = [("plain", None), ("full", None), ("early", 250),
                  ("last", last), ("best", best["step"])]
        if extended:
            checks.append(("original", 8000))
        for name, step in checks:
            folder = run / name
            audit(folder)
            m = read(folder / "manifest.json")
            assert m["step"] == step and m["weight_decay"] == decay
            first = 50 if last > 100000 else (36 if extended else 30)
            assert m["seeds"] == list(range(first, first + 6))
            if extended:
                assert m["training_count"] == int(label[5:]) and m["training_steps"] == last
            assert m["models"]["ncm"]["depth"] == (12 if name == "full" else 10)
            assert read(folder / "ar.json") == read(root / runs[0] / "plain/ar.json")
            if step:
                acc = next(r for r in history if r["step"] == step)["valid"]["accuracy"]
                assert m["gap_weight"] == float(max(acc, key=acc.get))
                net = Corrector()
                net.load_state_dict(torch.load(folder / "corrector.pt", weights_only=True, map_location="cpu"))
                assert all(torch.isfinite(p).all() for p in net.parameters())
            s = read(folder / "summary.json")
            n = s["ncm"]
            print(name, m["gap_weight"], *(round(v, 5) for v in
                  (n["gen_ppl"], n["adjacent_repeat_fraction"], n["words_per_second"],
                   n["words_per_second"]/s["ar"]["words_per_second"], s["ar"]["gen_ppl"])))


if __name__ == "__main__":
    torch.set_num_threads(2)
    check(Path(sys.argv[1]))
