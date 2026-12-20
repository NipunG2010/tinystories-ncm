"""Audit the two-T4 depth experiment and compare paired batches."""
import json
import re
import sys
from pathlib import Path

import numpy as np

from check_tinystories import audit, check_repair


def read(folder, key):
    return json.loads((folder / (key + ".json")).read_text(encoding="utf8"))


def analyze(root):
    check_repair()
    base = root / "12-plain"
    weights = np.random.default_rng(1).multinomial(12, [1/12]*12, 10000)
    draws = {}
    depths = sorted({int(p.name.split("-")[0]) for p in root.glob("*-plain")}, reverse=True)
    assert depths in ([12, 9, 7], [12, 11, 10])
    for depth in depths:
        for mode in ("plain", "repair"):
            folder = root / f"{depth}-{mode}"
            audit(folder)
            config = read(folder, "manifest")
            model = config["models"]["ncm"]
            assert model["depth"] == depth and model["repair"] == (mode == "repair")
            if mode == "repair":
                assert model.get("repair_margin", 4.) == (12. if 11 in depths else 4.)
            assert config["batch"] == 16 and config["samples_per_seed"] == 32
            assert config["seeds"] == list(range(20, 26))
            assert model["temperatures"] == read(base, "manifest")["models"]["ncm"]["temperatures"]
            assert read(folder, "ar") == read(base, "ar")
            assert read(folder, "validation") == read(base, "validation")
            rows = read(folder, "ncm_scored")
            plain = read(root / f"{depth}-plain", "ncm_scored")
            edits = sum(a["text"] != b["text"] for a, b in zip(rows, plain, strict=True))
            grams = []
            for row in rows:
                w = re.findall(r"[a-z]+(?:'[a-z]+)?", row["text"].lower())
                grams.extend(zip(w, w[1:], w[2:]))
            batches = np.array([[r["nll"], r["scored_tokens"]] for r in rows]).reshape(12,16,2).sum(1)
            nll, tokens = (weights @ batches).T
            draws[folder] = np.exp(nll / tokens)
            ref = root / f"{depth}-plain" if mode == "repair" else base
            interval = np.quantile(draws[folder] / draws[ref], [.025, .975])
            summary = read(folder, "summary")
            ncm, ar = summary["ncm"], summary["ar"]
            print(folder.name, "edited passages", edits, "PPL ratio CI", interval,
                  "distinct", round(len(set(grams))/len(grams), 4))
            print("vs full PPL ratio CI", np.quantile(draws[folder]/draws[base], [.025, .975]),
                  "vs GPT-Neo speed", read(folder, "comparison")["words_per_second"])
            print("PPL, repeats, words/s, EOS, GPT-Neo words/s, PPL",
                  *(round(v, 5) for v in (ncm["gen_ppl"], ncm["adjacent_repeat_fraction"],
                    ncm["words_per_second"], ncm["eos_fraction"], ar["words_per_second"], ar["gen_ppl"])))


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
