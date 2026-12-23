"""Export the non-text measurements for the main table from gain-repeat worker ZIPs."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

from main_table import CORPORA, POLICIES, CALIBRATION, TEST, SIZE, FIELDS


def extract(folder, worker):
    corpus, start = CORPORA[worker]
    with ZipFile(folder / f"worker{worker}.zip") as archive:
        def read(name):
            return json.loads(archive.read(name + ".json"))

        meta = read("manifest")
        seeds = list(range(start, start + CALIBRATION + TEST))
        if (meta["task"], meta["worker"], meta["seeds"], meta["calibration"], meta["batch"],
                meta["repeat"], meta["gain"]) != (corpus, worker, seeds, CALIBRATION, SIZE, True, True):
            raise ValueError("Unexpected gain-repeat manifest")
        scores = read("pythia")["scores"]
        shared = {}
        for name in POLICIES:
            policy = read(name)
            rows = policy["rows"]
            if len(rows) != len(seeds) * SIZE:
                raise ValueError("Missing or extra passages")
            for i, (seed, timing) in enumerate(zip(seeds, policy["timings"], strict=True)):
                block = rows[i*SIZE:(i+1)*SIZE]
                if (timing["seed"] != seed or timing["count"] != SIZE
                        or shared.setdefault(seed, timing["draft_sha256"]) != timing["draft_sha256"]
                        or any((r["seed"], r["index"]) != (seed, j) for j, r in enumerate(block))):
                    raise ValueError("Misaligned drafts")
                gpt = fmean(r["nll"]/r["scored_tokens"] for r in block)
                pythia = ""
                if i >= CALIBRATION:
                    keys = [hashlib.sha256(r["text"].strip().encode()).hexdigest() for r in block]
                    pythia = fmean(nll/tokens for nll, tokens in (scores[k] for k in keys))
                yield corpus, name, seed, timing["seconds"], gpt, pythia


def export(folder):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(FIELDS)
    for worker in range(len(CORPORA)):
        writer.writerows(extract(folder, worker))
    return stream.getvalue().encode("ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = export(args.folder)
    with args.output.open("xb") as out:
        out.write(data)
    print(hashlib.sha256(data).hexdigest(), args.output)
