"""Audit the two T4 decoder fits from tokens and logged scores, without loading weights."""
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

from reader_decode import tokenizer, ts
import identity as study
from package_identity import STUDY, WEIGHTS


def check(condition, message):
    if not condition:
        raise ValueError(message)


def panel(z, prefix, bpe, starts, pairs, saved):
    for cut in study.DEPTHS:
        with np.load(io.BytesIO(z.read(prefix+f"cut{cut}.npz")), allow_pickle=False) as data:
            check(np.array_equal(starts, data["starts"]) and np.array_equal(pairs, data["inputs"]),
                  "Wrong validation panel")
            outputs = {arm: data[arm] for arm in study.ARMS}
        for x in outputs.values():
            check(x.shape == (1024, 2, 2, 128) and x.dtype == np.uint16 and x.max() < len(bpe.vocab),
                  "Invalid decoder outputs")
        for j, stage in enumerate(("raw", "final")):
            key = f"cut{cut}_{stage}"
            scores = study.retention(bpe, pairs, {a: x[:, :, j] for a, x in outputs.items()})
            for label in ("names", "pronouns"):
                actual, expected = scores[label], saved[key][label]
                check(actual["successes"] == expected["successes"], "Count mismatch at "+key)
                for control in ("versus_uniform", "versus_frozen"):
                    a, b = actual[control], expected[control]
                    for field in ("pairs", "wins", "losses", "delta"):
                        check(a[field] == b[field], "Paired contrast mismatch at "+key)
                    # Report discrete bootstrap variation across NumPy versions.
                    # Require exact primary endpoints and at most one pair elsewhere.
                    gap = np.max(np.abs(np.subtract(a["interval95"], b["interval95"])))
                    if gap > 1e-12:
                        print(prefix, key, label, control, "saved vs local", b["interval95"], a["interval95"])
                        check((key, label) != ("cut6_final", "names") and gap <= 1/a["pairs"],
                              "Interval mismatch")
            print(key, *(scores[k]["successes"] for k in ("names", "pronouns")))
        if cut == 6:
            # An edit can fix a pair, damage it, or leave its exact-match status alone.
            gold = study.sequences(bpe, pairs.reshape(-1, 128), study.NAME)
            for arm, x in outputs.items():
                before, after = [
                    np.array([a == b for a, b in zip(gold, study.sequences(
                        bpe, x[:, :, j].reshape(-1, 128), study.NAME), strict=True)]).reshape(-1, 2).all(1)
                    for j in (0, 1)]
                print(arm, "rescued", sum(~before & after), "lost", sum(before & ~after))


def timing(get, worker, free):
    records = {a: get(a) for a in (*study.ARMS, "neo")}
    metrics = free["metrics"]
    for arm, record in records.items():
        rows, times = record["rows"], record["times"]
        check((len(rows), len(times)) == (4096, 256), "Incomplete timing panel")
        triples = []
        for i, t in enumerate(times):
            seed = 12000100 + 10000*worker + i
            check((t["seed"], t["offset"], t["count"]) == (seed, 0, 16)
                  and 0 < t["seconds"] < float("inf"), "Unmatched timing")
            for index, r in enumerate(rows[i*16:i*16+16]):
                words = ts.words_in(r["text"])
                check((r["seed"], r["index"], r["words"]) == (seed, index, len(words))
                      and r["adjacent_repeats"] == sum(a == b for a, b in zip(words, words[1:]))
                      and 0 <= r["scored_tokens"] <= 127 and 0 <= r["nll"] < float("inf"),
                      "Invalid generation record")
                triples.extend(zip(words, words[1:], words[2:]))
        summary = ts.summarize(rows, times)
        summary["distinct3"] = len(set(triples))/len(triples)
        summary["speed_vs_neo"] = summary["words_per_second"]/metrics["neo"]["words_per_second"]
        for key, value in summary.items():
            check(np.isclose(value, metrics[arm][key], rtol=1e-10), f"{arm} {key}")
        print(arm, "words/s, PPL, coverage", summary["words_per_second"], summary["gen_ppl"],
              1-summary["unscored"]/4096)
    comp = study.block_comparison(records)
    for control, outcomes in comp.items():
        for key, result in outcomes.items():
            saved = free["identity_vs"][control][key]
            for field in ("estimate", "interval95"):
                np.testing.assert_allclose(result[field], saved[field], rtol=1e-8, atol=1e-11)
    base = comp["frozen"]
    print("speed", comp["neo"]["wps"], "versus frozen", base)
    return dict(speed=comp["neo"]["wps"]["interval95"][0] > 3.5,
                perplexity=base["ppl"]["interval95"][1] <= 1.03,
                diversity=base["diversity"]["interval95"][0] >= -.01,
                repetition=base["repeat"]["interval95"][1] <= .0005,
                coverage=all(m["unscored"]/4096 <= .01 for m in metrics.values()))


def audit(path):
    with path.open("rb") as f:
        print("Archive SHA256", hashlib.file_digest(f, "sha256").hexdigest())
    bpe = tokenizer()
    starts, pairs = study.test_pairs(bpe)
    with zipfile.ZipFile(path) as z:
        check(len(set(z.namelist())) == len(z.namelist()) and z.testzip() is None, "Archive integrity")
        check(z.read("identity.py").decode().splitlines() == STUDY.read_text(encoding="utf8").splitlines(),
              "Study code differs")
        reports = json.loads(z.read("results.json"))
        checks = []
        splits = set()
        for worker in range(2):
            prefix = f"worker{worker}/"

            def get(name):
                return json.loads(z.read(prefix+name+".json"))

            m, h, report = get("manifest"), get("history"), get("summary")
            c = m["config"]
            check(m["worker"] == h["worker"] == worker and m["hardware"] == "Tesla T4"
                  and m["revisions"] == ts.REVISIONS and m["starts"] == starts.tolist()
                  and tuple(m["arms"]) == study.ARMS and tuple(m["cuts"]) == study.DEPTHS
                  and m["weight"] == 4 and m["depth"] == c["depth"] == 9 and m["long_runs"]
                  and c["edit_passes"] == 2 and c["editor_threshold"] == .60
                  and c["checkpoint_sha256"] == WEIGHTS["coupling-v2-worker1.pt"][1]
                  and c["editor_sha256"] == WEIGHTS["best.pt"][1], "Unexpected configuration")
            splits.add((h["train_windows"], h["split_sha256"]))
            last = h["snapshots"][-1]
            check(h["batch"] == study.BATCH and last["step"]-last["skipped"] >= 500
                  and all(np.isfinite(s["losses"]).all() for s in h["snapshots"]), "Training history")
            print("T4", worker, last)
            check(reports[worker] == report and get("retention") == {
                k: v for k, v in report.items() if k != "free"}, "Inconsistent summaries")
            panel(z, prefix, bpe, starts, pairs, report)
            names = report["cut6_final"]["names"]
            print(names)
            n = names["successes"]
            flags = timing(get, worker, report["free"])
            checks.append(dict(improved=n["identity"] > n["uniform"],
                               retained=n["identity"] >= n["frozen"], **flags))
        check(len(splits) == 1 and len(reports) == 2, "Training split or replica mismatch")
        result = dict(checks=checks, advance=all(all(c.values()) for c in checks))
        check(result == json.loads(z.read("screen.json")), "Decision mismatch")
        print(result)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
