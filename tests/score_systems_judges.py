"""Audit blinded Systems v2 packets and score first responses on aligned blocks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from score_judges import FIELDS, JUDGES, packets, recover_paste, require, unique, validate


ARMS = ("9-whole-runs", "0-cached-neo", "9-graph-direct-first2t100-fold",
        "12-graph-direct-first2t100-fold", "12-graph-original", "6-sncm-graph")
GROUPS = [f"system/{w}/{b}" for w in range(2) for b in range(16)]


def panel(root):
    key, layout = packets(root, packet_count=29)
    stories = {(v["group"], v["arm"]): v["story"] for uid, v in key.items() if uid[0] == "A"}
    for g in GROUPS:
        for arm in ARMS:
            require(stories[g, arm].strip(), "Unexpected empty excerpt")
    controls = [g for g, a in stories if a == "clean"]
    require(sorted(g.split("/")[1] for g in controls) == sorted(FIELDS*2)
            and all((g, "altered") in stories for g in controls), "Invalid control pairs")
    repeats = [(g, a.removesuffix("-again")) for g, a in stories if a.endswith("-again")]
    require(sorted(a for g, a in repeats) == sorted(ARMS*2)
            and all(g in GROUPS and stories[g, a] == stories[g, a+"-again"]
                    for g, a in repeats), "Invalid repeats")
    return key, layout, controls, repeats


def responses(folder, key, layout):
    scores, issues, hashes = {}, {}, {}
    for packet, ids in layout.items():
        j = packet[0]
        path = folder/f"Judge-{j}"
        files = [p for p in path.glob(packet+".*") if p.suffix.lower() == ".jsonl"]
        require(len(files) <= 1, f"Multiple responses for {packet}")
        if not files:
            issues[packet] = "Missing packet"
            continue
        raw = files[0].read_bytes()
        hashes[packet] = sha256(raw).hexdigest()
        seen = set()
        for line in raw.decode("utf-8-sig").splitlines():
            try:
                row = json.loads(line, object_pairs_hook=unique)
                require(isinstance(row, dict) and row.get("id") in ids, "Unknown response")
            except ValueError:
                issues[packet] = "Malformed or unexpected lines"
                continue
            uid = row["id"]
            k = key[uid]
            item = j, k["group"], k["arm"]
            if uid in seen:
                issues[uid] = "Duplicate response"
                scores.pop(item, None)
                continue
            seen.add(uid)
            try:
                scores[item] = validate(row, uid, k["story"])
            except ValueError as exc:
                issues[uid] = str(exc)
        for uid in set(ids)-seen:
            issues[uid] = "Missing response"
    return scores, dict(issues=issues, sha256=hashes, valid=len(scores))


def combined(root, folder, key, layout):
    """Audit the December 30 concatenations. Keep strict and recovered sets separate."""
    strict, recovered, audit = {}, {}, {}
    archive = root/"NCM-judge-systems.zip"
    require(sha256(archive.read_bytes()).hexdigest() ==
            "0784a88757f0a0343636a45005c2ca2002a4da63b672f73e6b1a1488c8a2eb81",
            "Unexpected packet archive")
    with ZipFile(archive) as bundle:
        for j in JUDGES:
            with ZipFile(root/f"Judge-{j}.zip") as prompts:
                for name in prompts.namelist():
                    path = f"Judge-{j}/{name}"
                    require(prompts.read(name) == bundle.read(path) == (folder/path).read_bytes(),
                            f"Changed prompt {path}")
    for j in JUDGES:
        raw = (folder/f"Judge-{j}/{j}.jsonl").read_bytes()
        lines = raw.decode("utf-8-sig").splitlines()
        ids = [uid for packet in layout if packet.startswith(j) for uid in layout[packet]]
        require(len(lines) == len(ids), f"Unexpected line count for {j}")
        info = audit[j] = dict(sha256=sha256(raw).hexdigest(), malformed=0, trailing=0,
                               doubled=0, spans=0, inexact=[])
        for uid, line in zip(ids, lines, strict=True):
            try:
                row = json.loads(line, object_pairs_hook=unique)
                original = True
            except json.JSONDecodeError:
                if j != "A":
                    raise
                row = recover_paste(line, uid)
                original = False
                info["malformed"] += 1
                info["trailing"] += line.endswith("\\")
                info["doubled"] += line.count(r'\\"')
            k = key[uid]
            item = j, k["group"], k["arm"]
            mismatches = []
            score = validate(row, uid, k["story"], mismatches=mismatches)
            info["spans"] += sum(map(len, row["evidence"].values()))
            if mismatches:
                info["inexact"].extend(mismatches)
                continue
            recovered[item] = score
            if original:
                strict[item] = score
    return strict, recovered, audit


def diagnostics(scores, key):
    """Post hoc checks for the complete revised/Neo panel and duplicate texts."""
    texts = {(k["group"], k["arm"]): k["story"] for k in key.values()}
    revised, neo, previous = ARMS[:3]
    if not all((j,g,a) in scores for j in JUDGES for g in GROUPS for a in (revised,neo)):
        return {"unavailable": "Incomplete revised/Neo panel"}
    complete = [[scores[j,g,a] for j in JUDGES] for g in GROUPS for a in ARMS
                if all((j,g,a) in scores for j in JUDGES)]
    flags = {a: np.array([[[scores[j,g,a][f] >= 2 for f in FIELDS] for j in JUDGES]
                          for g in GROUPS]) for a in (revised, neo)}
    same = [g for g in GROUPS if texts[g,revised] == texts[g,previous]]
    eligible = [g for g in same if all((j,g,a) in scores for j in JUDGES
                                       for a in (revised, previous))]
    return dict(complete=len(complete), exact=sum(x == y == z for x,y,z in complete),
                field_counts={a: x.sum(axis=(0,1)).tolist() for a,x in flags.items()},
                majority_counts={a: (x.sum(axis=1)>=2).sum(axis=0).tolist() for a,x in flags.items()},
                without_a=contrast(*(flags[a][:,1:].sum(axis=2).astype(float) for a in (revised,neo))),
                identical=len(same), identical_complete=len(eligible),
                identical_net=sum((scores[j,g,revised][f]>=2) - (scores[j,g,previous][f]>=2)
                                  for g in eligible for j in JUDGES for f in FIELDS))


def contrast(left, right):
    # Each side holds 32 blocks by judge. Keep a block only with every score.
    low = np.nan_to_num(left, nan=0.) - np.nan_to_num(right, nan=7.)
    high = np.nan_to_num(left, nan=7.) - np.nan_to_num(right, nan=0.)
    delta = (left-right).mean(axis=1).reshape(2, 16)
    cards = [d[np.isfinite(d)] for d in delta]
    n = sum(map(len, cards))
    result = dict(n=n, by_card=list(map(len, cards)), extremes=[low.mean(), high.mean()],
                  difference=float(np.nanmean(delta)) if n else None, ci95=None)
    if all(map(len, cards)):
        rng = np.random.default_rng(2026123002)
        boot = sum(rng.choice(d, size=(10000, len(d))).sum(axis=1) for d in cards)/n
        result["ci95"] = np.quantile(boot, [.025, .975]).tolist()
    return result


def summarize(scores, controls, repeats):
    counts = np.full((len(ARMS), 32, 3), np.nan)
    report = {}
    for i, j in enumerate(JUDGES):
        pairs = [(scores[j,g,"clean"], scores[j,g,"altered"], g.split("/")[1])
                 for g in controls if (j,g,"clean") in scores and (j,g,"altered") in scores]
        checks = [(scores[j,g,a], scores[j,g,a+"-again"]) for g,a in repeats
                  if (j,g,a) in scores and (j,g,a+"-again") in scores]
        diagnostic = dict(control_pairs=len(pairs), clean_flags=sum(any(c.values()) for c,a,f in pairs),
                          altered_flags=sum(any(a.values()) for c,a,f in pairs),
                          intended_increases=sum(a[f]>c[f] for c,a,f in pairs),
                          repeat_pairs=len(checks), exact_repeats=sum(a==b for a,b in checks))
        systems = {}
        for k, arm in enumerate(ARMS):
            valid = []
            for b,g in enumerate(GROUPS):
                row = scores.get((j,g,arm))
                if row is not None:
                    valid.append([row[f]>=2 for f in FIELDS])
                    counts[k,b,i] = sum(valid[-1])
            systems[arm] = dict(n=len(valid), mean=float(np.nanmean(counts[k,:,i])) if valid else None,
                                rates=dict(zip(FIELDS, np.mean(valid, axis=0))) if valid else None)
        report[j] = dict(diagnostics=diagnostic, systems=systems)
    for i, j in enumerate([*JUDGES, "pooled"]):
        data = counts if j=="pooled" else counts[:,:,i:i+1]
        report.setdefault(j, {})["revised_minus_other"] = {
            arm: contrast(data[0], data[k]) for k,arm in enumerate(ARMS) if k}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--responses", type=Path)
    source.add_argument("--combined", type=Path, help="Audit the original A/B/C concatenated files")
    args = parser.parse_args()
    key, layout, controls, repeats = panel(args.root)
    if args.combined:
        strict, recovered, audit = combined(args.root, args.combined, key, layout)
        print(json.dumps(dict(audit=audit, strict_valid=len(strict), recovered_valid=len(recovered),
                              strict=summarize(strict, controls, repeats),
                              post_hoc=diagnostics(recovered, key),
                              recovered=summarize(recovered, controls, repeats)),
                         indent=2, allow_nan=False))
    elif args.responses:
        scores, audit = responses(args.responses, key, layout)
        require(scores, "No valid responses")
        print(json.dumps(dict(audit=audit, results=summarize(scores, controls, repeats)),
                         indent=2, allow_nan=False))
    else:
        print(f"Verified {len(layout)} packets and {len(key)} blinded assignments.")
