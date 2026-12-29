"""Validate the private model-judge pilot and report diagnostics, never a winner."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


FIELDS = "actor object cause time grammar repeat plot".split()
JUDGES = "ABC"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON field")
    return result


def packets(root):
    key = json.loads((root/"private/key.json").read_bytes(), object_pairs_hook=unique)
    seen = set()
    template = None
    layout = {}
    for judge in JUDGES:
        items = {}
        with ZipFile(root/f"Judge-{judge}.zip") as z:
            require(len(z.namelist()) == 12 and z.testzip() is None, "Invalid archive")
            for i in range(1, 13):
                packet = f"{judge}{i:02}"
                lines = z.read(packet+".txt").decode().splitlines()
                if template is None:
                    template = lines[:-8]
                require(template and lines[:-8] == template, "Rubric mismatch")
                groups = set()
                layout[packet] = []
                for line in lines[-8:]:
                    row = json.loads(line, object_pairs_hook=unique)
                    uid = row["id"]
                    k = key[uid]
                    require(set(row) == {"id","story"} and uid.startswith(judge) and uid not in seen
                            and k["packet"] == i and k["story"] == row["story"]
                            and k["group"] not in groups, f"Layout mismatch in {packet}")
                    groups.add(k["group"])
                    seen.add(uid)
                    items[k["group"],k["arm"]] = row["story"]
                    layout[packet].append(uid)
        require(len(items) == 96, "Expected 96 distinct assignments")
        if judge == "A":
            reference = items
        require(items == reference, "Judge panels do not match")
    require(seen == set(key), "Key mismatch")
    return key, layout


def validate(row, uid, story):
    require(isinstance(row,dict) and set(row) == {"id","evidence",*FIELDS}
            and row["id"] == uid, f"Invalid id, order or fields for {uid}")
    require(all(type(row[f]) is int and 0 <= row[f] <= 3 for f in FIELDS),
            f"Invalid severity for {uid}")
    evidence = row["evidence"]
    require(isinstance(evidence,dict) and set(evidence) == {f for f in FIELDS if row[f]},
            f"Evidence fields mismatch for {uid}")
    for spans in evidence.values():
        require(isinstance(spans,list) and 1 <= len(spans) <= 2 and
                all(isinstance(s,str) and s.strip() and s in story for s in spans),
                f"Missing or inexact quotation for {uid}")
    return {f:row[f] for f in FIELDS}


def analyze(key, layout, folder):
    ratings = {j:{} for j in JUDGES}
    for packet, ids in layout.items():
        lines = (folder/(packet+".jsonl")).read_text(encoding="utf-8-sig").splitlines()
        require(len(lines)==8, f"Expected 8 responses in {packet}")
        for uid, line in zip(ids, lines, strict=True):
            k = key[uid]
            ratings[packet[0]][k["group"],k["arm"]] = validate(
                json.loads(line, object_pairs_hook=unique), uid, k["story"])
    report = {}
    for j, scores in ratings.items():
        controls = [(g,g.split("/")[1]) for g,a in scores if a=="clean"]
        repeats = [(g,a.removesuffix("-again")) for g,a in scores if a.endswith("-again")]
        require(len(controls)==14 and len(repeats)==8, "Missing controls")
        report[j] = dict(
            target_increases_of_14=sum(scores[g,"altered"][f] > scores[g,"clean"][f]
                                       for g,f in controls),
            clean_stories_flagged_of_14=sum(any(scores[g,"clean"].values()) for g,_ in controls),
            target_increases_of_2_by_field={f:sum(scores[g,"altered"][f] > scores[g,"clean"][f]
                for g,field in controls if f==field) for f in FIELDS},
            exact_repeats_of_8=sum(scores[g,a]==scores[g,a+"-again"] for g,a in repeats))
    native = [k for k in ratings["A"] if not k[0].startswith("control/")
              and not k[1].endswith("-again")]
    require(len(native)==60, "Expected 60 original generations")
    report["mean_absolute_disagreement_by_field"] = {
        a+b:{f:mean(abs(ratings[a][k][f]-ratings[b][k][f]) for k in native) for f in FIELDS}
        for a,b in combinations(JUDGES,2)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--responses",type=Path)
    args = parser.parse_args()
    key, layout = packets(args.root)
    if args.responses:
        print(json.dumps(analyze(key,layout,args.responses),indent=2))
    else:
        print(f"Verified {len(layout)} packets and {len(key)} blinded assignments.")
