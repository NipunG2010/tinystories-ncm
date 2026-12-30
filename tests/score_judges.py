"""Validate the private model-judge pilot and report diagnostics, never a winner."""
import argparse
from hashlib import sha256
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


def packets(root, *, packet_count=12):
    key = json.loads((root/"private/key.json").read_bytes(), object_pairs_hook=unique)
    seen = set()
    template = None
    layout = {}
    for judge in JUDGES:
        items = {}
        with ZipFile(root/f"Judge-{judge}.zip") as z:
            require(len(z.namelist()) == packet_count and z.testzip() is None, "Invalid archive")
            for i in range(1, packet_count+1):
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
        require(len(items) == 8*packet_count, "Wrong number of distinct assignments")
        if judge == "A":
            reference = items
        require(items == reference, "Judge panels do not match")
    require(seen == set(key), "Key mismatch")
    return key, layout


def validate(row, uid, story, *, mismatches=None):
    require(isinstance(row,dict) and set(row) == {"id","evidence",*FIELDS}
            and row["id"] == uid, f"Invalid id, order or fields for {uid}")
    require(all(type(row[f]) is int and 0 <= row[f] <= 3 for f in FIELDS),
            f"Invalid severity for {uid}")
    evidence = row["evidence"]
    require(isinstance(evidence,dict) and set(evidence) == {f for f in FIELDS if row[f]},
            f"Evidence fields mismatch for {uid}")
    for field, spans in evidence.items():
        require(isinstance(spans,list) and 1 <= len(spans) <= 2 and
                all(isinstance(s,str) and s.strip() for s in spans),
                f"Missing quotation for {uid}")
        for span in spans:
            if span not in story:
                require(mismatches is not None, f"Inexact quotation for {uid}")
                mismatches.append((uid,field))
    return {f:row[f] for f in FIELDS}


def recover_paste(line, uid):
    """Pilot rule for malformed A lines only. Preserve the entire score prefix."""
    restored = line.removesuffix("\\").replace(r'\\"', r'\"')
    require(line.partition('"evidence"')[0] == restored.partition('"evidence"')[0]
            and '"evidence"' in line, f"Unexpected score escaping for {uid}")
    return json.loads(restored, object_pairs_hook=unique)


def analyze(key, layout, folder, *, audit_return=False):
    ratings = {j:{} for j in JUDGES}
    mismatches = []
    excluded = set()
    audit = dict(sha256={}, malformed_json=0, trailing_slashes=0,
                 doubled_escapes=0, spans=0, inexact=mismatches)
    for packet, ids in layout.items():
        directory = folder/("Judge-"+packet[0]) if audit_return else folder
        files = [p for p in directory.glob(packet+".*") if p.suffix.lower()==".jsonl"]
        require(len(files)==1, f"Expected exactly one response file for {packet}")
        raw = files[0].read_bytes()
        audit["sha256"][packet] = sha256(raw).hexdigest()
        lines = raw.decode("utf-8-sig").splitlines()
        require(len(lines)==8, f"Expected 8 responses in {packet}")
        for uid, line in zip(ids, lines, strict=True):
            k = key[uid]
            item = k["group"], k["arm"]
            try:
                row = json.loads(line, object_pairs_hook=unique)
            except json.JSONDecodeError:
                if not (audit_return and packet.startswith("A")):
                    raise
                # December 30 paste artifacts. Never rewrite a raw file or a score.
                audit["malformed_json"] += 1
                audit["trailing_slashes"] += line.endswith("\\")
                audit["doubled_escapes"] += line.count(r'\\"')
                row = recover_paste(line, uid)
            before = len(mismatches)
            ratings[packet[0]][item] = validate(
                row, uid, k["story"], mismatches=mismatches if audit_return else None)
            audit["spans"] += sum(map(len,row["evidence"].values()))
            if len(mismatches) != before:
                excluded.add(item)
    report = {}
    for j, scores in ratings.items():
        controls = [(g,g.split("/")[1]) for g,a in scores if a=="clean"]
        repeats = [(g,a.removesuffix("-again")) for g,a in scores if a.endswith("-again")]
        require(len(controls)==14 and len(repeats)==8, "Missing controls")
        report[j] = dict(
            altered_stories_flagged_of_14=sum(any(scores[g,"altered"].values()) for g,_ in controls),
            target_increases_of_14=sum(scores[g,"altered"][f] > scores[g,"clean"][f]
                                       for g,f in controls),
            clean_stories_flagged_of_14=sum(any(scores[g,"clean"].values()) for g,_ in controls),
            target_increases_of_2_by_field={f:sum(scores[g,"altered"][f] > scores[g,"clean"][f]
                for g,field in controls if f==field) for f in FIELDS},
            exact_repeats_of_8=sum(scores[g,a]==scores[g,a+"-again"] for g,a in repeats),
            threshold_repeats_of_8=sum((max(scores[g,a].values())>=2) ==
                (max(scores[g,a+"-again"].values())>=2) for g,a in repeats))
    native = [k for k in ratings["A"] if not k[0].startswith("control/")
              and not k[1].endswith("-again")]
    require(len(native)==60, "Expected 60 original generations")
    repeated = {(g,a.removesuffix("-again")) for g,a in ratings["A"] if a.endswith("-again")}
    require(excluded <= set(native)-repeated, "Invalid control or repeat evidence")

    def diagnostics(items):
        votes = {k:sum(max(ratings[j][k].values())>=2 for j in JUDGES) for k in items}
        pairs = [g for g,a in items if a=="learned" and (g,"random") in votes]
        return dict(
            n=len(items),
            exact_all=sum(ratings["A"][k]==ratings["B"][k]==ratings["C"][k] for k in items),
            substantial_votes_0_to_3=[sum(v==i for v in votes.values()) for i in range(4)],
            allocation_pairs=len(pairs),
            both_substantial_unanimous=sum(votes[g,"learned"]==votes[g,"random"]==3 for g in pairs),
            mean_absolute_disagreement_by_field={
                a+b:{f:mean(abs(ratings[a][k][f]-ratings[b][k][f]) for k in items) for f in FIELDS}
                for a,b in combinations(JUDGES,2)})

    report.update(diagnostics([k for k in native if k not in excluded]))
    if audit_return:
        report["audit"] = audit
        report["sensitivity_including_inexact"] = diagnostics(native)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--responses",type=Path)
    source.add_argument("--audit-return",type=Path,
                        help="Audit the nested December 30 return with disclosed paste recovery")
    args = parser.parse_args()
    key, layout = packets(args.root)
    if args.responses or args.audit_return:
        print(json.dumps(analyze(key,layout,args.responses or args.audit_return,
                                 audit_return=bool(args.audit_return)),indent=2))
    else:
        print(f"Verified {len(layout)} packets and {len(key)} blinded assignments.")
