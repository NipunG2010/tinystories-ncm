"""Build the XLSX once, check returns while blind and score only the frozen file."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import secrets
from statistics import mean
from tempfile import TemporaryDirectory

import openpyxl

from decoder_pilot import CHECKS, MARKS, REPO, ROOT, SCALE, USES, assign, digest
from decoder_workbook import CODES, FIRST, HEADERS, LAST, NAME, ROWS, TABS, workbook
from reader_print import seal
from reader_return import preserve
from reader_score import allocation, estimate


PLAN = REPO / "DECODER_STUDY.md"
PAPER = ROOT / "study"


def inputs():
    import passages
    import reader_decode as d
    gpu = {f"passages/worker{w}": passages.seeds(w) for w in (0, 1)}
    if all((ROOT/f"{name}.npz").is_file() for name in gpu):
        return gpu
    # No mixing devices or selecting a source on the basis of decoded texts.
    return d.full_splits()


def material():
    import numpy as np
    import torch
    import reader_decode as d

    torch.set_num_threads(2)
    splits = inputs()
    for split in splits:
        if not (ROOT/f"{split}.npz").is_file():
            raise FileNotFoundError("A complete GPU or CPU set is required")
    if splits == d.full_splits():
        for split in (next(iter(splits)), next(reversed(splits))):
            d.check(split, splits[split])
    table = d.context_decode.fit(d.TRAIN)
    bpe = d.tokenizer()
    seen = set()
    for split, seeds in d.SEEDS.items():
        with np.load(ROOT/f"{split}.npz", allow_pickle=False) as data:
            assert data["seeds"].tolist() == list(seeds)
            seen.update(data["drafts"].tolist())
    assert len(seen) == 26
    pairs, routes, sources = {}, [], {}
    counts = Counter()
    mu, sd, coef = d.timing.reader_params()
    for split, seeds in splits.items():
        path = ROOT/f"{split}.npz"
        sources[split] = digest(path)
        with np.load(path, allow_pickle=False) as data:
            if split.startswith("passages/"):
                assert data["selector"].item() == d.timing.READER_FIT
                x = data["features"]
                assert x.shape == (8000, 1153) and x.dtype == np.float32 and np.isfinite(x).all()
                assert (x[:, 385:] >= 0).all() and 0 <= x[:, 0].min() <= x[:, 0].max() <= np.log(4096)+1e-5
                rank = ((x-mu)/sd @ coef).reshape(-1, 16)
                mask = np.zeros_like(rank, dtype=bool)
                np.put_along_axis(mask, np.argsort(-rank, axis=1, kind="stable")[:, :8], True, axis=1)
                assert np.array_equal(mask.ravel(), data["selected"])
            assert data["logits"].dtype == np.float32 and data["ids"].dtype == np.int64
        groups, route, hashes, _ = d.texts(split, table, seeds=seeds, bpe=bpe)
        assert len(hashes) == len(set(hashes)) == len(seeds) and seen.isdisjoint(hashes)
        seen.update(hashes)
        base = len(routes)
        routes.extend(route.astype(int).tolist())
        for j, rows in enumerate(zip(*groups, strict=True)):
            pair = tuple(" ".join(r["text"].split()) for r in reversed(rows))
            if all(pair) and pair[0] != pair[1]:
                counts[routes[base+j]] += 1
                pairs[base+j] = pair
    assert len(seen) == 1026 and Counter(routes) == {0: 8000, 1: 8000}
    return pairs, routes, sources, counts


def sample(pairs, routes):
    pool = dict(CHECKS)
    usable = Counter()
    for start in range(0, len(routes), 16):
        route = (start//16) % 2
        available = [i for i in range(start, start+16) if i in pairs and routes[i] == route]
        if available:
            k = secrets.choice(available)
            pool[k] = pairs[k]
            usable[route] += 1
    if min(usable[0], usable[1]) < 480:
        raise ValueError("Insufficient eligible batches")
    packets = assign(pool, routes, CODES)
    return packets, usable


def check_design(packets, routes, pairs):
    assert list(packets) == CODES
    seen = set()
    for start in range(0, len(CODES), 3):
        panel = [packets[c] for c in CODES[start:start+3]]
        keys = {k for k, side in panel[0] if k >= 0}
        assert len(keys) == 8 and not seen.intersection(keys)
        seen.update(keys)
        for packet in panel:
            assert len(packet) == 10 and {k for k, side in packet} == keys.union(CHECKS)
            assert {side for k, side in packet} == {0, 1}
            assert len({i//2 for i, (k, _) in enumerate(packet) if k < 0}) == 2
            assert Counter((routes[k], side) for k, side in packet if k >= 0) == {
                (r, side): 2 for r in (0, 1) for side in (0, 1)}
        for k in keys:
            assert routes[k] == (k//16) % 2
            assert {side for packet in panel for item, side in packet if item == k} == {0, 1}
    assert len({k//16 for k in seen}) == len({frozenset(pairs[k]) for k in seen}) == 960


def printed(book, edition, packets=None, pairs=None):
    """Bind every printed cell to the set. Verify sides against the source before release."""
    h = sha256()
    for name, codes in TABS.items():
        s = book[name]
        if s.max_row != 60*ROWS or s.max_column != 3:
            raise ValueError(f"Changed layout in {name}")
        rows = s.values
        for code in codes:
            for page in range(6):
                block = [next(rows) for _ in range(ROWS)]
                if block[0] != ("READING STUDY     /     "+edition, None, f"{code}     /     Page {page+1} of 6"):
                    raise ValueError(f"Changed packet {code}")
                h.update(json.dumps(block, separators=(",", ":")).encode())
                if page and packets is not None:
                    for j in (0, 1):
                        item = 2*(page-1)+j
                        k, side = packets[code][item]
                        for col, letter in enumerate("AB"):
                            assert block[4+6*j][2*col] == f"Pair {item+1:02}     /     {letter}"
                            assert block[6+6*j][2*col] == pairs[k][side ^ col]
    return h.hexdigest()


def responses(sheet, edition):
    if (sheet.max_row, sheet.max_column) != (LAST, len(HEADERS)):
        raise ValueError("Unexpected response grid")
    rows = list(sheet.values)
    if rows[0][0].split()[-1] != edition or rows[3] != tuple(h.replace(" ", "\n") for h in HEADERS):
        raise ValueError("Changed set or headers")
    entries = {}
    for code, (label, use, session, *votes) in zip(CODES, rows[FIRST-1:], strict=True):
        if label != code or use not in [None, *USES]:
            raise ValueError(f"Check code and Use for {code}")
        if session is not None and (type(session) is not int or not 1 <= session <= len(CODES)):
            raise ValueError(f"Check session for {code}")
        if (use == "Yes" and session is None) or (use is None and session is not None):
            raise ValueError(f"Missing or unexpected session for {code}")
        if any(v is not None and (use != "Yes" or v not in MARKS) for v in votes):
            raise ValueError(f"Invalid or ineligible marks for {code}")
        entries[code] = (use, session, list(zip(votes[::2], votes[1::2], strict=True)))
    return entries


def read(raw, edition, packets=None, pairs=None):
    book = openpyxl.load_workbook(BytesIO(raw), read_only=True, keep_links=False)
    try:
        if (book.sheetnames != ["Guide", "Index", "Entry", "Verify", "Review", *TABS]
                or any(s.sheet_state != "visible" for s in book)
                or book["Guide"]["A1"].value.split()[-1] != edition):
            raise ValueError("Changed workbook tabs or set")
        entries = responses(book["Entry"], edition)
        verify = responses(book["Verify"], edition)
        for code in entries:
            if entries[code] != verify[code]:
                raise ValueError(f"Reconcile both entries for {code}")
        return entries, printed(book, edition, packets, pairs)
    finally:
        book.close()


def build():
    if PAPER.exists():
        raise FileExistsError("Keep the existing workbook and key intact")
    pairs, routes, sources, counts = material()
    packets, usable = sample(pairs, routes)
    pairs.update(CHECKS)
    check_design(packets, routes, pairs)
    key = dict(protocol=digest(PLAN), inputs=sources, packets=packets, route=routes)
    plain = json.dumps(key, separators=(",", ":")).encode()
    edition = sha256(plain).hexdigest()[:10].upper()
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp)/"study"
        folder.mkdir()
        (folder/"allocation.dpapi").write_bytes(seal(plain))
        assert allocation(edition, folder) == key
        path = folder/NAME
        workbook(path, edition, packets, pairs)
        rows, fingerprint = read(path.read_bytes(), edition, packets, pairs)
        assert all(use is None for use, _, _ in rows.values())
        receipt = dict(edition=edition, protocol=key["protocol"], inputs=sources, eligible=counts,
                       usable_batches=usable, printed=fingerprint, workbook=digest(path))
        (folder/"receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
        folder.rename(PAPER)
    print(json.dumps(receipt, indent=2))


def summarize(entries, key):
    result = dict(eligible=sum(v[0] == "Yes" for v in entries.values()),
                  void=sum(v[0] == "Void" for v in entries.values()))
    sessions = {s for use, s, _ in entries.values() if use == "Yes"}
    result["sessions"] = len(sessions)
    checks = Counter(identical_both=0, role_story=0)
    for axis, name in enumerate(("story", "wording")):
        triples, grades, positions = {}, Counter(), Counter()
        orientations = [[], []]
        for i, code in enumerate(CODES):
            use, session, votes = entries[code]
            for (k, side), marks in zip(key["packets"][code], votes, strict=True):
                mark = marks[axis] if use == "Yes" else None
                grade = SCALE[mark]*(1 if side else -1) if mark in SCALE else None
                if k < 0:
                    if axis == 0 and use == "Yes":
                        checks["identical_both"] += int(k == -1 and tuple(marks) == ("T", "T"))
                        checks["role_story"] += int(k == -2 and grade is not None and grade > 0)
                    continue
                positions[mark or "blank"] += 1
                group = triples.setdefault((i//3, k), [])
                if grade is not None:
                    grades[grade] += 1
                    group.append(grade)
                    orientations[side].append(direction(grade))
        assert len(triples) == 960 and positions.total() == 2880
        complete = {k: v for k, v in triples.items() if len(v) == 3}
        panels, by_route, membership = [], [[], []], []
        for p in range(120):
            routes = [[], []]
            for (group, k), votes in complete.items():
                if group == p:
                    routes[key["route"][k]].append(mean(map(direction, votes)))
            if min(map(len, routes)) >= 3:
                for r in (0, 1):
                    by_route[r].append(mean(routes[r]))
                panels.append(mean(map(mean, routes)))
                membership.append({entries[c][1] for c in CODES[3*p:3*p+3]})
        leave_out = []
        for session in sessions:
            keep = [v for v, codes in zip(panels, membership, strict=True) if session not in codes]
            if 0 < len(keep) < len(panels):
                leave_out.append(mean(keep))
        paired = [x for v in complete.values() for x in combinations(v, 2)]
        def agreement(fn):
            return mean(fn(a) == fn(b) for a, b in paired) if paired else None
        n = grades.total()
        total = sum(direction(k)*v for k, v in grades.items())
        summary = estimate(panels)
        result[name] = dict(valid=n, missing=2880-n, positions=positions,
                            scores={str(k): grades[k] for k in range(-2, 3)},
                            signed_mean=mean(grades.elements()) if n else None,
                            complete_triples=len(complete), panels=len(panels),
                            low_coverage=len(panels)<108, estimate=summary,
                            direct=estimate(by_route[0]), refined=estimate(by_route[1]),
                            orientation=[dict(n=len(v), mean=mean(v) if v else None) for v in orientations],
                            direction_agreement=agreement(direction), magnitude_agreement=agreement(abs),
                            exact_agreement=agreement(lambda x: x),
                            bounds=[total/2880, (total+2880-n)/2880],
                            omit_session_range=[min(leave_out), max(leave_out)] if leave_out else None)
    result["instruction_checks"] = checks
    primary = result["story"]
    result["primary_benefit"] = not primary["low_coverage"] and primary["estimate"]["ci95"][0] > .5
    return result


def direction(grade):
    return 1. if grade > 0 else 0. if grade < 0 else .5


def returned(path, score):
    receipt = json.loads((PAPER/"receipt.json").read_bytes())
    raw = path.read_bytes()
    entries, fingerprint = read(raw, receipt["edition"])
    if fingerprint != receipt["printed"]:
        raise ValueError("The packet text or order changed")
    if not score:
        print("Entries match.", Counter(v[0] for v in entries.values()))
        return
    if not any(v[0] == "Yes" for v in entries.values()):
        raise ValueError("No eligible returns")
    if digest(PLAN) != receipt["protocol"] or digest(PAPER/NAME) != receipt["workbook"]:
        raise ValueError("Protocol or original workbook changed")
    for split, expected in receipt["inputs"].items():
        if digest(ROOT/f"{split}.npz") != expected:
            raise ValueError("Input changed")
    folder = PAPER/"returns"
    folder.mkdir(exist_ok=True)
    preserve(folder/"frozen.xlsx", raw)
    key = allocation(receipt["edition"], PAPER)
    assert key["protocol"] == receipt["protocol"] and key["inputs"] == receipt["inputs"]
    report = json.dumps(summarize(entries, key), indent=2)+"\n"
    preserve(folder/"summary.json", report.encode())
    print(report)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true")
    mode.add_argument("--check", type=Path, help="Validate both entries without opening the key")
    mode.add_argument("--score-frozen", type=Path, help="Only after reconciliation and withdrawal closure")
    args = parser.parse_args()
    if args.build:
        build()
    else:
        returned(args.check or args.score_frozen, args.score_frozen is not None)
