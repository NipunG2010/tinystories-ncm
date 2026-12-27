"""Issue and score the separate 12-reader pilot. Keep all source material private."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import secrets
from statistics import mean

import openpyxl
import pymupdf as pdf
import xlsxwriter


REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results/tinystories/reader-decoder"
PAPER = ROOT / "paper"
PLAN = REPO / "READER_PILOT_V2.md"
CODES = [f"D{i:02d}" for i in range(1, 13)]
SCALE = {"A2": -2, "A1": -1, "T": 0, "B1": 1, "B2": 2}
USES = ["Yes", "Void"]
MARKS = [*SCALE, "S"]
SAME = ("Before lunch, Noor and her brother took a basket to the garden. Their father had asked "
        "for three red tomatoes. Noor picked two and put them in the basket. Her brother found "
        "one more behind a leaf. On their way back they met a small dog. It followed them to "
        "the kitchen door and waited there while their father washed the tomatoes.")
ROLE = ("Mae had a red kite. Her friend Sam had a green boat. At the park a gust of wind carried "
        "the kite into a low tree. Mae could see the string but could not reach it. Sam put the "
        "boat on the grass and climbed up. He caught the string and came back down. ")
CHECKS = {-1: (SAME, SAME),
          -2: (ROLE + 'Sam handed the kite to Mae. "Thank you for getting my kite," Mae said to Sam.',
               ROLE + 'Mae handed the kite to Sam. "Thank you for getting my kite," Sam said to Mae.')}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def material():
    import numpy as np
    import torch
    from reader_decode import TRAIN, texts, context_decode
    torch.set_num_threads(2)
    groups, route, hashes, _ = texts("pilot", context_decode.fit(TRAIN))
    seen = set(hashes)
    assert len(seen) == 6
    for split in ("dev", "test"):
        with np.load(ROOT/f"{split}.npz", allow_pickle=False) as source:
            other = source["drafts"].tolist()
            assert not seen.intersection(other) and len(set(other)) == len(other)
            seen.update(other)
    pairs = {j: tuple(" ".join(r["text"].split()) for r in (new, old))
             for j, (old, new) in enumerate(zip(*groups, strict=True))}
    eligible = {j: pair for j, pair in pairs.items() if all(pair) and pair[0] != pair[1]}
    assert len({frozenset(p) for p in eligible.values()}) == len(eligible)
    return {**eligible, **CHECKS}, route.astype(int).tolist()


def assign(pairs, route, codes=CODES):
    rng = secrets.SystemRandom()
    panels, remainder = divmod(len(codes), 3)
    assert panels and not remainder and len(set(codes)) == len(codes)
    pools = [rng.sample([i for i in pairs if i >= 0 and route[i] == r], 4*panels) for r in (0, 1)]
    packets = {}
    for panel in range(panels):
        masks = [set() for _ in range(3)]
        keys = []
        for pool in pools:
            four = pool[4*panel:4*panel+4]
            keys.extend(four)
            left = set(rng.sample(four, 2))
            sides = [left, set(four)-left, set(rng.sample(four, 2))]
            rng.shuffle(sides)
            for mask, side in zip(masks, sides):
                mask.update(side)
        for j, mask in enumerate(masks):
            code = codes[panel*3+j]
            order = rng.sample(keys, 8)
            locations = rng.sample(range(5), 2)
            for pos, key in sorted(zip(locations, CHECKS)):
                order.insert(2*pos+rng.randrange(2), key)
            packets[code] = [[k, int(k not in mask) if k >= 0 else rng.randrange(2)] for k in order]
            assert len(order) == len(set(order)) == 10
        assert not set.intersection(*masks) and set.union(*masks) == set(keys)
    return packets


INK = (.09, .18, .23)
TEAL = (.02, .38, .36)
PALE = (.91, .96, .95)
WHITE = (1., 1., 1.)


def label(page, x, y, text, size=11, *, bold=False, color=INK):
    font = "hebo" if bold else "helv"
    if x + pdf.get_text_length(text, fontname=font, fontsize=size) > 570:
        raise ValueError("Label overflow")
    page.insert_text((x, y), text, fontsize=size, fontname=font, color=color)


def box(page, rect, text, size, *, story=False):
    for quarter in range(int(size*4), 39, -1):
        remaining = page.insert_textbox(rect, text, fontsize=quarter/4, color=INK,
                                        fontname="storyfont" if story else "helv", lineheight=1.18)
        if remaining >= 0:
            return
    raise ValueError("Text overflow")


def new_page(doc, code, edition, n):
    p = doc.new_page(width=595.28, height=841.89)
    p.insert_font(fontname="storyfont", fontbuffer=pdf.Font("tiro").buffer)
    p.draw_rect((29, 25, 566, 56), color=None, fill=INK)
    label(p, 40, 45, "READING STUDY    /    "+code, 12, bold=True, color=WHITE)
    label(p, 422, 45, f"Set  {edition}    /    {n} of 6", 10, color=WHITE)
    p.draw_line((30, 795), (565, 795), color=TEAL)
    label(p, 32, 812, f"{code}    /    Keep all six pages together. Return them face down without your name.", 10)
    return p


def guide(p):
    label(p, 32, 102, "Which version is easier to follow?", 25, bold=True)
    box(p, (33, 119, 560, 207), "Read ten pairs of short stories. The stories are computer-generated and may "
        "contain mistakes or upsetting material. Some pairs check the instructions. Work alone, without AI "
        "or discussion. You may skip any question, take a break or stop at any time.", 13)
    for y, heading, text in [
        (228, "1    Story", "Can you tell who did what, what belongs to whom and how events fit together? "
         "Ignore awkward wording unless it changes the meaning. Ignore an unfinished last sentence."),
        (334, "2    Wording", "Which version reads more naturally? Consider missing or repeated words and "
         "awkward sentences. Your two answers can be different.")]:
        label(p, 33, y, heading, 17, bold=True, color=TEAL)
        box(p, (34, y+12, 557, y+91), text, 13)
    p.draw_rect((30, 421, 565, 562), fill=PALE, color=None)
    label(p, 44, 447, "Circle one code on each line", 15, bold=True)
    for y, a, b in [(473, "A2    A is much clearer", "B2    B is much clearer"),
                    (500, "A1    A is slightly clearer", "B1    B is slightly clearer"),
                    (527, "T       No clear difference", "S      Skip this question")]:
        label(p, 46, y, a, 12)
        label(p, 307, y, b, 12)
    label(p, 46, 549, "Choose T when both are equally clear or equally confusing.", 11)
    label(p, 33, 600, "How big is the difference?", 16, bold=True, color=TEAL)
    box(p, (34, 613, 560, 692), "For Story, use 2 if one version clears up an important event or character "
        "mix-up. Use 1 for a small improvement. For Wording, use 2 if the difference makes reading much "
        "easier, or 1 for a small improvement.", 12)
    label(p, 33, 716, "Practice example", 14, bold=True)
    box(p, (34, 730, 560, 789), 'A   "Rae fed the the cat."       B   "Rae fed the cat."\n'
        'The same thing happens in both, so Story can be T. The extra word is a small slip, so Wording can be B1.', 12)


def comparison(page, top, number, pair):
    for x, letter, story in zip((31, 304), "AB", pair, strict=True):
        page.draw_rect((x, top, x+260, top+23), fill=PALE, color=None)
        label(page, x+8, top+16, f"Pair {number:02d}    /    {letter}", 12, color=TEAL, bold=True)
        box(page, (x+2, top+29, x+258, top+252), story, 12, story=True)
    for offset, name in [(267, "Story"), (294, "Wording")]:
        label(page, 35, top+offset, name, 12, bold=True)
        for j, mark in enumerate(MARKS):
            label(page, 160+74*j, top+offset, mark, 12, bold=True, color=TEAL)
    page.draw_line((31, top+306), (564, top+306), color=TEAL, width=.6)


def print_packets(folder, edition, packets, pairs):
    for first, stop in [(0, 10), (10, 12)]:
        path = folder / f"Story Pilot {CODES[first]}-{CODES[stop-1]}.pdf"
        with pdf.open() as doc:
            for code in CODES[first:stop]:
                guide(new_page(doc, code, edition, 1))
                for page in range(5):
                    p = new_page(doc, code, edition, page+2)
                    label(p, 31, 79, "Story    Who did what and why?         Wording    Which reads more naturally?", 12, bold=True)
                    label(p, 31, 99, "Circle one per line.     2  Much clearer      1  Slightly clearer      T  No clear difference      S  Skip", 11)
                    for j in range(2):
                        item = 2*page+j
                        k, side = packets[code][item]
                        comparison(p, 124+332*j, item+1, (pairs[k][side], pairs[k][1-side]))
            doc.save(path, deflate=True, garbage=4)
        with pdf.open(path) as doc:
            assert len(doc) == (stop-first)*6
            for n, p in enumerate(doc):
                code = CODES[first+n//6]
                text = p.get_text()
                assert code in text and edition in text
                if n % 6 == 0:
                    continue
                for j in range(2):
                    item = 2*(n%6-1)+j
                    top = 124+332*j
                    k, side = packets[code][item]
                    for col, x in enumerate((31, 304)):
                        clip = pdf.Rect(x, top+24, x+260, top+253)
                        printed = " ".join(p.get_text(clip=clip).split())
                        assert printed == pairs[k][side ^ col], (code, item, col)


def workbook(path, edition):
    with xlsxwriter.Workbook(path) as book:
        def fmt(bg, ink="#173343", size=12, **kwargs):
            return book.add_format(dict(bg_color=bg, font_color=ink, font_size=size,
                                        valign="vcenter", **kwargs))
        dark = fmt("#173343", "white", 15, bold=True, indent=1)
        title = fmt("#086660", "white", bold=True, align="center")
        body = fmt("#F1F5F7", text_wrap=True, indent=1)
        guide = book.add_worksheet("Guide")
        guide.hide_gridlines(2)
        guide.set_column_pixels(0, 0, 760)
        for i, line in enumerate([
            f"PRIVATE     /     Reading pilot      {edition}",
            "Use the two PDFs in order. Print A4, actual size, duplex on the long edge. Each D code gets six pages on three sheets. Keep this workbook private.",
            "Review READER_PILOT_V2.md before recruitment. Confirm ethics requirements, consent, withdrawal and privacy arrangements. Use 12 new independent adults, one packet per person. Keep names separate.",
            "Let readers work alone using the first page. No hints, time limits or watching choices. Both questions allow ties, skips and blanks. Store the paper forms securely.",
            "Entry and Verify use the same order. Enter each packet from paper twice, preferably with a second transcriber. Do not copy the first entry. Mark Yes once per eligible return. For Void, clear all marks. Leave unissued packets blank.",
            "Match the D code and pair number on each page. Record Story and Wording separately. A2 or B2 means much clearer, A1 or B1 slightly clearer, T a tie, S a skip. Leave uncertain or missing answers blank.",
            "After both passes, check the Review column on Entry against the originals. Resolve discrepancies without guessing. Keep all sheets. Return the saved .xlsx privately after withdrawals close. Do not export a CSV.",
        ]):
            guide.set_row(i, 36 if i == 0 else 68)
            guide.write(i, 0, line, dark if i == 0 else body)
        guide.protect()
        fixed = [fmt(c, bold=True, align="center") for c in ("#F1F5F7", "#E0F1ED")]
        entry = [fmt(c, "#104C8A", align="center", locked=False) for c in ("white", "#FFF4D9")]
        alert = fmt("#FFDFD9", "#902918", bold=True)
        for name in ("Entry", "Verify"):
            s = book.add_worksheet(name)
            s.hide_gridlines(2)
            s.freeze_panes(3, 2)
            s.set_column("A:F", 15)
            s.set_column("F:F", 23)
            s.set_row(0, 34)
            s.merge_range("A1:F1", f"{name}     /     {edition}", dark)
            s.set_row(1, 29)
            s.merge_range("A2:F2", "One row per printed pair.   A2    A1    T    B1    B2    S      Leave unclear marks blank.", body)
            s.set_row(2, 24)
            s.write_row(2, 0, ["Packet", "Pair", "Use once", "Story", "Wording",
                               "Review" if name == "Entry" else "Page"], title)
            for i, code in enumerate(CODES):
                r = 3 + i*10
                s.merge_range(r, 2, r+9, 2, "", entry[1])
                s.data_validation(r, 2, r, 2, {"validate": "list", "source": USES})
                for item in range(10):
                    j = r+item
                    s.set_row(j, 23)
                    form = fixed[i % 2]
                    s.write_row(j, 0, [code, f"{item+1:02}"], form)
                    for col in (3, 4):
                        s.write_blank(j, col, None, entry[(item//2) % 2])
                    if name == "Verify":
                        s.write(j, 5, 2+item//2, form)
                    else:
                        n, first = j+1, r+1
                        formula = (f'=IF(OR(C{first}<>Verify!C{first},D{n}<>Verify!D{n},E{n}<>Verify!E{n}),'
                                   f'"Check",IF(C{first}="Yes",IF(COUNTA(D{n}:E{n})=2,"Matched","Blank"),'
                                   f'IF(COUNTA(D{n}:E{n}),"Check use","")))')
                        s.write_formula(j, 5, formula, form, "")
            s.data_validation("D4:E123", {"validate": "list", "source": MARKS})
            s.conditional_format("F4:F123", {"type": "text", "criteria": "containing",
                                              "value": "Check", "format": alert})
            s.protect("", {"select_locked_cells": False})


def read_return(raw):
    from io import BytesIO
    book = openpyxl.load_workbook(BytesIO(raw))
    if book.sheetnames != ["Guide", "Entry", "Verify"]:
        raise ValueError("Expected all three original worksheets")
    edition = book["Guide"]["A1"].value.split()[-1]
    batches = []
    for sheet in (book["Entry"], book["Verify"]):
        if sheet["A1"].value.split()[-1] != edition or sheet.max_row != 123:
            raise ValueError("Changed layout or edition")
        rows = {}
        for i, code in enumerate(CODES):
            start = 4+10*i
            use = sheet.cell(start, 3).value
            if use not in [None, *USES]:
                raise ValueError(f"Invalid Use for {code}")
            votes = []
            for item in range(10):
                row = [sheet.cell(start+item, c).value for c in range(1, 6)]
                if row[:3] != [code, f"{item+1:02}", None if item else use]:
                    raise ValueError(f"Packet, item or Use layout changed at {code}")
                if any(x is not None and (use != "Yes" or x not in MARKS) for x in row[3:]):
                    raise ValueError(f"Invalid or ineligible marks at {code} pair {item+1}")
                votes.append(row[3:])
            rows[code] = (use, votes)
        batches.append(rows)
    for code in CODES:
        if batches[0][code] != batches[1][code]:
            raise ValueError(f"Reconcile both entries for {code} before scoring")
    return edition, batches[0]


def issue():
    from reader_print import seal
    from reader_score import allocation
    from tempfile import TemporaryDirectory
    if PAPER.exists():
        raise FileExistsError("Keep the issued set and key intact")
    pairs, route = material()
    packets = assign(pairs, route)
    key = dict(protocol=digest(PLAN), draft_file=digest(ROOT/"pilot.npz"),
               route=route, packets=packets)
    plain = json.dumps(key, separators=(",", ":")).encode()
    edition = sha256(plain).hexdigest()[:10].upper()
    with TemporaryDirectory(dir=ROOT) as name:
        folder = Path(name)
        (folder/"allocation.dpapi").write_bytes(seal(plain))
        assert allocation(edition, folder) == key
        print_packets(folder, edition, packets, pairs)
        book = folder / "Story Pilot.xlsx"
        workbook(book, edition)
        printed, rows = read_return(book.read_bytes())
        assert printed == edition and all(use is None for use, votes in rows.values())
        # Publish only after the key round trip, 240 printed excerpts and blank forms pass.
        PAPER.mkdir()
        for file in folder.iterdir():
            file.rename(PAPER/file.name)
    print("Issued", edition, "12 packets, 72 pages, 32 different pairs, 2 controls")


def summarize(rows, key):
    """Positive scores favor the contextual decoder. Checks never contribute."""
    result = {"eligible": sum(use == "Yes" for use, _ in rows.values())}
    checks = Counter(identical_both=0, role_story=0)
    for axis, name in enumerate(("story", "wording")):
        groups, position, grades = {}, Counter(), Counter()
        for i, code in enumerate(CODES):
            use, votes = rows[code]
            for (k, side), marks in zip(key["packets"][code], votes, strict=True):
                x = marks[axis] if use == "Yes" else None
                value = SCALE[x]*(1 if side else -1) if x in SCALE else None
                if k < 0:
                    if axis == 0 and use == "Yes":
                        if k == -1 and marks == ["T", "T"]:
                            checks["identical_both"] += 1
                        if k == -2 and value is not None and value > 0:
                            checks["role_story"] += 1
                    continue
                position[x or "blank"] += 1
                group = groups.setdefault((i//3, k), [])
                if value is not None:
                    grades[value] += 1
                    group.append(value)
        assert len(groups) == 32 and sum(position.values()) == 96
        complete = {k: v for k, v in groups.items() if len(v) == 3}
        def panel_score(route):
            scores = []
            for panel in range(4):
                items = [mean(v) for (p,k),v in complete.items()
                         if p == panel and (route is None or key["route"][k] == route)]
                if items:
                    scores.append(mean(items))
            return dict(panels=len(scores), mean=mean(scores) if scores else None)
        comparisons = [pair for v in complete.values() for pair in combinations(v, 2)]
        def agreement(f):
            return mean(f(a) == f(b) for a,b in comparisons) if comparisons else None
        n = sum(grades.values())
        magnitudes = [sum(freq for v, freq in grades.items() if abs(v) == j) for j in range(3)]
        result[name] = dict(valid=n, missing=96-n, positions=position,
                            scores={str(v): grades[v] for v in range(-2,3)},
                            complete_triples=len(complete), all_routes=panel_score(None),
                            direct=panel_score(0), refined=panel_score(1),
                            direction_agreement=agreement(lambda x: (x > 0)-(x < 0)),
                            magnitude_agreement=agreement(abs), exact_agreement=agreement(lambda x: x),
                            review_form=n < .9*96 or max(magnitudes) > .9*n)
    result["instruction_checks"] = checks
    result["review_form"] = min(checks.values()) < 10 or any(result[k]["review_form"] for k in ("story","wording"))
    return result


def score(path):
    from reader_return import preserve
    from reader_score import allocation
    raw = path.read_bytes()
    edition, rows = read_return(raw)
    if not any(use == "Yes" for use, _ in rows.values()):
        raise ValueError("No eligible returns")
    original, _ = read_return((PAPER/"Story Pilot.xlsx").read_bytes())
    if edition != original:
        raise ValueError("Different packet set")
    folder = PAPER/"returns"/sha256(raw).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    preserve(folder/"return.xlsx", raw)
    key = allocation(edition, PAPER)
    assert key["protocol"] == digest(PLAN) and key["draft_file"] == digest(ROOT/"pilot.npz")
    report = json.dumps(summarize(rows, key), indent=2) + "\n"
    preserve(folder/"summary.json", report.encode())
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--issue", action="store_true")
    mode.add_argument("--score-frozen", type=Path, help="After verified transcription and withdrawal closure")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if args.issue:
        issue()
    else:
        score(args.score_frozen)
