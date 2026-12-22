"""Make blank forms or score PDF or CSV returns for routing-v1. Requires PyMuPDF."""
import argparse
from collections import Counter
import csv
from itertools import combinations
import json
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist, mean, variance
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pymupdf as pdf


ROOT = Path(__file__).resolve().parents[1] / "results/tinystories/routing-v1"
OUT = ROOT / "human-review"
READERS = ("reader-1", "reader-2", "reader-3")
CHOICES = ("", "A", "B", "Tie", "Skip")
INK, TEAL, MUTED = (.08, .16, .23), (.0, .38, .36), (.27, .34, .40)
PALE, LINE = (.93, .97, .96), (.77, .84, .84)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def held_out():
    rows = {}
    for model in ("entropy", "random8"):
        rows[model] = {(p["seed"], p["index"]): p for w in range(2)
                       for p in read(ROOT/f"worker{w}/{model}-scored.json")[16*16:]}
    a, b = rows["entropy"], rows["random8"]
    assert a.keys() == b.keys() and len(a) == 1536
    return rows


def packets(rows):
    """Verify the frozen sample, orientations and keys against actual held-out rows."""
    a, b = rows["entropy"], rows["random8"]
    differing = [k for k in a if a[k]["text"] != b[k]["text"]]
    assert len(differing) == 741
    sample = np.random.default_rng(20261222).choice(len(differing), 48, replace=False)
    expected = {differing[i] for i in sample}
    for reader in READERS:
        pairs = read(ROOT/f"reader-pilot/{reader}.json")
        keys = read(ROOT/f"reader-keys/{reader}.json")
        seen = set()
        for i, (pair, key) in enumerate(zip(pairs, keys, strict=True)):
            assert pair.keys() == {"id", "A", "B"} and pair["id"] == key["id"] == i
            assert {key[s]["model"] for s in "AB"} == rows.keys()
            k = (key["A"]["seed"], key["A"]["index"])
            for s in "AB":
                assert k == (key[s]["seed"], key[s]["index"])
                assert pair[s] == rows[key[s]["model"]][k]["text"]
            seen.add(k)
        assert len(pairs) == 48 and seen == expected
        yield reader, pairs, keys


def line(page, y, text, size=12, x=48, color=INK, font="helv"):
    assert x + pdf.get_text_length(text, fontname=font, fontsize=size) <= 555
    page.insert_text((x, y), text, fontsize=size, fontname=font, color=color)


def paragraph(page, top, bottom, text, size=12, font="helv", x=48):
    spare = page.insert_textbox((x, top, 547, bottom), text, fontsize=size, fontname=font,
                                lineheight=1.30, color=INK)
    if spare < 0:
        raise ValueError(f"Text overflow on page {page.number+1}: {spare}")


def sheet(doc, label, footer):
    page = doc.new_page(width=595, height=842)
    page.draw_rect((0, 0, 595, 8), fill=TEAL, color=None)
    line(page, 45, "SHORT STORIES     /     CONTINUITY STUDY", 10, color=TEAL, font="hebo")
    line(page, 45, label, 10, x=425, color=MUTED, font="hebo")
    for y in (60, 787):
        page.draw_line((48, y), (547, y), color=LINE)
    line(page, 810, footer, 10, color=MUTED)
    return page


def guide(doc, reader=None):
    if reader:
        page = sheet(doc, reader.upper(), "Reader instructions     /     Keep your answers private.")
        title = "Which story is easier to follow?"
        items = [
            ("Read both versions on each page",
             "You will see 48 pairs of computer-generated excerpts. Read each version as written. "
             "Some passages may contain upsetting events. You can skip any pair, take breaks or stop at any time."),
            ("Track people, objects and events",
             "Who is acting or speaking? Who owns each object? Does the next action follow from what happened before? "
             "Judge grammar or repeated words only when they change the meaning or make events harder to follow."),
            ("Choose A, B or Tie",
             "Choose the version with clearer continuity. Choose Tie if neither is clearly better, even when both are poor. "
             "Ignore a sentence cut short at the end. Length, writing style and a happy ending carry no extra credit."),
            ("An example outside the study",
             'Mia hands her kite to Ben. If Ben then flies it, the event follows. If Mia suddenly flies it while Ben still '
             'holds it, the story needs an explanation. A change of name alone need not matter if it stays consistent.'),
            ("Record one choice per page",
             "Use the choice field or write your answer in the box on paper. Choose Skip if you prefer to omit a pair. "
             "A brief note is optional. Work alone, without AI tools or discussion. The order of versions varies."),
            ("Save and return your copy",
             "Save a local copy in a PDF reader that supports forms. Reopen it after the first answer to check it saved. "
             "Return just your packet privately to the coordinator. Leave out names and other identifying details."),
        ]
    else:
        page = sheet(doc, "COORDINATOR", "Study administration     /     Keep this guide separate from reader packets.")
        title = "How to run the reader pilot"
        items = [
            ("01    Before inviting anyone",
             "Check applicable ethics requirements. Document consent, eligibility, compensation, data handling and "
             "withdrawal terms separately. Explain that generated passages may contain upsetting material. This guide is not a consent form."),
            ("02    Assign one packet to each of three independent readers",
             "Give each person only their numbered PDF. Keep assignments, private keys, machine scores and other "
             "responses separate. Each packet contains the same 48 pairs in a different order, with randomized A and B labels."),
            ("03    Collect independently",
             "Use the same instructions for everyone. Ask readers to save their own copy and return it privately. "
             "Allow skips and breaks. Keep originals unchanged in a restricted folder. Record any deviations."),
            ("04    Match by packet and item",
             "Use the private key for that reader. Printed pair 01 maps to ID 0. Align readers by seed and row after "
             "decoding A and B. Score entropy as 1, random as 0 and Tie as 0.5. Blank and Skip are missing."),
            ("05    Report the pilot",
             "Count missing responses, ties, unanimous choices, opposing votes and pairwise agreement. Average three "
             "ratings per pair. With complete data, weight the mean by 741/1536 and add 0.5 x 795/1536 for identical texts."),
            ("06    Keep the claim narrow",
             "This pilot compares entropy with random allocation on the edited model. Use disagreement and ties to plan "
             "a new study. A learned selector needs fresh pairs. Keep machine preferences separate from reader ratings."),
        ]
    line(page, 110, title, 27, font="hebo")
    for i, (heading, body) in enumerate(items):
        y = 158 + i*103
        line(page, y, heading, 14, color=TEAL, font="hebo")
        paragraph(page, y+9, y+85, body)


def form(page, name, rect, choices=None):
    field = pdf.Widget()
    field.field_name = name
    field.rect = pdf.Rect(rect)
    field.fill_color, field.border_color = (1, 1, 1), TEAL
    field.border_width, field.text_fontsize = 1, 12
    if choices:
        field.field_type = pdf.PDF_WIDGET_TYPE_COMBOBOX
        field.choice_values = choices
    else:
        field.field_type = pdf.PDF_WIDGET_TYPE_TEXT
        field.text_maxlen = 44
    field.field_value = ""
    page.add_widget(field)


def build():
    OUT.mkdir(exist_ok=True)
    with pdf.open() as doc:
        guide(doc)
        doc.save(OUT/"coordinator.pdf", deflate=True)
    for reader, pairs, _ in packets(held_out()):
        with pdf.open() as doc:
            guide(doc, reader)
            for p in pairs:
                i = p["id"]
                page = sheet(doc, reader.upper(), f"Pair {i+1:02d} of 48     /     Read independently. Ignore a cut-off ending.")
                line(page, 100, f"Pair {i+1:02d}", 23, font="hebo")
                line(page, 99, "Which version tracks the events more consistently?", 13, x=168)
                for s, top in zip("AB", (127, 400)):
                    page.draw_rect((48, top, 547, top+28), color=None, fill=PALE)
                    line(page, top+19, f"VERSION   {s}", 11, x=60, font="hebo", color=TEAL)
                    paragraph(page, top+39, top+265, p[s].strip(), 13, "tiro")
                line(page, 700, "A   /   B   /   Tie   /   Skip", 11, color=TEAL, font="hebo")
                line(page, 700, "Optional note", 11, x=214, color=TEAL, font="hebo")
                form(page, f"{reader}-{i}", (48, 712, 192, 749), CHOICES)
                form(page, f"note-{i}", (214, 712, 547, 749))
            doc.save(OUT/f"{reader}.pdf", deflate=True, garbage=3)
    with ZipFile(OUT/"human-review.zip", "w", ZIP_DEFLATED) as bundle:
        for name in ("coordinator", *READERS):
            bundle.write(OUT/f"{name}.pdf", f"{name}.pdf")
    print(OUT)


def responses(path):
    """Index choices by packet and one-based printed pair number."""
    answers = {}
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            lines = csv.reader(stream, strict=True)
            if next(lines, None) != ["reader", "pair", "choice"]:
                raise ValueError("Expected CSV header reader,pair,choice")
            for reader, number, value in lines:
                pair = int(number)
                if reader not in READERS or not 1 <= pair <= 48 or (reader, pair) in answers:
                    raise ValueError(f"Invalid or duplicate packet item {reader} {number}")
                answers[reader, pair] = value
        return answers
    for reader in READERS:
        with pdf.open(path/f"{reader}.pdf") as doc:
            if len(doc) != 49:
                raise ValueError(f"Unexpected page count for {reader}")
            for i in range(48):
                page = doc[i+1]
                value, = [w.field_value or "" for w in page.widgets() if w.field_name == f"{reader}-{i}"]
                answers[reader, i+1] = value
    return answers


def tally(groups):
    counts = Counter(x for group in groups for x in group)
    return dict(pairs=len(groups), wins=counts[1], ties=counts[.5], losses=counts[0],
                score=mean(map(mean, groups)))


def analyze(votes, rows):
    """Keep the three votes together. Inference conditions on these readers and this run."""
    groups = list(votes.values())
    pair_scores = list(map(mean, groups))
    var = variance(pair_scores)
    z = NormalDist().inv_cdf
    half_width = z(.975) * sqrt(var * (1/len(groups) - 1/741))
    estimate = mean(pair_scores)
    interval = [estimate - half_width, estimate + half_width]
    def overall(x):
        return (795*.5 + 741*x)/1536

    # Exploratory reorientation of the same votes by which policy refined the draft.
    refined = {"entropy": [], "random8": []}
    for k, marks in votes.items():
        a, b = rows["entropy"][k], rows["random8"][k]
        assert {a["refined"], b["refined"]} == {0, 1}
        if a["refined"]:
            refined["entropy"].append(marks)
        else:
            refined["random8"].append([1-x for x in marks])

    # Planning scenarios for a new population, with three ratings per differing pair.
    sizes = {}
    for delta in (.03, .05, .075):
        n = (z(.975) + z(.80))**2 * var / delta**2
        sizes[str(delta)] = dict(independent=ceil(n), panels_of_16=ceil(n*(1+15*.02)/16))
    return dict(entropy=tally(groups), interval95=interval, overall=overall(estimate),
                overall_interval95=list(map(overall, interval)), pair_variance=var,
                pair_counts_by_half_points=Counter(int(2*sum(v)) for v in groups),
                refined=tally(refined["entropy"] + refined["random8"]),
                refined_by_policy={k: tally(v) for k, v in refined.items()}, planning=sizes)


def score(path):
    answers, rows = responses(path), held_out()
    votes, counts = {}, Counter()
    for reader, _, keys in packets(rows):
        for i, key in enumerate(keys, 1):
            value = answers.get((reader, i), "")
            if value not in CHOICES:
                raise ValueError(f"Invalid response on {reader} pair {i}")
            counts[value or "blank"] += 1
            if value in ("Skip", ""):
                continue
            k = (key["A"]["seed"], key["A"]["index"])
            mark = .5 if value == "Tie" else int(key[value]["model"] == "entropy")
            votes.setdefault(k, []).append(mark)
    full = [v for v in votes.values() if len(v) == 3]
    result = dict(responses=counts, complete_pairs=len(full))
    if full:
        result.update(unanimous=sum(len(set(v)) == 1 for v in full),
                      opposing_votes=sum(0 in v and 1 in v for v in full),
                      agreement=mean(a == b for v in full for a, b in combinations(v, 2)))
    if len(full) == 48:
        result.update(analyze(votes, rows))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path, help="Folder of returned PDFs or reader,pair,choice CSV")
    args = parser.parse_args()
    if args.score:
        print(json.dumps(score(args.score), indent=2, sort_keys=True))
    else:
        build()
