"""Check a readers-v1 response CSV without opening the allocation. Requires openpyxl."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path

from openpyxl import load_workbook


PAPER = Path(__file__).resolve().parents[1] / "results/tinystories/readers-v1/paper"
HEADER = ["Packet", "PDF pages", "Use", *[f"{n:02}" for n in range(1, 17)]]


def validate(data, sheet):
    """Match by printed codes and item numbers. Page ranges are display metadata."""
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, None) != HEADER or [cell.value for cell in sheet[5][:19]] != HEADER:
        raise ValueError("Unexpected packet, use or item columns")
    rows, mismatches = {}, []
    for row in reader:
        if len(row) != len(HEADER):
            raise ValueError(f"Wrong number of fields at line {reader.line_num}")
        code, pages, use, *votes = row
        if code in rows or use not in ("Yes", "Void", ""):
            raise ValueError(f"Duplicate code or invalid Use at line {reader.line_num}")
        if any(v not in ("A", "B", "Tie", "Skip", "") for v in votes):
            raise ValueError(f"Invalid choice at line {reader.line_num}")
        if use != "Yes" and any(votes):
            raise ValueError(f"Votes without Yes at line {reader.line_num}")
        rows[code] = (pages, use, votes)
    expected = [f"R{i:03}" for i in range(1, 106)]
    if set(rows) != set(expected):
        raise ValueError("Expected one row per printed code R001 through R105")
    for i, code in enumerate(expected):
        pages, use, votes = rows[code]
        original = [cell.value for cell in sheet[6+i][:19]]
        if original != [code, f"{8*i+1}–{8*i+8}", *([None]*17)]:
            raise ValueError("Use the original, blank coordinator workbook")
        if pages != original[1]:
            mismatches.append(code)
    return rows, mismatches


def preserve(path, data):
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(data)
    if path.read_bytes() != data:
        raise ValueError(f"Existing file differs from input at {path}")


def intake(path):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    book = load_workbook(PAPER / "StoryStudy.xlsx")
    sheet = book["Responses"]
    edition = sheet["A1"].value.split()[-1]
    if any(s["A1"].value.split()[-1] != edition for s in book):
        raise ValueError("Inconsistent workbook set IDs")
    rows, mismatches = validate(raw, sheet)
    out = PAPER / "returns" / digest
    out.mkdir(exist_ok=True, parents=True)
    preserve(out / "x.csv", raw)
    report = dict(source_sha256=digest, template_set=edition, csv_contains_set_id=False,
                  page_mismatches=mismatches, use=Counter(r[1] for r in rows.values()),
                  choices=Counter(v for _, use, votes in rows.values() if use == "Yes" for v in votes))
    for i in range(6, 111):
        _, use, votes = rows[sheet.cell(i, 1).value]
        for j, mark in enumerate([use, *votes], 3):
            sheet.cell(i, j).value = mark or None
    book.active = sheet
    review = out / "StoryStudy.review.xlsx"
    if not review.exists():
        with review.open("xb") as stream:
            book.save(stream)
    saved = load_workbook(review)
    for i, row in enumerate(saved["Responses"].iter_rows(min_row=6, max_row=110, values_only=True)):
        if row != tuple(c.value for c in sheet[i+6]):
            raise ValueError(f"Review copy differs at row {i+6}. Original CSV preserved.")
    if list(saved["Packets"].values) != list(book["Packets"].values):
        raise ValueError("Printed comparisons changed")
    preserve(out / "intake.json", (json.dumps(report, indent=2) + "\n").encode())
    print(f"Template {edition}. CSV has no set identifier. Check packet provenance separately.")
    print(len(mismatches), "page references corrected in review copy", dict(report["choices"]))
    print(review)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    intake(parser.parse_args().csv)
