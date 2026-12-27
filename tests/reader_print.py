"""Build the private readers-v1 Excel study once on the coordinator's Windows account."""
import hashlib
import json
from pathlib import Path
import secrets
import subprocess
from zipfile import ZipFile

import numpy as np
import xlsxwriter

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results/tinystories/readers-v1"
OUT = ROOT / "paper"
ARCHIVES = (
    "0905078ffd916ed1667a30b002244b3dd88f242c2e38ca93d6c9aa0bfccc0b04",
    "b1aaca93f1c078443708cb83f01ee6dfdf867c0b219909bf51585e4c1e39e3f1",
)
INK, TEAL, MID = "#173343", "#086660", "#435965"
PALE, LIGHT, WHITE = "#E0F1ED", "#F1F5F7", "#FFFFFF"


def stimuli():
    """Read only the two audited arms. Index by device and post-calibration offset."""
    from check_readers import sample, t
    study = t.reader_plan()
    start = study.calibration * t.BATCH
    report = json.loads((ROOT / "analysis.json").read_bytes())
    if not report["matched_and_sufficient"]:
        raise ValueError("Preparation audit did not pass")
    pairs = {}
    for worker, digest in enumerate(ARCHIVES):
        path = ROOT / f"worker{worker}.zip"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Archive differs from the audited input")
            with ZipFile(stream) as archive:
                left, right = [json.loads(archive.read(name + ".json"))["rows"][start:]
                               for name in ("gain12_8", "random12_8")]
        for arm in (left, right):
            assert [(p["seed"], p["index"]) for p in arm] == [
                (s, i) for s in study.seeds(worker)[study.calibration:] for i in range(t.BATCH)]
        different = np.array([a["text"].strip() != b["text"].strip()
                              for a, b in zip(left, right, strict=True)]).reshape(study.test, t.BATCH)
        candidates, chosen = sample(worker, different)
        assert (candidates, int(different.sum())) == [(303, 5062), (325, 5170)][worker]
        assert chosen is not None and len(set(chosen // t.BATCH)) == 280
        for i in chosen:
            texts = tuple(" ".join(arm[i]["text"].split()) for arm in (left, right))
            assert all(texts) and texts[0] != texts[1]
            pairs[worker, int(i)] = texts
    return pairs


def assign(pairs):
    rng = secrets.SystemRandom()
    by_worker = [[key for key in pairs if key[0] == w] for w in range(2)]
    packets = {}
    for panel in range(35):
        keys = [key for pool in by_worker for key in pool[8*panel:8*panel+8]]
        assert len(set(keys)) == 16
        for reader in range(3):
            order = rng.sample(keys, 16)
            sides = rng.sample(list("AB" * 8), 16)
            packets[f"R{3*panel + reader + 1:03}"] = [
                [worker, offset, side] for (worker, offset), side in zip(order, sides, strict=True)]
    return packets


def seal(data):
    """Use Windows DPAPI. No plaintext key on disk or in process arguments."""
    script = """
    $ErrorActionPreference = 'Stop'
    Add-Type -AssemblyName System.Security
    $plain = [Text.Encoding]::UTF8.GetBytes([Console]::In.ReadToEnd())
    $blob = [Security.Cryptography.ProtectedData]::Protect($plain,$null,'CurrentUser')
    $check = [Security.Cryptography.ProtectedData]::Unprotect($blob,$null,'CurrentUser')
    if (-not [Collections.StructuralComparisons]::StructuralEqualityComparer.Equals($plain,$check)) {
        throw 'Failed to verify encrypted allocation'
    }
    [Console]::OpenStandardOutput().Write($blob,0,$blob.Length)
    """
    return subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                          input=data, stdout=subprocess.PIPE, check=True).stdout


def style(book, size=11, color=INK, *, bold=False, fill=None, align="left", **extra):
    props = dict(font_name="Calibri", font_size=size, font_color=color, bold=bold,
                 align=align, valign="vcenter")
    props.update(extra)
    if fill:
        props["bg_color"] = fill
    return book.add_format(props)


def guide(book, edition):
    ws = book.add_worksheet("Guide")
    ws.hide_gridlines(2)
    ws.set_tab_color(INK)
    ws.set_column_pixels(0, 0, 705)
    ws.set_paper(9)
    ws.fit_to_pages(1, 1)
    ws.center_horizontally()
    ws.set_margins(.4, .4, .45, .45)
    label = style(book, 11, WHITE, bold=True, fill=TEAL, indent=1)
    head = style(book, 13, TEAL, bold=True, fill=PALE, indent=1)
    body = style(book, 11.5, indent=1, text_wrap=True)
    title = style(book, 23, WHITE, bold=True, fill=INK, indent=1)
    ws.set_row(0, 26)
    ws.write(0, 0, f"PRIVATE     /     PAPER STUDY                                     SET   {edition}", label)
    ws.set_row(1, 47)
    ws.write(1, 0, "Story continuity   /   Coordinator guide", title)
    sections = [
        ("01     Before handing anything out",
         "Confirm ethics requirements, consent, withdrawal and data handling first. See READER_STUDY.md for the script and rules. Use new adult readers comfortable with English. Keep consent records separate. No names in this file or on the packets."),
        ("02     Print only the Packets sheet or the matching PDF",
         "Use A4 portrait, double-sided, flip on the long edge. Keep the saved Excel scale or use actual size for the PDF. Test pages 1–8 first. Each code gets 8 pages on 4 sheets. Print each code once, in order. The full set has 105 packets, 840 pages and 420 sheets."),
        ("03     Give one packet to each person",
         "Hand out R001, R002, R003, then continue in order. Every three people cover the same 16 comparisons in different orders. Never reuse a packet. Do not show anyone this workbook or let readers see each other’s answers."),
        ("04     Read the same instructions to everyone",
         "Use the script in the protocol. Let readers work alone, pause, skip or stop. Keep your distance while they choose. Do not point out differences or suggest answers. Accept packets face down and keep all eight pages together."),
        ("05     Record one returned packet per row on Responses",
         "Match the printed code. Set Use to Yes for an eligible, consented return. Use Void for invalid or withdrawn packets and clear their votes. Leave unissued rows empty. Enter A, B, Tie or Skip under the printed pair number. Leave missing or unclear marks blank."),
        ("06     Check and save privately",
         "Check every entry against the paper a second time. Resolve highlighted errors. A blank is different from a Tie. Save a local .xlsx copy with all tabs intact. Return only that copy for analysis. Keep the originals secure until the agreed deletion date."),
    ]
    for i, (heading, text) in enumerate(sections):
        ws.set_row(2+i*2, 28)
        ws.write(2+i*2, 0, heading, head)
        ws.set_row(3+i*2, 72)
        ws.write(3+i*2, 0, text, body)
    ws.set_row(14, 28)
    ws.write(14, 0, "This file contains no scoring key. Keep it off shared drives and public repositories.", label)
    ws.print_area("A1:A15")
    ws.protect()


def responses(book, packets, edition):
    ws = book.add_worksheet("Responses")
    ws.set_tab_color(TEAL)
    ws.hide_gridlines(2)
    ws.set_zoom(85)
    ws.freeze_panes(5, 3)
    ws.set_column_pixels(0, 0, 79)
    ws.set_column_pixels(1, 1, 97)
    ws.set_column_pixels(2, 2, 73)
    ws.set_column_pixels(3, 18, 54)
    ws.set_column_pixels(19, 19, 66)
    ws.set_column_pixels(20, 20, 130)
    ws.set_row(0, 37)
    ws.merge_range("A1:U1", f"Reader responses      /      {edition}",
                   style(book, 19, WHITE, fill=INK, bold=True, indent=1))
    ws.set_row(1, 25)
    ws.merge_range("A2:U2", "Enter one packet per row.    Yes = eligible return      Void = excluded, clear votes      A / B / Tie / Skip = marked choice      Blank = missing or unclear",
                   style(book, 12, TEAL, fill=PALE, bold=True, indent=1))
    ws.set_row(2, 25)
    stat = style(book, 12, WHITE, fill=TEAL, bold=True, align="center")
    for start, stop, label, formula in (
        (0, 5, "Eligible returns", 'COUNTIF(C6:C110,"Yes")'),
        (6, 10, "Marked choices", 'SUMIF(C6:C110,"Yes",T6:T110)'),
        (11, 15, "Explicit skips", 'COUNTIF(D6:S110,"Skip")'),
        (16, 20, "Rows to check", 'COUNTIF(U6:U110,"Check*")'),
    ):
        ws.merge_range(2, start, 2, stop, "", stat)
        ws.write_formula(2, start, f'="{label}    "&{formula}', stat, label + "    0")
    ws.set_row(3, 6)
    ws.set_row(4, 28)
    headers = [style(book, 11, WHITE, bold=True, fill=c, align="center") for c in (INK, MID)]
    for col, txt in enumerate(["Packet", "PDF pages", "Use"] + [f"{n:02}" for n in range(1, 17)]
                              + ["Filled", "Review"]):
        ws.write(4, col, txt, headers[((col - 3) // 2) % 2 if 3 <= col <= 18 else 0])
    edges = dict(bottom=1, bottom_color="#D7E2E6", right=1, right_color="#D7E2E6")
    fixed = [style(book, 11, TEAL, bold=True, fill=c, align="center", **edges)
             for c in (LIGHT, PALE)]
    inputs = [style(book, 12, "#164E90", bold=True, fill=c, align="center", locked=False, **edges)
              for c in (WHITE, "#F1F7FF", "#FFF4D9")]
    for i, packet in enumerate(packets):
        r = i + 5
        row = r + 1
        fmt = fixed[(i // 3) % 2]
        ws.set_row(r, 24)
        ws.write(r, 0, packet, fmt)
        ws.write(r, 1, f"{8*i+1}–{8*i+8}", fmt)
        ws.write_blank(r, 2, None, inputs[2])
        for col in range(16):
            ws.write_blank(r, 3+col, None, inputs[(col // 2) % 2])
        votes = f"D{row}:S{row}"
        count = f"T{row}"
        use = f"C{row}"
        ws.write_formula(r, 19, f"=COUNTA({votes})", fmt, 0)
        valid = "+".join(f'COUNTIF({votes},"{c}")' for c in ("A", "B", "Tie", "Skip"))
        formula = (f'=IF({use}="Yes",IF({count}<>({valid}),"Check vote",'
                   f'IF({count}=16,"Entered",(16-{count})&" blank")),'
                   f'IF({count}>0,"Check use",IF({use}="Void","Void",IF({use}="","","Check use"))))')
        ws.write_formula(r, 20, formula, fmt, "")
    for cells, options in [("C6:C110", ["Yes", "Void"]), ("D6:S110", ["A", "B", "Tie", "Skip"])]:
        ws.data_validation(cells, {"validate": "list", "source": options, "error_type": "stop",
                                   "error_title": "Check the mark",
                                   "error_message": "Choose from the list or leave the cell blank."})
    alert = style(book, color="#902918", fill="#FFDFD9", bold=True)
    ws.conditional_format("U6:U110", {"type": "text", "criteria": "begins with",
                                      "value": "Check", "format": alert})
    ws.protect("", {"select_locked_cells": False})
    ws.set_selection("C6")
    ws.set_landscape()
    ws.set_paper(9)
    ws.fit_to_pages(1, 0)
    ws.repeat_rows(0, 4)


def print_pages(book, packets, pairs, edition):
    ws = book.add_worksheet("Packets")
    ws.hide_gridlines(2)
    ws.set_tab_color("#D49236")
    ws.set_column_pixels(0, 0, 336)
    ws.set_column_pixels(1, 1, 18)
    ws.set_column_pixels(2, 2, 336)
    ws.set_paper(9)
    ws.set_margins(.39, .39, .47, .47)
    ws.center_horizontally()
    ws.center_vertically()
    ws.set_print_scale(94)
    banner = style(book, 12, WHITE, bold=True, fill=INK, indent=1)
    code = style(book, 12, WHITE, bold=True, fill=INK, indent=1, align="right")
    prompt = style(book, 17, bold=True)
    helper = style(book, 10.5, MID)
    tag = style(book, 12, TEAL, fill=PALE, bold=True, indent=1)
    story = style(book, 12, font_name="Times New Roman", valign="top", text_wrap=True)
    choice = style(book, 12, bold=True, align="center", top=1, bottom=1, border_color="#92A9AB")
    foot = style(book, 10, MID, align="center")
    # Two complete comparisons per sheet side. Excel counts breaks before a zero-based row.
    breaks, row = [], 0
    for packet, items in packets.items():
        for page in range(8):
            if row:
                breaks.append(row)
            ws.set_row(row, 28)
            ws.write(row, 0, "STORY STUDY     /     " + edition, banner)
            ws.write_blank(row, 1, None, banner)
            ws.write(row, 2, f"Packet  {packet}       /       Page  {page+1} of 8", code)
            row += 1
            for height, text, fmt in [
                (30, "Which version is easier to follow?", prompt),
                (16, "Track who does what, who owns each object and how events fit together. Ignore a cut-off ending.", helper),
                (16, "Choose Tie if neither version is clearer, even if both are confusing. Work alone, without AI or discussion.", helper),
                (16, "Computer-generated stories may be upsetting. You can skip, pause or stop at any time. Please leave off your name.", helper),
            ]:
                ws.set_row(row, height)
                ws.merge_range(row, 0, row, 2, text, fmt)
                row += 1
            for j in (2*page, 2*page+1):
                worker, offset, side = items[j]
                texts = pairs[worker, offset]
                ws.set_row(row, 9)
                ws.set_row(row+1, 24)
                ws.set_row(row+2, 4)
                ws.set_row(row+3, 228)
                ws.set_row(row+4, 34)
                for k, letter in enumerate("AB"):
                    ws.write(row+1, 2*k, f"Pair  {j+1:02}       /       Version  {letter}", tag)
                    ws.write_string(row+3, 2*k, texts[int(letter != side)], story)
                line = f"Pair  {j+1:02}      ·      Circle one                 A                 B                 Tie                 Skip"
                ws.merge_range(row+4, 0, row+4, 2, line, choice)
                row += 5
            ws.set_row(row, 24)
            ws.merge_range(row, 0, row, 2, f"{packet}     /     {page+1} of 8        •        " +
                           ("Return all eight pages together." if page == 7 else "Keep all eight pages together."), foot)
            row += 1
    ws.set_h_pagebreaks(breaks)
    ws.print_area(0, 0, row-1, 2)
    ws.protect()


def build():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if OUT.exists():
        raise FileExistsError("A packet set already exists. Preserve its original allocation.")
    pairs = stimuli()
    packets = assign(pairs)
    key = json.dumps(dict(protocol=hashlib.sha256((REPO / "READER_STUDY.md").read_bytes()).hexdigest(),
                          archives=ARCHIVES, packets=packets), separators=(",", ":")).encode()
    edition = hashlib.sha256(key).hexdigest()[:10].upper()
    encrypted = seal(key)
    if len(encrypted) <= len(key):
        raise ValueError("Failed to seal packet assignments")
    OUT.mkdir()
    with (OUT / "allocation.dpapi").open("xb") as stream:
        stream.write(encrypted)
    with xlsxwriter.Workbook(OUT / "StoryStudy.xlsx", {"strings_to_urls": False,
                                                        "strings_to_formulas": False}) as book:
        book.set_properties({"title": "Story continuity", "author": "Reading study"})
        guide(book, edition)
        responses(book, packets, edition)
        print_pages(book, packets, pairs, edition)
    print(f"Set {edition}   {len(packets)} packets   {len(pairs)} pairs   {OUT}")


if __name__ == "__main__":
    build()
