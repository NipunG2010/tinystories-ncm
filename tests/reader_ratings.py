"""Issue one private, single-sheet workbook for the isolated continuity pilot."""
from collections import Counter
from hashlib import file_digest, sha256
import json
import secrets
from zipfile import ZipFile

from openpyxl import load_workbook
import xlsxwriter

from reader_print import ARCHIVES, ROOT, INK, TEAL, PALE, WHITE, seal, stimuli, style


OUT = ROOT / "ratings-pilot"
PAGES = 4
ITEMS = 3
ROWS = 5 + ITEMS * 3


def pool():
    # The earlier sample was drawn before seeing reader votes. Exclude those
    # drafts and both of their displayed texts without opening any ballots.
    old = stimuli()
    seen = {text for pair in old.values() for text in pair}
    cells = {(w, g): [] for w in range(2) for g in range(2)}
    for worker, digest in enumerate(ARCHIVES):
        with (ROOT / f"worker{worker}.zip").open("rb") as stream:
            assert file_digest(stream, "sha256").hexdigest() == digest
            with ZipFile(stream) as z:
                arms = [json.loads(z.read(name + ".json"))["rows"][80*16:]
                        for name in ("gain12_8", "random12_8", "direct", "mean12")]
        assert all(len(rows) == 10240 for rows in arms)
        for i, rows in enumerate(zip(*arms, strict=True)):
            assert len({(r["seed"], r["index"]) for r in rows}) == 1
            if (worker, i) in old or rows[0]["refined"] == rows[1]["refined"]:
                continue
            texts = [" ".join(r["text"].split()) for r in rows]
            if texts[0] == texts[1] or not all(texts) or seen.intersection(texts):
                continue
            group = int(rows[1]["refined"])
            assert texts[group] == texts[3] and texts[1-group] == texts[2]
            cells[worker, group].append((worker, i, group, texts[:2]))
    return cells


def assign(cells):
    rng = secrets.SystemRandom()
    for cell in cells.values():
        rng.shuffle(cell)
    used_batches, used_texts = set(), set()
    packets = {}
    for panel in range(6):
        order = [(w, g) for w, g in cells for _ in range(3)]
        rng.shuffle(order)
        # One reader gets three refined and three direct texts per group.
        # Swap readers for the other version of each draft.
        policies = {g: rng.sample([0, 1] * 3, 6) for g in (0, 1)}
        pair = [[], []]
        for cell in order:
            while True:
                w, i, g, texts = cells[cell].pop()
                if (w, i // 16) not in used_batches and not used_texts.intersection(texts):
                    break
            used_batches.add((w, i // 16))
            used_texts.update(texts)
            first = policies[g].pop()
            for packet, arm in zip(pair, (first, 1-first)):
                packet.append((w, i, g, arm, texts[arm]))
        for packet in pair:
            assert Counter((g, a) for _, _, g, a, _ in packet) == {
                (g, a): 3 for g in range(2) for a in range(2)}
            packets[f"C{len(packets)+1:02}"] = packet
    assert len(used_batches) == 72 and len(used_texts) == 144
    return packets


def workbook(path, edition, packets):
    with xlsxwriter.Workbook(path) as book:
        ws = book.add_worksheet("Continuity")
        ws.hide_gridlines(2)
        ws.set_paper(9)
        ws.set_margins(.4, .4, .42, .42)
        ws.set_print_scale(95)
        ws.center_horizontally()
        ws.set_column_pixels(0, 0, 610)
        ws.set_column_pixels(1, 1, 85)
        title = style(book, 12, WHITE, bold=True, fill=INK, indent=1)
        note = style(book, 10.5)
        tag = style(book, 11, TEAL, bold=True, fill=PALE, indent=1)
        story = style(book, 12, font_name="Times New Roman", text_wrap=True)
        line = style(book, 11, bold=True, align="center", bottom=1, border_color=TEAL)
        box = style(book, 12, bold=True, align="center", border=1, border_color=TEAL)
        breaks = []
        row = 0
        for code, packet in packets.items():
            for page in range(PAGES):
                if row:
                    breaks.append(row)
                for height, text, fmt in [
                    (28, f"STORY CONTINUITY     /     {code}      /      {page+1} of 4                          Set {edition}", title),
                    (22, "How easy is it to follow who does what, which objects they use and how events fit together?", note),
                    (18, "Rate each story on its own. Ignore an unfinished ending. Mark one score or Skip. Leave off your name.", note),
                    (18, "1  Very hard          2  Hard          3  Mixed          4  Easy          5  Very easy", tag),
                    (20, "Work alone without AI. Generated stories may be upsetting. You can skip, pause or stop at any time.", note),
                ]:
                    ws.set_row(row, height)
                    ws.merge_range(row, 0, row, 1, text, fmt)
                    row += 1
                for i in range(page * ITEMS, (page+1) * ITEMS):
                    ws.set_row(row, 20)
                    ws.merge_range(row, 0, row, 1, f"{code}      /      Story {i+1:02}", tag)
                    ws.set_row(row+1, 156)
                    ws.merge_range(row+1, 0, row+1, 1, "", story)
                    ws.write_string(row+1, 0, packet[i][-1], story)
                    ws.set_row(row+2, 27)
                    ws.write(row+2, 0, "Circle one         1          2          3          4          5          Skip         or enter at right", line)
                    ws.write_blank(row+2, 1, None, box)
                    ws.data_validation(row+2, 1, row+2, 1,
                                       {"validate": "list", "source": ["1", "2", "3", "4", "5", "Skip"]})
                    row += 3
        ws.set_h_pagebreaks(breaks)
        ws.print_area(0, 0, row-1, 1)


def build():
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    if OUT.exists():
        raise FileExistsError("Keep the issued packet set and its private assignment together")
    packets = assign(pool())
    data = json.dumps(packets, sort_keys=True).encode()
    edition = sha256(data).hexdigest()[:10].upper()
    key = seal(data)
    OUT.mkdir()
    (OUT / "allocation.dpapi").write_bytes(key)
    path = OUT / "ContinuityPilot.xlsx"
    workbook(path, edition, packets)
    book = load_workbook(path)
    ws, = book.worksheets
    assert [br.id for br in ws.row_breaks.brk] == list(range(ROWS, 48 * ROWS, ROWS))
    assert len(ws.data_validations.dataValidation) == 144
    for j, (code, packet) in enumerate(packets.items()):
        for i, item in enumerate(packet):
            page = (j * PAGES + i // ITEMS) * ROWS
            assert code in ws.cell(page+1, 1).value and edition in ws.cell(page+1, 1).value
            row = page + 6 + 3 * (i % ITEMS)
            assert ws.cell(row+1, 1).value == item[-1] and ws.cell(row+2, 2).value is None
    book.close()
    print(edition, "12 packets, 72 unique drafts, 144 isolated excerpts, 47 page breaks", path)


if __name__ == "__main__":
    build()
