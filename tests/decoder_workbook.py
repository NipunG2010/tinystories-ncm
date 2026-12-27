"""One private coordinator workbook. Only the 36 F tabs are for printing."""
from functools import lru_cache

from PIL import ImageFont
import xlsxwriter
from xlsxwriter.utility import xl_col_to_name

from decoder_pilot import MARKS, USES
from reader_print import INK, LIGHT, MID, PALE, TEAL, WHITE, style


CODES = [f"F{i:03}" for i in range(1, 361)]
TABS = {f"{CODES[i]}-{CODES[i+9]}": CODES[i:i+10] for i in range(0, len(CODES), 10)}
NAME = "Story Study - 360 readers.xlsx"
HEADERS = ["Packet", "Use", "Session"] + [
    f"{i:02} {axis}" for i in range(1, 11) for axis in ("Story", "Wording")]
FIRST, LAST = 5, 4+len(CODES)
ROWS = 16


def sheet(book, name, color):
    s = book.add_worksheet(name)
    s.set_tab_color(color)
    s.hide_gridlines(2)
    s.set_paper(9)
    s.set_margins(.36, .36, .4, .4)
    s.center_horizontally()
    return s


def guide(book, edition):
    s = sheet(book, "Guide", INK)
    s.set_column_pixels(0, 0, 805)
    s.fit_to_pages(1, 1)
    title = style(book, 21, WHITE, fill=INK, bold=True, indent=1)
    section = style(book, 12, TEAL, fill=PALE, bold=True, indent=1)
    body = style(book, 12, text_wrap=True, indent=1)
    flag = style(book, 12, "#794600", fill="#FFF1CB", bold=True, indent=1)
    s.set_row(0, 28)
    s.write(0, 0, "PRIVATE     /     COORDINATOR                                      SET     "+edition, section)
    s.set_row(1, 50)
    s.write(1, 0, "Reading study   /   360 participants", title)
    s.set_row(2, 31)
    s.write(2, 0, "Hold recruitment until the pilot, GPU audit and ethics steps below are complete.", flag)
    blocks = [
        ("01     Before recruitment",
         "Review the 12-reader pilot and GPU comparison under DECODER_STUDY.md. Confirm required ethics review, contact, consent, compensation, storage and withdrawal dates. Record a recruitment cutoff. Keep consent and names separate."),
        ("02     Print from the Index",
         "Open a packet tab from Index. Print the active sheet only. Use A4 portrait, duplex, long-edge flip and the saved scale. Preview pages 1–6 first. Each tab has ten packets, 60 pages. Keep each code together on three sheets. Never give readers the workbook."),
        ("03     Issue F001 through F360 once each",
         "Recruit new consenting adults comfortable with English. Exclude researchers and previous readers. Give one unused packet to each person in order. No replacements. Record the session number against each code. Explain how to withdraw by code."),
        ("04     Let readers work privately",
         "Use the first page for instructions. No hints, AI, discussion, time limits or watching answers. Allow ties, skips, breaks and stopping. Collect all six pages face down. Secure the originals and record any departures from the plan separately."),
        ("05     Transcribe twice from paper",
         "Use Entry first. A second person should use Verify independently, without seeing Entry. Match the F code and pair number. Mark Yes for eligible returns and enter the same session number for everyone in one sitting. Use Void with no answers for exclusions or withdrawals. Leave unissued rows empty."),
        ("06     Keep Story and Wording separate",
         "Enter A2 or B2 for much clearer, A1 or B1 for slightly clearer, T for no clear difference and S for an explicit skip. Leave unclear or missing marks blank. Do not turn blanks into ties. Record all ten pairs, including checks."),
        ("07     Reconcile on Review",
         "Check flagged cells against paper. Preserve genuine blanks. Close withdrawals, save a private .xlsx copy with every tab intact and return it for scoring. Do not export CSV or upload individual responses. This file contains no scoring key."),
    ]
    for j, (heading, text) in enumerate(blocks):
        r = 3+2*j
        s.set_row(r, 26)
        s.write(r, 0, heading, section)
        s.set_row(r+1, 82 if j == 4 else 68)
        s.write(r+1, 0, text, body)
    s.protect()


def index(book, edition):
    s = sheet(book, "Index", TEAL)
    s.set_column_pixels(0, 3, 166)
    s.set_column_pixels(4, 4, 202)
    s.freeze_panes(3, 0)
    s.fit_to_pages(1, 1)
    dark = style(book, 16, WHITE, fill=INK, bold=True, indent=1)
    label = style(book, 11, WHITE, fill=TEAL, bold=True, align="center")
    link = style(book, 12, "#145693", fill=PALE, bold=True, align="center", underline=1)
    s.set_row(0, 34)
    s.merge_range("A1:E1", "Print batches     /     "+edition, dark)
    s.set_row(1, 31)
    s.merge_range("A2:E2", "Open a range to print 10 packets. Local pages 1–6 are the first packet, 7–12 the second, and so on.",
                  style(book, 11, MID, fill=LIGHT, indent=1))
    s.set_row(2, 25)
    s.write_row(2, 0, ["Open packet tab", "Entry row range", "Eligible", "Void", "Check transcription"], label)
    for i, name in enumerate(TABS):
        r, start = i+3, FIRST+10*i
        s.set_row(r, 22)
        s.write_url(r, 0, f"internal:'{name}'!A1", link, name)
        s.write_url(r, 1, f"internal:Entry!B{start}", link, f"{start}–{start+9}")
        for col, (tab, letter, text) in enumerate([("Entry", "B", "Yes"), ("Entry", "B", "Void"),
                                                   ("Review", "B", "Check")], 2):
            s.write_formula(r, col, f'=COUNTIF({tab}!{letter}{start}:{letter}{start+9},"{text}")',
                            style(book, 11, fill=LIGHT if i % 2 else WHITE, align="center"), 0)
    s.set_row(39, 26)
    s.merge_range("A40:B40", "All 360 packets", label)
    for j, col in enumerate("CDE", 2):
        s.write_formula(39, j, f"=SUM({col}4:{col}39)", label, 0)
    s.protect()


def entries(book, edition):
    dark = style(book, 15, WHITE, fill=INK, bold=True, indent=1)
    label = [style(book, 11, WHITE, bold=True, fill=c, align="center", text_wrap=True)
             for c in (INK, TEAL)]
    body = style(book, 11, MID, fill=LIGHT, indent=1)
    border = dict(bottom=1, bottom_color="#CFDEE2", right=1, right_color="#CFDEE2")
    fixed = [style(book, 11, TEAL, bold=True, fill=c, align="center", **border) for c in (LIGHT, PALE)]
    inputs = [style(book, 12, "#144B87", bold=True, fill=c, align="center", locked=False, **border)
              for c in (WHITE, "#EBF4FF", "#FFF1CB")]
    alert = style(book, 11, "#892C16", fill="#FFDED6", bold=True)
    for name in ("Entry", "Verify", "Review"):
        review = name == "Review"
        s = sheet(book, name, MID if review else TEAL)
        s.freeze_panes(4, 3)
        s.set_zoom(85)
        s.set_column("A:C", 12)
        s.set_column("D:W", 11)
        s.set_row(0, 34)
        s.merge_range("A1:W1", f"{name}     /     Private responses     /     {edition}", dark)
        s.set_row(1, 24)
        hint = {"Entry": "Enter each paper once in packet order. Use Verify for the independent second pass.",
                "Verify": "Read the original papers independently. Do not refer to Entry or Review during this pass.",
                "Review": "Compare both passes after entry. Check means a mismatch or invalid record. Blank means both passes left the item empty."}
        s.merge_range("A2:W2", hint[name], body)
        s.set_row(2, 24)
        s.merge_range("A3:W3", "Yes = eligible     Void = excluded, clear responses     Session = sitting number     A2   A1   T   B1   B2   S     Leave unclear marks blank.", body)
        s.set_row(3, 36)
        for j, heading in enumerate(HEADERS):
            if review and j == 1:
                heading = "Status"
            s.write(3, j, heading.replace(" ", "\n"), label[((j-3)//2) % 2 if j >= 3 else 0])
        for i, code in enumerate(CODES):
            n = FIRST+i
            fmt = fixed[(i//3) % 2]
            s.set_row(n-1, 23)
            s.write(n-1, 0, code, fmt)
            if not review:
                for j in range(1, 23):
                    s.write_blank(n-1, j, None, inputs[2 if j < 3 else ((j-3)//2) % 2])
                continue
            for col in range(2, 23):
                cell = xl_col_to_name(col)+str(n)
                a, b = "Entry!"+cell, "Verify!"+cell
                valid = (f"AND(ISNUMBER({a}),{a}>=1,{a}<=360,INT({a})={a})" if col == 2 else
                         'OR('+','.join(f'EXACT({a},"{m}")' for m in MARKS)+')')
                formula = (f'=IFERROR(IF(AND(ISBLANK({a}),ISBLANK({b})),IF(Entry!B{n}="Yes","Blank",""),'
                           f'IF(AND(EXACT({a},{b}),{valid},TYPE({a})=TYPE({b})),"OK","Check")),"Check")')
                s.write_formula(n-1, col, formula, fmt, "")
            status = (f'=IFERROR(IF(OR(NOT(EXACT(Entry!B{n},Verify!B{n})),COUNTIF(C{n}:W{n},"Check")>0),"Check",'
                      f'IF(EXACT(Entry!B{n},"Yes"),IF(C{n}<>"OK","Check",IF(COUNTIF(D{n}:W{n},"Blank"),"Blanks","Matched")),'
                      f'IF(COUNTA(Entry!D{n}:W{n}),"Check",IF(EXACT(Entry!B{n},"Void"),"Void",'
                      f'IF(COUNTA(Entry!B{n}:C{n}),"Check",""))))),"Check")')
            s.write_formula(n-1, 1, status, fmt, "")
        if review:
            s.conditional_format(f"B5:W{LAST}", {"type": "cell", "criteria": "==", "value": '"Check"', "format": alert})
            s.autofilter(f"A4:W{LAST}")
            s.protect("", {"autofilter": True})
        else:
            for area, spec in [(f"B5:B{LAST}", dict(validate="list", source=USES)),
                               (f"C5:C{LAST}", dict(validate="integer", criteria="between", minimum=1, maximum=360)),
                               (f"D5:W{LAST}", dict(validate="list", source=MARKS))]:
                s.data_validation(area, dict(**spec, error_type="stop", error_title="Check the paper",
                                             error_message="Use a listed choice or session number. Leave unclear marks blank."))
            s.set_selection("B5")
            s.protect("", {"select_locked_cells": False})


@lru_cache(maxsize=16)
def font(size):
    return ImageFont.truetype("times.ttf", int(4*size), layout_engine=ImageFont.Layout.BASIC)


@lru_cache(maxsize=16384)
def width(word, size):
    return font(size).getlength(word)/4


def story_size(texts):
    # Leave slack for differences between Excel printer and screen font metrics.
    for size in (12.5, 12, 11.5, 11, 10.5, 10):
        longest = 0
        for story in texts:
            lines, used = 1, 0
            for word in story.split():
                w = width(word, size)
                if w > 238:
                    raise ValueError("Unbreakable word")
                if used+w > 238:
                    lines, used = lines+1, 0
                used += w+width(" ", size)
            longest = max(longest, lines)
        if longest*size*1.27 <= 255:
            return size
    raise ValueError("A story needs more room")


def print_tabs(book, edition, packets, pairs):
    dark = style(book, 12, WHITE, fill=INK, bold=True, indent=1)
    code_fmt = style(book, 12, WHITE, fill=INK, bold=True, indent=1, align="right")
    tag = style(book, 12, TEAL, fill=PALE, bold=True, indent=1)
    question = style(book, 21, bold=True, indent=1)
    body = style(book, 13, text_wrap=True, indent=1)
    small = style(book, 11.5, MID, align="center")
    line = style(book, 13, bold=True, align="center", bottom=1, bottom_color="#9DB9B7")
    story_formats = {}
    cover = [
        (54, question, "Which version is easier to follow?"),
        (91, body, "Read ten pairs of short stories on your own, without AI or discussion. The stories are computer-generated and may contain mistakes or upsetting material. Some pairs check the instructions. You may skip a question, take a break or stop at any time."),
        (32, tag, "01     Story"),
        (74, body, "Can you tell who did what, what belongs to whom and how events fit together? Ignore awkward wording unless it changes the meaning. Ignore an unfinished last sentence."),
        (32, tag, "02     Wording"),
        (65, body, "Which version reads more naturally? Consider missing or repeated words and awkward sentences. Your two answers can be different."),
        (32, tag, "Circle one code on each line"),
        (34, body, "A2   A is much clearer                           B2   B is much clearer"),
        (34, body, "A1   A is slightly clearer                         B1   B is slightly clearer"),
        (34, body, "T     No clear difference                        S     Skip this question"),
        (48, body, "Choose T when both are equally clear or equally confusing."),
        (75, body, "Use 2 if a version clears up an important event or character mix-up, or makes the wording much easier to read. Use 1 for a small improvement."),
        (31, tag, "Practice example"),
        (79, body, 'A    “Rae fed the the cat.”                  B    “Rae fed the cat.”\nThe same thing happens in both, so Story can be T. The extra word is a small slip, so Wording can be B1.'),
    ]
    for name, codes in TABS.items():
        s = sheet(book, name, "#CA872E")
        s.set_column_pixels(0, 0, 350)
        s.set_column_pixels(1, 1, 16)
        s.set_column_pixels(2, 2, 350)
        s.center_vertically()
        s.set_print_scale(91)
        s.set_zoom(90)
        s.set_h_pagebreaks([i*ROWS for i in range(1, 60)])
        s.print_area(0, 0, 60*ROWS-1, 2)
        def full(row, height, fmt, text):
            s.set_row(row, height)
            s.merge_range(row, 0, row, 2, text, fmt)
        for i, code in enumerate(codes):
            for page in range(6):
                r = ROWS*(6*i+page)
                s.set_row(r, 31)
                s.write(r, 0, "READING STUDY     /     "+edition, dark)
                s.write_blank(r, 1, None, dark)
                s.write(r, 2, f"{code}     /     Page {page+1} of 6", code_fmt)
                full(r+15, 27, small, f"{code}     /     Keep all six pages together. Return them face down without your name.")
                if not page:
                    for j, item in enumerate(cover, 1):
                        full(r+j, *item)
                    continue
                full(r+1, 25, small, "Story    Who did what and why?             Wording    Which reads more naturally?")
                full(r+2, 23, small, "Circle one per line.     2  Much clearer      1  Slightly clearer      T  No clear difference      S  Skip")
                for j in range(2):
                    item = 2*(page-1)+j
                    k, side = packets[code][item]
                    size = story_size(pairs[k])
                    if size not in story_formats:
                        story_formats[size] = style(book, size, font_name="Times New Roman", text_wrap=True, valign="top")
                    top = r+3+6*j
                    for offset, height in enumerate((7, 25, 5, 263, 29, 29)):
                        s.set_row(top+offset, height)
                    for col, letter in enumerate("AB"):
                        s.write(top+1, col*2, f"Pair {item+1:02}     /     {letter}", tag)
                        s.write_string(top+3, col*2, pairs[k][side ^ col], story_formats[size])
                    for h, axis in enumerate(("Story", "Wording")):
                        full(top+4+h, 29, line, f"{item+1:02}    {axis}          A2           A1           T           B1           B2           S")
        s.protect()


def workbook(path, edition, packets, pairs):
    with xlsxwriter.Workbook(path, {"strings_to_urls": False, "strings_to_formulas": False}) as book:
        book.set_properties({"title": "Story clarity", "author": "Reading study"})
        guide(book, edition)
        index(book, edition)
        entries(book, edition)
        print_tabs(book, edition, packets, pairs)
