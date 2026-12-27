"""Synthetic checks for the full study. No real assignments, returns or key access."""
from io import BytesIO

import openpyxl

from decoder_study import (CHECKS, CODES, check_design, read, responses, sample,
                           summarize, workbook)


def check():
    routes = [i % 2 for i in range(16000)]
    pairs = {i: (f"Test X {i}", f"Test Y {i}") for i in range(len(routes))}
    packets, usable = sample(pairs, routes)
    assert usable == {0: 500, 1: 500}
    pairs.update(CHECKS)
    check_design(packets, routes, pairs)
    key = dict(packets=packets, route=routes)
    raw = BytesIO()
    workbook(raw, "TESTONLY00", packets, pairs)
    blank, fingerprint = read(raw.getvalue(), "TESTONLY00", packets, pairs)
    assert all(use is None for use, _, _ in blank.values())
    assert len(fingerprint) == 64
    empty = summarize(blank, key)
    assert empty["story"]["estimate"] is None and empty["wording"]["bounds"] == [0, 1]
    assert not empty["primary_benefit"]
    entries = {}
    for i, code in enumerate(CODES):
        votes = []
        for k, side in packets[code]:
            story = ("B2" if side else "A2") if k != -1 else "T"
            wording = ("A1" if side else "B1") if k >= 0 and routes[k] else "T"
            votes.append((story, wording))
        entries[code] = ("Yes", i//30+1, votes)
    result = summarize(entries, key)
    assert result["instruction_checks"] == {"identical_both": 360, "role_story": 360}
    assert result["story"]["estimate"] == dict(mean=1, ci95=[1, 1])
    assert result["story"]["complete_triples"] == 960 and result["story"]["valid"] == 2880
    assert result["story"]["direction_agreement"] == 1 and result["primary_benefit"]
    assert result["wording"]["omit_session_range"] == [.25, .25]
    assert result["wording"]["direct"]["mean"] == .5 and result["wording"]["refined"]["mean"] == 0
    # With one direct comparison missing, keep equal route weights. Two lost
    # direct comparisons remove that panel, solely for the affected outcome.
    code = CODES[0]
    direct = [j for j, (k, _) in enumerate(packets[code]) if k >= 0 and not routes[k]]
    entries[code][2][direct[0]] = (entries[code][2][direct[0]][0], "S")
    partial = summarize(entries, key)["wording"]
    assert partial["panels"] == 120 and partial["estimate"]["mean"] == .25
    assert partial["valid"] == 2879 and partial["complete_triples"] == 959
    entries[code][2][direct[1]] = (entries[code][2][direct[1]][0], None)
    assert summarize(entries, key)["wording"]["panels"] == 119
    for p in range(13):
        entries[CODES[3*p]] = ("Void", None, [(None, None)]*10)
    partial = summarize(entries, key)
    assert partial["story"]["panels"] == 107 and not partial["primary_benefit"]

    book = openpyxl.load_workbook(BytesIO(raw.getvalue()))
    for s in book.worksheets[5:]:
        assert [b.id for b in s.row_breaks.brk] == list(range(16, 960, 16))
        assert s.protection.sheet and int(s.page_setup.paperSize) == 9
    sheet = book["Entry"]
    for cell, value in [("C5", 0), ("D5", "A1"), ("B5", "yes"), ("A5", "F002")]:
        old = sheet[cell].value
        sheet[cell] = value
        try:
            responses(sheet, "TESTONLY00")
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted invalid entry")
        sheet[cell] = old
    sheet["B5"], sheet["C5"], sheet["D5"] = "Yes", 1, "B2"
    mismatch = BytesIO()
    book.save(mismatch)
    try:
        read(mismatch.getvalue(), "TESTONLY00")
    except ValueError as e:
        assert "Reconcile" in str(e)
    else:
        raise AssertionError("Accepted mismatched entries")
    print("360 synthetic packets, controls, returns, missingness and scoring passed.")


if __name__ == "__main__":
    check()
