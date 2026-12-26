"""Score frozen readers-v1 CSV returns on the issuing Windows account. See READER_STUDY.md."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
from math import sqrt
import re
from statistics import mean, stdev
import subprocess
from zipfile import ZipFile

from openpyxl import load_workbook
from scipy.stats import t

from reader_return import PAPER, preserve, validate


def allocation(edition, folder=PAPER):
    """Keep the key in memory. Only the DPAPI ciphertext is read from disk."""
    script = """
    $ErrorActionPreference = 'Stop'
    Add-Type -AssemblyName System.Security
    $inputBytes = [IO.MemoryStream]::new()
    [Console]::OpenStandardInput().CopyTo($inputBytes)
    $plain = [Security.Cryptography.ProtectedData]::Unprotect($inputBytes.ToArray(),$null,'CurrentUser')
    [Console]::OpenStandardOutput().Write($plain,0,$plain.Length)
    """
    plain = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                           input=(folder / "allocation.dpapi").read_bytes(),
                           stdout=subprocess.PIPE, check=True).stdout
    if hashlib.sha256(plain).hexdigest()[:10].upper() != edition:
        raise ValueError("Allocation differs from the printed packet set")
    return json.loads(plain)


def decode(book, rows, key, pairs):
    """Check all three permutations, both printed excerpts and the left/right mapping."""
    packets = key["packets"]
    assert packets.keys() == rows.keys()
    pools = [[k for k in pairs if k[0] == w] for w in range(2)]
    assert [len(pool) for pool in pools] == [280, 280]
    sheet = book["Packets"]
    edition = book["Responses"]["A1"].value.split()[-1]
    sides = {letter: Counter() for letter in "AB"}
    marks = {k: [] for k in pairs}
    panels = []
    for panel in range(35):
        groups = [pool[8*panel:8*panel+8] for pool in pools]
        expected = set(groups[0] + groups[1])
        for reader in range(3):
            idx = 3*panel + reader
            code = f"R{idx+1:03}"
            items = packets[code]
            assert {(w, i) for w, i, _ in items} == expected
            assert Counter(s for _, _, s in items) == {"A": 8, "B": 8}
            for j, ((w, offset, side), vote) in enumerate(zip(items, rows[code][2], strict=True)):
                start = 128*idx + 16*(j//2) + 1
                assert sheet.cell(start, 1).value.split()[-1] == edition
                assert sheet.cell(start, 3).value.split() == ["Packet", code, "/", "Page", str(j//2+1), "of", "8"]
                tag = start + 6 + 5*(j % 2)
                for col, letter in [(1, "A"), (3, "B")]:
                    assert sheet.cell(tag, col).value.split() == ["Pair", f"{j+1:02}", "/", "Version", letter]
                    assert sheet.cell(tag+2, col).value == pairs[w, offset][int(letter != side)]
                sides[side][vote or "blank"] += 1
                score = None if vote in ("", "Skip") else .5 if vote == "Tie" else int(vote == side)
                marks[w, offset].append(score)
        panels.append([[marks[k] for k in group] for group in groups])
    return panels, sides, marks


def estimate(values):
    if not values:
        return None
    m, n = mean(values), len(values)
    if n == 1:
        return dict(mean=m, ci95=None)
    half = float(t.ppf(.975, n-1)) * stdev(values)/sqrt(n)
    return dict(mean=m, ci95=[m-half, m+half])


def conditional(m0, m1):
    return (5062*m0 + 5170*m1)/10232


def overall(c):
    return (10248*.5 + 10232*c)/20480


def analyze(panels):
    assert len(panels) == 35
    scores, devices, complete = [], [[], []], []
    bounds = {0: [], 1: []}
    minimum = 8
    for panel in panels:
        assert len(panel) == 2 and all(len(g) == 8 and all(len(v) == 3 for v in g) for g in panel)
        full = [[triple for triple in g if None not in triple] for g in panel]
        minimum = min(minimum, len(full[0]), len(full[1]))
        for group in full:
            complete.extend(group)
        if all(full):
            means = [mean(mean(v) for v in group) for group in full]
            for worker, value in enumerate(means):
                devices[worker].append(value)
            scores.append(conditional(*means))
        for fill in bounds:
            means = [mean(fill if m is None else m for votes in group for m in votes) for group in panel]
            bounds[fill].append(conditional(*means))
    primary = estimate([overall(c) for c in scores])
    agreements = [a == b for v in complete for a, b in combinations(v, 2)]
    valid = [m for panel in panels for g in panel for votes in g for m in votes if m is not None]
    limits = [mean(values) for values in bounds.values()]
    return dict(eligible_panels=len(scores), min_complete_per_device_panel=minimum,
                complete_pairs=len(complete), coverage_pass=minimum >= 6,
                learned=valid.count(1), random=valid.count(0), ties=valid.count(.5),
                missing=1680-len(valid), unanimous=sum(len(set(v)) == 1 for v in complete),
                opposing=sum(0 in v and 1 in v for v in complete),
                agreement=mean(agreements) if agreements else None,
                device_means=[mean(d) if d else None for d in devices],
                conditional=estimate(scores), primary=primary,
                conditional_bounds=limits, primary_bounds=list(map(overall, limits)),
                useful_threshold=overall(.55),
                useful=minimum >= 6 and primary["ci95"][0] > .5 and primary["mean"] >= overall(.55))


def diagnostics(marks, pairs, start):
    """Post hoc checks of branch preference and visible word repetition."""
    refined, repeats = Counter(), Counter()
    for w in (0, 1):
        with ZipFile(PAPER.parent / f"worker{w}.zip") as archive:
            arms = [json.loads(archive.read(name+".json"))["rows"][start:]
                    for name in ("gain12_8", "random12_8")]
        for (worker, offset), votes in marks.items():
            if worker != w or None in votes:
                continue
            flags = [a[offset]["refined"] for a in arms]
            assert sorted(flags) == [0, 1]
            counts = [len(re.findall(r"\b(\w+)\s+\1\b", s.lower())) for s in pairs[w, offset]]
            for m in votes:
                refined["tie" if m == .5 else "refined" if m == flags[0] else "direct"] += 1
            if mean(votes) == .5:
                repeats["no_preference"] += 1
            else:
                winner = int(mean(votes) < .5)
                delta = counts[winner] - counts[1-winner]
                repeats["fewer" if delta < 0 else "more" if delta > 0 else "equal"] += 1
    return dict(branch_votes=refined, preferred_text_double_words=repeats)


def score(digest):
    if not __debug__ or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Run with assertions enabled and the frozen CSV SHA-256")
    folder = PAPER / "returns" / digest
    data = (folder / "x.csv").read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Changed CSV")
    book = load_workbook(PAPER / "StoryStudy.xlsx")
    rows, mismatches = validate(data, book["Responses"])
    edition = book["Responses"]["A1"].value.split()[-1]
    intake = json.loads((folder / "intake.json").read_bytes())
    assert intake["source_sha256"] == digest and intake["template_set"] == edition
    assert intake["page_mismatches"] == mismatches
    assert intake["use"] == Counter(use for _, use, _ in rows.values())
    choices = Counter(v for _, use, votes in rows.values() if use == "Yes" for v in votes)
    assert intake["choices"] == choices
    key = allocation(edition)
    from reader_print import ARCHIVES, REPO, stimuli, t as timing
    assert key["protocol"] == hashlib.sha256((REPO / "READER_STUDY.md").read_bytes()).hexdigest()
    assert key["archives"] == list(ARCHIVES)
    pairs = stimuli()
    panels, sides, marks = decode(book, rows, key, pairs)
    report = analyze(panels)
    report.update(printed_choices=choices, choices_by_learned_position=sides,
                  incorrect_page_labels=len(mismatches), protocol_sha256=key["protocol"],
                  exploratory=diagnostics(marks, pairs, timing.reader_plan().calibration*timing.BATCH))
    result = json.dumps(report, indent=2, sort_keys=True) + "\n"
    preserve(folder / "aggregate.json", result.encode())
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-sha256", required=True, help="Only after collection and withdrawals close")
    score(parser.parse_args().frozen_sha256)
