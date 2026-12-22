"""Can the frozen TinyStories editor recover a known dialogue participant?"""
import re
from collections import Counter

import numpy as np
import torch

from analyze_semantics import NAMES, ts
from edits import REPLACE
from verify_edits import load_editor


NAME = r"\b(?:" + "|".join(sorted(NAMES)) + r")\b"
SPEECH = re.compile(rf"({NAME}) (asked|told|said to) ({NAME})(?!['’])")


def examples(bpe):
    stream = np.memmap(ts.fetch("hazyresearch/ncm-datasets", "tinystories/valid_bpe_8192.bin"),
                       dtype="<u2", mode="r")
    ends = np.flatnonzero(stream == bpe.eos_token_id)
    starts = np.r_[0, ends[:-1] + 1]
    seen = set()
    for start in starts[ends - starts >= ts.LENGTH]:
        ids = stream[start:start + ts.LENGTH].tolist()
        text = bpe.decode(ids)
        if text in seen:
            continue
        for m in SPEECH.finditer(text):
            a, _, b = m.groups()
            elsewhere = re.findall(NAME, text[:m.start()] + " " + text[m.end():])
            if a == b or a not in elsewhere or b not in elsewhere or text.count(m.group()) != 1:
                continue
            # Replace only the addressee with the speaker. Require a single changed token.
            damaged = text[:m.start(3)] + a + text[m.end(3):]
            corrupted = bpe.encode(damaged)
            if len(corrupted) != len(ids) or bpe.decode(corrupted) != damaged:
                continue
            diffs = [j for j, token in enumerate(ids) if token != corrupted[j]]
            if len(diffs) != 1 or bpe.decode([ids[diffs[0]]]).strip() != b:
                continue
            seen.add(text)
            yield ids, corrupted, diffs[0], m.group()
            break


def name_baseline(bpe, noisy, positions, phrases):
    """Given the same error location, copy the most frequent other listed name."""
    single = correct = 0
    for row, pos, phrase in zip(noisy, positions, phrases, strict=True):
        speaker, _, gold = SPEECH.fullmatch(phrase).groups()
        assert bpe.decode([row[pos]]).strip() == speaker
        counts = Counter(re.findall(NAME, bpe.decode(row)))
        del counts[speaker]
        assert gold in counts
        single += len(counts) == 1
        correct += counts.most_common(1)[0][0] == gold  # First mention breaks ties.
    print("One alternative", single, "most frequent other name correct", correct, flush=True)


@torch.inference_mode()
def probe(bpe, editor):
    clean, noisy, pos, phrases = zip(*examples(bpe))
    print("Eligible validation windows", len(clean), flush=True)
    name_baseline(bpe, noisy, pos, phrases)
    clean, noisy, pos = map(torch.tensor, (clean, noisy, pos))
    gold = clean[torch.arange(len(clean)), pos]
    assert torch.all((clean != noisy).sum(1) == 1)
    for label, inputs in (("clean", clean), ("corrupted", noisy)):
        rows = inputs
        for step in (1, 2):
            rows = torch.cat([editor.edit(batch, .60)[0] for batch in rows.split(16)])
            phrases_kept = sum(phrase in bpe.decode(row.tolist(), skip_special_tokens=True)
                               for row, phrase in zip(rows, phrases, strict=True))
            print(label, step, "original phrase", phrases_kept, "exact passage",
                  int(rows.eq(clean).all(1).sum()), flush=True)
    # Diagnose the replacement head separately by supplying the damaged position and action.
    h, actions = editor(noisy)
    idx = torch.arange(len(clean)), pos
    logits = editor.predict_words(h[idx], torch.full_like(pos, REPLACE))
    print("Corrupted position, replace probability >= 0.60",
          int((actions[idx].softmax(-1)[:, REPLACE] >= .60).sum()),
          "correct if forced", int(logits.argmax(-1).eq(gold).sum()),
          "correct with word probability >= 0.30",
          int((logits.argmax(-1).eq(gold) & (logits.softmax(-1).amax(-1) >= .30)).sum()))


if __name__ == "__main__":
    torch.set_num_threads(4)
    bpe = ts.load_hierarchy("cpu", .5, 1.)[3]
    editor = load_editor(ts.ROOT / "results/tinystories/edits-v2", bpe, "cpu")
    probe(bpe, editor)
