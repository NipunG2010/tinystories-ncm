"""Check exact repairs on held-out TinyStories excerpts with one known error."""
import re
import sys
from pathlib import Path

import numpy as np
import torch

from check_tinystories import ts
from edits import Editor, name_table
from semantics import validation_records


def examples(bpe):
    starts, tokens = validation_records(bpe, 0)
    swaps = name_table(bpe, "cpu").numpy()
    rng = np.random.default_rng(18451)
    # Leave space to duplicate one word without cutting off any original text.
    pad = bpe.pad_token_id
    cases = {k: [] for k in ("clean", "duplicate", "omission", "name")}
    for start, row in zip(starts, tokens[:, :-1].tolist(), strict=True):
        def add(kind, noisy):
            gold = row + [pad]
            noisy = noisy + [pad]*(ts.LENGTH - len(noisy))
            assert len(noisy) == len(gold) == ts.LENGTH
            assert (noisy == gold) == (kind == "clean")
            cases[kind].append((int(start), noisy, gold))

        add("clean", row)
        # Check both word boundaries to avoid damaging subwords.
        choices = [j for j in range(1, len(row)-1)
                   if re.fullmatch(r" [a-zA-Z]+", bpe.decode([row[j]]))
                   and re.match(r"[\s,.!?]", bpe.decode([row[j+1]]))]
        if choices:
            j = rng.choice(choices)
            add("duplicate", row[:j] + [row[j]] + row[j:])
            add("omission", row[:j] + row[j+1:])
        repeated = [j for j in choices if swaps[row[j]] != row[j]
                    and row.count(row[j]) >= 2 and swaps[row[j]] not in row]
        if repeated:
            j = rng.choice(repeated)
            add("name", row[:j] + [int(swaps[row[j]])] + row[j+1:])
    assert all(cases.values())
    return cases


@torch.inference_mode()
def probe(net, cases, threshold):
    report = {}
    for kind, rows in cases.items():
        starts, inputs, targets = zip(*rows)
        inputs, targets = torch.tensor(inputs), torch.tensor(targets)
        outputs = torch.cat([net.edit(batch, threshold)[0] for batch in inputs.split(16)])
        exact = outputs.eq(targets).all(1)
        changed = outputs.ne(inputs).any(1)
        report[kind] = dict(total=len(rows), exact=int(exact.sum()), changed=int(changed.sum()),
                            starts=list(starts), exact_mask=exact.tolist(), changed_mask=changed.tolist())
        print(kind, "total", len(rows), "exact", int(exact.sum()), "changed", int(changed.sum()))
    return report


def main():
    torch.set_num_threads(4)
    bpe = ts.load_hierarchy("cpu", .5, 1.)[3]
    cases = examples(bpe)
    net = Editor(bpe.eos_token_id, bpe.pad_token_id).eval()
    if len(sys.argv) == 1:
        # Force identity and check scoring before using the trained weights.
        for kind, rows in cases.items():
            print(kind, len(rows))
        result = probe(net, {k: v[:4] for k, v in cases.items()}, 1.)
        assert all(r["changed"] == 0 and r["exact"] == (r["total"] if k == "clean" else 0)
                   for k, r in result.items())
        return
    root = Path(sys.argv[1])
    report = {}
    for i in (0, 1):
        weights = torch.load(root/f"worker{i}/best.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(weights)
        for threshold in (.60, .85):
            print("Worker", i, "threshold", threshold)
            report[f"worker{i}/{threshold}"] = probe(net, cases, threshold)
    ts.save(root/"repair_probe.json", report)


if __name__ == "__main__":
    main()
