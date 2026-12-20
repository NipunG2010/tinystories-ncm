"""Audit both shards and measure lexical retention and paired name edits."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

from check_tinystories import ts
import semantics as study
from refinement import refine


NAMES = set(study.SWAP) | set("Jane Ella Leo Joe Jim Kate Molly Bella Spot Sally Jen Mary".split())
PLACES = set("park beach garden forest woods farm school zoo shop store kitchen yard lake river house room playground town pond street tree home pool village mountain field hill sea castle".split())
OBJECTS = set("ball book toy car truck bike kite doll apple cake cookie box hat bag stick boat train flower bird dog cat bear fish rabbit tree rock swing slide shoes dress cup water food candy ice cream banana bed door window table".split())
VERBS = set("saw went played liked loved got had wanted found came took started tried gave ran looked jumped made put ate fell smiled laughed cried helped picked walked decided asked said told called opened met heard felt sat climbed".split())


def markers(text):
    words = re.findall(r"[a-zA-Z]+", text)
    unique = {w.lower() for w in words}
    actions = {(a, b) for a, b in zip(words, words[1:]) if a in NAMES and b in VERBS}
    speakers = {name for name, verb in actions if verb in {"said", "asked", "told", "called"}}
    return dict(names=NAMES.intersection(words), places=PLACES & unique, objects=OBJECTS & unique,
                actions=actions, speakers=speakers, trigrams=set(zip(words, words[1:], words[2:])))


def retention(reference, samples):
    """Micro recall on distinct markers within stories. Keep denominators visible."""
    result = {}
    for key in reference[0]:
        gold = [r[key] for r in reference]
        pred = [s[key] for s in samples]
        hits = sum(len(a & b) for a, b in zip(gold, pred, strict=True))
        total = sum(map(len, gold))
        result[key] = dict(hits=hits, total=total, recall=hits/total if total else None)
    return result


def paired_edits(data, edits, depth, eos):
    passed, clean, collateral = [], [], []
    for i, edit in enumerate(edits):
        if edit is None:
            continue
        pos = edit["positions"]
        a, b = data["real"][i, depth], data["edited"][i, depth]
        # Both versions must place every mention correctly before the first EOS.
        ok = (eos not in a[:pos[-1]+1] and eos not in b[:pos[-1]+1] and
              np.array_equal(a[pos], data["ids"][i, pos]) and
              np.array_equal(b[pos], data["renamed"][i, pos]))
        changed = int(np.count_nonzero(np.delete(a != b, pos)))
        passed.append(ok)
        clean.append(ok and changed == 0)
        collateral.append(changed)
    return dict(count=len(passed), success=sum(passed), exact_pair=sum(clean),
                other_positions_changed=float(np.mean(collateral)) if passed else None)


def audit(root, bpe, info):
    arrays, edits = [], []
    for worker in range(2):
        path = root/f"worker{worker}"
        manifest = json.loads((path/"manifest.json").read_text())
        assert manifest["worker"] == worker and manifest["model"] == info
        assert "T4" in manifest["hardware"] and manifest["dtype"] == "fp32"
        assert manifest["revisions"] == ts.REVISIONS
        n = study.COUNT
        assert (manifest["count"], manifest["batch"]) == (n, study.BATCH)
        with np.load(path/"branches.npz", allow_pickle=False) as archive:
            d = dict(archive)
        starts, ids = study.validation_records(bpe, worker)
        assert np.array_equal(d["starts"], starts) and np.array_equal(d["ids"], ids)
        renamed, swaps = zip(*(study.rename(bpe, row) for row in ids.tolist()))
        assert np.array_equal(d["renamed"], renamed) and list(swaps) == manifest["edits"]
        assert d["stats"].shape == (n//study.BATCH, 11, 5) and np.isfinite(d["stats"]).all()
        assert (d["stats"] >= 0).all() and (d["stats"][:, :, -1] <= 1).all()
        same = d["same_prefix"]
        assert same.shape == (n, 12) and same.dtype == bool and (same[:, :-1] >= same[:, 1:]).all()
        assert same[[i for i, s in enumerate(swaps) if not s]].all()
        for key in ("real", "generated", "edited"):
            assert d[key].shape == (n, 12, ts.LENGTH)
            assert d[key].dtype == np.uint16 and d[key].max() < len(bpe.vocab)
        assert np.array_equal(d["real"][same], d["edited"][same])
        arrays.append(d)
        edits.extend(swaps)
    data = {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
    assert len(set(data["starts"])) == 2*study.COUNT
    return data, edits


def analyze(root, bpe, info):
    data, edits = audit(root, bpe, info)
    report = {"code_metrics": dict(zip(("unit_nll", "sampling_nll", "real_entropy",
                                       "generated_entropy", "unit_top1"),
                                      data["stats"].mean(0).T.tolist(), strict=True))}
    print(np.round(data["stats"].mean(0), 3))
    decode = lambda row: ts.decoded(row.tolist(), bpe)["text"]
    for key in ("real", "generated"):
        reference = data["ids"] if key == "real" else data[key][:, -1]
        gold = [markers(decode(r)) for r in reference]
        report[key] = dict(shuffled=retention(gold, gold[1:]+gold[:1]), depths=[])
        for j in range(12):
            outputs = data[key][:, j]
            texts = [decode(r) for r in outputs]
            scores = retention(gold, [markers(t) for t in texts])
            words = [ts.words_in(t) for t in texts]
            repeats = sum(a == b for w in words for a, b in zip(w, w[1:]))
            row = dict(depth=j+1, markers=scores, token_match=float((outputs == reference).mean()),
                       adjacent=repeats/sum(max(0, len(w)-1) for w in words))
            if key == "real":
                row["edits"] = paired_edits(data, edits, j, bpe.eos_token_id)
            report[key]["depths"].append(row)
            print(key, j+1, np.round([row["token_match"], row["adjacent"],
                                      *[s["recall"] for s in scores.values()]], 4), row.get("edits", ""))
    examples = []
    for i in [i for i, s in enumerate(edits) if s][:8]:
        examples.append(dict(start=int(data["starts"][i]), original=decode(data["ids"][i]),
                             edit=edits[i], **{k: [decode(r) for r in data[k][i]]
                                              for k in ("real", "edited", "generated")}))
    ts.save(root/"examples.json", examples)
    ts.save(root/"summary.json", report)


@torch.inference_mode()
def check(sample, model, codec, bpe):
    torch.manual_seed(3752)
    levels = sample(2, 12, True)
    torch.manual_seed(3752)
    z = sample(2, 1)
    for i in range(1, 12):
        z = refine(model, codec, bpe.eos_token_id, z, i, "sample")
        torch.testing.assert_close(z, levels[:, i], rtol=0, atol=0)
    assert study.rename(bpe, bpe.encode("Tim saw Tom. Tim smiled."))[1] is None
    assert study.rename(bpe, bpe.encode("Tim flew. Timmy ran."))[1] is None
    changed, edit = study.rename(bpe, bpe.encode("Tim flew. Tim ran."))
    assert bpe.decode(changed) == "Tom flew. Tom ran." and len(edit["positions"]) == 2
    assert markers("Tim said hello.")["speakers"] == {"Tim"}
    print("All 11 resampled passes match the official CPU trajectory.")


if __name__ == "__main__":
    torch.set_num_threads(4)
    sample, model, codec, bpe, info = ts.load_hierarchy("cpu", .5, 1.)
    if len(sys.argv) == 1:
        check(sample, model, codec, bpe)
    else:
        analyze(Path(sys.argv[1]), bpe, info)
