"""Audit the original private optimized-v1 ZIP without extracting or running its code."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import pickle
import re
import zipfile

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/".cache/huggingface"
SHA = "f7856ab45026c904886189108ad6076384fe0b897323cd77479824e499c5b836"
RULES = ("random", "entropy", "latent", "gain", "tuned")
ARMS = ["direct", "mean9", "mean12", "sample9", "sample12", "mean10", "mean11"]
ARMS += [f"{r}_{k}" for r in RULES for k in (range(1,16) if r in RULES[:3] else (12,8))]
TEST = ARMS + ["schedule_12", "schedule_8"]


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def decoder(worker):
    if worker:
        tok = Tokenizer.from_file(str(next(CACHE.glob(
            "models--google-bert--bert-base-uncased/snapshots/86b5e0934494bd15c9632b12f734a8a67f723594/tokenizer.json"))))
        return lambda ids: tok.decode(ids, skip_special_tokens=True).strip()
    raw = next(CACHE.glob("models--hazyresearch--ncm-checkpoints/snapshots/*/tinystories/bpe_vocab_8192.pickle")).read_bytes()
    check(digest(raw) == "fb176b4c68108e4b5ef61b9ff2af3731600124e3e160970a6bd78cd0a5d3ff6c", "BPE vocabulary")
    vocab = pickle.loads(raw)
    def decode(ids):
        end = ids.index(0) if 0 in ids else len(ids)
        return b"".join(vocab[i] for i in ids[:end] if i != 1).decode(errors="replace").strip()
    return decode


def audit_text(tokens, ids, texts, worker):
    # Check every distinct token sequence, including variants mapping to the same text.
    decode = decoder(worker)
    seen = {}
    for row, i in zip(tokens.reshape(-1,128), ids.ravel(), strict=True):
        key = row.tobytes()
        if key not in seen:
            check(decode(row.tolist()) == texts[i], f"decode mismatch at {i}")
            seen[key] = i
        check(seen[key] == i, "inconsistent token index")
    print("Decoded", len(seen), "sequences,", len(texts), "texts")


def check_metrics(texts, idx, row):
    triples = set()
    pairs = affected = repetitions = total = 0
    for i in idx.ravel():
        words = re.findall(r"[a-z]+(?:'[a-z]+)?", texts[i].lower())
        pairs += max(0, len(words)-1)
        total += max(0, len(words)-2)
        repeats = sum(x == y for x,y in zip(words, words[1:]))
        repetitions += repeats
        affected += repeats > 0
        triples.update(zip(words, words[1:], words[2:]))
    check((pairs, affected, repetitions, len(triples)/total) ==
          tuple(row[k] for k in ("word_pairs","affected","repeats","distinct3")), "word metrics")


def read_panel(z, prefix, phase, hashes, seeds, names, arms, rules, batch):
    """Validate the archived measurements common to the 16- and 32-row studies."""
    def array(name):
        return np.load(io.BytesIO(z.read(prefix+phase+"/"+name)), allow_pickle=False)
    test = phase == "test"
    n = len(seeds)
    print(prefix, phase)
    with array("measurements.npz") as m:
        np.testing.assert_array_equal(m["seeds"], seeds)
        np.testing.assert_array_equal(m["policies"], names)
        draft_ids = m["hashes"].tolist()
        new = set(draft_ids)
        check(len(new)==len(draft_ids)==n and hashes.isdisjoint(new), "reused draft")
        hashes.update(new)
        secs, ranks, ids, tokens = (m[k] for k in ("seconds","rankings","indices","tokens"))
    shape = (n,len(names),batch)
    check(ids.shape == shape and tokens.shape == (*shape,128) and ranks.shape == (n,len(rules),batch)
          and np.isfinite(ranks).all() and secs.shape == shape[:2], "panel")
    positions = np.argsort(np.argsort(-ranks, kind="stable"))
    for j, name in enumerate(arms[7:],7):
        rule, width = name.split("_")
        chosen = positions[:,rules.index(rule)] < int(width)
        changed = np.any(tokens[:,j] != tokens[:,0], axis=-1)
        np.testing.assert_array_equal(chosen, changed, err_msg=name)
        delta = (tokens[:,j] != tokens[:,2]).sum(-1)[chosen]
        if delta.max() > 2:
            print(name, "differing refined rows", np.count_nonzero(delta), "max", delta.max())
        if name == f"gain_{3*batch//4}":
            print(name, "changes from whole refinement", np.count_nonzero(delta), "max", delta.max())
    texts = [json.loads(v) for v in z.read(prefix+phase+"/texts.jsonl").splitlines()]
    check(len(texts)==len(set(texts)), "duplicate text")
    np.testing.assert_array_equal(np.unique(ids), np.arange(len(texts)))
    columns = [secs]
    for scorer in (("gpt2","pythia") if test else ("gpt2",)):
        scores = array(scorer+".npy").astype(float)
        check(scores.shape == (len(texts),2) and np.isfinite(scores).all() and scores.min()>0,
              "score coverage")
        loss, count = scores.T
        check(np.equal(count, np.floor(count)).all() and count.max() <= (127 if scorer=="gpt2" else 2046), "length")
        losses = loss/count
        if scorer == "gpt2":
            gains = losses[ids[:,0]] - losses[ids[:,2]]
        columns.append(losses[ids].mean(-1))
    table = np.stack(columns, axis=-1)
    check(np.isfinite(table).all() and table.min()>0, "timing or loss")
    np.testing.assert_array_equal(table, array("table.npy"))
    return table, tokens, ids, texts, gains, ranks[:,rules.index("gain")], draft_ids


def audit(z, worker, phase, hashes, out):
    prefix = f"worker{worker}/"
    def report(name):
        return json.loads(z.read(prefix+name+".json"))
    test = phase == "test"
    n, names, start = (1044, TEST, 2220000) if test else (168, ARMS, 2200000)
    seeds = start+10000*worker+np.arange(n)
    table, tokens, ids, texts, *_ = read_panel(z, prefix, phase, hashes, seeds, names, ARMS, RULES, 16)
    secs = table[:,:,0]
    out[f"{phase}{worker}"] = table
    if test:
        lock = report("locked")
        perm = np.random.default_rng(2240000+worker).permutation(n)
        cal = out[f"calibration{worker}"].mean(0)
        for label, mix in lock["mixes"].items():
            cap = cal[names.index(label.replace("schedule","gain")),0]
            times, losses = cal[:52].T
            # Check optimality against every feasible pure policy and crossing pair.
            best = min(losses[times <= cap])
            for i in np.flatnonzero(times < cap):
                for j in np.flatnonzero(times > cap):
                    best = min(best, np.interp(cap,times[[i,j]],losses[[i,j]]))
            np.testing.assert_allclose(sum(p*cal[names.index(k)] for k,p in mix.items()),
                                       [cap,best],rtol=0,atol=1e-12)
            lo, hi = sorted(mix,key=lambda key: times[names.index(key)])
            picks = np.where(perm < round(n*mix[hi]), hi, lo)
            check(dict(zip(map(str,seeds),picks)) == lock["assignments"][label], "assignment")
            cols = [names.index(k) for k in picks]
            np.testing.assert_array_equal(tokens[:,names.index(label)],tokens[np.arange(n),cols])
            print(label, mix, "expensive batches", sum(picks==hi))
    audit_text(tokens,ids,texts,worker)
    if test:
        metrics = report("metrics")
        for j,name in enumerate(names):
            row = metrics[name]
            np.testing.assert_allclose([row["mean_ms"],row["p95_ms"],*row["losses"].values()],
                [1000*secs[:,j].mean(),1000*np.percentile(secs[:,j],95),*table[:,j,1:].mean(0)])
            if name in ("gain_12","schedule_12","latent_12","entropy_12"):
                check_metrics(texts,ids[:,j],row)
                print(name,row)


def main(path):
    with path.open("rb") as f:
        check(hashlib.file_digest(f,"sha256").hexdigest()==SHA, "unexpected archive")
    out = dict(names=TEST)
    hashes = set()
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None and len(set(z.namelist()))==len(z.infolist())==37, "archive")
        check(digest(z.read("optimized.py"))=="91907b97b8e90f0d7bc37705338686fdb419e1ab6ab513aad081481f3184ef85"
              and digest(z.read("support.zip"))=="7dacb2b017ac706e8c6eb345f0ed78447d6b106d2fb3f7ea9080b5ef4b57e60b",
              "original notebook payload")
        support = zipfile.ZipFile(io.BytesIO(z.read("support.zip")))
        for w,task in enumerate(("tinystories","lm1b-small")):
            meta = json.loads(z.read(f"worker{w}/manifest.json"))
            check(meta["corpus"]==task and meta["worker"]==w and meta["hardware"]=="Tesla T4"
                  and meta["batch"]==16 and meta["graphs_verified"] and meta["rules"]==list(RULES)
                  and meta["precision"]=="fp16 autocast" and meta["transformers"]=="4.57.3"
                  and digest(support.read(f"kaggle/ranking{w}.npz"))==meta["ranking_sha256"]
                  and digest(support.read(f"runtime/config/eval/{task}.yaml"))==meta["config_sha256"], "manifest")
            for phase in ("calibration","test"):
                audit(z,w,phase,hashes,out)
    np.savez_compressed(ROOT/"reproduction/optimized.npz", **out)
    print("Verified", len(hashes), "disjoint batches")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    main(cli.parse_args().path)
