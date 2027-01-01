"""Reconstruct calibrated XSum schedules, rank assignments, outputs and paired intervals."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import check_xsum_timing as prior
import xsum_subsets as s

PAYLOAD = "b1fab11237692f5273fc1b62da1dc2a7b8469a5a4e2efd851921b4d863f78034"


def policy(key):
    return tuple(key) if isinstance(key,list) else key


def verify_batch(rows, tokens, x, names, schedules, seed, refs, rules, decode, scorer, *, dev=False):
    # Independently reconstruct the selected positions, including tie order.
    assert tokens.shape == (len(names),16,48) and tokens.dtype == np.int32
    assert 0 <= tokens.min() and tokens.max()<50304 and len(refs)==16
    assert len(rows)==len(names) and set(rows)==set(names)
    assert len({r["draft_sha256"] for r in rows.values() if r.get("executed",r["policy"])!=6})==1
    ranks = {r:rows[r,8] for r in s.xs.ROUTES}
    prior.check_ranks(ranks,x,rules,seed,dev)
    np.testing.assert_array_equal(rows["hardest",8]["scores"],ranks["gain"]["difficulty"])
    texts, scores, metrics = {}, {}, {}
    for i,name in enumerate(names):
        row = rows[name]
        assert np.isfinite(row["seconds"]) and row["seconds"]>0
        assert row["peak_bytes"]==0 if dev else row["peak_bytes"]>0
        chosen = policy(row.get("executed",name))
        if name in schedules:
            assert chosen==schedules[name][seed]
            np.testing.assert_array_equal(tokens[i],tokens[names.index(chosen)])
        else:
            assert "executed" not in row
        if isinstance(chosen,tuple):
            rule,k = chosen
            source = {"easiest":"hardest","low_entropy":"entropy"}.get(rule,rule)
            values = np.asarray(rows[source,8]["scores"])
            assert values.shape==(16,) and np.isfinite(values).all()
            np.testing.assert_array_equal(row["scores"],values)
            order = np.argsort(-values,kind="stable")
            selected = (order[::-1] if rule in s.xs.REVERSE else order)[:k]
            np.testing.assert_array_equal(row["selected"],selected)
            expected = tokens[names.index(7)].copy()
            expected[selected] = tokens[names.index(9),selected]
            np.testing.assert_array_equal(tokens[i],expected)
        else:
            texts[name] = [decode(t) for t in tokens[i]]
            scores[name] = [scorer.score(ref,text)["rougeL"].fmeasure
                            for ref,text in zip(refs,texts[name],strict=True)]
        if isinstance(chosen,tuple):
            refined = set(selected)
            strings = [texts[9 if j in refined else 7][j] for j in range(16)]
            actual = [scores[9 if j in refined else 7][j] for j in range(16)]
        else:
            strings,actual = texts[chosen],scores[chosen]
        assert s.study.text_hash(strings)==row["text_sha256"]
        np.testing.assert_allclose(actual,row["rougeL"],rtol=0,atol=1e-12)
        metrics[name] = [row["seconds"],np.mean(actual)]
    return metrics


def phase(z, worker, phase, ids, seeds, schedules, refs, rules, decode, scorer):
    path = f"worker{worker}/{phase}"
    log = json.loads(z.read(path+".json"))
    names = (*s.ARMS,*schedules)
    assert tuple(map(policy,log["policies"]))==names
    plan = s.study.timing.Plan(names,(0,0),0,len(ids))
    with np.load(io.BytesIO(z.read(path+".npz")),allow_pickle=False) as data:
        tokens, x = data["tokens"],data["x"]
    result = []
    for i,(batch,seed,record,outputs,features) in enumerate(zip(ids,seeds,log["batches"],tokens,x,strict=True)):
        assert record["seed"]==seed and record["ids"]==batch.tolist()
        assert tuple(policy(r["policy"]) for r in record["timings"])==plan.order(worker,i)
        rows = {policy(r["policy"]):r for r in record["timings"]}
        result.append(verify_batch(rows,outputs,features,names,schedules,seed,
                                   [refs[j] for j in batch],rules,decode,scorer))
    return {p:np.asarray([v[p] for v in result]) for p in names}


def report(results):
    draws = prior.table.draws(prior.table.TEST)
    for k in s.WIDTHS:
        for prefix in ("schedule","expanded"):
            key = f"{prefix}_{k}"
            gain, control = [np.stack([r[p] for r in results]) for p in (("gain",k),key)]
            ratios = gain[:,:,0].mean(1)/control[:,:,0].mean(1)
            diff = 100*(gain[:,:,1]-control[:,:,1])
            print(key, "time ratios by device",ratios.tolist(),"ROUGE-L differences by device",
                  diff.mean(1).tolist(),"pooled and 95% interval",prior.table.interval(diff,draws))


def audit(z):
    assert len(z.namelist())==len(set(z.namelist()))
    assert hashlib.sha256(z.read("support.zip")).hexdigest()==PAYLOAD
    screen = json.loads(z.read("screen.json"))
    assert screen["test_articles"]==6048
    _,refs,parts = s.xs.corpus()
    fit,cal,test = s.study.partitions(parts,False)
    with TemporaryDirectory() as tmp:
        for w in (0,1):
            name = f"worker{w}/training.npz"
            path = Path(tmp)/name
            path.parent.mkdir()
            path.write_bytes(z.read("fit/"+name))
        rules,_,seconds = s.study.shared_fit(Path(tmp),fit,"cpu")
        assert all(t>0 and np.isfinite(t) for t in seconds)
    tok = prior.HFTokenizer(s.xs.tokenizer_path(),pad_token="<|pad|>",eos_token="<|endoftext|>")
    def decode(tokens):
        ids = tokens.tolist()
        if s.xs.EOS in ids:
            ids = ids[:ids.index(s.xs.EOS)]
        return tok.decode([t for t in ids if t!=s.xs.PAD],skip_special_tokens=True)
    scorer = s.RougeScorer(["rougeL"],use_stemmer=True)
    results = []
    for w in (0,1):
        lock = json.loads(z.read(f"worker{w}/locked.json"))
        assert lock["fit_sha256"]==screen["fit_sha256"] and lock["worker"]==w
        assert not lock["development"] and lock["device"]=="cuda" and "T4" in lock["hardware"]
        start = 3210000+1000*w
        split = start+len(cal[w])
        metrics = phase(z,w,"calibration",cal[w],range(start,split),{},refs,rules,decode,scorer)
        seeds = list(range(split,split+len(test[w])))
        mixes,schedules = s.lock({p:r.mean(0) for p,r in metrics.items()},seeds,w)
        assert lock["schedules"]==json.loads(json.dumps(schedules))
        for label,mix in mixes.items():
            for (a,b),(p,q) in zip(lock["mixes"][label],mix,strict=True):
                assert policy(a)==p and abs(b-q)<1e-10
        results.append(phase(z,w,"test",test[w],seeds,schedules,refs,rules,decode,scorer))
    report(results)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    if not __debug__:
        parser.error("Assertions must be enabled")
    with zipfile.ZipFile(parser.parse_args().path) as archive:
        audit(archive)
