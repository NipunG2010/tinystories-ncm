"""Validate a private Spark or adaptive T4 archive without executing returned code."""
import argparse
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend(str(ROOT/p) for p in ("tests","kaggle","reproduction"))
from audit_batch32 import prior, check, compare, frontier, limits, weights
import spark as s

o = s.o
PAYLOAD = "5a36f78ed8f3856eef18e5d9533d5a2d3380da52223b5937352d136ef6822e33"
SPARK_KITS = {
    "3aab00fb32ca9edc7d7c45e7568b1cf99f566aa480ee669aa35e265ff5215cdd",
    "0eac4344d9af98c3450166ac4c403c9a2c0fd847af98b21095c1838717670b3f",
}


def verify_report(table, worker, report):
    """Replay each bootstrap with a supporting-line search instead of pair enumeration."""
    w = weights(np.random.default_rng(4070000+worker), len(table))
    m = (w @ table.reshape(len(table),-1)).reshape(len(w),len(s.TEST),3)
    expected = {}
    for policy, label, controls in ((s.ADAPTIVE,"static_8",o.ARMS),
                                     ("latent_12","untrained_12",s.UNTRAINED)):
        menu = m[:,[s.TEST.index(p) for p in controls]]
        selector, executed = (m[:,s.TEST.index(p)] for p in (policy,label))
        ratio = float(selector[0,0]/executed[0,0])
        row = dict(time_ratio=ratio, passed=.98 <= ratio <= 1.02)
        for j, name in enumerate(o.SCORERS,1):
            x, y = menu[:,:,0], menu[:,:,j]
            row[name] = dict(gain_vs_executed=limits(executed[:,j]-selector[:,j]),
                             gain_at_time=limits(frontier(x,y,selector[:,0])-selector[:,j]),
                             margin_ms=limits(1000*(frontier(y,x,selector[:,j])-selector[:,0])))
            row["passed"] = bool(row["passed"] and all(v is not None and v[1]>0 for v in row[name].values()))
        expected[policy] = row
    compare(report, expected)
    return {k:v["passed"] for k,v in expected.items()}


def verify_decisions(z, prefix, names, gate, scores, tokens, schedules, seeds):
    # Reconstruct each width from sorted prefix sums independently of the router.
    cumulative = np.sort(scores.astype(float), axis=1)[:,::-1].cumsum(1)/16
    k = (np.column_stack((np.zeros(len(scores)),cumulative))+gate["adjustment"]).argmax(1)
    with np.load(io.BytesIO(z.read(prefix+"measurements.npz")), allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw[s.ADAPTIVE], k)
    np.testing.assert_array_equal(json.loads(z.read(prefix+"width_histogram.json")), np.bincount(k,minlength=17))
    paths = {s.ADAPTIVE: [s.WIDTHS[i] for i in k]}
    paths.update({p:[assignments[i] for i in seeds] for p,assignments in schedules.items()})
    for label, choices in paths.items():
        cols = [names.index(p) for p in choices]
        np.testing.assert_array_equal(tokens[:,names.index(label)], tokens[np.arange(len(k)),cols])


def audit_worker(z, worker, hashes, t4, sources):
    base = f"card{worker}/" if t4 else ""
    prefix = base+f"worker{worker}/"
    def read(name):
        return json.loads(z.read(prefix+name+".json"))
    env = json.loads(z.read(base+"environment.json"))
    check(env["batch"]==16 and env["revisions"]==o.ts.REVISIONS and env["bert"]==o.transfer.BERT_REVISION
          and env["pythia"]==o.rescore.REVISION and env["transformers"]=="4.57.3", "model revisions")
    if t4:
        check("T4" in env["hardware"] and env["capability"]==[7,5], "expected T4")
    else:
        check("GB10" in env["hardware"] and env["platform"]=="aarch64", "expected Spark")
    meta = read("manifest")
    check(meta["corpus"]==o.transfer.TASKS[worker] and meta["graphs_verified"] is True and meta["peak_bytes"]>0
          and meta["ranking_sha256"]==sources[f"kaggle/ranking{worker}.npz"], "model manifest")
    locked = read("locked")
    r = locked["rotations"]
    check(type(r) is int and r in ((9,) if t4 else (1,3,6,9)), "rotations")
    offset = 100000 if t4 else 0
    def plan(names, start, rotations=1):
        return o.t.Plan(names, (start+offset,start+1000+offset), 0, rotations*len(names))
    def panel(phase, p, gate=None, schedules=None):
        seeds = p.seeds(worker)
        table,tokens,ids,texts,*_ = prior.read_panel(z,prefix,phase,hashes,seeds,p.policies,o.ARMS,o.RULES,16)
        prior.audit_text(tokens,ids,texts,worker)
        folder = prefix+phase+"/"
        with np.load(io.BytesIO(z.read(folder+"measurements.npz")),allow_pickle=False) as raw:
            scores = raw["rankings"][:,o.RULES.index("latent")]
        if gate is not None:
            verify_decisions(z,folder,p.policies,gate,scores,tokens,schedules or {},seeds)
        if phase=="test":
            metrics = read("metrics")
            for label in (s.ADAPTIVE,"latent_12",*schedules):
                j = p.policies.index(label)
                prior.check_metrics(texts,ids[:,j],metrics[label])
                compare(metrics[label]["mean_ms"], float(1000*table[:,j,0].mean()))
                compare(metrics[label]["p95_ms"], float(1000*np.quantile(table[:,j,0],.95)))
                compare(metrics[label]["losses"], dict(zip(o.SCORERS,table[:,j,1:].mean(0).tolist())))
        return table, scores
    gate = s.fit_gate(*panel("development",plan(o.ARMS,4020000)))
    compare(read("gate"),gate)
    cal,_ = panel("calibration",plan(s.CAL,4040000),gate)
    test = plan(s.TEST,4050000,r)
    mixes, schedules = s.lock(cal,test,worker)
    compare(locked["mixes"],mixes)
    check(locked["seeds"]==test.seeds(worker) and locked["assignments"]==json.loads(json.dumps(schedules)),
          "locked schedule mismatch")
    table,_ = panel("test",test,gate,schedules)
    report = read("summary")
    results = verify_report(table,worker,report)
    if t4:
        check(json.loads(z.read(base+"screen.json"))==results, "worker screen")
    print(meta["corpus"],r,"rotations",json.dumps(report,indent=2))
    return r, results


def audit(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        check(len(names)==len(set(names)) and "screen.json" in names, "partial or duplicate output")
        t4 = "support.zip" in names
        if t4:
            payload = z.read("support.zip")
            check(prior.digest(payload)==PAYLOAD, "unexpected T4 payload")
        else:
            payload = (ROOT/"results/tinystories/spark-kit/NCM-Spark-v1.zip").read_bytes()
            check(prior.digest(payload) in SPARK_KITS, "unexpected Spark kit")
        with zipfile.ZipFile(io.BytesIO(payload)) as kit:
            sources = {p:prior.digest(kit.read(p)) for p in kit.namelist() if p.endswith((".py",".npz",".yaml"))}
        if not t4:
            check(json.loads(z.read("inputs.json"))==sources, "Spark inputs")
        seen = set()
        a,b = [audit_worker(z,w,seen,t4,sources) for w in (0,1)]
        check(a[0]==b[0], "different rotation counts")
        result = {k:a[1][k] and b[1][k] for k in a[1]}
        check(json.loads(z.read("screen.json"))==result, "joint screen")
        print("Verified joint screens", result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    audit(parser.parse_args().path)
