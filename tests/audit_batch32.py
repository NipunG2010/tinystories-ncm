"""Read private v2 batch-32 ZIPs without extracting or executing their contents."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.extend(str(ROOT/p) for p in ("tests", "kaggle", "reproduction"))
import audit_optimized as prior
import batch32 as study
from optimized_table import envelope, interval
from timing_sensitivity import weights

PAYLOAD = "743faa1e3e989c9de25457d5187e644d64da0340cfd5230b0d823b046735290a"
check = prior.check


def compare(actual, expected):
    """Allow only numerical roundoff when checking archived JSON."""
    if isinstance(expected, dict):
        check(actual.keys() == expected.keys(), "report fields")
        for k, v in expected.items():
            compare(actual[k], v)
    elif isinstance(expected, (float, list)) and not isinstance(actual, bool):
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0, equal_nan=False)
    else:
        check(actual == expected, "report mismatch")


def frontier(x, y, cap):
    # The notebook marks a whole interval unavailable if any draw is infeasible.
    ok = x.min(1) <= cap
    result = np.full(len(cap), np.nan)
    result[ok] = envelope(x[ok], y[ok], cap[ok])
    return result


def limits(values):
    return interval(values) if np.isfinite(values).all() else None


def verify_forecast(table, gains, scores, prediction):
    """Rebuild the ordered gain curve and all control optima without using routed losses."""
    means = table.mean(0)
    order = np.argsort(-scores, kind="stable")
    ordered = np.take_along_axis(gains, order, axis=1)
    loss = means[0,1] - ordered.cumsum(1).mean(0)/32
    x, y = [np.broadcast_to(means[:100,j], (31,100)) for j in (0,1)]
    cap = means[100:,0]
    advantages = envelope(x,y,cap)-loss[:-1]
    for k, row in prediction["curve"].items():
        compare([row["seconds"],row["loss"],row["advantage"]], [cap[k-1],loss[k-1],advantages[k-1]])
    best = prediction["best"]
    compare(advantages[best-1], float(advantages.max()))
    check(prediction["use_selector"] == (advantages[best-1] > 0), "calibration decision")


def verify_results(table, names, prediction, worker, session, report):
    """Independent supporting-line calculation against the notebook's pair search."""
    k = prediction["best"]
    check(report["primary"] == str(k), "primary width")
    n = len(table)
    w = weights(np.random.default_rng(3510000+10*session+worker), n)
    m = (w @ table.reshape(n,-1)).reshape(len(w),len(names),3)
    advantages = {}
    for width in dict.fromkeys((k, 24, "latent_24")):
        latent = width == "latent_24"
        menu = m[:, :69 if latent else 100]
        selected = m[:,names.index(width if latent else f"gain_{width}")]
        executed = m[:,names.index("untrained_24" if latent else f"schedule_{width}")]
        ratio = float(selected[0,0]/executed[0,0])
        row = dict(time_ratio=ratio, passed=.98 <= ratio <= 1.02)
        for j, scorer in enumerate(("gpt2","pythia"),1):
            x, y = menu[:,:,0], menu[:,:,j]
            delta = frontier(x,y,selected[:,0])-selected[:,j]
            advantages[width,scorer] = delta
            row[scorer] = dict(gain_at_time=limits(delta),
                               gain_vs_executed=limits(executed[:,j]-selected[:,j]),
                               margin_ms=limits(1000*(frontier(y,x,selected[:,j])-selected[:,0])))
            row["passed"] = bool(row["passed"] and all(v is not None and v[1]>0 for v in row[scorer].values()))
        compare(report[str(width)], row)
    for j, scorer in enumerate(("gpt2","pythia"),1):
        compare(report["difference"][scorer], limits(advantages[k,scorer]-advantages[24,scorer]))
        x, y = [np.broadcast_to(m[0,:100,c], (31,100)) for c in (0,j)]
        observed = envelope(x,y,m[0,100:131,0])-m[0,100:131,j]
        result = report["widths"][scorer]
        compare(result["advantage"], observed.tolist())
        best = result["best"]
        check(1 <= best <= 31 and result["hit"] == (best == k), "observed width")
        compare(observed[best-1], float(observed.max()))
        compare(result["regret"], float(observed.max()-observed[k-1]))
        check(result["sign_correct"] == (prediction["use_selector"] == (observed[k-1]>0)), "forecast sign")


def audit_fit(z, prefix, seeds, corpus, hashes):
    rows = json.loads(z.read(prefix+"fit.json"))
    new = set(rows["hashes"])
    check(rows["seeds"] == seeds and len(rows["hashes"]) == len(new) == 128
          and hashes.isdisjoint(new), "fit batches")
    hashes.update(new)
    losses = []
    for key in ("direct","refined"):
        check([(r["seed"],r["index"]) for r in rows[key]] == [(s,i) for s in seeds for i in range(32)]
              and all(0 < r["scored_tokens"] <= 127 for r in rows[key]), "fit labels")
        losses.append(np.array([r["nll"]/r["scored_tokens"] for r in rows[key]]))
    target = losses[0]-losses[1]
    with np.load(io.BytesIO(z.read(prefix+"fit.npz")), allow_pickle=False) as fit:
        x = fit["x"]
        check(x.shape == (4096,1153) and np.isfinite(target).all(), "fit features")
        np.testing.assert_array_equal(target, fit["target"])
        penalty = (4.,1.)[corpus]
        for name, features, a, b in (("gain",x,1.,.001), ("latent",x[:,1:],penalty,penalty)):
            expected = study.o.gain.fit_targets(features, target, latent_penalty=a, entropy_penalty=b)
            np.testing.assert_allclose(fit[name], expected, rtol=1e-5, atol=1e-6)


def shared_refinement(z, prefix, test, seeds, schedules, table, tokens, ids, width):
    """Post hoc sensitivity to FP16 differences between subset and full-batch refinement."""
    names = test.policies
    direct, refined = names.index("direct"), names.index("mean12")
    shared = ids.copy()
    for name in study.ARMS[7:]:
        col = names.index(name)
        chosen = np.any(tokens[:,col] != tokens[:,direct], axis=-1)
        shared[:,col] = np.where(chosen, ids[:,refined], ids[:,direct])
        if name in (f"gain_{width}", "latent_24"):
            different = np.any(tokens[:,col] != tokens[:,refined], axis=-1) & chosen
            print(name, "selected rows differing from whole refinement", different.sum(), "/", chosen.sum())
    for label, choices in schedules.items():
        cols = [names.index(choices[seed]) for seed in seeds]
        shared[:,names.index(label)] = shared[np.arange(len(seeds)), cols]
    elapsed = table[:,:,0].mean(0)
    for scorer in study.o.SCORERS:
        scores = np.load(io.BytesIO(z.read(prefix+"test/"+scorer+".npy")), allow_pickle=False)
        nll, length = scores.astype(float).T
        loss = (nll/length)[shared].mean(axis=(0,2))
        for name, label, menu in ((f"gain_{width}",f"schedule_{width}",study.CONTROLS),
                                  ("latent_24","untrained_24",study.UNTRAINED)):
            k = names.index(name)
            cols = [names.index(p) for p in menu]
            best = envelope(elapsed[None,cols],loss[None,cols],elapsed[[k]])[0]
            print("Shared-row replay", name, scorer, "gain at time", best-loss[k],
                  "vs executed choices", loss[names.index(label)]-loss[k])


def audit_worker(z, worker, session, hashes, report):
    prefix = f"worker{worker}/"
    def read(name):
        return json.loads(z.read(prefix+name+".json"))
    meta = read("manifest")
    corpus = worker ^ (session-1)
    task = ("tinystories","lm1b-small")[corpus]
    train = study.plan(session,"fit").seeds(worker)
    cal = study.plan(session,"calibration").seeds(worker)
    check(meta["session"] == session and meta["worker"] == worker and meta["corpus"] == task
          and meta["graphs_verified"] and meta["rotations"] == 2 and meta["batch"] == 32
          and meta["hardware"] == "Tesla T4" and meta["rules"] == list(study.RULES)
          and meta["graph_pool"] == "shared sequential refinement v2"
          and meta["revisions"] == study.o.ts.REVISIONS and meta["pythia"] == study.o.rescore.REVISION
          and meta["bert"] == (study.o.transfer.BERT_REVISION if corpus else None)
          and meta["transformers"] == "4.57.3"
          and meta["config_sha256"] == prior.digest(study.o.transfer.config_path(corpus).read_text(encoding="utf8").encode())
          and meta["fit_seeds"] == train and meta["calibration_seeds"] == cal, "manifest")
    check(read("summary") == report, "screen differs from worker")
    audit_fit(z, prefix, train, corpus, hashes)
    def panel(phase, seeds, names):
        data = prior.read_panel(z,prefix,phase,hashes,seeds,names,study.ARMS,study.RULES,32)
        prior.audit_text(data[1], data[2], data[3], corpus)
        return data
    table, _, _, _, gains, ranks, drafts = panel("calibration", cal, study.ARMS)
    np.testing.assert_array_equal(gains, np.load(io.BytesIO(z.read(prefix+"calibration/paired_gains.npy")),
                                                allow_pickle=False))
    pred, test, counts, schedules = study.lock(table, gains, ranks, worker, session, 2)
    verify_forecast(table, gains, ranks, pred)
    lock = read("locked")
    compare(lock["prediction"], json.loads(json.dumps(pred)))
    compare(lock["means"], {p: table[:,i].mean(0).tolist() for i,p in enumerate(study.CONTROLS)})
    seeds = test.seeds(worker)
    check(lock["hashes"] == drafts and lock["test_seeds"] == seeds and lock["policies"] == list(test.policies)
          and lock["assignments"] == json.loads(json.dumps(schedules)), "calibration lock")
    table, tokens, ids, texts, *_ = panel("test", seeds, test.policies)
    metrics = read("metrics")
    for label, choices in schedules.items():
        cols = [test.policies.index(choices[s]) for s in seeds]
        np.testing.assert_array_equal(tokens[:,test.policies.index(label)],tokens[np.arange(len(seeds)),cols])
    for label in (*schedules, "latent_24", *(f"gain_{k}" for k in counts)):
        col = test.policies.index(label)
        prior.check_metrics(texts, ids[:,col], metrics[label])
        compare(metrics[label]["mean_ms"], float(1000*table[:,col,0].mean()))
        compare(metrics[label]["p95_ms"], float(1000*np.quantile(table[:,col,0], .95)))
        compare(metrics[label]["losses"], dict(zip(study.o.SCORERS,table[:,col,1:].mean(0).tolist())))
    verify_results(table, test.policies, pred, worker, session, report)
    shared_refinement(z, prefix, test, seeds, schedules, table, tokens, ids, counts[0])
    print(task, "width", counts[0], "full", report[str(counts[0])]["passed"],
          "latent", report["latent_24"]["passed"], "vs 24", report["difference"])


def audit(path, hashes):
    with path.open("rb") as file:
        print(path.name, hashlib.file_digest(file,"sha256").hexdigest())
    with zipfile.ZipFile(path) as z:
        check(len(set(z.namelist())) == len(z.infolist()) and "screen.json" in z.namelist(), "partial or duplicate")
        check(prior.digest(z.read("support.zip")) == PAYLOAD, "unexpected v2 payload")
        session = json.loads(z.read("worker0/manifest.json"))["session"]
        check(session in (1,2), "session")
        screen = json.loads(z.read("screen.json"))
        reports = screen["results"]
        check(len(reports) == 2, "worker count")
        for worker, report in enumerate(reports):
            audit_worker(z, worker, session, hashes, report)
        check(screen["joint_pass"] == all(r[r["primary"]]["passed"] for r in reports), "joint screen")
        print("Audited session", session, "full screen", screen["joint_pass"],
              "latent screen", all(r["latent_24"]["passed"] for r in reports))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    seen = set()
    for path in parser.parse_args().archives:
        audit(path, seen)
