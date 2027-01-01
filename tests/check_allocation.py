"""Exercise the actual T4 notebook payloads, worker barriers and independent adaptive audit."""
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import Mock, patch
import zipfile

import nbformat
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tests"))


def notebook(name, work):
    folder = work/name
    folder.mkdir()
    path = ROOT/f"results/tinystories/allocation-kit/NCM-{name}-T4x2.ipynb"
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    for cell in book.cells[1:]:
        compile(cell.source,cell.id,"exec")
    scope = dict(globals(), work=work, folder=folder, output=work, start=time.monotonic())
    exec(book.cells[2].source,scope)
    with zipfile.ZipFile(folder/"support.zip") as z:
        for entry in z.namelist():
            if entry.startswith("kaggle/ranking"):
                assert name=="adaptive-v1"
            else:
                assert z.read(entry)==(ROOT/entry).read_text(encoding="utf8").encode()
    # Run the actual launcher, including cleanup on worker failure.
    good = Mock()
    good.poll.return_value = 0
    bad = Mock()
    bad.poll.return_value = 1
    other = Mock()
    other.poll.return_value = None
    jobs = [bad,other] if name=="adaptive-v1" else [good,good,bad,other]
    scope["subprocess"] = Mock()
    with patch.object(scope["subprocess"],"Popen",side_effect=jobs) as start:
        with np.testing.assert_raises_regex(RuntimeError,"Worker failed"):
            exec(book.cells[3].source, scope)
        calls = start.call_args_list
        assert len(calls)==len(jobs)
        for i,c in enumerate(calls):
            assert c.kwargs["env"]["CUDA_VISIBLE_DEVICES"]==str(i%2)
            assert c.args[0][-1]==str(i%2)
            assert Path(c.args[0][2]).exists()
        if len(jobs)==4:
            assert "--prepare" in calls[0].args[0] and "--prepare" in calls[1].args[0]
            assert calls[2].args[0][2].endswith("xsum_subsets.py")
        other.terminate.assert_called_once()
        assert (work/(name+"-partial.zip")).exists() and not (work/(name+".zip")).exists()
    return hashlib.sha256(scope["support"]).hexdigest()


def check_adaptive(work, payload):
    sys.path.insert(0,str(work/"kaggle"))
    import audit_spark as audit
    s = audit.s
    assert s.o.ts.ROOT==work and payload==audit.PAYLOAD
    rng = np.random.default_rng(43)
    n = len(s.TEST)
    p = s.o.t.Plan(s.TEST,(4150000,4151000),0,n)
    # Benchmarks and both selectors reach feasible frontiers in every draw.
    table = rng.uniform(1,2,(n,n,3))
    table[:,0]=[.5,2.,2.]
    table[:,2]=[2.,.5,.5]
    report = s.evaluate(table,p,1)
    audit.verify_report(table,1,report)
    report["latent_12"]["time_ratio"] += .01
    with np.testing.assert_raises(AssertionError):
        audit.verify_report(table,1,report)
    scores = np.repeat(np.linspace(-1,1,n)[:,None],16,axis=1)
    gate = {"adjustment":[0.]*17}
    k = (s.cumulative(scores)+gate["adjustment"]).argmax(1)
    tokens = np.tile(np.arange(n),(n,1))
    tokens[:,s.TEST.index(s.ADAPTIVE)] = [s.TEST.index(s.WIDTHS[i]) for i in k]
    cal = table[:57,:57,:2].copy()
    _,schedules = s.lock(cal,p,1)
    for label,assignments in schedules.items():
        tokens[:,s.TEST.index(label)] = [s.TEST.index(assignments[seed]) for seed in p.seeds(1)]
    buffer = io.BytesIO()
    np.savez(buffer,**{s.ADAPTIVE:k})
    with zipfile.ZipFile(io.BytesIO(),"w") as z:
        z.writestr("measurements.npz",buffer.getvalue())
        z.writestr("width_histogram.json",json.dumps(np.bincount(k,minlength=17).tolist()))
        args = (z,"",s.TEST,gate,scores,tokens,schedules,p.seeds(1))
        audit.verify_decisions(*args)
        tokens[0,s.TEST.index(s.ADAPTIVE)] += 1
        with np.testing.assert_raises(AssertionError):
            audit.verify_decisions(*args)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    with TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        xsum = work/"xsum"
        adaptive = work/"adaptive"
        xsum.mkdir()
        adaptive.mkdir()
        notebook("xsum-subsets-v1",xsum)
        subprocess.run([sys.executable,"-I","-c",
                        "import sys; sys.path.insert(0,'kaggle'); import xsum_subsets as x; "
                        "assert x.study.MANIFEST.is_file() and len(x.ARMS)==81 and x.xs.CONFIG.is_file()"],
                       cwd=xsum,check=True)
        check_adaptive(adaptive,notebook("adaptive-v1",adaptive))
    print("Passed notebook packaging, failure recovery, routing and paired bootstrap checks")
