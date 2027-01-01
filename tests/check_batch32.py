"""Rehearse both batch-32 notebooks offline using their actual embedded sources."""
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
import zipfile

import nbformat
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_optimized import ROOT, tiny


def unpack(work):
    for s in (1,2):
        path = ROOT/f"results/tinystories/batch32-kit/NCM-batch32-s{s}-T4x2-v2.ipynb"
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        for cell in book.cells[1:]:
            compile(cell.source, cell.id, "exec")
        scope = dict(base64=base64, hashlib=hashlib, io=io, zipfile=zipfile, work=work, folder=work)
        exec(book.cells[2].source, scope)
        assert f'batch32-s{s}' in book.cells[3].source and f'str(gpu), "{s}"' in book.cells[3].source
        # The issued v2 notebooks predate adaptive routing in optimized.py.
        issued = "743faa1e3e989c9de25457d5187e644d64da0340cfd5230b0d823b046735290a"
        digest = hashlib.sha256((work/"support.zip").read_bytes()).hexdigest()
        with zipfile.ZipFile(work/"support.zip") as archive:
            for name in archive.namelist():
                assert Path(name).suffix in (".py", ".yaml") or name == "runtime/LICENSE"
                if name == "kaggle/optimized.py" and digest == issued:
                    assert hashlib.sha256(archive.read(name)).hexdigest() == "a311cbe50183afd4fbe3328e18f5e2b9be8dd8a6cb02589b12c5d028ff3038d4"
                    continue
                assert archive.read(name) == (ROOT/name).read_text(encoding="utf8").encode()


def check_capture(m):
    """Check pool ownership and the actual capture arguments without a CUDA device."""
    runner = m.o.CUDAGraphRunner
    with patch.object(torch, "cuda") as cuda, patch.object(torch.random, "fork_rng"), \
            patch.object(m.o, "CUDAGraphRunner", wraps=runner) as stages:
        m.o.pipeline(None, {}, True, batch=m.B, routes=m.ROUTES)
        shared = (cuda.graph_pool_handle.return_value, cuda.Stream.return_value)
        cuda.graph_pool_handle.assert_called_once_with()
        cuda.Stream.assert_called_once_with()
        captures = [c.kwargs["shared_capture"] for c in stages.call_args_list]
        assert captures.count(shared) == 31 + len(m.o.t.MEAN_LEVELS)
        assert captures.count(None) == 4 + len(m.RULES) + 1
        private_stream = cuda.Stream.return_value = MagicMock()
        x = MagicMock(device=torch.device("cuda:0"), shape=(32,), dtype=torch.float32)
        for capture in (shared, None):
            stage = runner(lambda a, b: a, shared_capture=capture)
            stage(x)
            stage(x)
            assert stage.replay_count == 2
            assert cuda.graph.call_args.kwargs["pool"] is (shared[0] if capture else None)
            assert cuda.graph.call_args.kwargs["stream"] is (shared[1] if capture else private_stream)
        assert cuda.graph.call_count == 2 and cuda.Stream.call_count == 2


def exercise(m, worker, chosen):
    n = len(m.ARMS)
    assert n == 131 and len(m.CONTROLS) == 100 and len(m.UNTRAINED) == 69
    table = np.full((n, n, 2), [3., 5.])
    table[:, m.ARMS.index("direct")] = [1., 4.]
    table[:, m.ARMS.index("mean12")] = [2., 3.]
    table[:, m.ARMS.index("latent_24")] = [1.75, 3.25]
    for k in m.WIDTHS:
        table[:, m.ARMS.index(f"gain_{k}"), 0] = 1+k/32
    scores = np.tile(np.arange(32.), (n,1))
    gains = np.tile([.75]*(32-chosen)+[.75+8/chosen]*chosen, (n,1))
    pred, plan, counts, schedules = m.lock(table, gains, scores, worker, worker+1, 1)
    assert pred["best"] == chosen and len(schedules) == (2 if chosen == 24 else 3)
    assert pred["latent_mix"] == {"direct": .25, "mean12": .75}
    assert list(schedules["untrained_24"].values()).count("mean12") == round(.75*plan.test)
    assert json.dumps([pred, schedules], allow_nan=False)
    assert all(len(set(c)) == plan.test for c in zip(*(plan.order(worker, i) for i in range(plan.test))))
    o = m.o
    runtime = tiny(o, worker)
    params = {r: torch.stack((torch.zeros(d),torch.ones(d),torch.randn(d)))
              for r,d in (("latent",72),("gain",73))}
    run = o.pipeline(runtime, params, False, batch=32, routes=m.ROUTES)
    initial = torch.arange(32).view(-1,1)
    short = m.Plan(plan.policies, plan.starts, 0, 1)
    with TemporaryDirectory() as folder, patch.object(o.t,"initial_codes",return_value=initial), \
            patch.object(torch.cuda,"synchronize"):
        path = Path(folder)
        o.measure(path, runtime, run, worker, short, schedules, batch=32, routes=m.ROUTES)
        with np.load(path/"measurements.npz") as a:
            tokens = a["tokens"][0]
            orders = np.argsort(-a["rankings"][0], kind="stable")
        for p,(r,k) in m.ROUTES.items():
            rows = orders[m.RULES.index(r),:k]
            expected = tokens[m.ARMS.index("direct")].copy()
            expected[rows] = tokens[m.ARMS.index("mean12")][rows]
            np.testing.assert_array_equal(tokens[m.ARMS.index(p)], expected)
    panel = np.full((plan.test, plan.test, 3), [3.,5.,5.])
    for i,p in enumerate(m.ARMS):
        panel[:,i] = table[0,i,[0,1,1]]
        if p.startswith("gain_"):
            k = int(p.split("_")[1])
            panel[:,i,1:] = pred["curve"][k]["loss"]
    for k in counts:
        panel[:,plan.policies.index(f"schedule_{k}")] = [1+k/32,4-k/32,4-k/32]
    panel[:,plan.policies.index("untrained_24")] = [1.75,3.25,3.25]
    result = m.evaluate(panel, plan, counts, worker, worker+1, pred, 120.)
    from audit_batch32 import verify_forecast, verify_results
    verify_forecast(table, gains, scores, pred)
    verify_results(panel, plan.policies, pred, worker, worker+1, result)
    assert result[str(chosen)]["passed"] and result["widths"]["pythia"]["hit"]
    assert not result["latent_24"]["passed"]
    panel[:,plan.policies.index("latent_24"),1:] -= .05
    probe = o.analyze(panel, worker, plan=plan, controls=m.UNTRAINED, counts=(24,),
                      selector="latent", comparator="untrained")["24"]
    assert probe["passed"]
    np.testing.assert_allclose(probe["pythia"]["margin_ms"], 50., atol=1e-9)
    assert (result["difference"]["gpt2"][1] > 0) == (chosen != 24)
    json.dumps(result, allow_nan=False)
    print(worker, "verified count", chosen, "paths", plan.test, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with TemporaryDirectory() as folder, torch.inference_mode():
        work = Path(folder).resolve()
        unpack(work)
        sys.path.insert(0, str(work/"kaggle"))
        import batch32 as m
        assert m.o.ts.ROOT == work
        check_capture(m)
        used = set()
        for s in (1,2):
            for w in (0,1):
                for stage in ("fit","calibration","test"):
                    seeds = m.plan(s,stage,("schedule_24","schedule_1","untrained_24"),3).seeds(w)
                    assert used.isdisjoint(seeds)
                    used.update(seeds)
        exercise(m,0,7)
        exercise(m,1,24)
