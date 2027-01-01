"""Exercise the actual Spark bundle offline. Optional replay uses the audited T4 ZIP."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import zipfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_optimized import ROOT, tiny


def replay(path):
    from audit_optimized import SHA
    from optimized_table import envelope
    with path.open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == SHA
    with zipfile.ZipFile(path) as z:
        for w in (0, 1):
            def panel(phase):
                folder = f"worker{w}/{phase}/"
                table = np.load(io.BytesIO(z.read(folder+"table.npy")))
                with np.load(io.BytesIO(z.read(folder+"measurements.npz"))) as saved:
                    assert tuple(saved["policies"][:len(o.ARMS)]) == o.ARMS
                    return table[:, :len(o.ARMS)], saved["rankings"][:, o.RULES.index("latent")]
            dev, scores = panel("calibration")
            gate = s.fit_gate(dev, scores)
            test, scores = panel("test")
            k = (s.cumulative(scores)+gate["adjustment"]).argmax(1)
            selected = test[np.arange(len(test)), [o.ARMS.index(s.WIDTHS[j]) for j in k]]
            menu = test.mean(0)
            margins = [1000*(o.fastest(menu[None,:,0], menu[None,:,j], selected[:,j].mean(keepdims=True))[0]
                             - selected[:,0].mean()) for j in (1, 2)]
            print(w, "Exploratory headroom ms before gate overhead", margins, flush=True)
            np.testing.assert_allclose(margins, ((.391,.421),(.290,.271))[w], atol=.001)
            # Freeze the gate. Re-optimize the competing mixture in each
            # paired test resample. No extra cost for routing is charged.
            hist = np.bincount(k,minlength=17)
            print(w, "Width counts", hist.tolist(), "mean", k.mean())
            np.testing.assert_array_equal(hist[[0,12]], ((298,644),(255,582))[w])
            n = len(test)
            values = np.concatenate((test,selected[:,None]),axis=1)
            rng = np.random.default_rng(2260000+w)
            draws = np.empty((10000,values.shape[1],3))
            for start in range(0,len(draws),500):
                weights = rng.multinomial(n,np.full(n,1/n),500)
                draws[start:start+500] = (weights @ values.reshape(n,-1)/n).reshape(500,-1,3)
            for j,name in enumerate(o.SCORERS,1):
                costs = envelope(draws[:,:-1,j],draws[:,:-1,0],draws[:,-1,j])
                lower,upper = np.quantile(1000*(costs-draws[:,-1,0]),[.025,.975])
                print(w, name, "conditional 95% pre-dispatch margin (ms)", lower, upper)


def check(work):
    assert o.ts.ROOT == work
    assert (len(o.ARMS), len(s.UNTRAINED), len(s.CAL), len(s.TEST)) == (56, 37, 57, 59)
    assert s.choose_rotations(5000, 500) == 3
    try:
        s.choose_rotations(500, 500)
    except TimeoutError:
        pass
    else:
        raise AssertionError("Infeasible deadline accepted")
    scores = np.repeat(np.array([[-1.], [1.]]), 16, axis=1)
    dev = np.ones((2, 56, 2))
    dev[:, [o.ARMS.index(p) for p in s.WIDTHS], 0] = np.arange(1,18)
    choose = s.router(s.fit_gate(dev, scores))
    assert [choose(torch.tensor(row)) for row in scores] == [0, 16]
    assert choose(torch.zeros(16)) == 0
    dev[:, [o.ARMS.index(p) for p in s.WIDTHS], 1] = np.arange(17,0,-1)
    gate = s.fit_gate(dev, scores)
    assert gate["price"] > 0
    choices = (s.cumulative(scores)+gate["adjustment"]).argmax(1)
    assert np.mean(np.array(gate["costs"])[choices]) <= gate["budget"]
    plan = o.t.Plan(s.TEST, (4050000, 4051000), 0, 59)
    cal = np.ones((57,57,2))
    cal[:,0] = [.5, 1.5]
    cal[:,2] = [1.5, .25]
    mixes, schedules = s.lock(cal, plan, 0)
    assert all(m == {"direct": .5, "mean12": .5} for m in mixes.values())
    json.dumps([gate, mixes, schedules], allow_nan=False)
    runtime = tiny(o, 0)
    params = {key: torch.stack((torch.zeros(d),torch.ones(d),torch.randn(d)))
              for key,d in (("latent",72),("gain",73),("tuned",73))}
    routes = dict(o.ROUTES)
    run = o.pipeline(runtime, params, False, routes=routes)
    initial = torch.arange(16).view(-1,1)
    for k in (0, 8, 16):
        routes[s.ADAPTIVE] = ("latent", lambda values: k)
        torch.manual_seed(10)
        expected = run(initial, s.WIDTHS[k])[0]
        torch.manual_seed(10)
        tokens, _, _, selected = run(initial, s.ADAPTIVE)
        assert torch.equal(tokens, expected) and len(selected) == k
    routes[s.ADAPTIVE] = ("latent", s.router(gate))
    short = o.t.Plan(plan.policies, plan.starts, 0, 1)
    with patch.object(o.t, "initial_codes", return_value=initial), patch.object(torch.cuda, "synchronize"):
        o.measure(work, runtime, run, 0, short, schedules, routes=routes)
    with np.load(work/"measurements.npz") as saved:
        expected = s.cumulative(saved["rankings"][:,2])+gate["adjustment"]
        np.testing.assert_array_equal(saved[s.ADAPTIVE], expected.argmax(1))
    import launch_spark
    with patch.object(launch_spark.shutil, "disk_usage", return_value=type("Disk", (), {"free": 20*2**30})), \
            patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("spark", 10)):
        try:
            launch_spark.launch()
        except subprocess.TimeoutExpired:
            pass
        assert (work/"spark-v1-partial.zip").exists() and not (work/"spark-v1.zip").exists()


if __name__ == "__main__":
    sys.path.append(str(ROOT/"reproduction"))
    torch.set_num_threads(2)
    with TemporaryDirectory() as directory, torch.inference_mode():
        work = Path(directory).resolve()
        with zipfile.ZipFile(ROOT/"results/tinystories/spark-kit/NCM-Spark-v1.zip") as archive:
            for name in archive.namelist():
                assert (work/name).resolve().is_relative_to(work)
                # The original Spark kit predates the optional two-T4 launcher.
                if name == "kaggle/spark.py" and hashlib.sha256(archive.read(name)).hexdigest() == (
                        "cb259b451406fdeaf1177a33e41953ec6d409703750a5fa21f198f1cab4c0395"):
                    continue
                if name not in ("kaggle/ranking0.npz", "kaggle/ranking1.npz"):
                    assert archive.read(name) == (ROOT/name).read_text(encoding="utf8").encode()
            archive.extractall(work)
        sys.path.insert(0, str(work/"kaggle"))
        import spark as s
        o = s.o
        if len(sys.argv) == 2:
            replay(Path(sys.argv[1]))
        check(work)
    print("Spark CPU checks passed")
