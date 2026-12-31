"""Check the portable notebook, paired generation, scheduling and statistical gate offline."""
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

import nbformat
import numpy as np
import torch
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]


def notebook():
    import base64
    import hashlib

    path = ROOT/"results/tinystories/optimized-kit/NCM-optimized-T4x2.ipynb"
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        folder = work/"optimized-v1"
        folder.mkdir()
        scope = dict(work=work, folder=folder, base64=base64, hashlib=hashlib,
                     io=io, zipfile=zipfile, shutil=shutil)
        for i, cell in enumerate(book.cells):
            if cell.cell_type == "code":
                code = compile(cell.source, cell.id, "exec")
                if i in (3, 4):
                    exec(code, scope)
        # Keep checking the original issued notebook after the shared runner evolves.
        issued = "f1699a3d35c7ab5e9b01e63526c80dc589d12a1aba996f94f414feeead0323fe"
        if hashlib.sha256(path.read_bytes()).hexdigest() != issued:
            assert (folder/"optimized.py").read_text() == (ROOT/"kaggle/optimized.py").read_text()
        with zipfile.ZipFile(folder/"support.zip") as archive:
            assert archive.testzip() is None
            assert all(Path(name).suffix in (".py", ".yaml", ".npz") or name == "runtime/LICENSE"
                       for name in archive.namelist())
        subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), str(work)], cwd=work, check=True)


def tiny(o, worker):
    from models.next_concept import NextConceptTransformer
    from models.vqvae import VQVAE
    torch.manual_seed(101)
    cfg = OmegaConf.load(o.transfer.config_path(worker))
    cfg.model.update(n_layer=2, n_embd=48, n_head=3, vocab_size=[32]*(11+worker))
    cfg.tokenizer.vqvae.update(embed_dim=24, in_vocab_size=128, vqvae_vocab_size=[32]*12)
    codec = VQVAE(**cfg.tokenizer.vqvae).eval()
    model = NextConceptTransformer(codec, cfg.model).eval()
    return SimpleNamespace(model=model, tokenizer=SimpleNamespace(vqvae=codec), eos=101 if worker else 0,
                           sampling=dict(temperature=1., top_k=0, top_p=1., use_kv_cache=True,
                                         return_latent=True, return_trajectory=True),
                           decoder=codec.decoder, pick_tokens=lambda x: x.argmax(-1),
                           decode=lambda row: " ".join(map(str, row)))


def check(work):
    sys.path.insert(0, str(work/"kaggle"))
    import optimized as o
    assert o.ts.ROOT == work
    torch.set_num_threads(2)
    assert (len(o.CONTROLS), len(o.ARMS), len(o.TEST.policies)) == (52, 56, 58)
    seen = set()
    for worker in (0, 1):
        for plan in (o.CAL, o.TEST):
            seeds = plan.seeds(worker)
            assert len(seeds) == plan.test and seen.isdisjoint(seeds)
            seen.update(seeds)
            for column in zip(*(plan.order(worker, i) for i in range(plan.test)), strict=True):
                assert all(column.count(p) == plan.test//len(plan.policies) for p in plan.policies)
        with np.load(work/f"kaggle/ranking{worker}.npz", allow_pickle=False) as saved:
            assert saved["latent"].shape == (3, 1152)
            assert saved["gain"].shape == saved["tuned"].shape == (3, 1153)
            assert all(np.isfinite(m).all() and (m[1] > 0).all() for m in saved.values())

        runtime = tiny(o, worker)
        model, codec = runtime.model, runtime.tokenizer.vqvae
        initial = torch.arange(16).view(16, 1)
        state = torch.get_rng_state()
        codes, scores, arms = o.transfer.trace(model, codec, runtime.eos, initial, runtime.sampling, verify=True)
        x = o.gain.features(arms["direct"], scores[:, 0])
        assert torch.equal(x[:, 1:], o.gain.features(arms["direct"], None))
        params = {r: torch.stack((torch.zeros(d), torch.ones(d), torch.randn(d)))
                  for r, d in (("latent", 72), ("gain", 73), ("tuned", 73))}
        run = o.pipeline(runtime, params, False)
        for name in o.ARMS:
            torch.set_rng_state(state)
            with patch.object(o.t, "refine", wraps=o.t.refine) as calls, patch.dict(o.t.RULES):
                if name.startswith("latent_"):
                    del o.t.RULES["entropy"]
                tokens, draft, values, selected = run(initial, name)
            assert torch.equal(draft, codes)
            if name in o.ROUTES:
                rule, k = o.ROUTES[name]
                assert calls.call_args.args[3].size(0) == k
                assert torch.equal(values.argsort(descending=True, stable=True)[:k], selected)
                if rule == "entropy":
                    torch.testing.assert_close(values, scores[:, 0])
                elif rule in params:
                    torch.testing.assert_close(values, (x[:, 1:] if rule == "latent" else x) @ params[rule][2])
                z = arms["direct"].index_copy(0, selected, arms["mean12"][selected])
                assert torch.equal(tokens, codec.decoder(z).argmax(-1))
            else:
                torch.set_rng_state(state)
                assert torch.equal(tokens, o.t.generate(runtime, initial, name)[0])

        panel = np.ones((o.CAL.test, len(o.ARMS), 2))
        panel[:, :, 1] = 4
        panel[:, o.ARMS.index("direct")] = [.5, 3.]
        panel[:, o.ARMS.index("mean12")] = [1.5, 1.]
        plan = o.t.Plan(o.TEST.policies, (10, 20), 0, 2)
        mixes, schedules = o.assignments(worker, panel, plan)
        assert all(m == {"direct": .5, "mean12": .5} for m in mixes.values())
        assert all(sorted(s.values()) == ["direct", "mean12"] for s in schedules.values())
        with TemporaryDirectory() as tmp, patch.object(o.t, "initial_codes", return_value=initial), \
                patch.object(torch.cuda, "synchronize"):
            seconds, ids, texts, _ = o.measure(Path(tmp), runtime, run, worker, plan, schedules)
            assert ids.shape == (2, 58, 16) and seconds.shape == (2, 58) and texts
            with np.load(Path(tmp)/"measurements.npz", allow_pickle=False) as saved:
                assert saved["tokens"].shape == (2, 58, 16, 128)
        print(o.transfer.TASKS[worker], "all paths paired and schedules replayed", flush=True)

    # Control frontier y=4-2t. Twelve beats it, eight loses at the same time.
    values = np.ones((o.TEST.test, len(o.TEST.policies), 3))
    values[:, :, 1:] = 4
    for name, time, loss in (("direct", .5, 3.), ("mean12", 1.5, 1.),
                             ("gain_12", 1., 1.8), ("gain_8", 1., 2.2),
                             ("schedule_12", 1., 2.), ("schedule_8", 1., 2.)):
        values[:, o.TEST.policies.index(name)] = [time, loss, loss]
    report = o.analyze(values, 0)
    assert report["12"]["passed"] and not report["8"]["passed"]
    for scorer in o.SCORERS:
        np.testing.assert_allclose(report["12"][scorer]["margin_ms"], 100.)
        np.testing.assert_allclose(report["8"][scorer]["gain_at_time"], -.2)
    json.dumps(report, allow_nan=False)
    print("Notebook, ranking matrices, balanced orders and joint decision checks passed.")


if __name__ == "__main__":
    with torch.inference_mode():
        if len(sys.argv) == 1:
            notebook()
        else:
            check(Path(sys.argv[1]).resolve())
