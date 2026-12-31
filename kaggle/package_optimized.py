"""Build one private upload with frozen rankings and no story or credential files."""
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

import nbformat as nb
import numpy as np

import gain
import transfer_timing as t


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/"results/tinystories/optimized-kit/NCM-optimized-T4x2.ipynb"
TRAIN = (
    ("d99e66decdd4e7e5aa3a5a666db1a3fd8717adf0adb7c2e44441726fbea8e8f4",
     "83cab9dbc873e7c63a1c1ffcc5aa4299abf72d0269bbe5d3864ac03fa8458265"),
    ("d0dbe2ec34cb4e220c9c945eb8094ebe164e4739fe786af0ac2108b531138787",
     "8bc6476fb09a475e9fda851ae24142af5efc128fb9af564dd868f51b04556524"),
)


def rankings(worker):
    folder = ROOT/f"results/tinystories/gain-repeat-v1/worker{worker}"
    raw, matrix = [(folder/f"training.{ext}").read_bytes() for ext in ("json", "npy")]
    if tuple(hashlib.sha256(data).hexdigest() for data in (raw, matrix)) != TRAIN[worker]:
        raise ValueError("Different training archive")
    rows = json.loads(raw)
    x = np.load(io.BytesIO(matrix), allow_pickle=False)

    def losses(branch):
        return np.array([p["nll"]/p["scored_tokens"] if p["scored_tokens"] else np.nan
                         for p in rows[branch]])

    target = losses("direct")-losses("refined")
    original = (t.reader_params, t.small_params)[worker]()
    np.testing.assert_allclose(gain.fit_targets(x, target), original, atol=1e-6, rtol=1e-5)
    penalty = (4., 1.)[worker]
    latent = gain.fit_targets(x[:, 1:], target, latent_penalty=penalty, entropy_penalty=penalty)
    tuned = gain.fit_targets(x, target, latent_penalty=(1., 4.)[worker], entropy_penalty=(1., .1)[worker])
    stream = io.BytesIO()
    np.savez(stream, gain=original, latent=latent, tuned=tuned)
    return stream.getvalue()


def bundle(*, extra=(), frozen=True):
    paths = [ROOT/f"kaggle/{m}.py" for m in
             "tinystories transfer transfer_timing gain adaptive refinement rescore".split()]
    paths.extend(ROOT/f"reproduction/{m}.py" for m in ("break_even", "main_table", "selection"))
    paths.append(ROOT/"runtime/LICENSE")
    paths.extend(ROOT/path for path in extra)
    paths.extend(ROOT/f"runtime/config/eval/{m}.yaml" for m in ("tinystories", "lm1b-small"))
    for folder in ("models", "utils", "kernels", "evaluation", "tokenization"):
        paths.extend(sorted((ROOT/"runtime"/folder).glob("*.py")))
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for path in paths:
            data = path.read_text(encoding="utf8").encode()
            if path.suffix == ".py":
                compile(data, str(path), "exec")
            archive.writestr(zipfile.ZipInfo(path.relative_to(ROOT).as_posix()), data, zipfile.ZIP_DEFLATED)
        if frozen:
            for worker in (0, 1):
                archive.writestr(zipfile.ZipInfo(f"kaggle/ranking{worker}.npz"), rankings(worker), zipfile.ZIP_DEFLATED)
    return stream.getvalue()


INTRO = """# Does selective refinement still pay on optimized T4s?

**Private Kaggle notebook · T4 ×2 · Internet on · no attached files or keys**

Use **Save Version → Save & Run All** in a fresh session. Download **optimized-v1.zip**
from Output. Public model snapshots are pinned. The notebook embeds the project runtime,
its license and six small frozen ranking matrices. Each card runs one corpus independently.

The primary question is whether ranking 12 of 16 drafts beats the best time-matched
alternative on both TinyStories and LM1B small. Eight of 16 is diagnostic. This experiment
tests allocation with unedited generators. It does not train a new model or measure
speed relative to GPT-Neo. The time limit is 11 h 30 min including setup. It finishes
as soon as both workers complete. Keep the ZIP private for the independent audit."""

SETUP = '''import base64, hashlib, io, json, os, shutil, subprocess, sys, tempfile, time, zipfile
from pathlib import Path
start = time.monotonic()
import torch
if torch.cuda.device_count() != 2 or not all("T4" in torch.cuda.get_device_name(i) for i in range(2)):
    raise RuntimeError("Select GPU T4 x2 and restart the session.")
output = Path("/kaggle/working")
if any(output.glob("optimized-v1*")):
    raise FileExistsError("Start a fresh session to preserve the previous output.")
work = Path(tempfile.mkdtemp(prefix="ncm-"))
folder = work/"optimized-v1"
folder.mkdir()
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "hydra-core", "einops", "transformers==4.57.3"], timeout=600)
print("Both T4s detected.")'''

LAUNCH = '''deadline = start + 11*3600 + 30*60
jobs = []
complete = False
try:
    for gpu in (0, 1):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_DISABLE_XET="1",
                   HF_HUB_DOWNLOAD_TIMEOUT="120", HF_HUB_ETAG_TIMEOUT="60", OMP_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
        jobs.append(subprocess.Popen([sys.executable, "-u", str(script), str(folder/f"worker{gpu}"),
                                      str(gpu)], env=env, cwd=work))
    while True:
        codes = [job.poll() for job in jobs]
        if any(code not in (None, 0) for code in codes):
            raise RuntimeError(f"Worker failure {codes}. Preserve the partial archive and the Kaggle logs.")
        if codes == [0, 0]:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("Worker deadline reached. The partial archive cannot support a claim.")
        time.sleep(5)
    reports = []
    for gpu in (0, 1):
        path = folder/f"worker{gpu}"
        manifest = json.loads((path/"manifest.json").read_bytes())
        if manifest["worker"] != gpu or not manifest["graphs_verified"]:
            raise RuntimeError("Invalid worker or replay verification")
        reports.append(json.loads((path/"summary.json").read_bytes()))
    passed = all(report[report.get("primary", "12")]["passed"] for report in reports)
    (folder/"screen.json").write_text(json.dumps({"joint_pass": passed, "results": reports}, indent=2))
    complete = True
finally:
    for job in jobs:
        if job.poll() is None:
            job.terminate()
            try:
                job.wait(timeout=20)
            except subprocess.TimeoutExpired:
                job.kill()
                job.wait()
    name = "optimized-v1" if complete else "optimized-v1-partial"
    archive = shutil.make_archive(str(output/name), "zip", folder)
    with zipfile.ZipFile(archive) as saved:
        if saved.testzip() is not None:
            raise RuntimeError("Damaged output archive")
    print("Download", archive)
print("Joint screen", "PASS pending audit" if passed else "HOLD")
print(json.dumps(reports, indent=2))'''

METHOD = """## Locked comparison

Seven whole-batch policies and three ranking controls at every width 1–15 form a
52-policy menu. The latent-only control never computes entropy. The original full
selector is primary and a retuned full selector is exploratory. For each checkpoint,
168 calibration batches determine the GPT-2 schedules. On 1,044 fresh batches we
time 58 paths in balanced rotations, including the two schedules actually executed.
Every path draws the same first eight levels for each seed. The timer includes
routing, gathering, scattering, token selection and text decoding. All paths must
match eager FP16 on the preflight seeds. Scorers use FP32 outside the timer.

Intervals show the estimate followed by the 2.5th and 97.5th percentiles from
10,000 paired batch resamples conditional on calibration. A positive margin means
the fastest control mixture reaching the selector loss takes longer. Positive gain
means lower selector loss. Passing requires complete scoring, mean time within
2% of the executed schedule, and positive lower bounds for the executed gain,
best-mixture gain and time margin on both scorers and both corpora at 12/16.
An unreachable frontier yields null and cannot pass. This evaluates external
predictability. It cannot establish human preference."""


def build():
    payload = bundle()
    digest = hashlib.sha256(payload).hexdigest()
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    cells = [md(INTRO), code(SETUP), md(METHOD),
             code(f'support = base64.b64decode("{base64.b64encode(payload).decode()}")\n'
                  f'if hashlib.sha256(support).hexdigest() != "{digest}":\n'
                  '    raise ValueError("Embedded archive changed")\n'
                  'with zipfile.ZipFile(io.BytesIO(support)) as bundle:\n'
                  '    bundle.extractall(work)\n'
                  '(folder/"support.zip").write_bytes(support)\n'
                  'script = work/"kaggle/optimized.py"'),
             code("source = r'''" + (ROOT/"kaggle/optimized.py").read_text(encoding="utf8")
                  + "'''\ncompile(source, str(script), 'exec')\nscript.write_text(source, encoding='utf8')\n"
                  + 'shutil.copyfile(script, folder/"optimized.py")'),
             md("## Run both cards\nGPU 0 runs TinyStories. GPU 1 runs LM1B small. "
                "A partial ZIP is diagnostic only."), code(LAUNCH)]
    for i, cell in enumerate(cells):
        cell.id = f"optimized-{i}"
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
    notebook = nb.v4.new_notebook(cells=cells, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python")))
    nb.validate(notebook)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nb.write(notebook, OUTPUT)
    print(OUTPUT, hashlib.sha256(OUTPUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
