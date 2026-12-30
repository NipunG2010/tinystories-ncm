"""Build the portable T4 notebook and its separate private checkpoint archive."""
import base64
import hashlib
import io
from pathlib import Path
import zipfile

import nbformat as nb


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "kaggle/identity.py"
OUTPUT = ROOT / "results/tinystories/identity-kit"
WEIGHTS = {
    "coupling-v2-worker1.pt": ("kaggle/coupling-v2-input/coupling-v2-worker1.pt",
                              "25cabaac308075b59ae902bdcd46c3008c86c02dd25775d4e98630ab7e940020"),
    "best.pt": ("results/tinystories/edits-v2/worker1/best.pt",
                "f870abe3c1cc222b7f8d92540be5cc082f55d02035e4b2ffa4091267636b1af7"),
}


def sources():
    modules = "tinystories refinement semantics residual coupling edits verify_edits compare_sncm replay calibration depth"
    files = [ROOT / f"kaggle/{name}.py" for name in modules.split()]
    files.extend([ROOT/"runtime/LICENSE", ROOT/"runtime/config/eval/tinystories.yaml",
                  ROOT/"tests/analyze_repeats.py"])
    for folder in ("models", "utils", "kernels", "evaluation", "tokenization"):
        files.extend(sorted((ROOT/"runtime"/folder).glob("*.py")))
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as bundle:
        for path in files:
            data = path.read_text(encoding="utf-8").encode()
            if path.suffix == ".py":
                compile(data, str(path), "exec")
            bundle.writestr(zipfile.ZipInfo(path.relative_to(ROOT).as_posix()), data, zipfile.ZIP_DEFLATED)
    return base64.b64encode(stream.getvalue()).decode("ascii")


INTRO = """# Can a nine-level NCM keep track of names?

**TinyStories · two T4 GPUs · about 10–11 hours · private run**

1. Use a fresh Kaggle notebook session with T4 ×2 and Internet enabled.
2. Attach the two frozen weights as a private input using **ncm-identity-input.zip**.
   Kaggle may unpack it. Either layout works. The runner also recognizes the original
   coupling dataset and edits notebook output attached together.
3. Use **Save Version → Save & Run All** once. The notebook needs no API tokens.
   Download **identity-v1.zip** from Output. Keep the input and results private.

Both cards train both objectives. The two replicas use different training orders and
sampling seeds. A clock shared across the workers ends training at 9 h 45 min from
the first setup cell. Evaluation follows. The watchdog stops worker processes at
11 h 30 min. Failed or interrupted runs do not produce a complete report.

The training intervention adds a loss for distinguishing names from other names
and pronouns from other pronouns. The decoder architecture, generator, two edit
passes and cleanup stay fixed across conditions. The unchanged decoder is also
evaluated. This design isolates the extra loss from ordinary fine-tuning.
"""

SETUP = '''from pathlib import Path
import base64, hashlib, io, json, os, shutil, subprocess, sys, tempfile, time, zipfile
import torch

start = time.monotonic()
if torch.cuda.device_count() != 2 or any("T4" not in torch.cuda.get_device_name(i) for i in range(2)):
    raise RuntimeError("Select the T4 x2 accelerator before running.")
output = Path("/kaggle/working")
inputs = Path("/kaggle/input")
work = Path(tempfile.mkdtemp(prefix="identity-"))
weights = work/"weights"
weights.mkdir()
expected = EXPECTED
for name, digest in expected.items():
    # Read only the two named files, verifying hashes before any model loads.
    candidates = list(inputs.rglob(name)) + list(inputs.rglob("ncm-identity-input.zip"))
    if name == "best.pt":
        candidates += list(inputs.rglob("worker1.zip"))
    for path in candidates:
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                if name not in archive.namelist() or archive.getinfo(name).file_size > 100_000_000:
                    continue
                data = archive.read(name)
        elif path.stat().st_size <= 100_000_000:
            data = path.read_bytes()
        else:
            continue
        if hashlib.sha256(data).hexdigest() == digest:
            (weights/name).write_bytes(data)
            del data
            break
    else:
        raise FileNotFoundError(f"Missing or incorrect {name}. Attach ncm-identity-input.zip privately.")
    print("Verified", name)
if (output/"identity-v1").exists() or (output/"identity-v1.zip").exists():
    raise FileExistsError("Start a fresh session to preserve the earlier run.")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "hydra-core", "einops", "transformers==4.57.3"])
print("Both T4s and both checkpoints are ready.")'''

LAUNCH = '''folder = output/"identity-v1"
folder.mkdir()
deadline = start + 9*3600 + 45*60
limit = start + 11*3600 + 30*60
processes = []
try:
    for gpu in (0, 1):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_DISABLE_XET="1",
                   HF_HUB_DOWNLOAD_TIMEOUT="120", OMP_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
        cmd = [sys.executable, "-u", str(script), str(folder/f"worker{gpu}"),
               str(gpu), str(deadline), str(weights)]
        processes.append(subprocess.Popen(cmd, env=env))
    while True:
        codes = [job.poll() for job in processes]
        if any(code not in (None, 0) for code in codes):
            raise RuntimeError(f"Worker failed {codes}. Inspect logs. Keep partial files for diagnosis.")
        if codes == [0, 0]:
            break
        if time.monotonic() >= limit:
            raise TimeoutError("Time limit reached. Incomplete runs must be reported separately.")
        time.sleep(5)
finally:
    for job in processes:
        if job.poll() is None:
            job.terminate()
            try:
                job.wait(timeout=20)
            except subprocess.TimeoutExpired:
                job.kill()
                job.wait()
print("Both workers finished.")'''

REPORT = '''reports = []
checks = []
for gpu in (0, 1):
    path = folder/f"worker{gpu}"
    def read(name):
        return json.loads((path/name).read_bytes())
    result = read("summary.json")
    manifest = read("manifest.json")
    history = read("history.json")
    if manifest["worker"] != gpu or history["worker"] != gpu or len(set(manifest["starts"])) != 1024:
        raise ValueError("Wrong worker or invalid validation sample")
    if gpu and (manifest["starts"] != starts or history["split_sha256"] != split):
        raise ValueError("The two replicas need the same split and test pairs")
    starts, split = manifest["starts"], history["split_sha256"]
    for cut in (5, 6, 7):
        if result[f"cut{cut}_final"]["names"]["versus_uniform"]["pairs"] != 1024:
            raise ValueError("Incomplete counterfactual test")
    print(f"T4 {gpu}   Paired name retention after six encoded levels")
    names = result["cut6_final"]["names"]
    print("Exact successes out of 1,024 pairs", names["successes"])
    print("Identity minus ordinary fine-tuning", names["versus_uniform"])
    print("System           words/s   vs Neo   GPT-2 PPL   Distinct-3")
    for arm in ("frozen", "uniform", "identity", "neo"):
        scores = result["free"]["metrics"][arm]
        if scores["samples"] != 4096:
            raise ValueError("Incomplete generation benchmark")
        print(f"{arm:14} {scores['words_per_second']:8.0f} {scores['speed_vs_neo']:7.2f}x "
              f"{scores['gen_ppl']:10.3f} {scores['distinct3']:11.2%}")
    comparison = result["free"]["identity_vs"]
    print("Throughput ratio vs cached GPT-Neo", comparison["neo"]["wps"])
    print("GPT-2 perplexity ratio vs frozen decoder", comparison["frozen"]["ppl"])
    base = comparison["frozen"]
    flags = dict(
        improved=names["versus_uniform"]["delta"] > 0,
        retained=names["versus_frozen"]["delta"] >= 0,
        speed=comparison["neo"]["wps"]["interval95"][0] > 3.5,
        perplexity=base["ppl"]["interval95"][1] <= 1.03,
        diversity=base["diversity"]["interval95"][0] >= -.01,
        repetition=base["repeat"]["interval95"][1] <= .0005,
        coverage=all(m["unscored"]/m["samples"] <= .01 for m in result["free"]["metrics"].values()))
    print("Screen for blinded review", flags)
    checks.append(flags)
    reports.append(result)
advance = all(all(row.values()) for row in checks)
print("Advance to blinded review after audit" if advance else "Hold for diagnosis")
(folder/"screen.json").write_text(json.dumps(dict(checks=checks, advance=advance), indent=2))
(folder/"results.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
shutil.copyfile(script, folder/"identity.py")
archive = shutil.make_archive(str(folder), "zip", folder)
with zipfile.ZipFile(archive) as saved:
    if saved.testzip() is not None:
        raise ValueError("Archive integrity check failed")
print("Download", archive, "and retain both replicas for audit.")'''


def build():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUTPUT/"ncm-identity-input.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, (src, digest) in WEIGHTS.items():
            data = (ROOT/src).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Wrong checkpoint {src}")
            bundle.writestr(name, data)
    md, code = nb.v4.new_markdown_cell, nb.v4.new_code_cell
    cells = [
        md(INTRO),
        code(SETUP.replace("EXPECTED", repr({k: v[1] for k, v in WEIGHTS.items()}))),
        md("## Local runtime\nThe embedded archive contains the supporting Python modules, "
           "configuration and upstream license. The experiment code follows in full."),
        code(f'support = "{sources()}"\nwith zipfile.ZipFile(io.BytesIO(base64.b64decode(support))) as bundle:\n'
             '    bundle.extractall(work)\nscript = work/"kaggle/identity.py"'),
        md("## Paired training and evaluation\nThe model sees the same 128-token opening and latent in "
           "both arms. The generator samples the remaining levels after retaining 9, 7, 6 or 5 encoded levels. "
           "The treatment adds four times the within-group cross-entropy, averaged over all positions. "
           "Training saves the latest paired weights every 500 steps. The final weights are used for evaluation."),
        code("source = r'''" + STUDY.read_text(encoding="utf8") +
             "'''\ncompile(source, str(script), 'exec')\nscript.write_text(source, encoding='utf8')"),
        md("## Run both replicas\nEach worker first verifies CUDA graph replay and the external models. "
           "The preflight precedes the long training run. Setup and downloads count toward the time budget."),
        code(LAUNCH),
        md("## Results\nThe primary outcome requires both versions of the same opening to retain every listed "
           "name in order after both edits and cleanup. Intervals resample pairs within each replica. "
           "The same 1,024 openings are used twice, so keep the replicas separate. "
           "Check the **3.5×** speed target against cached GPT-Neo on each T4. Compare diversity only within "
           "this equal-size panel. Name retention measures reconstruction. A narrative quality claim requires "
           "a separate blinded comparison of the saved free generations."),
        code(REPORT),
    ]
    for i, cell in enumerate(cells):
        cell.id = f"identity-{i}"
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
    book = nb.v4.new_notebook(cells=cells, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python")))
    nb.validate(book)
    nb.write(book, OUTPUT/"NCM-identity-T4x2.ipynb")
    print(OUTPUT)


if __name__ == "__main__":
    build()
