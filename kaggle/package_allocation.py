"""Build private two-T4 notebooks for the adaptive and conditional allocation tests."""
import base64
import hashlib

import nbformat as nb

import package_optimized as kit


ADAPTIVE = "adaptive-v1"
XSUM = "xsum-subsets-v1"
NOTES = {
    ADAPTIVE: """# Adaptive refinement on two T4s

GPU 0 runs TinyStories and GPU 1 runs LM1B small. Development fits a time
price at the latent 8/16 budget. Calibration locks an executed mixture of
56 static policies. A separate comparison tests latent 12/16 against 37
untrained controls. Each GPU measures nine full rotations of 59 test paths
on 531 fresh batches. The Spark experiment uses different generation seeds.
The two screens are separate. Both require an independent audit.""",
    XSUM: """# Conditional refinement on XSum

First both T4s create disjoint fitting shards. After both complete, each
T4 fits the same predictor on 4,096 pairs, calibrates on 28 local batches,
then measures 85 paths on 189 local batches. Compare learned 8 and 12 to
executed schedules using 34 and 79 controls. The expanded menu is exploratory.
These articles were examined previously. Report ROUGE-L separately from
factual accuracy. Branch replay and scoring are outside the timer.""",
}

LAUNCH = '''def run_pair(commands):
    jobs = []
    try:
        for gpu, args in enumerate(commands):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_DISABLE_XET="1",
                       HF_HUB_DOWNLOAD_TIMEOUT="120", HF_HUB_ETAG_TIMEOUT="60",
                       OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                       TOKENIZERS_PARALLELISM="false")
            jobs.append(subprocess.Popen([sys.executable, "-u", *map(str, args)], cwd=work, env=env))
        while True:
            codes = [job.poll() for job in jobs]
            if any(c not in (None, 0) for c in codes):
                raise RuntimeError(f"Worker failed {codes}. Save the logs and partial ZIP.")
            if codes == [0, 0]:
                return
            if time.monotonic() >= deadline:
                raise TimeoutError("Notebook deadline reached")
            time.sleep(5)
    finally:
        for job in jobs:
            if job.poll() is None:
                job.terminate()
                try:
                    job.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    job.kill()
                    job.wait()

def read(path):
    return json.loads(path.read_bytes())

complete = False
try:
    scripts = work/"kaggle"
    if name == "adaptive-v1":
        cards = [folder/f"card{i}" for i in range(2)]
        for card in cards:
            card.mkdir()
        run_pair([(scripts/"spark.py", card, "--t4-worker", i) for i,card in enumerate(cards)])
        reports = [read(card/f"worker{i}"/"summary.json") for i,card in enumerate(cards)]
        result = {p: all(report[p]["passed"] for report in reports)
                  for p in ("adaptive_8", "latent_12")}
    elif name == "xsum-subsets-v1":
        fit = folder/"fit"
        run_pair([(scripts/"xsum_timing.py", fit, "--prepare", i) for i in range(2)])
        paths = [folder/f"worker{i}" for i in range(2)]
        run_pair([(scripts/"xsum_subsets.py", fit, path, i) for i,path in enumerate(paths)])
        locks = [read(p/"locked.json") for p in paths]
        if len({lock["fit_sha256"] for lock in locks}) != 1:
            raise ValueError("Inconsistent shared fit")
        for i,(path,lock) in enumerate(zip(paths,locks)):
            if lock["development"] or lock["worker"] != i:
                raise ValueError("Invalid worker")
            for phase,n,k in (("calibration",28,81),("test",189,85)):
                log = read(path/(phase+".json"))
                if len(log["batches"]) != n or len(log["policies"]) != k:
                    raise ValueError("Incomplete phase")
                with zipfile.ZipFile(path/(phase+".npz")) as z:
                    if z.testzip() is not None:
                        raise ValueError("Damaged tokens")
        result = {"fit_sha256": locks[0]["fit_sha256"], "test_articles": 6048}
    else:
        raise ValueError(name)
    (folder/"screen.json").write_text(json.dumps(result, indent=2))
    complete = True
finally:
    archive = shutil.make_archive(str(output/(name if complete else name+"-partial")), "zip", folder)
    with zipfile.ZipFile(archive) as saved:
        if saved.testzip() is not None:
            raise RuntimeError("Invalid result archive")
    print("Download privately", archive)
print("Pending audit", result)'''


def build(name):
    adaptive = name == ADAPTIVE
    extra = (("kaggle/optimized.py", "kaggle/spark.py") if adaptive else (
        "kaggle/xsum.py", "kaggle/xsum_timing.py", "kaggle/xsum_subsets.py",
        "runtime/config/eval/xsum.yaml", "results/tinystories/xsum-dev/analysis.json"))
    payload = kit.bundle(extra=extra, frozen=adaptive)
    digest = hashlib.sha256(payload).hexdigest()
    hours = 10 if adaptive else 9
    intro = NOTES[name] + f"""

Use **Save & Run All** in a fresh private Kaggle session with **GPU T4 ×2**
and Internet enabled. No attached files or credentials. The {hours}-hour
watchdog includes setup. Download **{name}.zip** and the logs. Keep outputs
private. A partial archive is diagnostic only."""
    setup = kit.SETUP.replace("optimized-v1", name).replace(
        '"hydra-core", "einops"', '"hydra-core==1.3.2", "einops==0.8.1"')
    if not adaptive:
        setup = setup.replace('"transformers==4.57.3"', '"transformers==4.57.3", "rouge-score==0.1.2"')
    unpack = f'''name = "{name}"
deadline = start + {hours}*3600
support = base64.b64decode("{base64.b64encode(payload).decode()}")
if hashlib.sha256(support).hexdigest() != "{digest}":
    raise ValueError("Embedded payload changed")
with zipfile.ZipFile(io.BytesIO(support)) as z:
    z.extractall(work)
(folder/"support.zip").write_bytes(support)'''
    cells = [nb.v4.new_markdown_cell(intro), *map(nb.v4.new_code_cell, (setup, unpack, LAUNCH))]
    for i, cell in enumerate(cells):
        cell.id = f"{name}-{i}"
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
    book = nb.v4.new_notebook(cells=cells, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python")))
    nb.validate(book)
    path = kit.ROOT/f"results/tinystories/allocation-kit/NCM-{name}-T4x2.ipynb"
    path.parent.mkdir(exist_ok=True, parents=True)
    nb.write(book, path)
    print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), "support", digest)


if __name__ == "__main__":
    for experiment in NOTES:
        build(experiment)
