"""Single-GPU test of content-dependent batch width and frozen latent ranking."""
import hashlib
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
import transformers

import optimized as o


WIDTHS = ("direct", *(f"latent_{k}" for k in range(1, o.B)), "mean12")
ADAPTIVE = "adaptive_8"
CAL = (*o.ARMS, ADAPTIVE)
TEST = (*CAL, "static_8", "untrained_12")
UNTRAINED = tuple(p for p in o.CONTROLS if not p.startswith("latent_"))


def cumulative(scores):
    """Predicted benefit in batch-mean loss units, including zero refinement."""
    ordered = np.sort(np.asarray(scores, dtype=np.float64), axis=-1)[..., ::-1]
    return np.cumsum(np.pad(ordered, [(0, 0)]*(ordered.ndim-1)+[(1, 0)]), axis=-1)/o.B


def fit_gate(table, scores):
    """Fit width offsets and a time price on development data only."""
    if (table.shape != (len(scores), len(o.ARMS), 2) or scores.shape != (len(table), o.B)
            or not len(table) or not np.isfinite(scores).all()
            or not np.isfinite(table).all() or table.min() <= 0):
        raise ValueError("Invalid development panel")
    costs, losses = table.mean(0)[[o.ARMS.index(p) for p in WIDTHS]].T
    gain = cumulative(scores)
    # A within-batch ridge fit omits the intercept. Re-center each width
    # separately on observed GPT-2 loss, retaining between-batch variation.
    offset = -losses - gain.mean(0)
    budget = costs[8]

    def feasible(price):
        choices = (gain + (offset - price*costs)).argmax(1)
        return costs[choices].mean() <= budget + 1e-12

    low, high = 0., 0.
    if not feasible(0.):
        high = 1.
        while not feasible(high):
            high *= 2
            if high > 1e12:
                raise ValueError("Cannot bracket the shadow price")
        for _ in range(60):
            mid = (low+high)/2
            if feasible(mid):
                high = mid
            else:
                low = mid
    return dict(price=high, budget=float(budget), costs=costs.tolist(),
                adjustment=(offset-high*costs).tolist())


def router(gate):
    adjustment = np.asarray(gate["adjustment"])

    def width(scores):
        # The device-to-host transfer is inside the generation timer.
        return int(np.argmax(cumulative(scores.cpu().numpy()) + adjustment))
    return width


def lock(table, plan, worker):
    if (table.shape != (len(CAL), len(CAL), 2) or not np.isfinite(table).all()
            or table.min() <= 0):
        raise ValueError("Incomplete calibration")
    metrics = dict(zip(CAL, table.mean(0), strict=True))
    order = np.random.default_rng(4060000+worker).permutation(plan.test)
    mixes, schedules = {}, {}
    for label, target, controls in (("static_8", ADAPTIVE, o.ARMS),
                                    ("untrained_12", "latent_12", UNTRAINED)):
        mix = o.t.best_fixed({p: metrics[p] for p in controls}, metrics[target][0])
        if not mix:
            raise ValueError("No feasible calibration mixture")
        mixes[label] = mix
        left, right = next(iter(mix)), next(reversed(mix))
        n = round(mix[right]*plan.test)
        schedules[label] = {s: right if i < n else left
                            for s, i in zip(plan.seeds(worker), order, strict=True)}
    return mixes, schedules


def evaluate(table, plan, worker):
    def compare(k, selector, control, menu):
        return o.analyze(table, worker, plan=plan, controls=menu, counts=(k,),
                         seed=4070000, selector=selector, comparator=control)[str(k)]

    return {ADAPTIVE: compare(8, "adaptive", "static", o.ARMS),
            "latent_12": compare(12, "latent", "untrained", UNTRAINED)}


def choose_rotations(seconds_left, calibration_seconds):
    # Both corpora have completed one calibration rotation. Allow for the
    # larger menu, a second scorer, timing variation and final analysis.
    estimate = 1.65*calibration_seconds*(len(TEST)/len(CAL))**2
    for r in (9, 6, 3, 1):
        if r*estimate + 420 <= seconds_left:
            return r
    raise TimeoutError("No full paired rotation fits. Keep calibration for diagnosis.")


@torch.inference_mode()
def main(out, deadline, *, t4_worker=None):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one CUDA device with CUDA_VISIBLE_DEVICES")
    if t4_worker is not None and (t4_worker not in (0, 1) or "T4" not in torch.cuda.get_device_name()):
        raise RuntimeError("Expected one Kaggle T4 per worker")
    workers = (0, 1) if t4_worker is None else (t4_worker,)
    offset = 0 if t4_worker is None else 100000
    info = dict(hardware=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                device_bytes=torch.cuda.mem_get_info()[1], platform=platform.machine(),
                python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                numpy=np.__version__, transformers=transformers.__version__, revisions=o.ts.REVISIONS,
                bert=o.transfer.BERT_REVISION, pythia=o.rescore.REVISION, batch=o.B)
    print(info, flush=True)
    o.ts.save(out/"environment.json", info)
    # Check the pinned scorers and device kernels before generating the panels.
    torch.ones(16, 16, device="cuda").half().square().sum().item()
    for load in (lambda: o.ts.load_transformer("openai-community/gpt2", "cuda"),
                 lambda: o.rescore.load("cuda")):
        scorer = load()
        del scorer
    contexts, hashes = [], set()
    elapsed = 0.

    def measure(stage, plan, schedules, scorers):
        path = folder/stage
        path.mkdir()
        secs, idx, texts, used = o.measure(path, runtime, run, w, plan, schedules, routes=routes)
        if not hashes.isdisjoint(used):
            raise ValueError("Draft reuse across panels")
        hashes.update(used)
        table = o.score(path, texts, idx, secs, scorers)
        if not np.isfinite(table).all():
            raise ValueError("Incomplete scoring")
        with np.load(path/"measurements.npz", allow_pickle=False) as saved:
            latent = saved["rankings"][:, o.RULES.index("latent")]
            if ADAPTIVE in plan.policies:
                widths = (cumulative(latent)+gate["adjustment"]).argmax(1)
                np.testing.assert_array_equal(widths, saved[ADAPTIVE])
                o.ts.save(path/"width_histogram.json", np.bincount(widths, minlength=o.B+1).tolist())
        if stage == "test":
            o.ts.save(folder/"metrics.json", o.describe(texts, idx, table, plan.policies))
        return table, latent

    for w in workers:
        folder = out/f"worker{w}"
        folder.mkdir()
        weights = Path(__file__).with_name(f"ranking{w}.npz")
        with np.load(weights, allow_pickle=False) as saved:
            params = {k: torch.from_numpy(saved[k]).cuda() for k in ("latent","gain","tuned")}
        runtime = o.transfer.load(w)
        o.transfer.batch(runtime, 4000000+offset+w, 2, verify=True)
        routes = dict(o.ROUTES)
        run = o.pipeline(runtime, params, True, routes=routes)
        o.verify(runtime, run, params, w, start=4010000+offset)
        print(w, "Verified FP16 graphs", flush=True)
        dev = o.t.Plan(o.ARMS, (4020000+offset, 4021000+offset), 0, len(o.ARMS))
        table, scores = measure("development", dev, {}, ("gpt2",))
        gate = fit_gate(table, scores)
        o.ts.save(folder/"gate.json", gate)
        routes[ADAPTIVE] = ("latent", router(gate))
        o.verify(runtime, run, params, w, start=4030000+offset, routes=routes)
        cal = o.t.Plan(CAL, (4040000+offset, 4041000+offset), 0, len(CAL))
        start = time.monotonic()
        table, _ = measure("calibration", cal, {}, ("gpt2",))
        elapsed += time.monotonic()-start
        contexts.append((folder, runtime, run, routes, gate, table))
        o.ts.save(folder/"manifest.json", dict(corpus=o.transfer.TASKS[w], graphs_verified=True,
                  ranking_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                  peak_bytes=torch.cuda.max_memory_allocated()))

    rotations = choose_rotations(deadline-time.monotonic(), elapsed) if t4_worker is None else 9
    plan = o.t.Plan(TEST, (4050000+offset, 4051000+offset), 0, rotations*len(TEST))
    print("Locked", rotations, "rotations per checkpoint", flush=True)
    assignments = {}
    for w, (folder, _, _, _, _, table) in zip(workers, contexts, strict=True):
        mixes, schedules = lock(table, plan, w)
        assignments[w] = schedules
        o.ts.save(folder/"locked.json", dict(mixes=mixes, assignments=schedules,
                  seeds=plan.seeds(w), rotations=rotations, calibration_seconds=elapsed))
    reports = []
    for w, (folder, runtime, run, routes, gate, _) in zip(workers, contexts, strict=True):
        for name in CAL:
            run(o.t.initial_codes(runtime), name)
        table, _ = measure("test", plan, assignments[w], o.SCORERS)
        report = evaluate(table, plan, w)
        reports.append(report)
        o.ts.save(folder/"summary.json", report)
        print(w, report, flush=True)
    o.ts.save(out/"screen.json", {k: all(r[k]["passed"] for r in reports) for k in reports[0]})


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[2] == "--t4-worker":
        main(Path(sys.argv[1]), None, t4_worker=int(sys.argv[3]))
    else:
        main(Path(sys.argv[1]), float(sys.argv[2]))
