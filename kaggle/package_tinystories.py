"""Build a private Kaggle script from the benchmark and upstream runtime."""
import base64
import argparse
import io
import json
from pathlib import Path
import zipfile

parser = argparse.ArgumentParser(description=__doc__)
study = parser.add_mutually_exclusive_group()
study.add_argument("--refinement", action="store_true", help="Run the inference-only paired study")
study.add_argument("--confirm", action="store_true", help="Confirm on fresh seeds and tune baseline precision")
study.add_argument("--semantics", action="store_true", help="Resample suffixes on held-out and generated stories")
study.add_argument("--residual-pilot", action="store_true", help="Test training and evaluation on two GPUs")
study.add_argument("--residual", action="store_true", help="Train final passes on clean and sampled drafts")
study.add_argument("--coupling-pilot", action="store_true", help="Smoke-test within-level conditioning")
study.add_argument("--coupling", action="store_true", help="Train paired and independent concept predictors")
study.add_argument("--early", action="store_true", help="Evaluate the saved coupling v2 predictor on fresh seeds")
study.add_argument("--edits-pilot", action="store_true", help="Smoke-test parallel editing on both T4s")
study.add_argument("--edits", action="store_true", help="Train random and story-specific parallel editors")
study.add_argument("--verify-edits", action="store_true", help="Replicate the frozen editor on fresh seeds")
study.add_argument("--compare-sncm", action="store_true", help="Compare released TinyStories SNCM on two T4s")
study.add_argument("--replay", action="store_true", help="Benchmark fixed-batch CUDA graphs for NCM and SNCM")
study.add_argument("--direct", action="store_true", help="Test direct decoding and duplicate cleanup on fresh seeds")
study.add_argument("--diversity", action="store_true", help="Sweep concept temperatures for refined and direct NCM")
study.add_argument("--calibration", action="store_true", help="Fit and evaluate early concept frequency corrections")
study.add_argument("--depth", action="store_true", help="Compare eight and twelve levels at fixed and tuned settings")
study.add_argument("--frontier", action="store_true", help="Compare eight, nine and twelve levels with matched editing")
study.add_argument("--systems", action="store_true", help="Benchmark whole-run cleanup, NCM, SNCM and cached GPT-Neo")
study.add_argument("--characters", action="store_true", help="Trace name retention by depth and editing pass")
study.add_argument("--memory", action="store_true", help="Train matched persistent and reset entity slots")
study.add_argument("--adaptive", action="store_true", help="Pair direct and refined outputs on identical drafts")
study.add_argument("--routing", action="store_true", help="Time selective refinement on fresh drafts")
study.add_argument("--routing-repeat", action="store_true", help="Repeat timing with fixed-depth controls")
study.add_argument("--level9", action="store_true", help="Compare selective level-nine and full-width refinement")
study.add_argument("--transfer", action="store_true", help="Probe the frozen rule on TinyStories and LM1B small")
study.add_argument("--transfer-timing", action="store_true", help="Time partial batches on both released models")
study.add_argument("--transfer-repeat", action="store_true", help="Replicate timing and vary the level-twelve budget")
study.add_argument("--transfer-gain", action="store_true", help="Learn and time a draft-level gain predictor")
study.add_argument("--gain-repeat", action="store_true", help="Replicate with 4,096 pairs, two scorers and Qwen")
study.add_argument("--medium", action="store_true", help="Test transfer from LM1B small to medium")
study.add_argument("--medium-scale", action="store_true", help="Compare nested 4K and 16K medium fits")
study.add_argument("--budgets", action="store_true", help="Time frozen selectors at 4, 8 and 12 refinements")
study.add_argument("--schedules", action="store_true", help="Execute calibrated schedules and test contextual decoding")
study.add_argument("--retarget", action="store_true", help="Learn refinement gains under contextual decoding")
study.add_argument("--scale", action="store_true", help="Train 1B and 2B generators across both T4s")
study.add_argument("--specialists", action="store_true", help="Train matched shared and level-specific branches on v5e-8")
study.add_argument("--specialists-repeat", action="store_true", help="Train six matched pairs on one v5e-8")
study.add_argument("--dense-growth", action="store_true", help="Grow dense 1B and 4B NCMs on one v5e-8")
study.add_argument("--six-step", action="store_true", help="Train matched 4B generators on full and shortened hierarchies")
study.add_argument("--dual-exit", action="store_true", help="Train a 4B generator with two exits from a shared prefix")
study.add_argument("--level-balance", action="store_true", help="Fork the audited 1B checkpoint on two T4s")
study.add_argument("--passages", action="store_true", help="Prepare fresh paired TinyStories decoder inputs")
study.add_argument("--xsum", action="store_true", help="Compare conditional XSum policies on two T4s")
study.add_argument("--preference", action="store_true", help="Fit a preference selector on saved gain-repeat drafts")
study.add_argument("--readers", action="store_true", help="Time fresh TinyStories pairs with a frozen selector")
study.add_argument("--strength", action="store_true", help="Cross two TinyStories selectors with three step sizes")
study.add_argument("--allocation", action="store_true", help="Test repeat-aware routing with fixed strength")
study.add_argument("--distill", action="store_true", help="Distill a local correction for skipped drafts")
study.add_argument("--weighted", action="store_true", help="Compare token and repeat-weighted students")
study.add_argument("--rescore", action="store_true", help="Score the saved gain study branches with Pythia")
args = parser.parse_args()
args.six_step = args.six_step or args.dual_exit
args.specialists = args.specialists or args.specialists_repeat
tpu = args.specialists or args.dense_growth or args.six_step
medium_study = args.medium or args.medium_scale
strength_study = args.strength or args.allocation or args.distill or args.weighted
transfer_timing = (args.transfer_timing or args.transfer_repeat or args.transfer_gain or args.gain_repeat
                   or args.preference or args.readers or args.budgets or args.schedules or args.retarget or args.passages
                   or medium_study or strength_study)
refinement = args.refinement or args.confirm
routing = args.routing or args.routing_repeat or args.level9
replay = args.replay or args.direct or args.diversity or args.calibration or args.depth or args.frontier or args.systems or args.characters or args.memory or args.adaptive or routing
with_sncm = args.compare_sncm or replay
with_editor = args.verify_edits or with_sncm
root = Path(__file__).resolve().parents[1]
if args.six_step:
    runner = "six_step"
elif tpu:
    runner = "dense_growth" if args.dense_growth else "specialists"
elif args.level_balance:
    runner = "level_balance"
elif args.scale:
    runner = "scale"
elif args.xsum:
    runner = "xsum"
elif args.rescore:
    runner = "rescore"
elif args.transfer or transfer_timing:
    runner = "transfer"
elif args.edits or args.edits_pilot or with_editor:
    runner = "edits"
elif args.coupling or args.coupling_pilot or args.early:
    runner = "coupling"
elif args.residual or args.residual_pilot:
    runner = "residual"
elif args.semantics:
    runner = "semantics"
else:
    runner = "refinement" if refinement else "grok"
name = next((label for flag, label in [(args.retarget, "retarget"), (args.passages, "passages"), (args.schedules, "schedules"),
                                       (args.budgets, "budgets"),
                                       (args.medium_scale, "medium-scale"), (args.medium, "medium"),
                                       (args.weighted, "weighted"), (args.distill, "distill"),
                                       (args.allocation, "allocation"),
                                       (args.strength, "strength"),
                                       (args.readers, "readers"), (args.preference, "preference"),
                                       (args.gain_repeat, "gain-repeat"),
                                       (args.transfer_gain, "transfer-gain"),
                                       (args.transfer_repeat, "transfer-repeat"),
                                       (args.transfer_timing, "transfer-timing"),
                                       (args.level9, "level9"), (args.routing_repeat, "routing-repeat"),
                                       (args.routing, "routing"), (args.adaptive, "adaptive"), (args.memory, "memory"),
                                       (args.calibration, "calibration"), (args.depth, "depth"), (args.frontier, "frontier"),
                                       (args.systems, "systems"), (args.characters, "characters"),
                                       (args.diversity, "diversity"),
                                       (replay, "replay"), (args.compare_sncm, "compare-sncm"),
                                       (args.verify_edits, "verify-edits"), (args.early, "early")] if flag), runner)
if args.specialists_repeat:
    name = "specialists-repeat"
if args.dense_growth:
    name = "dense-growth"
if args.six_step:
    name = "dual-exit" if args.dual_exit else "six-step"
out = root / "kaggle" / ("tinystories-t4" if runner == "grok" else f"tinystories-{name}")
out.mkdir(exist_ok=True)
archive = io.BytesIO()
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
    files = [f"kaggle/{runner}.py", "kaggle/tinystories.py"]
    if args.six_step:
        files.append("kaggle/dense_growth.py")
    if args.dense_growth or args.six_step:
        files.append("kaggle/specialists.py")
    if tpu:
        files.extend(["kaggle/scale.py", "kaggle/level_balance.py"])
    if args.scale or args.level_balance or tpu:
        files.extend(["kaggle/residual.py", "kaggle/refinement.py"])
    if args.level_balance:
        files.extend(["kaggle/scale.py", "results/tinystories/scale-v1/audit.json"])
    if args.xsum:
        files.extend(["kaggle/xsum_timing.py", "kaggle/transfer.py", "kaggle/transfer_timing.py",
                      "kaggle/gain.py", "tests/check_xsum.py", "runtime/config/eval/xsum.yaml",
                      "results/tinystories/xsum-dev/analysis.json"])
    if runner in ("transfer", "xsum"):
        files.extend(["kaggle/refinement.py", "kaggle/adaptive.py", "runtime/config/eval/lm1b-small.yaml"])
    if transfer_timing:
        files.extend(["kaggle/transfer_timing.py", "kaggle/gain.py"])
    if args.gain_repeat:
        files.extend(["kaggle/rescore.py", "kaggle/judge.py"])
    if medium_study:
        files.extend(["kaggle/medium.py", "kaggle/rescore.py", "kaggle/selector_lm1b_small.json",
                      "runtime/config/eval/lm1b-medium.yaml"])
    if args.retarget:
        files.append("kaggle/retarget.py")
    if args.schedules or args.retarget:
        files.extend(["kaggle/schedules.py", "kaggle/context_decode.py"])
    if args.budgets or args.schedules or args.retarget:
        files.extend(["kaggle/budgets.py", "kaggle/rescore.py"])
        if not args.retarget:
            files.append("kaggle/selector_lm1b_small.json")
    if args.passages:
        files.append("kaggle/passages.py")
    if args.readers or strength_study or args.budgets or args.schedules or args.retarget or args.passages:
        files.append("kaggle/selector.json")
    if strength_study:
        files.extend(["kaggle/strength.py", "kaggle/rescore.py"])
    if args.strength:
        files.append("kaggle/selector_compact.json")
    if args.allocation:
        files.extend(["kaggle/selector_expanded.json", "kaggle/selector_balanced.json"])
    if args.preference:
        files.extend(["kaggle/preference.py", "kaggle/judge.py"])
        # Include only generated excerpts. Remove order, labels and IDs from the blank packet.
        source = root/"results/tinystories/routing-v1/reader-pilot/reader-1.json"
        blank = json.loads(source.read_bytes())
        if len(blank) != 48 or any(p.keys() != {"id", "A", "B"} for p in blank):
            raise ValueError("Expected the original blank routing pilot")
        pilot = sorted(sorted((p["A"].strip(), p["B"].strip())) for p in blank)
        bundle.writestr("kaggle/pilot.json", json.dumps(pilot, ensure_ascii=False))
    if runner in ("semantics", "residual", "coupling", "edits"):
        files.append("kaggle/refinement.py")
    if runner in ("residual", "coupling", "edits"):
        files.append("kaggle/semantics.py")
    if runner in ("coupling", "edits"):
        files.append("kaggle/residual.py")
    if runner == "edits":
        files.append("kaggle/coupling.py")
    if with_editor:
        files.append("kaggle/verify_edits.py")
    if with_sncm:
        files.append("kaggle/compare_sncm.py")
    if replay:
        files.extend(["kaggle/replay.py", "kaggle/calibration.py"])
    if args.depth or args.frontier or args.systems:
        files.extend(["kaggle/depth.py", "tests/analyze_repeats.py"])
    if args.characters:
        files.append("kaggle/characters.py")
    if args.memory:
        files.extend(["kaggle/memory.py", "kaggle/roles.py"])
    if args.adaptive or routing:
        files.append("kaggle/routing.py" if routing else "kaggle/adaptive.py")
    for pattern in [*files, "runtime/LICENSE", "runtime/config/eval/tinystories.yaml",
                    "runtime/models/*.py", "runtime/utils/*.py", "runtime/kernels/*.py",
                    "runtime/evaluation/*.py", "runtime/tokenization/*.py"]:
        for path in root.glob(pattern):
            bundle.write(path, path.relative_to(root))

dependencies = ["hydra-core", "einops", "transformers==4.57.3"]
if args.xsum:
    dependencies.append("rouge-score==0.1.2")
script = """import base64, io, os, shutil, subprocess, sys, zipfile
import torch
assert torch.cuda.device_count() == 2 and all('T4' in torch.cuda.get_device_name(i) for i in range(2))
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *DEPENDENCIES])
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))) as bundle:
    bundle.extractall('/tmp/study')
def run(commands):
    jobs = []
    for gpu, args in enumerate(commands):
        cmd = [sys.executable, '/tmp/study/kaggle/' + args[0], *args[1:]]
        jobs.append(subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                                     HF_HUB_DISABLE_XET='1', HF_HUB_DOWNLOAD_TIMEOUT='120', OMP_NUM_THREADS='2')))
    if any([job.wait() for job in jobs]):
        raise RuntimeError('Study failed')
""".replace("DEPENDENCIES", repr(dependencies))
if args.xsum:
    script += """manifest = '/tmp/study/results/tinystories/xsum-dev/analysis.json'
run([['../tests/check_xsum.py', manifest, '--routing', f'/tmp/preflight{i}.json', '--cuda'] for i in range(2)])
run([['xsum_timing.py', '/tmp', '--prepare', str(i)] for i in range(2)])
for i in range(2):
    shutil.copyfile(f'/tmp/preflight{i}.json', f'/tmp/worker{i}/preflight.json')
"""
if args.depth:
    script += """run([['depth.py', '/tmp', str(i), 'calibrate'] for i in range(2)])
subprocess.check_call([sys.executable, '/tmp/study/kaggle/depth.py', '/tmp', 'freeze'])
"""
if tpu:
    title = "TinyStories NCM Specialists" + (" Repeat" if args.specialists_repeat else "")
    if args.dense_growth:
        title = "TinyStories NCM Dense Growth"
    seconds = 25200 if args.specialists_repeat or args.dense_growth else 28800
    if args.six_step:
        title = "TinyStories NCM Six Step"
        seconds = 34200
    if args.dual_exit:
        title = "TinyStories NCM Dual Exit"
        seconds = 23400
    commands = []
    script = """import base64, io, os, subprocess, sys, time, zipfile, importlib.util
os.environ.update(NCM_DEADLINE=str(time.monotonic()+STUDY_SECONDS), HF_HUB_DISABLE_XET="1",
                  HF_HUB_DOWNLOAD_TIMEOUT="120", JAX_PLATFORMS="tpu", OMP_NUM_THREADS="8")
packages = ["hydra-core", "einops", "huggingface-hub", "regex"]
if importlib.util.find_spec("jax") is None or importlib.util.find_spec("libtpu") is None:
    packages.append("jax[tpu]")
if importlib.util.find_spec("torch") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch",
                           "--index-url", "https://download.pytorch.org/whl/cpu"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))) as bundle:
    bundle.extractall("/tmp/study")
subprocess.check_call([sys.executable, "-u", "/tmp/study/kaggle/RUNNER.py", *STUDY_ARGS])
""".replace("RUNNER", runner).replace("STUDY_SECONDS", str(seconds)).replace(
        "STUDY_ARGS", repr(["--repeat"] if args.specialists_repeat else ["--dual-exit"] if args.dual_exit else []))
elif args.level_balance:
    title = "TinyStories NCM Level Balance"
    commands = [["level_balance.py", str(i)] for i in range(2)]
    script = "import os, time\nos.environ['NCM_DEADLINE'] = str(time.monotonic() + 11700)\n" + script
    script += "run(COMMANDS)\n"
elif args.scale:
    title = "TinyStories NCM Scale"
    commands = []
    script += """subprocess.check_call([sys.executable, '-u', '/tmp/study/kaggle/scale.py'],
    env=dict(os.environ, HF_HUB_DISABLE_XET='1', HF_HUB_DOWNLOAD_TIMEOUT='120', OMP_NUM_THREADS='2'))
"""
else:
    script += "run(COMMANDS)\n"
if not tpu and runner not in ("grok", "scale", "level_balance"):
    title = "TinyStories NCM " + name.replace("-", " ").title()
    extra = [] if args.semantics or args.transfer else [str(int(args.confirm or args.residual_pilot or args.coupling_pilot
                                             or args.edits_pilot))]
    if args.early:
        extra = ["early"]
    if args.verify_edits:
        title = "TinyStories NCM Verify Edits"
        runner, extra = "verify_edits", []
    if args.compare_sncm:
        title = "TinyStories NCM Compare SNCM"
        runner, extra = "compare_sncm", []
    if replay:
        runner, extra = "replay", [name] if args.diversity or args.calibration else ["direct"] if args.direct else []
    if args.memory or args.adaptive or args.routing or args.depth or args.characters:
        runner, extra = name, []
    if args.routing_repeat:
        runner, extra = "routing", ["--repeat"]
    if args.level9:
        runner, extra = "routing", ["--level9"]
    if transfer_timing:
        runner, extra = "transfer_timing", ["--repeat"] if args.transfer_repeat else []
        if args.transfer_gain:
            extra = ["--gain"]
        if args.gain_repeat:
            extra = ["--gain", "--repeat"]
        if medium_study:
            runner, extra = "medium", ["--scale"] if args.medium_scale else []
        if args.budgets or args.schedules or args.retarget or args.passages:
            runner, extra = name, []
        if args.readers:
            extra = ["--readers"]
        if strength_study:
            runner, extra = "strength", [] if args.strength else ["--" + name]
        if args.preference:
            runner, extra = "preference", ["/kaggle/input"]
    if args.rescore:
        extra = ["/kaggle/input"]
    commands = [[f"{runner}.py", f"/tmp/worker{i}", str(i), *extra] for i in range(2)]
    if args.depth:
        commands = [["depth.py", "/tmp", str(i)] for i in range(2)]
    if args.frontier or args.systems:
        commands = [["depth.py", "/tmp", str(i), name] for i in range(2)]
    if args.xsum:
        title = "TinyStories NCM XSum"
        commands = [["xsum_timing.py", "/tmp", "--measure", str(i)] for i in range(2)]
    if args.medium:
        # Leave time for compression and output upload before the 8,760-second platform limit.
        script = "import os, time\nos.environ['NCM_DEADLINE'] = str(time.monotonic() + 8610)\n" + script
    elif not medium_study:
        script += "for i in range(2): shutil.make_archive(f'worker{i}', 'zip', f'/tmp/worker{i}')\n"
    if args.gain_repeat:
        # Both generation processes must exit and release their T4 memory first.
        script += "run([['judge.py', f'/tmp/worker{i}', str(i)] for i in range(2)])\n"
elif runner == "grok":
    title = "TinyStories NCM Long Training"
    commands = [["grok.py", "train"+count, "0.5", count, "100000", "19800"]
                for count in ("512", "4096")]
script = script.replace("COMMANDS", repr(commands))
(out / "study.py").write_text(script.replace("PAYLOAD", repr(base64.b64encode(archive.getvalue()))))
metadata = dict(id="nipung2010/" + title.lower().replace(" ", "-"), title=title,
                code_file="study.py", language="python", kernel_type="script",
                is_private=True, enable_gpu=True, enable_internet=True,
                dataset_sources=[], competition_sources=[], kernel_sources=[], model_sources=[])
if tpu:
    metadata.update(enable_gpu=False, enable_tpu=True, machine_shape="TpuV5E8")
if args.early or runner == "edits" or with_editor:
    metadata["dataset_sources"] = ["nipung2010/tinystories-ncm-coupling-v2"]
if with_editor:
    metadata["kernel_sources"] = ["nipung2010/tinystories-ncm-edits"]
if args.rescore:
    metadata["kernel_sources"] = ["nipung2010/tinystories-ncm-transfer-gain"]
if args.preference:
    metadata["kernel_sources"] = ["nipung2010/tinystories-ncm-gain-repeat"]
if args.level_balance:
    metadata["kernel_sources"] = ["nipung2010/tinystories-ncm-scale"]
(out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
