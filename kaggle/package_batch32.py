"""Build two private, self-contained T4×2 sessions, with no archived labels or keys."""
import argparse
import base64
import hashlib

import nbformat as nb

import package_optimized as kit


EXTRA = ["kaggle/optimized.py", "kaggle/batch32.py", *(f"reproduction/{p}.py" for p in
         ("budget_table", "medium_table", "predict_budget", "timing_sensitivity", "xsum_table"))]


def build(session, rotations):
    if session not in (1, 2) or rotations not in (1, 2, 3):
        raise ValueError("Invalid session or test rotations")
    name = f"batch32-s{session}"
    support = kit.bundle(extra=EXTRA, frozen=False)
    digest = hashlib.sha256(support).hexdigest()
    header = f"""# NCM batch 32 · independent session {session} · v2

Use a fresh private Kaggle T4×2 session with Internet enabled. No credentials
or attached files. Keep the output **{name}.zip** private for auditing.
Refinement graphs share scratch memory. Look for **Verified graph replay**
with free GPU memory for each worker before its calibration begins.
GPU {session-1} runs TinyStories and GPU {2-session} runs LM1B small.
Each checkpoint fits a new selector on 4,096 pairs. One 131-batch calibration
rotation chooses the width using GPT-2 and freezes schedules before testing.
The test uses {rotations} complete rotation(s) of 133 or 134 paths. The same
width as 24 shares its schedule. Compare all 31 widths against 100 controls.
A joint screen concerns the chosen selector. Superiority over always picking
24 requires a separate paired comparison across both sessions and scorers.
The separate latent-only test at 24 uses its own executed schedule from
69 policies without fitted rankings. See latent_24 in each worker report.
The joint screen refers only to the original full predictor.
The 11 h 30 min watchdog includes setup. A partial ZIP is diagnostic only."""
    payload = f'''support = base64.b64decode("{base64.b64encode(support).decode()}")
if hashlib.sha256(support).hexdigest() != "{digest}":
    raise ValueError("Embedded archive changed")
with zipfile.ZipFile(io.BytesIO(support)) as bundle:
    bundle.extractall(work)
(folder/"support.zip").write_bytes(support)
script = work/"kaggle/batch32.py"'''
    setup = kit.SETUP.replace("optimized-v1", name)
    launch = kit.LAUNCH.replace("optimized-v1", name).replace(
        "str(gpu)], env=env", f'str(gpu), "{session}", "{rotations}"], env=env')
    if f'"{session}", "{rotations}"' not in launch:
        raise ValueError("Missing session arguments")
    cells = [nb.v4.new_markdown_cell(header), *map(nb.v4.new_code_cell, (setup, payload, launch))]
    for i, cell in enumerate(cells):
        cell.id = f"{name}-{i}"
        if cell.cell_type == "code":
            compile(cell.source, cell.id, "exec")
    notebook = nb.v4.new_notebook(cells=cells, metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python")))
    nb.validate(notebook)
    path = kit.ROOT/f"results/tinystories/batch32-kit/NCM-{name}-T4x2-v2.ipynb"
    path.parent.mkdir(parents=True, exist_ok=True)
    nb.write(notebook, path)
    print(path, hashlib.sha256(path.read_bytes()).hexdigest())
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotations", type=int, choices=(1, 2, 3), required=True)
    args = parser.parse_args()
    for s in (1, 2):
        build(s, args.rotations)
