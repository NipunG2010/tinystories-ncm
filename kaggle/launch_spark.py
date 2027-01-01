"""Run the private single-GPU kit with a shared clock and preserve partial files."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def launch():
    deadline = time.monotonic() + 5.5*3600
    out = ROOT/"spark-v1"
    if any(ROOT.glob("spark-v1*")):
        raise FileExistsError("Move prior results to a safe location or use a fresh directory.")
    if shutil.disk_usage(ROOT).free < 15*2**30:
        raise RuntimeError("Reserve at least 15 GiB for model downloads and results.")
    out.mkdir(mode=0o700)
    env = dict(os.environ, HF_HUB_DISABLE_XET="1", HF_HUB_DOWNLOAD_TIMEOUT="120",
               HF_HUB_ETAG_TIMEOUT="60", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
               TOKENIZERS_PARALLELISM="false")
    complete = False
    try:
        sources = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for folder in ("kaggle", "runtime", "reproduction")
                   for p in sorted((ROOT/folder).rglob("*"))
                   if p.suffix in (".py", ".npz", ".yaml") and p.is_file()}
        (out/"inputs.json").write_text(json.dumps(sources, indent=2), encoding="utf8")
        subprocess.run([sys.executable, "-u", str(ROOT/"kaggle/spark.py"), str(out), str(deadline)],
                       env=env, cwd=ROOT, check=True, timeout=deadline-time.monotonic())
        complete = (out/"screen.json").is_file()
        if not complete:
            raise RuntimeError("Missing final screen")
    finally:
        dest = ROOT/("spark-v1.zip" if complete else "spark-v1-partial.zip")
        with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(out.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(out))
        with zipfile.ZipFile(dest) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("Result archive damaged. Preserve the result folder.")
        print("Private result for audit:" if complete else "Partial, diagnostic only:", dest)


if __name__ == "__main__":
    launch()
