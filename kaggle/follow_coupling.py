"""Check the coupling or editor pilot, then submit the reviewed v2 package once."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time
import zipfile

from kaggle import api
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
from requests import RequestException

ROOT = Path(__file__).resolve().parents[1]


def log(*args):
    print(dt.datetime.now().isoformat(timespec="seconds"), *args, flush=True)


def check_remote(ref, pilot, limit):
    req = ApiGetKernelRequest()
    req.user_name, req.kernel_slug = ref.split("/")
    with api.build_kaggle_client() as client:
        service = client.kernels.kernels_api_client
        remote = service.get_kernel(req)
        meta = remote.metadata
        if (meta.ref != ref or meta.current_version_number != 1 or not meta.is_private
                or meta.machine_shape != "NvidiaTeslaT4"
                or remote.blob.source.replace("\r", "").strip() != (pilot/"pilot.py").read_text().strip()):
            raise RuntimeError("Pilot changed on Kaggle. Stopping before submission.")
        quota = service.get_accelerator_quota_statistics().gpu_quota
        remaining = quota.total_time_allowed.total_seconds() - sum(
            v.total_seconds() for v in (quota.time_used, quota.time_reserved) if v)
        if quota.is_pay_to_scale_enabled or remaining < limit:
            raise RuntimeError("Insufficient free-only allocation")
    return api.kernels_status(ref).status.name


def validate_pilot(ref, pilot, study):
    api.kernels_output(ref, path=str(pilot), file_pattern=r"^worker[01]\.zip$", quiet=True, force=True)
    steps = 12 if study == "edits" else 64
    for worker in ("worker0", "worker1"):
        folder = pilot/worker
        with zipfile.ZipFile(pilot/(worker+".zip")) as archive:
            for item in archive.infolist():
                if not (folder/item.filename).resolve().is_relative_to(folder.resolve()):
                    raise ValueError("Unexpected archive path")
            archive.extractall(folder)
        history = json.loads((folder/"history.json").read_text(encoding="utf8"))
        if history["requested_steps"] != steps or history["evaluations"][-1]["step"] != steps:
            raise RuntimeError("Pilot stopped early")
    subprocess.run([ROOT/".venv/Scripts/python.exe", f"tests/check_{study}.py", pilot],
                   cwd=ROOT, env=dict(os.environ, HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8",
                                      PYTHONOPTIMIZE="0"), check=True, timeout=600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=["coupling", "edits"], default="coupling")
    parser.add_argument("--follow", action="store_true", help="Wait for v1 and submit v2 if it passes")
    args = parser.parse_args()
    study = args.study
    package = ROOT/f"kaggle/tinystories-{study}"
    pilot = ROOT/f"results/tinystories/{study}-v1"
    ref = f"nipung2010/tinystories-ncm-{study}"
    limit = 32400 if study == "edits" else 21600
    script = (package/"study.py").read_bytes()
    metadata = (package/"kernel-metadata.json").read_bytes()
    meta = json.loads(metadata)
    if (meta["id"] != ref or meta["is_private"] is not True or meta["code_file"] != "study.py"
            or any(f"['{study}.py', '/tmp/worker{i}', '{i}', '0']".encode() not in script for i in (0, 1))):
        raise RuntimeError("Expected the private full package")
    state = check_remote(ref, pilot, limit)
    log("Pilot", state)
    if not args.follow:
        return
    deadline = time.time() + 12*3600
    while state in ("QUEUED", "RUNNING") and time.time() < deadline:
        time.sleep(45)
        try:
            state = api.kernels_status(ref).status.name
        except RequestException as error:
            log("Kaggle status unavailable", type(error).__name__)
            continue
        log("Pilot", state)
    if state != "COMPLETE" or check_remote(ref, pilot, limit) != "COMPLETE":
        raise RuntimeError("Pilot did not complete. No new job submitted.")
    validate_pilot(ref, pilot, study)
    if (check_remote(ref, pilot, limit) != "COMPLETE" or script != (package/"study.py").read_bytes()
            or metadata != (package/"kernel-metadata.json").read_bytes()):
        raise RuntimeError("Run or package changed. No new job submitted.")
    # Atomic guard against duplicate monitors or an ambiguous response to the push.
    with (pilot/"submission-attempt.txt").open("x") as marker:
        marker.write(dt.datetime.now().isoformat())
    log("Pilot passed. Submitting", ref, "with time limit", limit, "seconds")
    subprocess.run(["kaggle", "kernels", "push", "-p", str(package), "--accelerator",
                    "NvidiaTeslaT4", "-t", str(limit)], cwd=ROOT, check=True, timeout=180)
    log("Submitted", ref, api.kernels_status(ref).status.name)


if __name__ == "__main__":
    main()
