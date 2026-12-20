"""Fresh-seed replication of the frozen TinyStories editor on both T4s."""
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import torch

import tinystories as ts
from coupling import CHECKPOINT_SHA256, load_conditioned, prepare_case
from edits import Editor
from residual import benchmark_cases
from semantics import validation_records


EDITOR_SHA256 = "f870abe3c1cc222b7f8d92540be5cc082f55d02035e4b2ffa4091267636b1af7"
# (depth, output label) -> (draft sampler, initial temperature, edit passes)
CASES = {
    (12, "plain"): ("plain", .50, 0),
    (12, "plain-edit"): ("plain", .50, 1),
    (10, "twice-early"): ("twice-early", .50, 0),
    (10, "twice-early-edit"): ("twice-early", .50, 1),
    (10, "twice-coupled-edit"): ("twice-coupled", .50, 1),
    (9, "early"): ("early", .50, 0),
    (9, "early-edit"): ("early", .50, 1),
    (9, "early-edit2"): ("early", .50, 2),
    (9, "coupled-edit"): ("coupled", .50, 1),
    (9, "coupled-edit65"): ("coupled", .65, 1),
    (9, "coupled-edit80"): ("coupled", .80, 1),
}


def seeds(worker):
    if worker not in (0, 1):
        raise ValueError("Expected one worker per T4")
    start = 6000 + 64*worker
    return list(range(start, start + 64))


def load_editor(root, bpe, device):
    # Kaggle may expose the previous notebook output as an archive or unpack it.
    for path in [*root.rglob("worker1.zip"), *root.rglob("best.pt")]:
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                data = archive.read("best.pt")
        else:
            data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == EDITOR_SHA256:
            net = Editor(bpe.eos_token_id, bpe.pad_token_id)
            net.load_state_dict(torch.load(io.BytesIO(data), map_location="cpu", weights_only=True))
            return net.to(device).eval()
    raise ValueError("Expected the targeted step-80670 editor from edits v2")


def prepare(components, coupler, net, depth, mode):
    return prepare_recipe(components, coupler, net, depth, *CASES[depth, mode])


def prepare_recipe(components, coupler, net, depth, sampler, start, passes, *, refinements=None):
    sample, model, codec, bpe, info = components
    model.schedule = ts.level_temperatures(model.levels, start, 1.)
    draft, settings = prepare_case(sample, model, codec, bpe, info, coupler, depth, sampler,
                                   refinements=refinements)
    settings.update(temperatures=list(model.schedule.values()), checkpoint_sha256=CHECKPOINT_SHA256,
                    editor_sha256=EDITOR_SHA256 if passes else None, edit_passes=passes,
                    editor_threshold=.60 if passes else None)

    def generate(size):
        ids = draft(size)
        for _ in range(passes):
            ids, _ = net.edit(ids, .60)
        return ids

    return generate, settings


@torch.inference_mode()
def clean_check(net, bpe, worker):
    """Compare intact input with the same prefix followed by a single padding slot."""
    starts, tokens = validation_records(bpe, worker)
    clean = torch.from_numpy(tokens).to(next(net.parameters()).device)
    report = dict(starts=starts.tolist())
    for length in (128, 127):
        inputs = clean.clone()
        inputs[:, length:] = net.pad
        for threshold in (.60, .85):
            edited = torch.cat([net.edit(batch, threshold)[0] for batch in inputs.split(16)])
            report[f"{length}/{threshold}"] = edited.ne(inputs).any(1).tolist()
    return report


def main(out, worker):
    out.mkdir(exist_ok=False)
    components = ts.load_hierarchy("cuda", .5, 1.)
    _, model, codec, bpe, _ = components
    root = Path("/kaggle/input")
    checkpoint, = root.rglob("coupling-v2-worker1.pt")
    coupler = load_conditioned(model, codec, checkpoint)
    net = load_editor(root, bpe, "cuda")
    print("Verified editor", worker, EDITOR_SHA256, seeds(worker)[0], flush=True)
    with torch.autocast("cuda"):
        ts.save(out/"clean_check.json", clean_check(net, bpe, worker))
    benchmark_cases(out, worker, seeds(worker), bpe, list(CASES),
                    lambda d, m: prepare(components, coupler, net, d, m))


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
