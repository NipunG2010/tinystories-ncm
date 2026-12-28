"""Fork Scale v1 at 512 updates. Compare per-code and per-level training."""
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from omegaconf import OmegaConf

import scale as s
import tinystories as ts


END = 2560
SEED = 152100
ARMS = ("code", "level")
SAMPLES, BATCH = 1024, 16
AUDIT = Path(__file__).resolve().parents[1] / "results/tinystories/scale-v1/audit.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def held_out(train, valid):
    """Draw distinct first windows outside the original validation panel."""
    path = ts.fetch("hazyresearch/ncm-datasets", "tinystories/valid_bpe_8192.bin")
    data = np.memmap(path, mode="r", dtype="<u2")
    starts = np.random.default_rng(SEED).permutation(s.story_starts(data, 0))
    seen = set(map(bytes, valid)) | set(map(bytes, train))
    rows = []
    for i in starts:
        row = data[i:i+ts.LENGTH]
        if row.tobytes() not in seen:
            rows.append(row)
            seen.add(row.tobytes())
            if len(rows) == SAMPLES:
                return np.stack(rows)
    raise ValueError("Insufficient independent windows")


def read_parent(root, size, hashes):
    source, = root.rglob(f"{size}/metrics.json")
    path = source.with_name("checkpoint.pt")
    audit = json.loads(AUDIT.read_bytes())[size]
    raw = source.read_bytes()
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != audit["checkpoint_sha256"] or sha(raw) != audit["metrics_sha256"]:
        raise ValueError("Scale v1 input differs from audited files")
    metrics = json.loads(raw)
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if (state["windows_sha256"] != hashes or metrics["windows_sha256"] != hashes
            or state["updates"] != s.STEPS or metrics["revisions"] != ts.REVISIONS):
        raise ValueError("Parent windows or revisions changed")
    return state, metrics


def restore_optimizer(model, state, kernel, scaler):
    device = next(model.parameters()).device
    opt = s.FactoredRMS(model.parameters(), {device: kernel})
    opt.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    if opt.param_groups[0]["updates"] != state["updates"] or len(opt.state) != len(list(model.parameters())):
        raise ValueError("Incomplete optimizer state")
    return opt


def per_level(logits, y, widths):
    losses = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y)
    return torch.stack([t.mean(1) for t in losses.split(widths, 1)], dim=1)


def balanced(model, x, y):
    return per_level(s.predict(model, x), y, model.levels[1:]).mean()


@torch.no_grad()
def probe(model, codec, test):
    """The same predictions scored on genuine and cyclically mismatched targets."""
    model.eval()
    rows = []
    for ids in test.split(s.MICRO):
        x, y = s.encode(codec, ids)
        logits = s.predict(model, x)
        rows.append(torch.stack([per_level(logits, labels, model.levels[1:])
                                 for labels in (y, y.roll(1, 0))], 1))
    return torch.cat(rows).cpu().numpy()


@torch.inference_mode()
def generate(model, codec, draw, bpe):
    model.eval()
    rows = []
    # Each batch has its own seed. All NCM variants share the same root draws.
    for i in range(SAMPLES // BATCH):
        seed = SEED + 1 + i
        torch.manual_seed(seed)
        first = draw(BATCH)
        with torch.autocast("cuda", enabled=first.is_cuda):
            _, z = model.generate(first, torch.zeros_like(first), temperature=1., top_k=0,
                                  top_p=1., use_kv_cache=True, return_latent=True)
        logits = codec.decoder(z.float())
        if not torch.isfinite(logits).all():
            raise ArithmeticError("Nonfinite decoder logits")
        roots = first.flatten().tolist()
        for j, ids in enumerate(logits.argmax(-1).tolist()):
            rows.append(dict(seed=seed, index=j, root=roots[j], **ts.decoded(ids, bpe)))
    return rows


def run(out, worker, root, deadline):
    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Run one isolated worker per T4")
    device = torch.device("cuda:0")
    arm = ARMS[worker]
    out.mkdir(exist_ok=False)
    train, valid = s.get_windows(END)
    test = held_out(train, valid)
    parent_hashes = [sha(train[:s.STEPS*s.BATCH]), sha(valid)]
    if len(set(map(bytes, train))) != END*s.BATCH:
        raise ValueError("Duplicate training windows")
    report = dict(arm=arm, seed=SEED, parent_windows=parent_hashes, test_sha256=sha(test),
                  planned_train_sha256=sha(train), revisions=ts.REVISIONS, torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(0), validation=[], updates=[], skipped=0,
                  parent_sha256=json.loads(AUDIT.read_bytes())["1b"]["checkpoint_sha256"],
                  status="initializing")
    _, released, codec, bpe, info = ts.load_hierarchy(device, 1., None)
    if bpe.eos_token_id != 0:
        raise ValueError("Unexpected prefix")
    report["widths"] = info["levels"][1:]
    train_ids, valid_ids, test_ids = [torch.tensor(a.astype(np.int64), device=device)
                                     for a in (train, valid, test)]
    valid_batches = [s.encode(codec, v) for v in valid_ids.split(s.MICRO)]
    groups = {}

    def assess(name, model):
        losses = probe(model, codec, test_ids)
        if not np.isfinite(losses).all():
            raise ArithmeticError("Nonfinite probe")
        np.save(out / (name + ".npy"), losses)
        groups[name] = generate(model, codec, released.draw_initial, bpe)
        ts.save(out / (name + ".json"), groups[name])
        print(arm, name, "mean losses by level", losses[:, 0].mean(0).tolist(), flush=True)

    def load(size):
        state, metrics = read_parent(root, size, parent_hashes)
        model = s.SplitNCM(codec, OmegaConf.create(state["config"])).partition(device, device)
        model.load_state_dict(state["model"], strict=True)
        loss = s.evaluate(model, valid_batches)
        if not math.isclose(loss, metrics["validation"][-1][1], abs_tol=2e-4):
            raise ValueError(f"{size} restart loss mismatch: {loss}")
        report[size + "_rechecked"] = loss
        return model, state

    if worker == 0:
        assess("released", released)
        groups["stories"] = [ts.decoded(ids, bpe) for ids in test.tolist()]
    else:
        larger, state = load("2b")
        del state
        assess("2b", larger)
        del larger
        gc.collect()
        torch.cuda.empty_cache()
    model, state = load("1b")
    if worker == 0:
        assess("1b", model)
    kernel, report["kernel"] = s.benchmark(device, model.config.n_embd)
    scaler = torch.amp.GradScaler("cuda")
    opt = restore_optimizer(model, state, kernel, scaler)
    del state
    model.train()
    loss_fn = (s.objective, balanced)[worker]
    report["status"] = "training"
    s.write_report(out, report)
    torch.cuda.reset_peak_memory_stats()
    done = s.STEPS
    for step in range(s.STEPS + 1, END + 1):
        if time.monotonic() >= deadline:
            break
        # Moving from two cards to one changes dropout streams. Pair the new
        # streams explicitly by absolute update, including after any retries.
        torch.manual_seed(SEED + step)
        ids = train_ids[(step-1)*s.BATCH:step*s.BATCH]
        torch.cuda.synchronize()
        start = time.monotonic()
        loss, skips = s.update_batch(model, codec, opt, scaler, ids, loss_fn)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite training loss")
        report["updates"].append([step, loss.item(), elapsed, scaler.get_scale()])
        report["skipped"] += skips
        done = step
        if step == s.STEPS+1 or step % 128 == 0 or step == END:
            val = s.evaluate(model, valid_batches)
            report["validation"].append([step, val])
            s.write_report(out, report)
            print(arm, step, "per-code validation", val, flush=True)
    if done == s.STEPS:
        raise TimeoutError("No updates")
    report["peak_allocated"] = torch.cuda.max_memory_allocated()
    report["peak_reserved"] = torch.cuda.max_memory_reserved()
    report["windows_sha256"] = [sha(train[:done*s.BATCH]), sha(valid)]
    s.save_checkpoint(out, model, opt, scaler, done, report)
    s.write_report(out, report)
    del opt, scaler, valid_batches
    assess(arm, model)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    # Preserve the expensive model outputs if a late external download fails.
    # Missing scores must be regenerated before the paired test can count.
    if worker == 0:
        ts.save(out / "stories.json", groups["stories"])
        try:
            ar, tokenizer, _ = ts.load_ar("cuda")
            groups["neo"], _ = ts.benchmark(ar, tokenizer, list(range(SEED+1, SEED+1+SAMPLES//BATCH)),
                                             BATCH, BATCH, "cuda")
            del ar, tokenizer
            ts.save(out / "neo.json", groups["neo"])
        except OSError as error:
            report["missing_neo"] = type(error).__name__
    try:
        ref = ts.load_transformer("openai-community/gpt2", "cuda")
        for name, rows in groups.items():
            ts.score_rows(rows, "cuda", ref)
            ts.save(out / (name + ".json"), rows)
    except OSError as error:
        report["missing_scores"] = type(error).__name__
    report["status"] = "complete" if done == END else "time_limit"
    if "missing_scores" in report or "missing_neo" in report:
        report["status"] = "incomplete_evaluation"
    s.write_report(out, report)
    print(arm, report["status"], done, flush=True)


if __name__ == "__main__":
    i = int(sys.argv[1])
    run(Path("/kaggle/working") / ARMS[i], i, Path("/kaggle/input"),
        float(os.environ["NCM_DEADLINE"]))
