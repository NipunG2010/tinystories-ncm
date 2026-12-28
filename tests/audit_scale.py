"""Audit the two Scale v1 reports and optionally the saved checkpoints.

Run with a Scale v1 output directory. On Kaggle attach the original notebook
output to a private CPU script, disable internet and run this file unchanged.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys


# Parameter layouts and config hashes from the pinned runtime instantiated
# on the meta device with the layer counts and widths in kaggle/scale.py.
EXPECTED = {
    "1b": (998707083, 18, "6dc081504d4f5aac31827b277eba4e167d87199ce33c119b8295c6c54493a9b2",
           "39973ae4252177b63aa432d98d75a3e0c8489e03f05f3882934ba2ae48973bc7"),
    "2b": (2023801867, 20, "f19cd4d73acdba853d8b1840c0daf93aa8d7804d762b6d5cf15edc4ed40168b4",
           "5572c1609682269395c6bbaa4b95a98ce43fa1e72d4a75691eeca953894ebdd7"),
}


def reports(root):
    out = {}
    for size, (n, *_) in EXPECTED.items():
        raw = (root / size / "metrics.json").read_bytes()
        r = json.loads(raw)
        assert r["size"] == size and r["generator"] == n and r["status"] == "complete"
        assert r["devices"] == ["Tesla T4"] * 2 and r["partition_check"] is True
        assert (r["batch"], r["microbatch"], r["seed"]) == (8, 4, 151000)
        assert sum(r["partition"]) == n and min(r["partition"]) > .45*n
        assert len(r["windows_sha256"]) == 2 and len(set(r["windows_sha256"])) == 2
        assert all(len(bytes.fromhex(d)) == 32 for d in r["windows_sha256"])
        for p, a, b in zip(r["partition"], r["peak_allocated"], r["peak_reserved"], strict=True):
            assert 8*p <= a <= b < 16*2**30
        assert len(r["kernel"]) == 2
        for k in r["kernel"]:
            assert 0 < k["cuda_ms"] < k["eager_ms"] and k["fused"]
        u = r["updates"]
        assert [i for i, *_ in u] == list(range(1, 513)) and r["skipped"] == 0
        assert all(math.isfinite(x) and x > 0 for _, loss, t, scale in u for x in (loss,t,scale))
        assert [i for i, _ in r["validation"]] == [0, 1, 8, 32, *range(64, 513, 64)]
        assert all(math.isfinite(loss) and loss > 0 for _, loss in r["validation"])
        for name, count in [("text_tokens", 128), ("concept_targets", 640)]:
            rate = (512-8)*8*count / sum(x[2] for x in u[8:])
            assert math.isclose(rate, r[name+"_per_second"], rel_tol=1e-10)
        out[size] = dict(metrics_sha256=sha256(raw).hexdigest(),
                         update_seconds=sum(x[2] for x in u), report=r)
    a,b = [v["report"] for v in out.values()]
    for k in ("windows_sha256", "revisions", "torch", "devices"):
        assert a[k] == b[k]
    return out


def checkpoint(path, r):
    import torch
    n, split, layout, cfg = EXPECTED[r["size"]]
    assert path.stat().st_size == r["checkpoint_bytes"]
    digest = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            digest.update(block)
    data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert data["updates"] == 512 and data["windows_sha256"] == r["windows_sha256"]
    assert sha256(json.dumps(data["config"],sort_keys=True).encode()).hexdigest() == cfg
    assert data["scaler"]["scale"] == r["updates"][-1][3]
    assert len(data["cuda_rng"]) == 2
    for rng in [data["rng"], *data["cuda_rng"]]:
        assert rng.dtype == torch.uint8 and rng.numel() > 0
    model = data["model"]
    shapes = [(k, list(v.shape), str(v.dtype)) for k,v in model.items()]
    assert sha256(json.dumps(shapes).encode()).hexdigest() == layout
    pars = {k:v for k,v in model.items() if k not in ("lvl_1L","attn_mask_for_masking")}
    assert sum(p.numel() for p in pars.values()) == n
    state = data["optimizer"]["state"]
    group, = data["optimizer"]["param_groups"]
    assert group["updates"] == 512 and group["lr"] == 1e-4
    assert group["params"] == list(range(len(pars))) and set(state) == set(group["params"])
    counts, storage = [0,0], [0,0]
    for i, (name, p) in enumerate(pars.items()):
        assert p.dtype == torch.float32 and torch.isfinite(p).all()
        device = int(name.startswith("transformer.blocks.") and int(name.split(".")[2]) < split)
        counts[device] += p.numel()
        expected = ({"row": (p.size(0),1), "col": (1,p.size(1))} if p.ndim == 2
                    else {"second": tuple(p.shape)})
        assert set(state[i]) == set(expected)
        for k, shape in expected.items():
            v = state[i][k]
            assert v.shape == shape and v.dtype == torch.float32
            assert torch.isfinite(v).all() and (v >= 0).all()
            storage[device] += v.nbytes
    assert counts == r["partition"] and storage == r["optimizer_bytes"]
    return dict(checkpoint_sha256=digest.hexdigest(), tensors=len(pars), parameters=sum(counts),
                updates=group["updates"], optimizer_bytes=storage, layout_sha256=layout)


def audit(root, full):
    results = reports(root)
    for size, item in results.items():
        r = item.pop("report")
        print(size, "final validation", r["validation"][-1], "update seconds", item["update_seconds"],
              "peak GiB", [round(x/2**30,3) for x in r["peak_allocated"]], flush=True)
        if full:
            item.update(checkpoint(root / size / "checkpoint.pt", r))
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without Python optimization so checks remain active")
    if len(sys.argv) > 1:
        result = audit(Path(sys.argv[1]), "--reports-only" not in sys.argv)
    else:
        source, = Path("/kaggle/input").rglob("1b/metrics.json")
        result = audit(source.parent.parent, True)
        Path("audit.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(json.dumps(result, indent=2))
