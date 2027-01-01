"""Check the XSum split manifest and optionally run conditional generation on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"kaggle"))
import xsum
import xsum_subsets as subsets
import gain
from models.next_concept import NextConceptTransformer
from models.vqvae import VQVAE


@torch.inference_mode()
def offline():
    """Exercise fixed and conditional paths without any downloads or real articles."""
    torch.manual_seed(42)
    torch.set_num_threads(2)
    cfg = OmegaConf.load(xsum.CONFIG)
    cfg.model.update(n_layer=2, n_embd=48, n_head=3, vocab_size=[32]*9, prefix_pad_token_id=127)
    cfg.tokenizer.vqvae.update(embed_dim=24, in_vocab_size=128, vqvae_vocab_size=[32]*9)
    codec = VQVAE(**cfg.tokenizer.vqvae).eval()
    model = NextConceptTransformer(codec, cfg.model).eval()
    sampling = dict(temperature=0., soft_decisions=True, soft_temperature=1., return_latent=True)
    runtime = SimpleNamespace(model=model, sampling=sampling, decoder=codec.decoder,
                              pick_tokens=lambda logits: logits.argmax(-1))
    prefix = torch.randint(0, 127, (16, 512))
    for row in range(16):
        prefix[row, 512-20*row:] = 127
    with np.testing.assert_raises(ValueError):
        xsum.generate(runtime, torch.zeros((16, 560), dtype=torch.long), 9)
    with np.testing.assert_raises(ValueError):
        model.generate(None, prefix, route_after=7, select_rows=lambda *_: torch.tensor([1, 1]), **sampling)
    _, path = model.generate(None, prefix, return_trajectory=True, **sampling)
    for k in xsum.DEPTHS:
        actual, _, selected, scores = xsum.generate(runtime, prefix, k)
        assert selected is None and scores is None
        assert torch.equal(actual, codec.decoder(path[:, k-1]).argmax(-1))
    features, direct, full = xsum.training_batch(runtime, prefix)
    assert torch.equal(features[:, 1:], gain.features(path[:, 6], features[:, 0])[:, 1:])
    assert torch.equal(direct, codec.decoder(path[:, 6]).argmax(-1))
    assert torch.equal(full, codec.decoder(path[:, 8]).argmax(-1))
    for policy in xsum.ROUTES:
        actual, _, selected, _ = xsum.generate(runtime, prefix, policy, rng=torch.Generator(),
                                               predictor=lambda z, h: torch.zeros_like(h))
        if policy == "gain":
            assert torch.equal(selected, torch.arange(8))
        expected = direct.clone()
        expected[selected] = full[selected]
        assert torch.equal(actual, expected)
    for invalid in (0, -1, 16, True, 1.5):
        with np.testing.assert_raises(ValueError):
            xsum.generate(runtime, prefix, "entropy", count=invalid)
    runtime.decode = lambda row: " ".join(map(str, row))
    params = torch.stack((torch.zeros(73), torch.ones(73), torch.randn(73)))
    rules = {"gain": gain.Predictor(params), "difficulty": gain.Predictor(
        torch.stack((params[0], params[1], -params[2])))}
    _, _, selected, _ = xsum.generate(runtime, prefix, "easiest",
                                       predictor=lambda z,h: torch.zeros_like(h))
    assert torch.equal(selected, torch.arange(15,7,-1))
    assert (len(subsets.CONTROLS), len(subsets.EXPANDED)) == (34,79)
    metrics = {p: [2., .1] for p in subsets.ARMS}
    metrics[7], metrics["entropy",12] = [1.,.2], [3.,.8]
    mix, schedules = subsets.lock(metrics, [10,11], 0)
    assert all(dict(v) == {7: .5, ("entropy",12): .5} for v in mix.values())
    assert all(set(v.values()) == {7, ("entropy",12)} for v in schedules.values())
    metrics["easiest",8] = [2.,.9]
    mix, schedules = subsets.lock(metrics, [10,11], 0)
    for k in (8,12):
        assert dict(mix[f"schedule_{k}"]) == {7: .5, ("entropy",12): .5}
        assert dict(mix[f"expanded_{k}"]) == {("easiest",8): 1.}
    with TemporaryDirectory() as folder:
        path = Path(folder)/"test"
        result = subsets.phase(path, runtime, prefix.numpy(), ["1 2 3"]*16,
            np.tile(np.arange(16), (2,1)), [10,11], 0, "cpu", rules, schedules)
        assert len(result) == 85
        with np.load(path.with_suffix(".npz")) as saved:
            assert saved["tokens"].shape == (2,85,16,48)
            assert saved["x"].shape == (2,16,73)
            np.testing.assert_array_equal(saved["x"][0], saved["x"][1])
            tokens, features = saved["tokens"], saved["x"]
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import audit_xsum_subsets as audit
        records = json.loads(path.with_suffix(".json").read_text())["batches"]
        padded = {key: gain.Predictor(torch.stack((
            torch.nn.functional.pad(value.mean, (0,1080)),
            torch.nn.functional.pad(value.scale, (0,1080), value=1),
            torch.nn.functional.pad(value.coef, (0,1080))))) for key,value in rules.items()}
        names = (*subsets.ARMS, *schedules)
        scorer = subsets.RougeScorer(["rougeL"], use_stemmer=True)
        for i, record in enumerate(records):
            rows = {audit.policy(r["policy"]):r for r in record["timings"]}
            args = (rows, tokens[i], np.pad(features[i], ((0,0),(0,1080))), names, schedules,
                    record["seed"], ["1 2 3"]*16, padded, runtime.decode, scorer)
            audit.verify_batch(*args, dev=True)
            tokens[i,-1,0,0] += 1
            with np.testing.assert_raises(AssertionError):
                audit.verify_batch(*args, dev=True)
        for record in records:
            by_rule = {tuple(r["policy"]): r for r in record["timings"] if isinstance(r["policy"], list)}
            np.testing.assert_allclose(by_rule["hardest",8]["scores"], -np.array(by_rule["gain",8]["scores"]))
            for high, low in (("hardest","easiest"), ("entropy","low_entropy")):
                for k in range(1,16):
                    assert sorted(by_rule[high,k]["selected"] + by_rule[low,16-k]["selected"]) == list(range(16))
    print("Verified XSum fixed depths, training pairs, routing, stable ties and invalid inputs")


def check(report):
    with xsum.artifact("passages.pickle").open("rb") as f:
        raw = xsum.ListsOnly(f).load()
    sources, refs, parts = xsum.corpus()
    assert sources.shape == (11334, 512) and sources.dtype == np.int64
    assert all(len(row) == 560 for row in raw)
    np.testing.assert_array_equal(sources, [row[:512] for row in raw])
    assert all(50256 in row[512:] for row in raw)
    assert dict(dev=128, fit=4096, calibration=896, test=6048) == {
        k: len(v) for k, v in parts.items() if k != "unused"}
    ids = np.concatenate(list(parts.values()))
    assert len(ids) == len(set(ids)) and min(ids) >= 0 and max(ids) < len(refs)
    assert len({sources[i].tobytes() for i in ids}) == len(ids)
    assert len({" ".join(refs[i].casefold().split()) for i in ids}) == len(ids)
    assert (sources[ids].min(1) < 50256).all()
    for k, v in parts.items():
        assert len(v) == report["split_sizes"][k]
        assert hashlib.sha256(v.astype("<i8").tobytes()).hexdigest() == report["split_sha256"][k]
    assert report["device"] == "cpu" and report["dtype"] == "fp32"
    assert report["batch"] == report["verified_exits"] == 4
    assert set(report["depths"]) == {"6", "7", "8", "9"}
    for k, d in report["depths"].items():
        assert all(0 <= d[m] <= 1 for m in ("rouge1", "rouge2", "rougeL"))
        assert 0 < d["words"] and np.isfinite(d["words"])
        assert 0 <= d["identical"] <= d["tied"] <= 128
        assert d["improved"] >= 0 and d["worsened"] >= 0
        assert d["improved"] + d["worsened"] + d["tied"] == 128
        if k == "9":
            assert d["identical"] == 128
    print("Verified 512-token source boundary and disjoint splits", report["split_sizes"])
    return sources, refs, parts["dev"]


@torch.inference_mode()
def routing(sources, refs, dev, *, device="cpu"):
    """Development only. Compare every output position to independent exits."""
    torch.set_num_threads(4 if device == "cpu" else 2)
    torch.manual_seed(20261225)
    runtime = xsum.load(device)
    model = runtime.model
    train, verify = dev[:32], dev[32:64]
    predictors = xsum.fit(runtime, sources[train], [refs[i] for i in train])
    assert all(p.coef.shape == (1153,) and torch.isfinite(p.coef).all() for p in predictors.values())
    print("Fitted two disposable development selectors", flush=True)
    rows = []
    for batch, indices in enumerate(verify.reshape(-1, 16)):
        prefix = torch.as_tensor(sources[indices], device=device)
        padded = prefix.eq(xsum.PAD).any(dim=1)
        assert padded.any() and not padded.all()
        # Read entropy from the unmodified seven-level run, independently of routing.
        draft_logits = []
        original = model._kv_level

        def observe(*args):
            logits = original(*args)
            if logits.size(1) == 32:
                draft_logits.append(logits)
            return logits

        with patch.object(model, "_kv_level", observe):
            codes, draft = model.generate(None, prefix, max_levels=7, **runtime.sampling)
        full_codes, full = model.generate(None, prefix, **runtime.sampling)
        assert torch.equal(codes, full_codes[:, :sum(model.levels[:7])])
        direct = runtime.pick_tokens(runtime.decoder(draft))
        refined = runtime.pick_tokens(runtime.decoder(full))
        logits, = draft_logits
        h = torch.distributions.Categorical(logits=logits).entropy().mean(-1)
        x = gain.features(draft, h)
        p = predictors["gain"]
        expected_scores = {
            "random": torch.rand(16, device=device,
                                 generator=torch.Generator(device=device).manual_seed(20261226+batch)),
            "entropy": h, "gain": ((x-p.mean)/p.scale) @ p.coef,
        }
        for policy in xsum.ROUTES:
            sizes = []

            def trace(x, kv, mask, rope, head):
                sizes.append((head, len(x)))
                assert all(k.shape[0] == v.shape[0] == len(x) and k.shape[2] == 512 for k, v in kv)
                assert mask.shape == (len(x), 1, x.size(1), 512+x.size(1))
                return original(x, kv, mask, rope, head)

            with (patch.object(model, "_kv_prefix", wraps=model._kv_prefix) as encode,
                  patch.object(model, "_kv_level", trace),
                  patch.object(runtime, "decoder", wraps=runtime.decoder) as decode):
                tokens, shared, selected, scores = xsum.generate(
                    runtime, prefix, policy, predictor=p,
                    rng=torch.Generator(device=device).manual_seed(20261226+batch))
            assert encode.call_count == decode.call_count == 1
            assert sizes == [(i, 16 if i < 7 else 8) for i in range(1, 9)]
            assert torch.equal(shared, codes)
            torch.testing.assert_close(scores, expected_scores[policy], atol=1e-5, rtol=1e-5)
            assert torch.equal(selected, expected_scores[policy].argsort(descending=True, stable=True)[:8])
            expected = direct.clone()
            expected[selected] = refined[selected]
            actual_z = decode.call_args.args[0]
            expected_z = draft.clone()
            expected_z[selected] = full[selected]
            skipped = torch.ones(16, dtype=torch.bool, device=device)
            skipped[selected] = False
            assert torch.equal(actual_z[skipped], draft[skipped])
            changed = (tokens != expected)
            record = dict(batch=batch, policy=policy, padded=int(padded.sum()),
                          selected_padded=int(padded[selected].sum()),
                          max_latent_delta=float((actual_z-expected_z).abs().max()),
                          token_mismatches=int(changed.sum()), row_mismatches=int(changed.any(1).sum()))
            print(record, flush=True)
            rows.append(record)
            torch.testing.assert_close(tokens, expected, rtol=0, atol=0)
            assert [runtime.decode(t) for t in tokens.tolist()] == [runtime.decode(t) for t in expected.tolist()]
    return dict(device=device, dtype="fp32", torch=torch.__version__, batch=16, selected=8,
                dev_fit=len(train), dev_verify=len(verify), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path, help="Also verify a public development report")
    parser.add_argument("--routing", type=Path, help="Run the CPU branch audit and save aggregate checks")
    parser.add_argument("--cuda", action="store_true", help="Run the development branch audit on a T4")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run the audit with assertions enabled")
    if args.cuda and (not args.routing or not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name()):
        parser.error("--cuda requires --routing on a T4")
    if args.routing and not args.report:
        parser.error("--routing requires a development report")
    if not args.report:
        offline()
    else:
        data = check(json.loads(args.report.read_bytes()))
        if args.routing:
            xsum.ts.save(args.routing, routing(*data, device="cuda" if args.cuda else "cpu"))
