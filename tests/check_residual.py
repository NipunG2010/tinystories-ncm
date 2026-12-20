"""Exercise the real model and a checkpoint round trip without GPU access."""
import tempfile
import sys
from pathlib import Path

import numpy as np
import torch

from check_tinystories import audit, ts
from analyze_refinement import check_trials, distinct, paired_metrics, read
from refinement import refine
from residual import (corrected, draft, make_pass, measure_edits, objective, restore, story_starts,
                      updated_weights)
from semantics import rename, validation_records


def check():
    torch.set_num_threads(4)
    stream = np.array([1]*128 + [0, 0] + [1]*127 + [0] + [3]*129 + [0] + [4]*128)
    assert story_starts(stream, 0).tolist() == [0, 258]
    sample, model, codec, bpe, _ = ts.load_hierarchy("cpu", .5, 1.)
    eos = bpe.eos_token_id
    torch.manual_seed(9941)
    tokens = codec.decoder(sample(2)).argmax(-1)
    net = make_pass(model, codec)
    assert not any(p.requires_grad for p in [*model.parameters(), *codec.parameters()])
    assert net.transformer.blocks[0] is model.transformer.blocks[0]
    assert net.transformer.blocks[-1] is not model.transformer.blocks[-1]
    z, target = draft(model, codec, eos, tokens, 9, 2)
    clean, target2 = draft(model, codec, eos, tokens, 9, 0)
    assert not torch.equal(clean, z) and torch.equal(target, target2)
    assert torch.equal(refine(model, codec, eos, z, 11, "mean"), corrected(net, codec, eos, z))
    for row in validation_records(bpe, 0)[1].tolist():
        edit, meta = rename(bpe, row)
        if meta:
            scores = measure_edits([(row, edit)], model, codec, eos, net)
            assert scores["mean"] == scores["residual"] and scores["mean"]["pairs"] == 1
            break
    else:
        raise AssertionError("No eligible name edits")
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-4)
    for i in range(2):
        opt.zero_grad(set_to_none=True)
        loss, _, ce, mse = objective(net, codec, eos, z, target, tokens)
        print("step", i, "CE", ce.item(), "MSE", mse.item(), flush=True)
        loss.backward()
        assert torch.isfinite(loss) and net.delta.weight.grad.norm() > 0
        if i:
            assert next(net.transformer.blocks[-1].parameters()).grad.norm() > 0
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"weights.pt"
        torch.save(updated_weights(net), path)
        other = make_pass(model, codec)
        restore(other, path)
        with torch.no_grad():
            assert torch.equal(corrected(net, codec, eos, z), corrected(other, codec, eos, z))
            torch.manual_seed(9941)
            assert torch.equal(tokens, codec.decoder(sample(2)).argmax(-1))
    print("Frozen generation, gradient flow and checkpoint replay passed.")


def paired_results(path, depth, weights):
    # Each common seed produced one 16-story batch from the same draft.
    control, learned = [read(path/f"amp-{depth}-{mode}"/"ncm_scored.json")
                        for mode in ("mean", "residual")]
    return paired_metrics(control, learned, weights)


def analyze(root):
    torch.set_num_threads(4)
    _, model, codec, _, _ = ts.load_hierarchy("cpu", .5, 1.)
    histories = []
    controls = {}
    paired = {}
    weights = np.random.default_rng(20261219).multinomial(24, [1/24]*24, 10000)
    for worker in range(2):
        path = root / f"worker{worker}"
        h = read(path/"history.json")
        anchored = h.get("anchored", False)
        net = make_pass(model, codec, anchored=anchored)
        assert h["worker"] == worker and h["batch"] == (192 if anchored else 64)
        assert h["train_size"] > 9000 and len(set(h["dev_starts"])) == 512
        assert h["trainable"] == sum(p.numel() for p in net.parameters() if p.requires_grad)
        if histories:
            for k in ("order_sha256", "dev_starts", "requested_steps", "train_size"):
                assert h[k] == histories[0][k]
        histories.append(h)
        evaluations = h["evaluations"]
        assert all(a["step"] < b["step"] for a, b in zip(evaluations, evaluations[1:]))
        best = min(evaluations, key=lambda e: e["clean"][0] + e["sampled"][0])
        assert best["step"] == h["best_step"] <= evaluations[-1]["step"] <= h["requested_steps"]
        print(worker, "initial", h["initial"], "selected", best, "last", evaluations[-1]["step"])
        restore(net, path/"best.pt")
        assert all(torch.isfinite(p).all() for p in net.parameters() if p.requires_grad)
        pilot = h["requested_steps"] == 20
        if not pilot:
            edits = read(path/"edits.json")
            assert set(edits) == {"draft", "mean", "residual"}
            for k, v in edits.items():
                assert 0 <= v["clean"] <= v["both"] <= v["pairs"] == 629
                if k != "residual":
                    assert controls.setdefault(k, v) == v
            print("Name probe", edits)
        seeds = list(range(160, 162)) if pilot else list(range(200, 224))
        mode, ar = check_trials(path, seeds)
        for name in ("12-plain", "10-mean", "9-mean", "8-residual", "9-residual", "10-residual"):
            folder = path/f"amp-{name}"
            audit(folder)
            meta = read(folder/"manifest.json")
            assert meta["worker"] == worker and meta["seeds"] == seeds
            assert meta["models"]["ar"]["dtype"] == mode
            assert read(folder/"ar.json") == ar["rows"] and read(folder/"ar_timings.json") == ar["times"]
            assert meta["models"]["ncm"]["depth"] == int(name.split("-")[0])
            assert meta["models"]["ncm"]["final_pass"] == name.split("-")[1]
            rows = read(folder/"ncm_scored.json")
            if not name.endswith("residual"):
                raw = read(folder/"ncm.json")
                assert controls.setdefault(name, raw) == raw
            scores = read(folder/"summary.json")
            s = scores["ncm"]
            print(worker, name, "PPL, adjacent, distinct-3, words/s, ratio, GPT-Neo PPL",
                  np.round([s["gen_ppl"], s["adjacent_repeat_fraction"], distinct(rows),
                            s["words_per_second"], s["words_per_second"]/scores["ar"]["words_per_second"],
                            scores["ar"]["gen_ppl"]], 4))
        if not pilot:
            paired[path.name] = {str(d): paired_results(path, d, weights) for d in (9, 10)}
            print("Paired vs frozen mean", paired[path.name])
    if paired:
        ts.save(root/"paired.json", paired)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        analyze(Path(sys.argv[1]))
    else:
        check()
