"""Offline coupling invariants and Kaggle output audit."""
import sys
from pathlib import Path

import numpy as np
import torch

from check_tinystories import ts, audit
from analyze_refinement import check_trials, distinct, paired_metrics, read
from analyze_repeats import analyze as audit_repeats, summarize
from coupling import Coupler, losses, name_probe, split_sampler
from refinement import level_output
from semantics import validation_records


def check():
    torch.set_num_threads(4)
    sample, model, codec, bpe, _ = ts.load_hierarchy("cpu", .5, 1.)
    model.requires_grad_(False)
    codec.requires_grad_(False)
    tokens = torch.tensor(validation_records(bpe, 0)[1][:3])
    eos = bpe.eos_token_id
    torch.manual_seed(68)
    net = Coupler(model, codec, True)
    control = Coupler(model, codec, False)
    control.load_state_dict(net.state_dict())
    codes, zs = codec.vq.z_to_idx(codec.encode_z(tokens), return_zhats=True)
    logits = level_output(model, codec, eos, zs[2], 3)
    ids = codes.split(list(model.levels), 1)[3]
    even = ids[:, ::2]
    assert net(logits, even).count_nonzero() == 0
    assert torch.equal(losses(net, model, codec, eos, tokens), losses(control, model, codec, eos, tokens))

    def replay(sampler):
        model.pair_sampler = sampler
        torch.manual_seed(9851)
        return sample(2, 12, True)

    original = replay(None)
    split = replay(split_sampler(net, 0.))
    assert torch.equal(split, replay(split_sampler(net, 1.)))
    assert torch.equal(original[:, 0], split[:, 0])
    opt = torch.optim.AdamW(net.parameters(), lr=4e-4)
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        ce = losses(net, model, codec, eos, tokens)
        ce.mean().backward()
        assert torch.isfinite(ce).all() and net.readout[-1].weight.grad.norm() > 0
        if step:
            assert net.project.weight.grad.norm() > 0
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        print("step", step, "odd-code CE", ce.mean().item(), flush=True)
    assert all(p.grad is None for p in [*model.parameters(), *codec.parameters()])
    net.eval()
    control.load_state_dict(net.state_dict())
    changed = even.roll(1, 1)
    assert torch.equal(control(logits, even), control(logits, changed))
    assert not torch.equal(net(logits, even), net(logits, changed))
    # All levels consume the same random numbers with or without a correction.
    torch.manual_seed(1467)
    a = split_sampler(net, 0.)(model, logits, .6, 0, 1.)
    rng = torch.get_rng_state()
    torch.manual_seed(1467)
    b = split_sampler(net, 1.)(model, logits, .6, 0, 1.)
    assert torch.equal(a[:, ::2], b[:, ::2]) and torch.equal(rng, torch.get_rng_state())
    assert torch.equal(split, replay(split_sampler(net, 0.)))
    assert torch.equal(original, replay(None))
    clone = Coupler(model, codec, True).eval()
    clone.load_state_dict(net.state_dict())
    assert torch.equal(replay(split_sampler(net, 1.)), replay(split_sampler(clone, 1.)))
    print("Name probe", name_probe(model, codec, bpe, net, True))
    assert model.pair_sampler is None
    print("Frozen generator, split draws, gradient flow, conditioning and replay passed.")


def analyze(root):
    torch.set_num_threads(4)
    _, model, codec, _, _ = ts.load_hierarchy("cpu", .5, 1.)
    histories, generations, probes = [], [], []
    for worker in (0, 1):
        folder = root / f"worker{worker}"
        h = read(folder/"history.json")
        histories.append(h)
        pilot = h["requested_steps"] == 64
        seeds = list(range(260, 262) if pilot else range(300, 324))
        assert h["worker"] == worker and len(set(h["dev_starts"])) == 512
        assert all(h[k] == histories[0][k] for k in
                   ("order_sha256", "batch", "dev_starts", "requested_steps", "train_size", "trainable"))
        assert np.allclose(h["initial"], histories[0]["initial"], atol=1e-5, rtol=1e-5)
        net = Coupler(model, codec, bool(worker))
        net.load_state_dict(torch.load(folder/"best.pt", map_location="cpu", weights_only=True))
        assert sum(p.numel() for p in net.parameters()) == h["trainable"]
        assert all(torch.isfinite(p).all() for p in net.parameters())
        assert net.readout[-1].weight.count_nonzero() > 0
        events = h["evaluations"]
        assert all(0 < a["step"] < b["step"] for a, b in zip(events, events[1:]))
        assert all(len(row["dev"]) == 6 and np.isfinite(row["dev"]).all() for row in events)
        best = min(events, key=lambda x: sum(x["dev"]))
        assert best["step"] == h["best_step"] <= events[-1]["step"] <= h["requested_steps"]
        if pilot:
            assert events[-1]["step"] == 64
        print("Worker", worker, "trainable", h["trainable"], "initial", np.mean(h["initial"]),
              "best", np.mean(best["dev"]), "last", events[-1])
        mode, winner = check_trials(folder, seeds)
        edits = read(folder/"edits.json")
        probes.append(edits)
        assert edits["split"] == probes[0]["split"]
        for totals in edits.values():
            assert 0 <= totals["clean"] <= totals["both"] <= totals["pairs"] == (16 if pilot else 629)
        print("Edits", edits)
        groups = {}
        generations.append(groups)
        cases = ["12-plain", "12-split", "12-half", "12-coupled", "10-split", "10-coupled"]
        if not pilot:
            cases.extend(["10-twice-split", "10-twice-coupled"])
        for case in cases:
            path = folder/("amp-" + case)
            audit(path)
            meta = read(path/"manifest.json")
            assert meta["seeds"] == seeds and meta["worker"] == worker and "T4" in meta["hardware"]
            assert meta["models"]["ncm"]["conditioned"] == bool(worker)
            assert meta["models"]["ncm"]["depth"] == int(case[:2])
            assert meta["models"]["ncm"]["final_pass"] == (
                "twice" if "twice" in case else "mean" if case.startswith("10") else "plain")
            strength = {"plain": None, "split": 0., "half": .5, "coupled": 1.}[case.split("-")[-1]]
            assert meta["models"]["ncm"]["strength"] == strength
            assert meta["models"]["ar"]["dtype"] == mode
            assert read(path/"ar.json") == winner["rows"] and read(path/"ar_timings.json") == winner["times"]
            groups[case] = rows = read(path/"ncm_scored.json")
            if case.endswith(("plain", "split")):
                assert read(path/"ncm.json") == read(root/"worker0"/path.name/"ncm.json")
            summary = read(path/"summary.json")
            ncm, ar = summary["ncm"], summary["ar"]
            print(case, "PPL, repeats %, distinct-3 %, words/s, speed vs AR, AR PPL",
                  [round(x, 4) for x in (ncm["gen_ppl"], ncm["adjacent_repeat_fraction"]*100,
                   distinct(rows)*100, ncm["words_per_second"], ncm["words_per_second"]/ar["words_per_second"],
                   ar["gen_ppl"])])
    audit_repeats(root)
    if not pilot:
        weights = np.random.default_rng(20261220).multinomial(24, [1/24]*24, 10000)
        def comparison(a, b):
            result = paired_metrics(a, b, weights)
            def repeat_draws(rows):
                data = summarize(rows)[1].reshape(24, 16, 3).sum(1)
                pairs, spaces, _ = (weights @ data).T
                return 100*spaces/pairs
            result["space_change_pp_95"] = np.quantile(
                repeat_draws(b)-repeat_draws(a), [.025, .975]).tolist()
            return result

        paired = {}
        control, conditioned = generations
        for case in ("12-coupled", "12-half", "10-coupled", "10-twice-coupled"):
            split = case.rsplit("-", 1)[0] + "-split"
            paired[case] = {"vs_independent": comparison(control[case], conditioned[case]),
                            "vs_split": comparison(control[split], conditioned[case]),
                            "vs_plain": comparison(conditioned["12-plain"], conditioned[case])}
        # Same seeds, different draw order from plain NCM. Check the earlier
        # two-pass result against the split sampler as well.
        paired["10-twice-split"] = {
            "vs_plain": comparison(conditioned["12-plain"], conditioned["10-twice-split"]),
            "vs_split": comparison(conditioned["12-split"], conditioned["10-twice-split"])}
        print("Paired intervals", paired)
        ts.save(root/"paired.json", paired)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        analyze(Path(sys.argv[1]))
