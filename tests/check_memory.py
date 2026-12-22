"""Exercise the real TinyStories checkpoints on CPU, or audit both T4 workers."""
import copy
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from check_tinystories import audit, ts
from analyze_refinement import distinct, read
from analyze_repeats import summarize as repeats
from check_diversity import length_check
from check_sncm import blind_review, collect, summarize
from verify_edits import CHECKPOINT_SHA256, EDITOR_SHA256
import memory as m
import roles


def check():
    torch.set_num_threads(4)
    torch.manual_seed(1029)
    parts = ts.load_hierarchy("cpu", .5, 1.)
    _, model, codec, bpe, _ = parts
    model.requires_grad_(False)
    codec.requires_grad_(False)
    targets = roles.RoleTargets(bpe, "cpu")
    scenes, (start, end) = roles.transfers(bpe)
    assert len(set(roles.TEST)) == 64
    held = set(map(tuple, scenes[..., start:end+2].reshape(-1, 7).tolist()))
    assert len(held) == 512 and not held.intersection(map(tuple, targets.events[:, :7].tolist()))
    for row in targets.events.tolist():
        first, last = (roles.NAMES[k-1] for k in row[7:])
        text = bpe.decode(row[:7])
        assert text.startswith((f" {first} gave the ", f" {last} got the "))
        assert text.endswith(f" to {last}." if " gave " in text else f" from {first}.")
    rows = scenes[0].flatten(0, 1)
    tokens, mentions, transfers = targets.batch(rows, np.random.default_rng(253), 2)
    assert torch.equal(tokens[:6], rows[:6])
    assert torch.equal(mentions, targets.names[rows[:6, [start, end]]])
    assert torch.all(transfers[:, 0] != transfers[:, 1])
    # A pure first-name-position representation must fail on reversed word order.
    surface = torch.eye(2)[torch.tensor([[0, 1], [0, 1], [1, 0], [1, 0]])][None]
    assert roles.retrieval(surface)["same_order"]["accuracy"] == 1
    assert roles.retrieval(surface)["opposite_order"]["accuracy"] == 0
    assert roles.retrieval(torch.zeros_like(surface))["opposite_order"]["accuracy"] == .5
    assert roles.retrieval(surface[:, :1].expand_as(surface))["opposite_order"]["accuracy"] == 1
    inputs = m.observations(model, codec, bpe.eos_token_id, tokens)
    net = m.StoryMemory(model, codec)
    nets = {"reset": net, "carry": copy.deepcopy(net)}
    params = [p for network in nets.values() for p in network.parameters()]
    opt = torch.optim.AdamW(params, lr=.001)
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        results = [m.losses(network, inputs, mentions, transfers, arm == "carry")
                   for arm, network in nets.items()]
        assert all(torch.isfinite(t).all() for t in results)
        if not step:
            assert torch.equal(results[0][:, 0], results[1][:, 0])
            assert torch.equal(results[0][0], results[1][0])
        sum(values.mean() for values in results).backward()
        for network in nets.values():
            for p in (network.readout[-1].weight, network.slots, network.names.weight):
                assert 0 < p.grad.norm() < float("inf")
        opt.step()
    assert all(p.grad is None for p in [*model.parameters(), *codec.parameters()])
    logits, codes = inputs[0]
    even = codes[:, ::2]
    with torch.no_grad():
        # A change to another passage cannot influence this passage. A change
        # to its own previous slots must have a path into later code scores.
        delta, state = net(logits, even, None)
        other = state.clone()
        other[1:] += 1.
        assert torch.equal(net(logits, even, state)[0][0], net(logits, even, other)[0][0])
        assert not torch.equal(net(logits, even, state)[0], delta)
    print("Role labels, leakage, slot isolation and gradient checks passed", flush=True)
    for network in nets.values():
        network.eval()
    coupler = m.load_conditioned(model, codec)
    editor = m.load_editor(ts.ROOT/"results/tinystories/edits-v2", bpe, "cpu")
    fold = m.replay.duplicate_filter(bpe, "cpu")
    assert m.seeds(0)+m.seeds(1) == list(range(21000, 21128))
    with torch.inference_mode():
        starts, valid = m.validation_records(bpe, 0)
        with patch.object(m, "validation_records", return_value=(starts[:4], valid[:4])):
            natural = m.natural_probe(parts, nets, targets, 0)
        for pred in natural["predicted"].values():
            metrics = mention_metrics(natural["gold"], pred)
            assert metrics["both_present"] == metrics["present"][1]
        labels = [[1, 2], [1, 0], [0, 0]]
        scores = mention_metrics(labels, np.repeat(np.array(labels)[:, None], 4, 1))
        assert scores["correct_present"] == [[2, 1]]*4 and scores["both_correct"] == [1]*4
        assert scores["false_positive"] == [[0, 0]]*4
        for _, mode in m.CASES:
            eager, fixed, refresh, cfg = m.recipe(parts, coupler, editor, fold, nets, mode, 1)
            assert cfg["temperatures"][:4] == ([1.]*4 if mode.endswith("-warm") else [1., 1., .6, .65])
            assert ("memory" in cfg) == (mode.partition("-")[0] in m.ARMS)
            torch.manual_seed(160101)
            expected = eager(1)
            rng = torch.get_rng_state()
            if mode == m.DIRECT:
                control = rng
            assert torch.equal(rng, control)
            torch.manual_seed(160101)
            refresh()
            assert torch.equal(expected, fixed(1))
            assert expected.shape == (1, 128)
            print("CPU replay passed", mode, flush=True)
        report = m.probe(parts, coupler, editor, fold, nets, targets, 1)
        assert set(report["completion"]) == {m.DIRECT, *m.ARMS}
        for arm in m.ARMS:
            assert np.shape(report["readout"][arm]["forced_choice"]) == (4, 4)
        print("Matched role completion passed", flush=True)


def mention_metrics(gold, guesses):
    gold = np.asarray(gold)[:, None, :]
    pred = np.asarray(guesses)
    assert pred.shape == (len(gold), 4, 2)
    assert 0 <= pred.min() <= pred.max() <= len(roles.NAMES)
    both = gold[:, 0, 1] != 0
    return dict(present=(gold != 0).sum(0)[0].tolist(),
                correct_present=((gold != 0) & (gold == pred)).sum(0).tolist(),
                false_positive=((gold == 0) & (pred != 0)).sum(0).tolist(),
                both_present=int(both.sum()),
                both_correct=(gold[both] == pred[both]).all(-1).sum(0).tolist())


def check_worker(folder, worker, model, codec, bpe, targets):
    h = read(folder/"history.json")
    assert h["worker"] == worker and h["arms"] == list(m.ARMS)
    assert h["batch"] == m.BATCH and h["requested_steps"] == m.STEPS
    assert h["widths"] == list(m.WIDTHS) and len(set(h["dev_starts"])) == 512
    initial = np.array(h["initial"])
    assert np.isfinite(initial).all() and initial.shape == (2, 4, 3)
    np.testing.assert_allclose(initial[0, :, 0], initial[1, :, 0], atol=1e-5)
    events = h["evaluations"]
    assert events[0]["step"] == 1 and events[-1]["step"] <= m.STEPS
    assert all(x["step"] < y["step"] for x, y in zip(events, events[1:]))
    scores = np.asarray([event["dev"] for event in events])
    assert scores.shape == (len(events), 2, 4, 3) and np.isfinite(scores).all()
    best = scores[:, :, :, 0].mean((1, 2)).argmin()
    assert events[best]["step"] == h["best_step"]
    net = m.StoryMemory(model, codec)
    assert sum(p.numel() for p in net.parameters()) == h["trainable_per_arm"]
    weights = torch.load(folder/"best.pt", map_location="cpu", weights_only=True)
    assert set(weights) == set(m.ARMS)
    for arm in m.ARMS:
        net.load_state_dict(weights[arm], strict=True)
        assert net.readout[-1].weight.count_nonzero() and all(torch.isfinite(p).all() for p in net.parameters())
    probe = read(folder/"roles.json")
    assert probe["scenes"] == len(roles.TEST) and probe["forms"] == list(roles.FORMS)
    assert set(probe["completion"]) == {m.DIRECT, *m.ARMS}
    for item in probe["completion"].values():
        exact, accepted, reverse = (np.array(item[k]) for k in ("exact", "equivalent", "reversed"))
        assert (exact >= 0).all() and (exact <= accepted).all() and (reverse >= 0).all()
        assert (accepted+reverse <= 2*probe["scenes"]).all()
        assert len(item["recovered_by_scene"]) == probe["scenes"]
        assert sum(item["recovered_by_scene"]) == accepted.sum()
    mentions = read(folder/"mentions.json")
    starts, ids = m.validation_records(bpe, worker)
    assert mentions["starts"] == starts.tolist() and mentions["widths"] == list(m.WIDTHS)
    assert mentions["gold"] == targets.mentions(torch.from_numpy(ids)).tolist()
    metrics = {}
    for arm in m.ARMS:
        for key in ("exact_both", "forced_choice"):
            values = np.asarray(probe["readout"][arm][key])
            assert values.shape == (4, 4) and 0 <= values.min() <= values.max() <= 2*probe["scenes"]
        metrics[arm] = mention_metrics(mentions["gold"], mentions["predicted"][arm])
    return h, dict(steps=events[-1]["step"], best_step=h["best_step"], mentions=metrics,
                   roles=probe, generation={})


def check_case(path, depth, mode, cfg):
    temperatures = list(ts.level_temperatures(cfg["levels"], .5, 1.).values())
    count = 4 if mode.endswith("-warm") else 2
    temperatures[:count] = [1.]*count
    audit(path, expected_temperatures=temperatures)
    assert depth == 8 and cfg["cuda_graph"] and cfg["duplicate_filter"]
    assert cfg["checkpoint_sha256"] == CHECKPOINT_SHA256 and cfg["editor_sha256"] == EDITOR_SHA256
    assert cfg["corrected_levels"] == [2, 3] and cfg["strength"] == .5
    assert cfg["edit_passes"] == 2 and cfg["editor_threshold"] == .6 and cfg["final_pass"] == "plain"
    arm = mode.split("-")[0]
    if arm in m.ARMS:
        assert cfg["memory"] == arm and cfg["memory_widths"] == list(m.WIDTHS)
        assert cfg["memory_strength"] == (1. if mode.endswith("-full") else .5)
        assert cfg["memory_parameters"] == read(path.parent/"history.json")["trainable_per_arm"]
    else:
        assert "memory" not in cfg


def analyze(root):
    torch.set_num_threads(4)
    _, model, codec, bpe, _ = ts.load_hierarchy("cpu", .5, 1.)
    targets = roles.RoleTargets(bpe, "cpu")
    history, reports = zip(*(check_worker(root/f"worker{w}", w, model, codec, bpe, targets)
                             for w in (0, 1)))
    assert history[0]["dev_starts"] == history[1]["dev_starts"]
    assert history[0]["starts_sha256"] != history[1]["starts_sha256"]
    assert reports[0]["roles"]["completion"][m.DIRECT] == reports[1]["roles"]["completion"][m.DIRECT]
    rows, times, latency = collect(root, m.CASES, m.seeds, check_case)
    for w, report in enumerate(reports):
        for name, group in rows.items():
            shard = group[1024*w:1024*(w+1)]
            result = ts.summarize(shard, times[name][64*w:64*(w+1)])
            result.update(distinct3=distinct(shard), repeats=repeats(shard)[0])
            report["generation"][name] = result
            print(w, name, result["gen_ppl"], result["distinct3"], result["words_per_second"])
    ts.save(root/"replicates.json", reports)
    direct = "8-"+m.DIRECT
    summarize(root, rows, times, latency, (direct, "8-reset", "8-direct-warm", "8-reset-warm",
                                           "8-reset-full", "GPT-Neo"))
    length_check(root, rows)
    blind_review(root, rows, models=(direct, "8-reset", "8-carry"), seed=91052, matched=True)
    blind_review(root/"systems", rows, models=("8-carry", "GPT-Neo"), seed=91053)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        analyze(Path(sys.argv[1]))
