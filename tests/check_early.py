"""Check the early-only sampler, then optionally pool the two private T4 outputs."""
import sys
from pathlib import Path

import numpy as np
import torch

from check_tinystories import audit, ts
from analyze_refinement import check_trials, distinct, read
from analyze_repeats import summarize
from coupling import CHECKPOINT_SHA256, EARLY_CASES, early_seeds, load_conditioned, prepare_case


@torch.inference_mode()
def check():
    torch.set_num_threads(4)
    components = ts.load_hierarchy("cpu", .5, 1.)
    sample, model, codec, bpe, info = components
    net = load_conditioned(model, codec)
    assert not net.training and all(torch.isfinite(p).all() for p in net.parameters())
    assert early_seeds(0) + early_seeds(1) == list(range(4000, 4128))
    assert len(set(EARLY_CASES)) == 9
    widths, outputs, states = [], {}, {}
    hook = net.register_forward_pre_hook(lambda _, args: widths.append(args[0].size(1)))
    for depth, mode in EARLY_CASES:
        widths.clear()
        generate, meta = prepare_case(*components, net, depth, mode)
        torch.manual_seed(4000)
        result = generate(2)
        assert result.shape == (2, 128)
        label = mode.split("-")[-1]
        expected = {"early": [8, 16], "plain": [], "split": []}.get(label, [8, 16, 24, 32, 40, 52])
        assert widths == expected
        assert [model.levels[i-1] for i in meta["corrected_levels"]] == expected
        assert meta["final_pass"] == ("twice" if depth == 10 else "plain")
        if label != "plain":
            assert torch.equal(states.setdefault(depth, torch.get_rng_state()), torch.get_rng_state())
        outputs[depth, label] = result
    hook.remove()
    for depth in (10, 12):
        assert not torch.equal(outputs[depth, "early"], outputs[depth, "split"])
        assert not torch.equal(outputs[depth, "early"], outputs[depth, "half"])
    model.pair_sampler = None
    torch.manual_seed(4000)
    assert torch.equal(outputs[12, "plain"], codec.decoder(sample(2, 12)).argmax(-1))
    print("All nine cases passed. Checkpoint, correction widths, RNG alignment and NCM replay verified.")


def review_sample(root, rows):
    """Shuffle three systems and keep the key separate until the stories are rated."""
    rng = np.random.default_rng(91827)
    trials = []
    for name in ("12-plain", "10-twice-early", "GPT-Neo"):
        for worker in (0, 1):
            for batch in rng.choice(64, 6, replace=False):
                row = rows[name][(64*worker + batch)*16 + rng.integers(16)]
                trials.append((name, row))
    rng.shuffle(trials)
    ts.save(root/"blind.json", [dict(id=i, text=r["text"]) for i, (_, r) in enumerate(trials)])
    ts.save(root/"key.json", [dict(id=i, model=name, seed=r["seed"], index=r["index"])
                              for i, (name, r) in enumerate(trials)])


def analyze(root):
    cases = [f"{d}-{mode}" for d, mode in EARLY_CASES]
    rows = {name: [] for name in [*cases, "GPT-Neo"]}
    timings = {name: [] for name in rows}
    for i in (0, 1):
        worker = root/f"worker{i}"
        seeds = early_seeds(i)
        precision, ar = check_trials(worker, seeds)
        for case in cases:
            path = worker/("amp-" + case)
            audit(path)
            meta = read(path/"manifest.json")
            cfg = meta["models"]["ncm"]
            assert meta["worker"] == i and "T4" in meta["hardware"] and meta["seeds"] == seeds
            assert meta["batch"] == meta["samples_per_seed"] == 16 and meta["revisions"] == ts.REVISIONS
            assert cfg["checkpoint_sha256"] == CHECKPOINT_SHA256 and cfg["conditioned"]
            assert cfg["depth"] == int(case[:2])
            assert cfg["final_pass"] == ("twice" if case.startswith("10") else "plain")
            label = case.split("-")[-1]
            assert cfg["strength"] == {"plain": None, "split": 0., "early": .5,
                                        "half": .5, "coupled": 1.}[label]
            assert cfg["corrected_levels"] == {"plain": [], "split": [], "early": [2, 3]}.get(
                label, [2, 3, 4, 5, 6, 7])
            assert meta["models"]["ar"]["dtype"] == precision
            assert read(path/"ar.json") == ar["rows"] and read(path/"ar_timings.json") == ar["times"]
            rows[case].extend(read(path/"ncm_scored.json"))
            timings[case].extend(read(path/"ncm_timings.json"))
        rows["GPT-Neo"].extend(read(worker/"amp-12-plain/ar_scored.json"))
        timings["GPT-Neo"].extend(ar["times"])

    review_sample(root, rows)
    pool(root, rows, timings, ("12-plain", "12-split", "12-half", "12-early", "10-twice-split",
                               "10-twice-half", "10-twice-coupled", "GPT-Neo"))


def pool(root, rows, timings, bases):
    """Pool 64 disjoint seed batches per GPU, preserving within-seed comparisons."""
    rng = np.random.default_rng(20261220)
    # Keep GPU load and batches intact. Split variants share the same draws.
    def resample():
        return np.hstack([rng.multinomial(64, [1/64]*64, 10000) for _ in range(2)])

    stats, draws = {}, {}
    weights = resample()
    for name, group in rows.items():
        assert len(group) == 2048
        counts, data = summarize(group)
        stats[name] = dict(ts.summarize(group, timings[name]), repeats=counts, distinct3=distinct(group))
        totals = np.array([[r["nll"], r["scored_tokens"], r["words"]] for r in group])
        batches = np.column_stack([np.column_stack([totals, data[:, :2]]).reshape(-1, 16, 5).sum(1),
                                   [t["seconds"] for t in timings[name]]])
        nll, tokens, words, pairs, repeats, seconds = ((resample() if name == "GPT-Neo" else weights)
                                                       @ batches).T
        draws[name] = np.exp(nll/tokens), 100*repeats/pairs, words/seconds

    def interval(x):
        return np.quantile(x, [.025, .975]).tolist()

    for name in rows:
        if name == "GPT-Neo":
            continue
        s = stats[name]
        ppl, repeats, speed = draws[name]
        s["speed_vs_gpt"] = s["words_per_second"]/stats["GPT-Neo"]["words_per_second"]
        s["speed_vs_gpt_95"] = interval(speed / draws["GPT-Neo"][2])
        s["comparisons"] = {}
        for base in bases:
            if base != name:
                p, r, v = draws[base]
                s["comparisons"][base] = dict(ppl_ratio_95=interval(ppl/p),
                                               repeat_change_pp_95=interval(repeats-r),
                                               speed_ratio_95=interval(speed/v))
    ts.save(root/"pooled.json", stats)
    for name, s in stats.items():
        print(name, "PPL, space repeats %, distinct-3 %, words/s, vs GPT",
              np.round([s["gen_ppl"], s["repeats"]["space_pct"], 100*s["distinct3"],
                        s["words_per_second"], s.get("speed_vs_gpt", 1.)], 4))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        analyze(Path(sys.argv[1]))
