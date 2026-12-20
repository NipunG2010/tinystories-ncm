"""Audit both T4 workers and pool passage scores across their disjoint seeds."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

from check_tinystories import audit, ts
from refinement import refine


@torch.inference_mode()
def replay():
    """Check that the separate final passes preserve the official trajectory."""
    torch.set_num_threads(4)
    sample, model, codec, bpe, _ = ts.load_hierarchy("cpu", .5, 1.)
    torch.manual_seed(4242)
    trajectory = sample(2, 12, True)
    torch.manual_seed(4242)
    z = sample(2, 10)
    torch.testing.assert_close(z, trajectory[:, 9], rtol=0, atol=0)
    for i in (10, 11):
        z = refine(model, codec, bpe.eos_token_id, z, i, "sample")
        torch.testing.assert_close(z, trajectory[:, i], rtol=0, atol=0)
    draft = trajectory[:, 9].clone()
    for mode in ("mean", "greedy"):
        z = refine(model, codec, bpe.eos_token_id, draft, 11, mode)
        assert z.shape == draft.shape and torch.isfinite(z).all()
        assert torch.equal(draft, trajectory[:, 9])
    # This seed triggers overflow if the first learned upsampler runs in FP16.
    torch.manual_seed(12345)
    with torch.autocast("cpu", dtype=torch.float16):
        z = sample(2, 12)
        assert torch.isfinite(codec.decoder(z)).all()
    print("CPU replay matched both final levels")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def distinct(rows):
    triples = []
    for row in rows:
        words = re.findall(r"[a-z]+(?:'[a-z]+)?", row["text"].lower())
        assert len(words) == row["words"]
        assert sum(x == y for x, y in zip(words, words[1:])) == row["adjacent_repeats"]
        triples.extend(zip(words, words[1:], words[2:]))
    return len(set(triples)) / len(triples)


def ppl_draws(rows, weights):
    batches = np.array([[r["nll"], r["scored_tokens"]] for r in rows]).reshape(24, 16, 2).sum(1)
    nll, tokens = (weights @ batches).T
    return np.exp(nll / tokens)


def paired_metrics(control, learned, weights):
    """Compare aligned generation runs by resampling 24 whole seed batches."""
    assert [(r["seed"], r["index"]) for r in control] == [(r["seed"], r["index"]) for r in learned]

    def repeats(rows):
        counts = np.array([[r["adjacent_repeats"], max(0, r["words"]-1)] for r in rows])
        num, den = (weights @ counts.reshape(24, 16, 2).sum(1)).T
        return 100 * num / den

    def interval(draws):
        return np.quantile(draws, [.025, .975]).tolist()

    return dict(identical=sum(a["text"] == b["text"] for a, b in zip(control, learned)),
                ppl_ratio_95=interval(ppl_draws(learned, weights) / ppl_draws(control, weights)),
                repeat_change_pp_95=interval(repeats(learned) - repeats(control)))


def check_diagnostics(workers):
    errors = []
    for i, worker in enumerate(workers):
        diag = read(worker / "diagnostic.json")
        assert diag["positions"] == 128 and len(diag["errors"]) == len(set(diag["starts"])) == 192
        for k, v in diag["error_fraction"].items():
            assert v == sum(r[k] for r in diag["errors"]) / (192 * 128)
        errors.extend(diag["errors"])
    print("Position mismatch fractions")
    for key in errors[0]:
        print(key, sum(row[key] for row in errors) / (len(errors) * 128))


def check_trials(worker, seeds):
    trials = read(worker / "ar_trials.json")
    assert set(trials) == {"fp32", "amp", "fp16"}
    for mode, trial in trials.items():
        rows, times = trial["rows"], trial["times"]
        assert [(r["seed"], r["index"]) for r in rows] == [(s, j) for s in seeds for j in range(16)]
        assert [(t["seed"], t["offset"], t["count"]) for t in times] == [(s, 0, 16) for s in seeds]
        assert all(t["seconds"] > 0 for t in times)
        words = sum(len(ts.words_in(row["text"])) for row in rows)
        assert trial["words_per_second"] == words / sum(t["seconds"] for t in times)
        print(worker.name, mode, round(trial["words_per_second"], 2), "words/s")
    mode = max(trials, key=lambda m: trials[m]["words_per_second"])
    return mode, trials[mode]


def analyze(root):
    workers = [root / f"worker{i}" for i in range(2)]
    names = sorted(p.name for p in workers[0].iterdir() if p.is_dir())
    confirm = (workers[0] / "ar_trials.json").exists()
    start = 100 if confirm else 60
    seeds = [list(range(start+12*i, start+12*i+12)) for i in range(2)]
    if confirm:
        assert set(names) == {"amp-12-plain", "amp-10-mean", "amp-9-mean", "amp-10-twice", "amp-9-twice"}
        winners = [check_trials(w, seeds[i]) for i, w in enumerate(workers)]
    else:
        check_diagnostics(workers)
        assert set(names) == {"fp32-10-plain", "fp32-12-plain", "amp-10-plain", "amp-12-plain",
                              "amp-9-mean", "amp-10-mean", "amp-11-mean", "amp-11-greedy"}
    assert names == sorted(p.name for p in workers[1].iterdir() if p.is_dir())
    print("System / GPT-2 PPL / adjacent % / distinct-3 % / words per second / speed on each GPU / unscored")
    controls = {}
    # Shared batch indices only within the NCM family. Stratify by GPU.
    rng = np.random.default_rng(20261218)
    weights = np.hstack([rng.multinomial(12, [1/12]*12, 10000) for _ in workers])
    draws = {}
    for name in names:
        rows, times, speeds = [], [], []
        precision = name.split("-")[0]
        for i, worker in enumerate(workers):
            path = worker / name
            audit(path)
            meta = read(path / "manifest.json")
            model = meta["models"]["ncm"]
            assert name == f"{precision}-{model['depth']}-{model['final_pass'] or 'plain'}"
            assert meta["seeds"] == seeds[i]
            assert meta["worker"] == i and meta["dtype"] == precision and meta["ar_first"] == (i == 0)
            assert meta["batch"] == meta["samples_per_seed"] == 16
            ar = read(path / "ar_scored.json"), read(path / "ar_timings.json")
            if confirm:
                mode, fastest = winners[i]
                assert meta["models"]["ar"]["dtype"] == mode
                assert ar[1] == fastest["times"] and read(path / "ar.json") == fastest["rows"]
            if precision not in controls:
                controls[precision] = {}
            if i in controls[precision]:
                assert controls[precision][i] == ar
            controls[precision][i] = ar
            rows.extend(read(path / "ncm_scored.json"))
            times.extend(read(path / "ncm_timings.json"))
            speeds.append(read(path / "comparison.json")["words_per_second"]["ncm_over_ar"])
        show(name, rows, times, speeds)
        draws[name] = ppl_draws(rows, weights)
    for precision, runs in controls.items():
        label = "fastest" if confirm else precision
        show("GPT-Neo " + label, runs[0][0] + runs[1][0], runs[0][1] + runs[1][1], [1., 1.])
    for name, values in draws.items():
        if name.startswith("amp-"):
            ratio = values / draws["amp-12-plain"]
            print(name, "95% PPL", np.quantile(values, [.025, .975]).round(4),
                  "ratio vs sampled 12", np.quantile(ratio, [.025, .975]).round(4))


def show(name, rows, timings, speeds):
    s = ts.summarize(rows, timings)
    assert len(rows) == 384
    # Keep whitespace-only generations in the timing and sample count.
    assert all(r["nll"] == 0 for r in rows if not r["scored_tokens"])
    assert all(r["scored_tokens"] == 0 for r in rows if not r["text"].strip())
    print(name, *np.round([s["gen_ppl"], 100*s["adjacent_repeat_fraction"],
                           100*distinct(rows), s["words_per_second"], *speeds], 4), s["unscored"])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        replay()
    else:
        analyze(Path(sys.argv[1]))
