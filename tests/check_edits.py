"""Check the parallel editor before training, or audit its two worker archives."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

from check_tinystories import audit, ts
from analyze_refinement import check_trials, distinct, read
from analyze_repeats import summarize
from edits import CASES, CHECKPOINT_SHA256, DELETE, INSERT, KEEP, REPLACE, Editor, apply_edits, corrupt


def check():
    torch.set_num_threads(4)
    torch.manual_seed(29)
    net = Editor(0, 1)
    table = torch.arange(8192)
    table[2:20] += 1
    clean = torch.randint(2, 200, (64, 128))
    for targeted in (False, True):
        rng = torch.Generator().manual_seed(9)
        batch = corrupt(clean, 1, table, targeted, rng)
        noisy, actions, words = batch
        assert actions.dtype == torch.long and torch.equal(actions.eq(-100), noisy.eq(1))
        assert set(actions.unique().tolist()) == {-100, KEEP, REPLACE, DELETE, INSERT}
        recovered = apply_edits(noisy, actions, words, 1)
        # Extra tokens at the input cap can push the last few source words out.
        valid = recovered.ne(1)
        assert torch.equal(recovered[valid], clean[valid])
        assert valid.float().mean() > .96
    loss = net.loss(*(x[:4] for x in batch))
    loss.backward()
    assert torch.isfinite(loss) and net.action.weight.grad.norm() > 0
    assert net.head[0].weight.grad.norm() > 0 and net.token.weight.grad.norm() > 0
    net.eval()
    with torch.inference_mode():
        ids = clean[:2].clone()
        ids[:, 6] = 0
        assert torch.equal(net.edit(ids, 1.)[0], ids)
        assert torch.isfinite(net.loss(ids, torch.zeros_like(ids), ids))
        net.action.weight.zero_()
        net.action.bias.zero_()
        net.action.bias[DELETE] = 30
        result, actions = net.edit(ids, .60)
        assert (actions[:, :6] == DELETE).all() and (actions[:, 6:] == KEEP).all()
        assert (result[:, 0] == 0).all()
        assert (net.edit(clean[:2], .60)[1].ne(KEEP).sum(1) == 12).all()
    print("Alignment, all four operations, gradients, EOS, edit cap and identity passed.",
          sum(p.numel() for p in net.parameters()), "parameters")


def review_sample(root):
    """Show each distinct version of 24 matched excerpts once, without model labels."""
    rng = np.random.default_rng(20261221)
    rows = {name: read(root/f"worker{i}/amp-10-twice-early{suffix}/ncm.json")
            for name, i, suffix in (("draft", 0, ""), ("random", 0, "-edit"), ("targeted", 1, "-edit"))}
    blind, key = [], []
    for batch in rng.choice(128, 24, replace=False):
        index = int(batch * 16 + rng.integers(16))
        versions = {}
        for name, group in rows.items():
            row = group[index]
            assert (row["seed"], row["index"]) == (5100 + batch, index % 16)
            versions.setdefault(row["text"], []).append(name)
        texts = list(versions)
        rng.shuffle(texts)
        for text in texts:
            blind.append(dict(id=len(blind), text=text))
            key.append(dict(id=len(key), seed=row["seed"], index=row["index"], models=versions[text]))
    ts.save(root/"blind.json", blind)
    ts.save(root/"key.json", key)


def analyze(root):
    histories = [read(root/f"worker{i}/history.json") for i in (0, 1)]
    for key in ("order_sha256", "dev_starts", "train_size", "requested_steps", "batch"):
        assert histories[0][key] == histories[1][key]
    pilot = histories[0]["requested_steps"] == 12
    seeds = list(range(5000, 5002) if pilot else range(5100, 5228))
    rng = np.random.default_rng(20261220)
    # Every editor sees the same draft for each seed. GPT-Neo draws are independent.
    n = len(seeds)
    weights, ar_weights = rng.multinomial(n, [1/n]*n, (2, 10000))
    stats, draws, controls = {}, {}, {}

    def record(name, rows, times, weights):
        counts, repeats = summarize(rows)
        summary = dict(ts.summarize(rows, times), repeats=counts, distinct3=distinct(rows))
        stats[name] = summary
        assert len(rows) == 16*n and len(times) == n and all(t["seconds"] > 0 for t in times)
        totals = np.array([[r["nll"], r["scored_tokens"], r["words"]] for r in rows])
        batches = np.column_stack([totals, repeats[:, :2]]).reshape(n, 16, 5).sum(1)
        values = np.column_stack([batches, [t["seconds"] for t in times]])
        nll, tokens, words, pairs, repeated, seconds = (weights @ values).T
        draws[name] = np.exp(nll/tokens), 100*repeated/pairs, words/seconds
        return summary

    def compare(name, base):
        p, r, v = draws[name]
        bp, br, bv = draws[base]
        stats[name].setdefault("comparisons", {})[base] = {
            k: np.quantile(a, [.025, .975]).tolist() for k, a in
            (("ppl_ratio_95", p/bp), ("repeat_change_pp_95", r-br), ("speed_ratio_95", v/bv))}

    for i, history in enumerate(histories):
        worker = root/f"worker{i}"
        assert history["worker"] == i and history["targeted"] == bool(i)
        assert history["trainable"] == 23442948 and history["batch"] == 192
        assert len(set(history["dev_starts"])) == 512
        assert history["requested_steps"] == (12 if pilot else 6*(history["train_size"]//192))
        events = history["evaluations"]
        assert events[0]["step"] == 1 and 10 < events[-1]["step"] <= history["requested_steps"]
        assert all(math.isfinite(e["dev_ce"]) and math.isfinite(e["train_ce"])
                   and 0 <= e["clean_edit_rate"] <= 1 for e in events)
        best = min(events, key=lambda e: e["dev_ce"])
        assert best["step"] == history["best_step"] and best["dev_ce"] < events[0]["dev_ce"]
        assert (worker/"best.pt").is_file()
        print(worker.name, "best checkpoint", best)
        precision, ar = check_trials(worker, seeds)
        prefix = worker.name + "/"
        gpt = prefix + "GPT-Neo"
        record(gpt, read(worker/"amp-12-plain/ar_scored.json"), ar["times"], ar_weights)
        for depth, mode in CASES:
            case = f"{depth}-{mode}"
            name = prefix + case
            path = worker/("amp-" + case)
            audit(path)
            manifest = read(path/"manifest.json")
            cfg = manifest["models"]["ncm"]
            assert manifest["worker"] == i and "T4" in manifest["hardware"] and manifest["seeds"] == seeds
            assert manifest["batch"] == manifest["samples_per_seed"] == 16
            assert manifest["revisions"] == ts.REVISIONS and manifest["models"]["ar"]["dtype"] == precision
            assert read(path/"ar.json") == ar["rows"] and read(path/"ar_timings.json") == ar["times"]
            assert cfg["depth"] == depth and cfg["checkpoint_sha256"] == CHECKPOINT_SHA256
            assert cfg["final_pass"] == {9: "mean", 10: "twice", 12: "plain"}[depth]
            assert cfg["strength"] == (None if depth == 12 else .5 if "early" in mode else 1.)
            assert cfg["corrected_levels"] == ([] if depth == 12 else [2, 3] if "early" in mode else list(range(2, 8)))
            assert cfg["targeted"] == bool(i) and cfg["editor_step"] == best["step"]
            threshold = .85 if mode.endswith("-strict") else .60 if mode.endswith("-edit") else None
            assert cfg["editor_threshold"] == threshold
            rows = read(path/"ncm_scored.json")
            texts = [r["text"] for r in rows]
            s = record(name, rows, read(path/"ncm_timings.json"), weights)
            s["speed_vs_gpt"] = s["words_per_second"]/stats[gpt]["words_per_second"]
            if threshold is None:
                assert controls.setdefault(case, texts) == texts, "Unmatched drafts"
            else:
                base = case.rsplit("-", 1)[0]
                s["changed_passages"] = sum(a != b for a, b in zip(texts, controls[base], strict=True))
                if not pilot:
                    compare(name, prefix + base)
                    if i:
                        compare(name, "worker0/" + case)
            if not pilot:
                compare(name, gpt)
                if depth != 12:
                    compare(name, prefix + "12-plain")
            print(name, "PPL, space repeats %, distinct-3 %, speed vs GPT, changed",
                  np.round([s["gen_ppl"], s["repeats"]["space_pct"], 100*s["distinct3"], s["speed_vs_gpt"]], 4),
                  s.get("changed_passages", 0))
    ts.save(root/"editor_audit.json", stats)
    if not pilot:
        review_sample(root)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        analyze(Path(sys.argv[1]))
