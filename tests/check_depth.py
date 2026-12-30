"""Check the depth protocol or audit the extracted workers before reporting."""
import json
from pathlib import Path
import re
import sys

import numpy as np

from check_tinystories import ts
import depth as d
from analyze_repeats import WORD
from verify_edits import CHECKPOINT_SHA256, EDITOR_SHA256


def read(path):
    return json.loads(path.read_bytes())


def verify_settings(case, cfg):
    depth, mode = case
    assert cfg["depth"] == depth and cfg["final_pass"] == "plain"
    assert cfg["levels"] == [1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108, 128]
    assert (cfg["generator_parameters"], cfg["codec_parameters"]) == (88605707, 36434816)
    if mode == d.ORIGINAL:
        assert depth == 12 and cfg["temperatures"] == [1.]*11
        assert not cfg["conditioned"] and not cfg["edit_passes"] and not cfg.get("duplicate_filter")
        assert cfg["editor_sha256"] is cfg["checkpoint_sha256"] is None
    else:
        assert cfg["checkpoint_sha256"] == CHECKPOINT_SHA256 and cfg["editor_sha256"] == EDITOR_SHA256
        assert cfg["conditioned"] and cfg["strength"] == .5 and cfg["corrected_levels"] == [2, 3]
        assert cfg["edit_passes"] == 2 and cfg["editor_threshold"] == .6 and cfg["duplicate_filter"]
        temps = list(ts.level_temperatures(cfg["levels"], .5, 1.).values())
        prefix = d.replay.OVERRIDES.get(mode, [.8, .85] if mode == "graph-direct-hot-fold" else [])
        temps[:len(prefix)] = prefix
        np.testing.assert_allclose(cfg["temperatures"], temps, rtol=0, atol=1e-12)


def repeat_runs(text):
    """Exploratory counts of isolated pairs and pairs inside longer runs."""
    text = text.lower()
    words = list(WORD.finditer(text))
    isolated = longer = run = 0
    for left, right in zip(words, words[1:]):
        if left.group() == right.group() and re.fullmatch(r"[ \t]+", text[left.end():right.start()]):
            run += 1
        else:
            isolated += run == 1
            longer += run if run > 1 else 0
            run = 0
    return isolated + (run == 1), longer + (run if run > 1 else 0)


def collect(root, stage, configs, frontier, *, systems=False):
    latency = stage == "latency"
    size = 1 if latency else d.BATCH
    count = d.CAL_BLOCKS if stage == "calibrate" else d.TEST_BLOCKS
    tables = {d.label(c): [] for c in configs}
    for worker in range(2):
        path = root/f"worker{worker}"
        manifest = read(path/("calibrate-manifest.json" if stage == "calibrate" else "test-manifest.json"))
        assert manifest["worker"] == worker and "T4" in manifest["hardware"]
        assert manifest["revisions"] == ts.REVISIONS and manifest["prefix_seed"] == 8899999
        assert manifest["precision"] == "cuda-fp16-autocast"
        folder = path/stage
        meta = read(folder/"cases.json")
        assert set(meta) == set(tables)
        saved = {} if latency else read(folder/"blocks.json")
        expected = [s for block in range(count) for s in d.seeds(worker, stage, block, frontier, systems=systems)]
        for case in configs:
            name = d.label(case)
            cfg = meta[name]["settings"]
            if case == d.NEO:
                trials = read(path/"ar_trials.json")
                assert trials.keys() == {"fp32", "amp", "fp16"}
                for trial in trials.values():
                    seeds = d.seeds(worker, "calibrate", 0, systems=True)
                    assert [t["seed"] for t in trial["times"]] == seeds
                    assert [(r["seed"], r["index"]) for r in trial["rows"]] == [
                        (s, i) for s in seeds for i in range(d.BATCH)]
                    words = sum(len(ts.words_in(r["text"])) for r in trial["rows"])
                    assert all(t["seconds"] > 0 for t in trial["times"])
                    assert trial["words_per_second"] == words/sum(t["seconds"] for t in trial["times"])
                assert cfg["dtype"] == max(trials, key=lambda k: trials[k]["words_per_second"])
            elif case == d.SNCM:
                from compare_sncm import HASHES, REVISION
                assert cfg["sha256"] == HASHES and cfg["revision"] == REVISION
                assert cfg["top_p"] == .9 and cfg["depth"] == 6 and not cfg["edit_passes"]
            else:
                assert cfg.get("long_runs", False) == (case == d.RUNS)
                verify_settings((9, d.FIXED) if case == d.RUNS else case, cfg)
            assert meta[name]["capture_s"] == 0 if case == d.NEO else meta[name]["capture_s"] > 0
            group = read(folder/(name+".json"))
            rows, times = group["rows"], group["times"]
            assert [t["seed"] for t in times] == expected
            assert all(t["offset"] == 0 and t["count"] == size and 0 < t["seconds"] < 60 for t in times)
            if latency:
                assert not rows
                table = np.array([t["seconds"] for t in times]).reshape(count, d.BLOCK).mean(1)
            else:
                assert [(r["seed"], r["index"]) for r in rows] == [(s, i) for s in expected for i in range(size)]
                assert all(0 <= r["scored_tokens"] < 128 and 0 <= r["nll"] < np.inf
                           and 0 <= r["native_tokens"] <= 128 and r["eos"] == (r["native_tokens"] < 128)
                           and r["words"] == len(ts.words_in(r["text"])) for r in rows)
                table = np.array([d.block_totals(rows[j*size:(j+d.BLOCK)*size], times[j:j+d.BLOCK])
                                  for j in range(0, len(times), d.BLOCK)])
                np.testing.assert_array_equal(table, saved[name])
                if frontier:
                    counts = np.array([repeat_runs(r["text"]) for r in rows])
                    runs = counts.reshape(count, d.BLOCK*size, 2).sum(1)
                    np.testing.assert_array_equal(runs.sum(1), table[:, 2])
                    table = np.column_stack((table, runs[:, 1]))
            tables[name].append(table)
    return {k: np.array(v) for k, v in tables.items()}


def contrast(left, right, eligible):
    # Same draw for both depths, both batch sizes and every measured endpoint.
    rng = np.random.default_rng(20261229)
    n = d.TEST_BLOCKS
    draws = rng.multinomial(n, np.full(n, 1/n), size=(10000, 2))
    w = np.concatenate([np.ones((1, 2, n)), draws]).reshape(-1, 2*n)/(2*n)

    def sample(pair):
        table, latency = pair
        return dict(d.metrics(w @ table.reshape(2*n, 8)), latency=w @ latency.ravel())

    a, b = sample(left), sample(right)
    result = {}
    for key in ("wps", "samples_s", "latency", "ppl", "repeat", "diversity", "length"):
        diff = key in ("repeat", "diversity")
        x = a[key]-b[key] if diff else a[key]/b[key]
        result[key] = dict(estimate=float(x[0]), kind="difference" if diff else "ratio",
                           ci95=np.quantile(x[1:], [.025, .975]).tolist())
    ci = {k: v["ci95"] for k, v in result.items()}
    checks = dict(calibrated=eligible, speed=ci["wps"][0] > 1,
                  coverage=bool(min(a["coverage"][0], b["coverage"][0]) >= .99),
                  ppl=ci["ppl"][1] <= 1+d.PPL_MARGIN,
                  repeat=ci["repeat"][1] <= d.REPEAT_MARGIN,
                  diversity=ci["diversity"][0] >= -d.DIVERSITY_MARGIN,
                  length=ci["length"][0] >= 1-d.LENGTH_MARGIN and ci["length"][1] <= 1+d.LENGTH_MARGIN)
    return dict(metrics=result, checks=checks, passes=all(checks.values()))


def compare(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            compare(actual[key], expected[key])
    elif isinstance(expected, list):
        for x, y in zip(actual, expected, strict=True):
            compare(x, y)
    elif isinstance(expected, float):
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-9)
    else:
        assert actual == expected


def load_blocks(archive, stage, configs, frontier=False):
    n = d.CAL_BLOCKS if stage == "calibrate" else d.TEST_BLOCKS
    shape = (2, n) if stage == "latency" else (2, n, 9 if frontier else 8)
    with np.load(archive, allow_pickle=False) as saved:
        data = {d.label(c): saved[stage+"_"+d.label(c)] for c in configs}
    for v in data.values():
        assert v.shape == shape and np.isfinite(v).all() and (v >= 0).all()
        assert (v > 0).all() if stage == "latency" else (v[..., [1, 3, 5, 6]] > 0).all()
    return data


def systems_audit(root, replay=False):
    def get(stage):
        if replay:
            return load_blocks(root/"blocks.npz", stage, d.SYSTEMS)
        return collect(root, stage, d.SYSTEMS, False, systems=True)

    latency, tables = get("latency"), get("test")
    expected = read(root/"audit.json") if replay else None
    summary = {}
    for name, v in tables.items():
        summary[name] = dict(d.metrics(v.mean((0, 1))), latency_s=latency[name].mean(),
                             pairs=int(v[..., 2].sum()))
        if replay:
            continue
        rows = [r for i in range(2) for r in read(root/f"worker{i}/test/{name}.json")["rows"]]
        runs = np.asarray([repeat_runs(r["text"]) for r in rows])
        assert runs.sum() == v[..., 2].sum()
        triples = []
        for row in rows:
            w = ts.words_in(row["text"])
            triples.extend(zip(w, w[1:], w[2:]))
        summary[name].update(pooled_distinct3=len(set(triples))/len(triples),
                             long_pairs=int(runs[:, 1].sum()), affected=int((runs.sum(1)>0).sum()))

    def pair(case):
        return tables[d.label(case)], latency[d.label(case)]

    depth = contrast(pair(d.RUNS), pair((12, d.FIXED)), True)
    speed = contrast(pair(d.RUNS), pair(d.NEO), True)["metrics"]["wps"]
    cleanup = contrast(pair(d.RUNS), pair((9, d.FIXED)), True)["metrics"]["repeat"]
    result = dict(systems=summary, depth=depth, speed_vs_neo=speed, repeat_vs_nine=cleanup,
                  speed_pass=speed["ci95"][0] > 3.5, cleanup_pass=cleanup["ci95"][1] < 0)
    if replay:
        # Pooled vocabulary and run/affected counts require individual texts.
        for row in expected["systems"].values():
            for field in ("pooled_distinct3", "long_pairs", "affected"):
                row.pop(field)
        compare(result, expected)
        print("Reproduced six-system block measures, intervals and decisions")
        return
    ts.save(root/"audit.json", result)
    np.savez_compressed(root/"blocks.npz", **{"test_"+k:v for k,v in tables.items()},
                        **{"latency_"+k:v for k,v in latency.items()})
    print(json.dumps(result, indent=2))


def audit(root, replay=False, frontier=False):
    archive = root/"blocks.npz"
    blocks = {}

    def tables(stage, configs):
        if not replay:
            data = collect(root, stage, configs, frontier)
            blocks.update({stage+"_"+k: v for k, v in data.items()})
            return data
        return load_blocks(archive, stage, configs, frontier)

    if frontier:
        configs = d.FRONTIER
    else:
        calibration = tables("calibrate", d.cases())
        stats = {k: d.metrics(v.mean((0, 1))) for k, v in calibration.items()}
        selected = d.choose(stats)
        if not replay:
            for i in range(2):
                assert read(root/f"worker{i}"/"selection.json") == selected
        configs = d.cases(selected)
    test = tables("test", configs)
    latency = tables("latency", configs)
    if frontier:
        runs = {}
        for name, v in test.items():
            assert (v[..., 8] <= v[..., 2]).all()
            runs[name] = dict(pairs=int(v[..., 2].sum()), in_runs_of_three_or_more=int(v[..., 8].sum()))
            test[name] = v[..., :8]
    summary = {k: dict(d.metrics(v.mean((0, 1))), latency_s=latency[k].mean(),
                       wps_by_card=[d.metrics(x.mean(0))["wps"] for x in v]) for k, v in test.items()}

    def pair(depth, mode):
        name = d.label((depth, mode))
        return test[name], latency[name]

    fixed = contrast(pair(8, d.FIXED), pair(12, d.FIXED), True)
    if frontier:
        result = dict(test=summary, exploratory_repeats=runs, eight_vs_twelve=fixed,
                      nine_vs_twelve=contrast(pair(9, d.FIXED), pair(12, d.FIXED), True),
                      eight_vs_nine=contrast(pair(8, d.FIXED), pair(9, d.FIXED), True)["metrics"])
    else:
        tuned = contrast(*(pair(n, selected[str(n)]["mode"]) for n in d.DEPTHS),
                         eligible=all(s["eligible"] for s in selected.values()))
        reference = contrast(pair(8, d.FIXED), pair(12, d.ORIGINAL), False)["metrics"]
        result = dict(calibration=stats, selection=selected, test=summary,
                      fixed=fixed, tuned=tuned, system_reference=reference)
    if replay:
        compare(result, read(root/"audit.json"))
        print("Reproduced measurements, intervals and decisions from public blocks")
    else:
        np.savez_compressed(archive, **blocks)
        ts.save(root/"audit.json", result)
    print("Eight vs twelve", fixed, "Nine vs twelve" if frontier else "Tuned",
          result["nine_vs_twelve" if frontier else "tuned"])


def check():
    assert repeat_runs("A a a, A a. B b b b") == (1, 5)
    assert repeat_runs("it's\tit's\nit's") == (1, 0)
    assert repeat_runs("") == (0, 0)
    assert len(set(d.cases())) == 16
    seeds = [s for stage in ("calibrate", "test", "latency") for i in range(2)
             for j in range(d.CAL_BLOCKS if stage == "calibrate" else d.TEST_BLOCKS)
             for s in d.seeds(i, stage, j)]
    assert d.FRONTIER == [(n, d.FIXED) for n in (8, 9, 12)]
    seeds += [s for stage in ("test", "latency") for i in range(2)
              for j in range(d.TEST_BLOCKS) for s in d.seeds(i, stage, j, True)]
    assert len(seeds) == len(set(seeds))
    seeds += [s for stage in ("calibrate", "test", "latency") for i in range(2)
              for j in range(1 if stage == "calibrate" else d.TEST_BLOCKS)
              for s in d.seeds(i, stage, j, systems=True)]
    assert len(seeds) == len(set(seeds)) and len(set(d.SYSTEMS)) == 6
    stats = {d.label(c): dict(coverage=1, length=100, diversity=.55, repeat=.001, ppl=15) for c in d.cases()}
    stats[d.label((8, d.GRID[1]))].update(ppl=10, diversity=.53)
    stats[d.label((12, d.GRID[2]))].update(ppl=14)
    selected = d.choose(stats)
    assert selected["8"]["mode"] == d.FIXED and selected["12"]["mode"] == d.GRID[2]
    for c in d.cases():
        if c[0] == 8:
            stats[d.label(c)]["coverage"] = .95
    assert not d.choose(stats)["8"]["eligible"]
    configs = d.cases(selected)
    for j in range(d.TEST_BLOCKS):
        assert d.order(configs, 0, j) == d.order(configs, 1, j)[::-1]
    data = np.tile([100., 80, 2, 500, .55, 512, 2, 256], (2, d.TEST_BLOCKS, 1))
    fast = data.copy()
    fast[:, :, 6] /= 2
    latency = np.ones(data.shape[:2])
    result = contrast((fast, latency), (data, latency), True)
    assert result["passes"] and result["metrics"]["wps"]["ci95"] == [2., 2.]
    assert not contrast((fast, latency), (data, latency), False)["passes"]
    fast[:, :, 4] -= .011
    assert not contrast((fast, latency), (data, latency), True)["passes"]
    print("Depth protocol, seed separation, selection and paired decision checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Audit requires assertions enabled")
    check()
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--frontier", action="store_true")
    mode.add_argument("--systems", action="store_true")
    args = parser.parse_args()
    if args.systems:
        if not args.path:
            parser.error("--systems requires the worker directory")
        replay = args.path.name == "blocks.npz"
        systems_audit(args.path.parent if replay else args.path, replay)
    elif args.path:
        replay = args.path.name == "blocks.npz"
        audit(args.path.parent if replay else args.path, replay, args.frontier)
