"""Separate the value of ranking drafts from the extra work a fixed mixture can afford."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = {"transfer-gain-v1": 16384, "gain-repeat-v1": 4096}
TASKS = {"tinystories": "TinyStories", "lm1b-small": "LM1B small"}
RULES = ("local", "transferred", "entropy", "rescaled", "pooled_local", "pooled_transfer")
SCORERS = ("gpt2", "pythia")
BATCHES, SIZE = 520, 16


def load(data, run, task, binary=None):
    prefix = f"{run}/{task}/"
    q = float(data[prefix+"q"])
    if not 0 <= q <= 1:
        raise ValueError("Mixture probability outside [0,1]")
    orders = {rule: data[prefix+rule] for rule in RULES}
    if binary is not None:
        orders["binary"] = binary[prefix+"binary"]
    for rule, order in orders.items():
        if order.shape != (BATCHES, SIZE) or not (np.sort(order, axis=1) == np.arange(SIZE)).all():
            raise ValueError(f"Invalid within-batch ranks for {prefix}{rule}")
    # At a half budget, taking the opposite eight negates the ranking advantage.
    orders["opposite"] = SIZE - 1 - orders["transferred"]
    gains = {name: data[prefix+name] for name in SCORERS}
    for name, g in gains.items():
        if g.shape != (BATCHES, SIZE) or not np.isfinite(g).all():
            raise ValueError(f"Invalid paired gains for {prefix}{name}")
    return q, orders, gains


def sign_only(g):
    """Expected selection given the true sign, breaking ties uniformly within each sign."""
    remaining = np.full((len(g), 1), SIZE//2)
    probability = np.zeros_like(g, dtype=float)
    for group in (g > 0, g == 0, g < 0):
        count = group.sum(axis=1, keepdims=True)
        take = np.minimum(remaining, count)
        probability += group * (take / np.maximum(1, count))
        remaining -= take
    np.testing.assert_allclose(probability.sum(axis=1), SIZE//2, atol=1e-12, rtol=0)
    return probability


def decompose(g, orders, q, draws):
    """All comparisons use the same full branches and the same paired batch draws."""
    mean = g.mean(axis=1)
    premium = (q - .5) * mean
    ceiling = .5 * (np.sort(g, axis=1)[:, SIZE//2:].mean(axis=1) - mean)
    columns = {"mean_gain": mean, "extra_refinement": premium, "hindsight": ceiling}
    sign = sign_only(g)
    sign_gain = ((sign - .5) * g).mean(axis=1)
    if (sign_gain < -1e-12).any() or (sign_gain > ceiling + 1e-12).any():
        raise ValueError("Sign-only allocation outside random and full hindsight bounds")
    columns.update(sign_only=sign_gain, sign_net=sign_gain-premium)
    for name, order in orders.items():
        selected = order < SIZE//2
        ranking = ((selected - .5) * g).mean(axis=1)
        net = ranking - premium
        # Check against the direct calculation of mixture minus routed loss.
        np.testing.assert_allclose(net, ((selected - q) * g).mean(axis=1), atol=1e-12, rtol=0)
        if (ranking > ceiling + 1e-12).any():
            raise ValueError("A policy exceeded the hindsight bound")
        columns[name] = ranking
        columns[name+"_net"] = net

    local = orders["local"] < SIZE//2
    columns["local_over_sign"] = ((local-sign)*g).mean(axis=1)
    if "binary" in orders:
        columns["local_over_binary"] = columns["local"] - columns["binary"]
    columns["positive_gains"] = ((local-.5)*np.maximum(g, 0)).mean(axis=1)
    columns["avoided_losses"] = ((local-.5)*np.minimum(g, 0)).mean(axis=1)
    np.testing.assert_allclose(columns["local_over_sign"], columns["local"]-sign_gain, atol=1e-12, rtol=0)
    np.testing.assert_allclose(columns["positive_gains"] + columns["avoided_losses"],
                               columns["local"], atol=1e-12, rtol=0)
    values = np.column_stack(list(columns.values()))
    limits = np.quantile(draws @ values / len(g), [.025, .975], axis=0)
    return {name: dict(value=float(col.mean()), interval=interval.tolist())
            for (name, col), interval in zip(columns.items(), limits.T, strict=True)}


def verify(run, task, q, results):
    """Compare with the archived audits only after calculating the estimates."""
    root = HERE.parent/"results"/"tinystories"
    record = json.loads((root/run/"analysis.json").read_bytes())[task]
    mixture = record["learned"]["calibration"]["mixture"]
    np.testing.assert_allclose([1-q, q], [mixture["direct"], mixture["mean12"]], atol=1e-12, rtol=0)
    if run == "transfer-gain-v1":
        replay = json.loads((root/"rescore-v1"/"analysis.json").read_bytes())[task]
        for name, result in results.items():
            for rule in ("local", "transferred"):
                ref = replay[name][rule]["vs"]["mixture"]["gain"]
                np.testing.assert_allclose(result[rule+"_net"]["value"], ref, atol=1e-11, rtol=0)
    else:
        for name, report in (("gpt2", record), ("pythia", record["pythia"])):
            ref = report["learned"]["fixed_mixture"]["gain"]["value"]
            # GPT-2 scored timed texts separately. Pythia reused scores by text.
            tolerance = 1e-8 if name == "gpt2" else 1e-11
            np.testing.assert_allclose(results[name]["local_net"]["value"], ref, atol=tolerance, rtol=0)


def plot(data, path):
    """Plot the independent scorer, centered on each batch's average improvement."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 7))
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    fig.subplots_adjust(top=.80, left=.11, right=.97, bottom=.14, hspace=.30, wspace=.12)
    fig.suptitle("Which drafts benefit most from refinement?", fontsize=18, weight="bold", y=.97)
    styles = (("local", "Local fit", "#007266", "o"), ("transferred", "Transferred fit", "#bb4333", "s"),
              ("entropy", "Entropy", "#435888", "^"))
    for i, (run, count) in enumerate(RUNS.items()):
        for j, (task, label) in enumerate(TASKS.items()):
            ax = axes[i, j]
            _, orders, gains = load(data, run, task)
            g = gains["pythia"]
            ax.axvspan(.5, 8.5, color="#edf4f1")
            ax.axhline(0, color="#788591", lw=1, ls="--")
            for key, title, color, marker in styles:
                ordered = np.take_along_axis(g, np.argsort(orders[key], axis=1), axis=1)
                curve = (ordered - g.mean(axis=1, keepdims=True)).mean(axis=0)
                ax.plot(np.arange(1, SIZE+1), curve, marker=marker, color=color, label=title,
                        markersize=4, lw=1.8)
            ax.set_title(f"{label}  ·  {count:,} training pairs", fontsize=11, weight="bold")
            ax.set(xlim=(.5, 16.5), xticks=(1, 4, 8, 9, 12, 16))
            ax.spines[["right", "top"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#b0b9c3")
            ax.tick_params(length=0, pad=6)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(.5, .924))
    fig.supylabel("Pythia loss reduction relative to batch mean (nats/token)", x=.018, fontsize=11)
    fig.supxlabel("Rank within a batch of 16. Shading marks the eight selected drafts.", y=.045, fontsize=11)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE/"selection.npz")
    parser.add_argument("--binary", type=Path, help="Include the companion binary-label rankings")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.check:
        example = np.array([[1]*12 + [-1]*4, [-1]*10 + [0]*4 + [1]*2, [0]*SIZE])
        np.testing.assert_allclose(sign_only(example),
                                   [[2/3]*12 + [0]*4, [.2]*10 + [1]*6, [.5]*SIZE])
        digest = hashlib.sha256(args.input.read_bytes()).hexdigest()
        if digest != (HERE/"selection.sha256").read_text().strip():
            raise ValueError("Selection data differ from the archived measurements")
    binary = None
    if args.binary:
        if args.check:
            digest = hashlib.sha256(args.binary.read_bytes()).hexdigest()
            if digest != (HERE/"binary.sha256").read_text().strip():
                raise ValueError("Binary rankings differ from the archived measurements")
        with np.load(args.binary, allow_pickle=False) as archive:
            binary = dict(archive)
        if set(binary) != {f"{run}/{task}/binary" for run in RUNS for task in TASKS}:
            raise ValueError("Unexpected binary ranking keys")
    output = {}
    print("Training pairs, target, scorer, extra refinement gain, rule, gain vs expected random, gain vs mixture [95% CI]")
    with np.load(args.input, allow_pickle=False) as data:
        for session, (run, count) in enumerate(RUNS.items()):
            output[run] = {}
            for worker, task in enumerate(TASKS):
                q, orders, gains = load(data, run, task, binary)
                rng = np.random.default_rng(20261238 + 2*session + worker)
                draws = rng.multinomial(BATCHES, np.full(BATCHES, 1/BATCHES), 10000).astype(float)
                results = {name: decompose(g, orders, q, draws) for name, g in gains.items()}
                if args.check:
                    verify(run, task, q, results)
                output[run][task] = dict(q=q, **results)
                for scorer, result in results.items():
                    for rule in orders:
                        net = result[rule+"_net"]
                        low, high = net["interval"]
                        print(f'{count} {task} {scorer} {result["extra_refinement"]["value"]:.5f} '
                              f'{rule} {result[rule]["value"]:+.5f} {net["value"]:+.5f} [{low:+.5f}, {high:+.5f}]')
                    for label in ("sign", "binary"):
                        if "local_over_"+label in result:
                            diff = result["local_over_"+label]
                            lo, hi = diff["interval"]
                            print(f'{count} {task} {scorer} local vs {label} '
                                  f'{diff["value"]:+.5f} [{lo:+.5f}, {hi:+.5f}]')
        if args.plot:
            plot(data, args.plot)
    if args.json:
        args.json.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
