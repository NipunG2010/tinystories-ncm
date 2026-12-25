"""Estimate the refinement fraction and generation time at which selection breaks even."""
import argparse
import hashlib

import numpy as np

import main_table as mt
import selection


def fastest(times, losses, target):
    """Least time to reach target loss or better. Each row is a separate frontier."""
    best = np.where(losses <= target[:, None], times, np.inf).min(axis=1)
    for i, left in enumerate(losses.T):
        for j, right in enumerate(losses.T[:i]):
            use = ((left < target) & (target < right)) | ((right < target) & (target < left))
            w = (target[use] - left[use]) / (right[use] - left[use])
            t = (1-w) * times[use, i] + w * times[use, j]
            best[use] = np.minimum(best[use], t)
    return best


def estimate(table, orders, gains, draws, column, check):
    """Recompute ratios of means and optimize the fixed frontier in every batch resample."""
    test = {k: v[mt.CALIBRATION:] for k, v in table.items()}
    fixed = np.stack([test[k] for k in mt.FIXED], axis=1)
    routed = test["gain12_8"]
    direct = test["direct"][:, column]
    full = test["mean12"][:, column]
    local, transferred = [((orders[key] < mt.SIZE//2) * gains).mean(axis=1)
                          for key in ("local", "transferred")]
    if check:
        np.testing.assert_allclose(direct-full, gains.mean(axis=1), rtol=0, atol=1e-12)
        # Separately scored GPT-2 batches have small floating point differences.
        np.testing.assert_allclose(direct-routed[:, column], local,
                                   rtol=0, atol=1e-7 if column == 1 else 1e-12)

    mu, a, b, time, loss = (draws @ np.column_stack(
        (gains.mean(axis=1), local, transferred, routed[:, 0], routed[:, column]))).T
    if (mu <= 0).any():
        raise ValueError("The positive-mean break-even interpretation fails for this sample")
    times = draws @ fixed[:, :, 0]
    losses = draws @ fixed[:, :, column]
    limit = fastest(times, losses, loss)
    if not np.isfinite(limit).all():
        raise ValueError("A fixed mixture cannot reach the target in at least one draw")
    return a/mu, b/mu, 1000*(limit-time)


def interval(values, scale):
    low, high = np.quantile(scale*values[1:], [.025, .975])
    return f"{scale*values[0]:.2f} [{low:.2f}, {high:.2f}]"


def plot(results, path):
    """Show where a content-independent mixture catches each ranking rule."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(11, 4.5))
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.10, right=.97, bottom=.20, top=.65, wspace=.10)
    fig.suptitle("How often must a fixed schedule refine to match the selector?",
                 y=.97, fontsize=16, weight="bold")
    for ax, (label, (q, rows)) in zip(axes, results.items(), strict=True):
        ax.set_title(label, fontsize=12, weight="bold", pad=14)
        ax.axvline(.5, color="#afb4be", linestyle=":", lw=1.5, label="Equal count (50%)")
        ax.axvline(q, color="#353e54", linestyle="--", lw=1.5, label="Time budget (≈53%)")
        for j, (name, color) in enumerate((("Local fit", "#007266"), ("Transferred fit", "#b4422e"))):
            for y, values in zip((1, 0), rows, strict=True):
                v = values[j]
                low, high = np.quantile(v[1:], [.025, .975])
                level = y + (.12 if not j else -.12)
                ax.hlines(level, low, high, color=color, linewidth=2)
                ax.plot(v[0], level, "o" if not j else "s", color=color, label=name if y else None)
                ax.text(v[0], level+.13, f"{v[0]:.2%}", ha="center", color=color, fontsize=10)
        ax.set(xlim=(.465, .575), ylim=(-.45, 1.6), yticks=[0, 1], yticklabels=["Pythia", "GPT-2"],
               xticks=[.47, .50, .53, .56])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#afb4be")
        ax.tick_params(length=0, pad=6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4,
               frameon=False, bbox_to_anchor=(.5, .895))
    fig.supxlabel("Break-even share of fully refined batches with paired 95% intervals", y=.04, fontsize=11)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--plot", type=str)
    args = parser.parse_args()
    if args.check:
        for name in ("batches.csv", "selection.npz"):
            path = mt.HERE/name
            if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
                raise ValueError(f"Unexpected archive {name}")
    tables = mt.load(mt.HERE/"batches.csv")
    results = {}
    print("| Target | Scorer | Calibrated % | Local break-even % | Transferred break-even % | Time margin (ms) |")
    print("|---|---|---:|---:|---:|---:|")
    with np.load(mt.HERE/"selection.npz", allow_pickle=False) as data:
        for worker, (task, label) in enumerate(selection.TASKS.items()):
            table = tables[task]
            q, orders, gains = selection.load(data, "gain-repeat-v1", task)
            if args.check:
                mix = mt.mixture({k: v[:mt.CALIBRATION] for k, v in table.items()})
                np.testing.assert_allclose([1-q, q], [mix["direct"], mix["mean12"]], atol=1e-12, rtol=0)
            rng = np.random.default_rng(20261221+worker)
            counts = rng.multinomial(mt.TEST, np.full(mt.TEST, 1/mt.TEST), size=10000)
            draws = np.vstack((np.ones(mt.TEST), counts)) / mt.TEST
            rows = []
            for j, (name, g) in enumerate(gains.items(), 1):
                local, transfer, margin = estimate(table, orders, g, draws, j, args.check)
                rows.append((local, transfer))
                print(f"| {label} | {name} | {q:.2%} | {interval(local, 100)} | "
                      f"{interval(transfer, 100)} | {interval(margin, 1)} |")
            results[label] = q, rows
    if args.plot:
        plot(results, args.plot)


if __name__ == "__main__":
    main()
