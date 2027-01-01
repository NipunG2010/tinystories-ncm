"""Replay the FP16 schedule comparison from text-free paired batch measurements."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from main_table import mixture


def envelope(x, y, cap):
    """Minimize mean y at mean x <= cap. Refine a supporting line in each draw."""
    if (x.min(1) > cap).any():
        raise ValueError("Infeasible comparison")
    i = np.arange(len(x))
    left, right = x.argmin(1), y.argmin(1)
    result = y[i,right].copy()
    active = i[x[i,right] > cap]
    for _ in range(x.shape[1]+1):
        if not len(active):
            return result
        a = active
        l, r = left[a], right[a]
        slope = (y[a,r]-y[a,l])/(x[a,r]-x[a,l])
        result[a] = y[a,l]+slope*(cap[a]-x[a,l])
        # A point strictly below the chord improves one endpoint of the bracket.
        dist = y[a]-y[a,l,None]-slope[:,None]*(x[a]-x[a,l,None])
        j = dist.argmin(1)
        keep = dist.min(1) < -1e-13
        active, j = a[keep], j[keep]
        low = x[active,j] <= cap[active]
        left[active[low]] = j[low]
        right[active[~low]] = j[~low]
    raise ArithmeticError("Frontier did not converge")


def interval(v):
    return [v[0], *np.percentile(v[1:], [2.5,97.5])]


def show(label, values):
    print(label, "%.6f [%.6f, %.6f]" % tuple(values))


def attribution(policies):
    """Change only the available controls on the same FP16 test batches."""
    fixed = ["direct", "mean9", "mean12", "sample9", "sample12", "mean10", "mean11"]
    def menu(rules, widths):
        return np.stack([policies[p] for p in fixed +
                         [f"{r}_{k}" for r in rules for k in widths]], axis=1)
    untrained = ("random", "entropy")
    menus = [menu(untrained, (4, 8, 12)), menu(untrained, range(1, 16)),
             menu((*untrained, "latent"), range(1, 16))]
    full, latent = policies["gain_12"], policies["latent_12"]
    show("full minus latent time (ms)", interval(1000*(full[:,0]-latent[:,0])))
    for j, scorer in enumerate(("gpt2", "pythia"), 1):
        values = [envelope(m[:,:,0], m[:,:,j], full[:,0]) for m in menus]
        for m, v in zip(menus, values, strict=True):
            show(f"{scorer} full vs {m.shape[1]}", interval(v-full[:,j]))
        for label, left, right in (("additional widths", values[0], values[1]),
                                    ("latent controls", values[1], values[2])):
            if np.any(left < right-1e-10):
                raise ArithmeticError("Adding controls worsened the optimum")
            show(f"{scorer} improvement from {label}", interval(left-right))
        # Separate differences in output at equal width from the extra
        # passes that can be bought at the full predictor's measured time.
        same_count = full[:,j]-latent[:,j]
        extra = latent[:,j]-values[2]
        np.testing.assert_allclose(same_count+extra, full[:,j]-values[2], atol=1e-12)
        show(f"{scorer} full minus latent loss at 12", interval(same_count))
        show(f"{scorer} latent at 12 minus best 52 at full time", interval(extra))


def figure(data, destination):
    """Optional PDF with the same test-time menu as the primary comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.8), sharex="col")
    names = data["names"].tolist()
    for w, title in enumerate(("TinyStories", "LM1B small")):
        table = data[f"test{w}"]
        m = table.mean(0)
        for j, scorer in enumerate(("GPT-2", "Pythia"), 1):
            ax = axes[j-1,w]
            zoom = ax.inset_axes([.51,.53,.46,.43])
            x, y = 1000*m[:52,0], m[:52,j]
            grid = np.unique(x)
            for k, color, label in ((37, "#788493", "37 untrained controls"),
                                    (52, "#006954", "52 controls")):
                t = grid[grid >= min(x[:k])]
                shape = (len(t), k)
                line = envelope(np.broadcast_to(x[:k], shape), np.broadcast_to(y[:k], shape), t)
                ax.plot(t, line, color=color, lw=1.2, ls="--" if k == 37 else "-", label=label)
                zoom.plot(t, line, color=color, lw=1.1, ls="--" if k == 37 else "-")
            ax.scatter(x[:37], y[:37], color="#788493", s=6)
            ax.scatter(x[37:], y[37:], color="#006954", s=10, marker="^", label="Latent widths")
            for p, mark, color, label in (("gain_12","X","#a83223","Full at 12"),
                                           ("latent_12","o","#006954","Latent at 12"),
                                           ("schedule_12","s","#2a408a","Executed schedule")):
                col = names.index(p)
                ax.scatter(1000*m[col,0], m[col,j], s=46, marker=mark, facecolors="none",
                           edgecolors=color, linewidths=1.1, label=label, zorder=5)
                zoom.scatter(1000*m[col,0], m[col,j], s=28, marker=mark, facecolors="white",
                             edgecolors=color, linewidths=1.1, zorder=5)
            t0, y0 = m[names.index("gain_12"), [0,j]]
            zoom.set_xlim(t0*1000-2.25, t0*1000+.65)
            zoom.set_ylim(y0-(.032 if not w else .014), y0+.032)
            zoom.tick_params(labelsize=6, pad=1)
            zoom.set_facecolor("#fafafa")
            zoom.yaxis.set_major_locator(plt.MaxNLocator(3))
            if j == 1:
                ax.set_title(title, fontsize=10)
            else:
                ax.set_xlabel("Mean time (ms per batch)", fontsize=9)
            ax.set_ylabel(f"{scorer} (nats/token)", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="lower center", ncol=3,
               frameon=False, fontsize=8)
    fig.tight_layout(rect=(0,.1,1,1))
    fig.savefig(destination, metadata={"CreationDate": None})
    plt.close(fig)


def evaluate(data, w):
    names = data["names"].tolist()
    test, cal = data[f"test{w}"], data[f"calibration{w}"]
    if (cal.shape != (168,56,2) or test.shape != (1044,58,3)
            or not all(np.isfinite(v).all() and v.min()>0 for v in (test,cal))):
        raise ValueError("Incomplete panel")
    print(("TinyStories","LM1B small")[w])
    n = len(test)
    rng = np.random.default_rng(2260000+w)
    means = np.empty((10001,58,3))
    means[0] = test.mean(0)
    for start in range(1,10001,500):
        counts = rng.multinomial(n, np.full(n,1/n), 500)
        means[start:start+500] = (counts @ test.reshape(n,-1)/n).reshape(500,58,3)
    policies = dict(zip(names,means.transpose(1,0,2),strict=True))
    attribution(policies)
    report = {}
    for k in (12,8):
        full, actual = policies[f"gain_{k}"], policies[f"schedule_{k}"]
        mix = mixture(dict(zip(names[:56],cal.transpose(1,0,2))), f"gain_{k}", names[:52])
        ratio = full[0,0]/actual[0,0]
        print(k, mix, "ratio", ratio)
        row = dict(time_ratio=ratio, passed=.98 <= ratio <= 1.02)
        for j,scorer in enumerate(("gpt2","pythia"),1):
            x, y = means[:,:52,0], means[:,:52,j]
            effects = dict(
                gain_vs_executed=interval(actual[:,j]-full[:,j]),
                gain_at_time=interval(envelope(x,y,full[:,0])-full[:,j]),
                margin_ms=interval(1000*(envelope(y,x,full[:,j])-full[:,0])))
            row[scorer] = effects
            for key,values in effects.items():
                show(f"{scorer} {key}", values)
                row["passed"] = bool(row["passed"] and values[1]>0)
            if k==12:
                # Post hoc. Exclude all learned rankings from the competing menu.
                for selector in ("gain_12","latent_12"):
                    s = policies[selector]
                    show(f"exploratory {selector} vs 37", interval(
                        envelope(x[:,:37],y[:,:37],s[:,0])-s[:,j]))
                show("exploratory tuned vs 52", interval(
                    envelope(x,y,policies["tuned_12"][:,0])-policies["tuned_12"][:,j]))
        report[str(k)] = row
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, help="Optional plot (requires matplotlib)")
    args = parser.parse_args()
    path = Path(__file__).with_name("optimized.npz")
    if hashlib.sha256(path.read_bytes()).hexdigest()!=path.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Panel checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        results = [evaluate(data,w) for w in (0,1)]
        if args.figure:
            figure(data, args.figure)
    print("Joint 12/16 pass", all(r["12"]["passed"] for r in results))
