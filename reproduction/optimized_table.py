"""Replay the FP16 schedule comparison from text-free paired batch measurements."""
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
    path = Path(__file__).with_name("optimized.npz")
    if hashlib.sha256(path.read_bytes()).hexdigest()!=path.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Panel checksum mismatch")
    with np.load(path, allow_pickle=False) as data:
        results = [evaluate(data,w) for w in (0,1)]
    print("Joint 12/16 pass", all(r["12"]["passed"] for r in results))
