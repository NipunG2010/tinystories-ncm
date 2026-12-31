"""Forecast the largest matched-time loss advantage using calibration data alone."""
import numpy as np

import budget_table as b
from break_even import fastest
from main_table import mixture
from timing_sensitivity import archive, weights


def ordered_gains(gains, scores):
    """Sort by the selector's prediction, never by observed improvement."""
    if (gains.ndim != 2 or gains.shape != scores.shape or not gains.size
            or not np.isfinite(gains).all() or not np.isfinite(scores).all()):
        raise ValueError("Incomplete paired gains or predictions")
    return np.take_along_axis(gains, np.argsort(-scores, kind="stable"), axis=1)


def forecast(ordered, controls, seconds):
    """Inputs are paired GPT-2 gains, control [seconds, loss] and selector times by k."""
    n, size = ordered.shape
    if (not n or not np.isfinite(ordered).all() or not seconds
            or any(type(k) is not int or not 0 < k < size for k in seconds)
            or not {"direct", "mean12"} <= controls.keys()):
        raise ValueError("Invalid menu or paired gains")
    for rows in controls.values():
        if rows.shape != (n, 2) or not np.isfinite(rows).all() or rows.min() <= 0:
            raise ValueError("Missing control measurements")
    direct = controls["direct"][:, 1]
    np.testing.assert_allclose(ordered.mean(1), direct-controls["mean12"][:, 1],
                               atol=1e-10, rtol=0, err_msg="Unpaired endpoint losses")
    curve = direct.mean() - np.cumsum(ordered.mean(0))/size
    rows = {}
    for k, times in sorted(seconds.items()):
        if times.shape != (n,) or not np.isfinite(times).all() or times.min() <= 0:
            raise ValueError("Missing selector times")
        # The selector contributes its time only. Never use its observed score here.
        mix = mixture({**controls, k: times[:, None]}, k, tuple(sorted(controls)))
        baseline = sum(w*controls[p][:, 1].mean() for p, w in mix.items())
        rows[k] = dict(seconds=float(times.mean()), loss=float(curve[k-1]),
                       advantage=float(baseline-curve[k-1]), mix=mix)
    best = max(rows, key=lambda k: rows[k]["advantage"])
    return dict(best=best, use_selector=rows[best]["advantage"] > 0, curve=rows)


def predict32(gains, scores, controls, seconds):
    """One fresh session. Require the entire 100-control and 31-width panel."""
    widths = set(range(1, 32))
    menu = set(b.FIXED) | {f"{r}_{k}" for r in ("random", "entropy", "latent") for k in widths}
    if gains.ndim != 2 or gains.shape[1] != 32 or set(controls) != menu or set(seconds) != widths:
        raise ValueError("Incomplete batch-32 panel")
    return forecast(ordered_gains(gains, scores), controls, seconds)


def stability(ordered, cal, times, prediction, seed):
    """Re-estimate both the gain curve and the control frontier in paired resamples."""
    w = weights(np.random.default_rng(seed), len(ordered))
    menu = np.stack([w @ v for v in cal.values()], axis=1)
    captured = w @ (ordered.cumsum(1)/ordered.shape[1])
    direct = w @ cal["direct"][:, 1]
    widths = sorted(times)
    values = []
    for k in widths:
        loss = fastest(menu[:, :, 1], menu[:, :, 0], w @ times[k])
        if not np.isfinite(loss).all():
            raise ValueError("Infeasible calibration frontier")
        values.append(loss-direct+captured[:, k-1])
    delta = np.column_stack(values)
    # Independent check of the single-policy and mixture optimization.
    np.testing.assert_allclose(delta[0], [prediction["curve"][k]["advantage"] for k in widths],
                               atol=1e-10, rtol=0)
    best = np.asarray(widths)[delta[1:].argmax(1)]
    return best, delta[1:].max(1) > 0


def backtest(data, task, ordered, worker):
    """Replay the rule on known FP32 results. Test with actual routed outputs."""
    table = {p: data[f"{task}/{p}"] for p in b.POLICIES}
    cal = {p: table[p][:b.CAL, :2] for p in b.CONTROLS}
    times = {k: table[f"gain12_{k}"][:b.CAL, 0] for k in b.COUNTS}
    prediction = forecast(ordered, cal, times)
    print(task, "predicted", prediction["best"], "use selector", prediction["use_selector"])
    widths, use = stability(ordered, cal, times, prediction, 2026123102+worker)
    choices = np.where(use, widths, 0)
    print("calibration frequencies", {k: float(np.mean(choices == k)) for k in [0, *times]})
    draws = weights(np.random.default_rng(20261227 + worker), b.TEST)
    means = {p: draws @ v[b.CAL:] for p, v in table.items()}
    menu = np.stack([means[p] for p in b.CONTROLS], axis=1)
    for j, scorer in enumerate(b.SCORERS, 1):
        actual = {}
        for k, row in prediction["curve"].items():
            selected = means[f"gain12_{k}"]
            baseline = fastest(menu[:, :, j], menu[:, :, 0], selected[:, 0])
            if not np.isfinite(baseline).all():
                raise ValueError("Infeasible test frontier")
            actual[k] = baseline - selected[:, j]
            lo, hi = np.quantile(actual[k][1:], [.025, .975])
            print(scorer, k, "forecast", f"{row['advantage']:.5f}" if j == 1 else "-",
                  "actual", f"{actual[k][0]:.5f} [{lo:.5f}, {hi:.5f}]")
        winner = max(actual, key=lambda k: actual[k][0])
        regret = actual[winner][0] - actual[prediction["best"]][0]
        print(scorer, "observed best", winner, "regret", f"{regret:.5f}")
        # Isolate width choice. Hold the test panel fixed, including when
        # the calibration rule would decline to use the selector.
        selected = np.array([actual[k][0] for k in widths])
        print(scorer, "mean advantage after recalibration", f"{selected.mean():.6f}",
              "minus fixed 12", f"{selected.mean()-actual[12][0]:+.6f}",
              "negative advantage", f"{np.mean(selected < 0):.2%}")


def regroup(task, selection, order, worker):
    """Pool consecutive pairs of old batches. No new execution or timing implied."""
    prefix = f"gain-repeat-v1/{task}/"
    if order.shape != (260, 32) or not (np.sort(order, axis=1) == np.arange(32)).all():
        raise ValueError("Invalid pooled ordering")
    ranks = order.argsort(axis=1).reshape(-1, 16)
    np.testing.assert_array_equal(ranks.argsort(axis=1).argsort(axis=1), selection[prefix+"local"])
    gains = selection[prefix+"gpt2"].reshape(-1, 32)
    ordered = np.take_along_axis(gains, order, axis=1)
    draws = weights(np.random.default_rng(2026123100 + worker), len(gains))
    full = draws @ gains.mean(1)
    if not (full > 0).all():
        raise ValueError("Invalid break-even denominator")
    captured = draws @ (ordered.cumsum(1)/32)
    premium = captured - full[:, None]*np.arange(1, 33)/32
    np.testing.assert_allclose(premium[:, -1], 0, atol=1e-12)
    print(task, "highest replay premium vs random at", 1+premium[0, :-1].argmax())
    for k in (8, 16, 24):
        q = captured[:, k-1]/full
        lo, hi = np.quantile(q[1:], [.025, .975])
        print(k, "premium", f"{premium[0, k-1]:.5f}", "break-even",
              f"{q[0]:.2%} [{lo:.2%}, {hi:.2%}]")


if __name__ == "__main__":
    panel, selection, budgets = map(archive, ("forecast", "selection", "budgets"))
    for worker, task in enumerate(b.TASKS):
        backtest(budgets, task, panel[task+"/ordered"], worker)
        regroup(task, selection, panel[task+"/pooled"], worker)
