"""Exploratory XSum replay at equal mean refinement count, without a timing model."""
import numpy as np

from timing_sensitivity import archive
from xsum_table import CAL, TEST, draws


CONTROLS = ("entropy", "low_entropy", "hardest", "easiest", "expected_random")


def best_mix(scores, k):
    """Best ROUGE-L at exactly k rows on average. Each draw can pick its own pair."""
    best = scores[:, k].copy()
    for left in range(k):
        for right in range(k+1, 17):
            weight = (k-left)/(right-left)
            best = np.maximum(best, (1-weight)*scores[:,left] + weight*scores[:,right])
    return best


def validate(data, original):
    if set(data) != {*CONTROLS, "gain", "oracle"}:
        raise ValueError("Unexpected XSum width menu")
    direct, full = (original[p][:, CAL:, 1] for p in ("7", "9"))
    for key, rows in data.items():
        if (rows.shape != (2, TEST, 17) or not np.isfinite(rows).all() or
                rows.min() < -1e-12 or rows.max() > 1+1e-12 or (rows > data["oracle"]+1e-12).any()):
            raise ValueError(f"Invalid replay for {key}")
        np.testing.assert_allclose(rows[:,:,0], direct, atol=1e-12, rtol=0)
        np.testing.assert_allclose(rows[:,:,16], full, atol=1e-12, rtol=0)
        if key != "low_entropy":
            np.testing.assert_allclose(rows[:,:,8], original[key][:, CAL:, 1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(data["expected_random"], np.linspace(direct, full, 17, axis=-1),
                               atol=1e-12, rtol=0)
    for high, low in (("entropy","low_entropy"), ("hardest","easiest")):
        np.testing.assert_allclose(data[high]+data[low][:,:,::-1],
                                   np.repeat((direct+full)[:,:,None], 17, axis=2), atol=1e-12, rtol=0)


def evaluate(data):
    # Preserve the original paired draws, but optimize both devices separately.
    weights = np.concatenate((np.full((2,1,TEST), 1/TEST), 2*draws(TEST)), axis=1)
    means = {key: weights @ rows for key,rows in data.items()}
    menu = np.maximum.reduce([means[key] for key in CONTROLS])
    for k in (8,12):
        selected = means["gain"][:,:,k]
        best = np.stack([best_mix(s, k) for s in menu])
        print(k, "of 16, ROUGE-L points", round(100*selected[:,0].mean(), 5))
        comparisons = {key: means[key][:,:,k] for key in (*CONTROLS, "oracle")}
        comparisons["best mixture"] = best
        for key, alternative in comparisons.items():
            delta = 100*(selected-alternative).mean(0)
            print(key, "%.5f [%.5f, %.5f]" % (delta[0], *np.quantile(delta[1:], [.025, .975])))
        print("device deltas vs mixture", 100*(selected[:,0]-best[:,0]))


if __name__ == "__main__":
    data = archive("xsum_widths")
    validate(data, archive("xsum"))
    evaluate(data)
