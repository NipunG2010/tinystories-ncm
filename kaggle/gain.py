"""Predict the relative value of refining a draft using only pre-decoding features."""
import numpy as np
import torch


def training_seeds(worker, repeat=False):
    if repeat:
        start = (53000, 54000)[worker]
        return list(range(start, start+256))
    start = (47000, 49000)[worker]
    return list(range(start, start+1024))


def features(z, entropy):
    # A per-channel summary of content, energy and variation across positions.
    return torch.cat((entropy[:, None], z.mean(1), z.square().mean(1),
                      z.diff(dim=1).square().mean(1)), dim=1)


def fit(x, direct, refined):
    """Ridge on paired loss reductions. Omit the intercept for within-batch ranking."""
    def loss(rows):
        return np.array([r["nll"]/r["scored_tokens"] if r["scored_tokens"] else np.nan
                         for r in rows])

    if len(direct) != len(x) or len(refined) != len(x):
        raise ValueError("Invalid training pair count")
    return fit_targets(x, loss(direct) - loss(refined))


def fit_targets(x, y):
    """Fit the same selector to a signed benefit for each training draft."""
    if y.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError("Invalid training features or target shape")
    keep = np.isfinite(y)
    if keep.sum() < 2:
        raise ValueError("Insufficient scoreable training pairs")
    x, y = x[keep].astype(np.float64), y[keep]
    mean, scale = x.mean(0), x.std(0).clip(min=1e-6)
    x = (x-mean)/scale
    # Keep a single entropy slope lightly regularized relative to the 1,152
    # correlated latent features. Both penalties apply to the mean square loss.
    penalty = np.ones(x.shape[1])
    penalty[0] = .001
    coef = np.linalg.solve(x.T @ x + len(x)*np.diag(penalty), x.T @ (y-y.mean()))
    return np.stack((mean, scale, coef)).astype(np.float32)


class Predictor:
    def __init__(self, params):
        self.mean, self.scale, self.coef = params

    def __call__(self, z, entropy):
        self.last = features(z, entropy)
        return ((self.last-self.mean)/self.scale) @ self.coef
