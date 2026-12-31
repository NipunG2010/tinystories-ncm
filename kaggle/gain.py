"""Predict the relative value of refining a draft using only pre-decoding features."""
import numpy as np
import torch


def training_seeds(worker, repeat=False):
    if repeat:
        start = (53000, 54000)[worker]
        return list(range(start, start+256))
    start = (47000, 49000)[worker]
    return list(range(start, start+1024))


def features(z, entropy, *, compact=False):
    """Keep the first two moments in both fits, in the original archive order."""
    blocks = [z.mean(1), z.square().mean(1)]
    if entropy is not None:
        blocks.insert(0, entropy[:, None])
    if not compact:
        blocks.append(z.diff(dim=1).square().mean(1))
    return torch.cat(blocks, dim=1)


def fit(x, direct, refined, *, latent_penalty=1.):
    """Ridge on paired loss reductions. Omit the intercept for within-batch ranking."""
    def loss(rows):
        return np.array([r["nll"]/r["scored_tokens"] if r["scored_tokens"] else np.nan
                         for r in rows])

    if len(direct) != len(x) or len(refined) != len(x):
        raise ValueError("Invalid training pair count")
    return fit_targets(x, loss(direct) - loss(refined), latent_penalty=latent_penalty)


def fit_targets(x, y, *, latent_penalty=1., entropy_penalty=.001):
    """Fit the same selector to a signed benefit for each training draft."""
    if y.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError("Invalid training features or target shape")
    keep = np.isfinite(y)
    if keep.sum() < 2:
        raise ValueError("Insufficient scoreable training pairs")
    x, y = x[keep].astype(np.float64), y[keep]
    mean, scale = x.mean(0), x.std(0).clip(min=1e-6)
    x = (x-mean)/scale
    for value in (latent_penalty, entropy_penalty):
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Expected positive finite penalties")
    penalty = np.full(x.shape[1], latent_penalty, dtype=np.float64)
    penalty[0] = entropy_penalty
    coef = np.linalg.solve(x.T @ x + len(x)*np.diag(penalty), x.T @ (y-y.mean()))
    return np.stack((mean, scale, coef)).astype(np.float32)


class Predictor:
    def __init__(self, params):
        self.mean, self.scale, self.coef = params

    def __call__(self, z, entropy):
        self.last = features(z, entropy, compact=self.coef.numel() == 1 + 2*z.size(-1))
        return ((self.last-self.mean)/self.scale) @ self.coef
