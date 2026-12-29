"""Use exported TinyStories specializations with the original cached PyTorch sampler."""
from contextlib import contextmanager

import numpy as np
import torch
from torch.nn import functional as F


@contextmanager
def residuals(model, path, arm, width=14336, replica=None):
    """Install one trained arm for cached generation, then restore the original model."""
    if arm not in ("shared", "specialists") or model.training:
        raise ValueError("Choose one trained arm and an eval-mode model")
    device = next(model.parameters()).device
    weights = []
    with path.open("rb") as f:
        for i in range(9):
            pair = []
            for shape in [(12, 768, width), (12, width, 768)]:
                a = np.load(f, allow_pickle=False)
                if replica is not None:
                    if a.ndim != 4 or not 0 <= replica < a.shape[0]:
                        raise ValueError("Missing replica")
                    a = a[replica]
                if a.shape != shape or a.dtype != np.uint16:
                    raise ValueError("Invalid residual weights")
                if (i == 0) == (arm == "shared"):
                    pair.append(torch.from_numpy(a).view(torch.bfloat16).to(device=device, dtype=torch.float32))
            if pair:
                weights.append(pair)
        if f.read(1):
            raise ValueError("Trailing data in weights")

    def hook(layer):
        def add(module, inputs, output):
            h, = inputs
            if h.size(1) == 1:
                return output  # EOS prefix
            if h.size(1) not in model.levels[1:]:
                raise ValueError("Requires one cached level per call")
            level = model.levels.index(h.size(1))
            up, down = weights[0 if arm == "shared" else max(0, level-4)]
            residual = F.gelu(h @ up[layer], approximate="tanh") @ down[layer]
            return output + residual / (width/768)**.5
        return add

    handles = []
    try:
        for i, block in enumerate(model.transformer.blocks):
            handles.append(block.mlp.register_forward_hook(hook(i)))
        yield
    finally:
        for handle in handles:
            handle.remove()
