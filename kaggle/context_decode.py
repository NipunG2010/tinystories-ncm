"""Reconsider weak parallel token decisions with a TinyStories bigram prior."""
import hashlib
from pathlib import Path

import numpy as np
import torch


VOCAB = 8192
TRAIN_BYTES = 16 * 1024**2
TRAIN_SHA256 = "ef78cd69be13944b8839176d7312aa26b88ff308dba9879e6667c76698ef3356"


def fit(path):
    """Estimate log P(right|left)/P(right), backed off to the unigram.

    Use only the pinned prefix of train_bpe_8192.bin. The two special
    IDs never contribute a transition. Store clipped scores in 64 MiB.
    """
    with Path(path).open("rb") as stream:
        raw = stream.read(TRAIN_BYTES)
    if hashlib.sha256(raw).hexdigest() != TRAIN_SHA256:
        raise ValueError("Unexpected TinyStories training prefix")
    ids = np.frombuffer(raw, dtype="<u2")
    if ids.max() >= VOCAB:
        raise ValueError("Unexpected token vocabulary")
    counts = np.bincount(ids, minlength=VOCAB).astype(float)
    counts[:2] = 0
    prob = (counts + 1)/(counts.sum()+VOCAB)
    # Sort packed keys to avoid a second dense vocabulary-by-vocabulary array.
    packed = ids[:-1].astype(np.int32)*VOCAB + ids[1:]
    keys, freq = np.unique(packed, return_counts=True)
    left, right = np.divmod(keys, VOCAB)
    table = np.empty((VOCAB, VOCAB), np.int8)
    table[:] = np.rint(24*np.log(64/(counts + 64)).clip(-5, 5))[:, None]
    scores = np.log((freq/prob[right] + 64)/(counts[left] + 64))
    table[left, right] = np.rint(24*scores.clip(-5, 5))
    table[:2] = 0
    table[:, :2] = 0
    return torch.from_numpy(table)


def choose(values, ids, table, weight):
    """One even/odd sweep. Each substep optimizes nonadjacent positions in parallel."""
    best = ids[..., 0].clone()
    if weight == 0:
        return best
    editable = best.gt(1) & best.eq(0).cumsum(1).eq(0)
    for parity in (0, 1):
        # EOS, padding and the context outside either boundary have neutral scores.
        padded = torch.nn.functional.pad(best, (1, 1))
        left = padded[:, parity:-2:2, None]
        right = padded[:, parity+2::2, None]
        options = ids[:, parity::2]
        bonus = table[left, options].float() + table[options, right].float()
        scores = values[:, parity::2].float() + (weight/24)*bonus
        index = scores.masked_fill(options.le(1), -torch.inf).argmax(-1, keepdim=True)
        token = options.gather(-1, index).squeeze(-1)
        best[:, parity::2] = torch.where(editable[:, parity::2], token, best[:, parity::2])
    return best


def decode(logits, table, weight):
    """Decode a batch using the eight highest-scoring alternatives per position."""
    if logits.shape[-1] != VOCAB or table.shape != (VOCAB, VOCAB):
        raise ValueError("Expected the TinyStories BPE vocabulary")
    if weight == 0:
        return logits.argmax(-1)
    return choose(*logits.topk(8, dim=-1), table, weight)
