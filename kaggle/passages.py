"""Cache shared decoder candidates for the full reader study. No ratings or keys."""
import argparse
from pathlib import Path

import numpy as np
import torch

import gain
import transfer
import transfer_timing as t


def seeds(worker):
    start = 826000 + 500*worker
    return range(start, start+500)


def candidates(logits):
    values, ids = logits.topk(8, dim=-1)
    # topk need not return the ordinary argmax first when logits tie.
    ties = values[..., 0] == values[..., 1]
    if ties.any():
        ordered = logits[ties].argsort(dim=-1, descending=True, stable=True)[:, :8]
        ids[ties] = ordered
    assert torch.equal(ids[..., 0], logits.argmax(-1)) and torch.isfinite(values).all()
    return values, ids


@torch.inference_mode()
def main(out, worker):
    out.mkdir(exist_ok=False)
    runtime = transfer.load(0)
    runtime.pick_tokens = candidates
    predictor = gain.Predictor(torch.from_numpy(t.reader_params()).cuda())
    batches = seeds(worker)
    scores, choices, selected, drafts, features = [], [], [], [], []
    for seed in batches:
        torch.manual_seed(seed)
        pair, codes, order, _ = t.generate(runtime, t.initial_codes(runtime), "gain12_8", predictor)
        values, ids = pair
        assert values.dtype == torch.float32 and values.shape == (16, 128, 8)
        scores.append(values.cpu().numpy())
        choices.append(ids.cpu().numpy())
        drafts.append(t.draft_hash(codes))
        features.append(predictor.last.cpu().numpy())
        selected.append(np.isin(np.arange(16), order.tolist()))
        if len(drafts) % 100 == 0:
            print(worker, "batches", len(drafts), flush=True)
    np.savez(out/"passages.npz", logits=np.concatenate(scores), ids=np.concatenate(choices),
             features=np.concatenate(features), selected=np.concatenate(selected),
             drafts=drafts, seeds=list(batches), selector=t.READER_FIT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("worker", type=int, choices=(0, 1))
    main(**vars(parser.parse_args()))
