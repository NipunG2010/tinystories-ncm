"""Time three allocation budgets with the two frozen 4,096-pair selectors."""
import argparse
from pathlib import Path

import torch

import gain
import rescore
import tinystories as ts
import transfer
import transfer_timing as timing


LEARNED = tuple(f"gain12_{k}" for k in timing.COUNTS)
CONTROLS = (*timing.EXPANDED_FIXED, *timing.FULL_ROUTES)
PLAN = timing.Plan((*CONTROLS, *LEARNED), (120000, 122000), calibration=80, test=640)
FITS = (timing.READER_FIT, timing.SMALL_FIT)


def params(worker):
    return (timing.reader_params, timing.small_params)[worker]()


@torch.inference_mode()
def main(out, worker):
    out.mkdir(exist_ok=False)
    runtime = transfer.load(worker)
    transfer.batch(runtime, 124000+worker, 2, verify=True)
    selector = gain.Predictor(torch.from_numpy(params(worker)).cuda())
    groups = timing.run_batches(runtime, worker, out, PLAN, dict.fromkeys(LEARNED, selector),
                                worker, 124002+worker, frozen_fit=FITS[worker])
    del runtime
    ts.score_gpt2(groups, "cuda")
    for name, data in groups.items():
        ts.save(out/f"{name}.json", data)
    scores = rescore.score_policies(groups, PLAN.calibration*timing.BATCH, worker)
    ts.save(out/"pythia.json", scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("worker", type=int, choices=(0, 1))
    main(**vars(parser.parse_args()))
