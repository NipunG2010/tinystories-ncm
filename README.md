# TinyStories NCM

How much faster can a next-concept model generate short passages, and what does it give up in variety and continuity? This repository studies that question using the released [HazyResearch NCM](https://github.com/HazyResearch/ncm), [TinyStories GPT-Neo](https://huggingface.co/roneneldan/TinyStories-33M) and [Sparse NCM](https://github.com/skal65535/ncm/tree/sncm) checkpoints.

[Short report](TINYSTORIES_REPORT.md) · [Calibration protocol](TINYSTORIES.md#early-concept-calibration) · [Research log](TINYSTORIES.md) · [Sweep measurements](results/tinystories/diversity-v1/pooled.json)

## Results from the temperature sweep

Each setting generated 2,048 excerpts on two Tesla T4s. Throughput is per GPU at batch size 16, including text decoding. Generation perplexity (PPL) measures predictability under GPT-2. Distinct-3 measures the fraction of unique word triples across excerpts.

| System | Words/s | GPT-2 PPL | Distinct-3 |
|---|---:|---:|---:|
| GPT-Neo with KV cache | 2,440 | 14.19 | 60.07% |
| SNCM with the released training sampler | 12,495 | 247.93 | 63.95% |
| Refined NCM, first two predictions at 1.25 | 10,010 | 15.47 | 48.59% |
| Direct NCM with cleanup, first two at 1.00 | 13,733 | 15.50 | 46.11% |

Direct decoding skips a full-resolution refinement pass. A learned predictor conditions neighboring early concepts, then two parallel edits and a duplicate filter repair the draft. Most of the original diversity gap came from reusing phrases across stories. Characters still change names and roles.

These are exploratory comparisons of different pretrained systems. NCM and SNCM used CUDA graphs, while GPT-Neo used cached generation. Parameter counts, training histories and tokenizers differ. The speed ratios apply to these implementations. No independent human preference study has been conducted.

## Run a small benchmark

Use Python 3.11 or newer in a virtual environment. Select a PyTorch build appropriate for your hardware. The first benchmark downloads pinned public checkpoints and validation data into `.cache/`. CPU execution is supported.

```sh
python -m pip install -r requirements.txt
python tests/check_tinystories.py
python kaggle/tinystories.py --out results/tinystories/local --samples 4 --batch 4 --seeds 42 0 1
python tests/check_tinystories.py results/tinystories/local
```

Choose a fresh output directory for each run. This small benchmark exercises the original hierarchy and GPT-Neo. The edited variants need additional checkpoints.

## Reproduce the GPU studies

1. [Train the neighbor predictor](kaggle/coupling.py) and [parallel editor](kaggle/edits.py) using the procedures in the [research log](TINYSTORIES.md#can-neighboring-concept-choices-improve-generation). Exact replay requires the original private checkpoints. The loaders verify their hashes in [coupling.py](kaggle/coupling.py) and [verify_edits.py](kaggle/verify_edits.py).
2. Run `python kaggle/package_tinystories.py --diversity` to build a private dual-T4 script. Packaging does not submit a job. The supplied metadata references the original private Kaggle inputs. Other accounts need their own input references and verified checkpoint hashes.
3. After running the job, extract each worker archive into its own `worker0/` or `worker1/` directory under a fresh run folder. Run `python tests/check_diversity.py <run-folder>` to audit and pool the results.

The repository includes selected summaries and review samples. Full worker archives, generated bundles, model weights, and local viewers stay outside Git.

The [upstream runtime](runtime/) comes from [HazyResearch NCM at af2cf6f](https://github.com/HazyResearch/ncm/tree/af2cf6f63d4b4a1f8b0906a16388d6753f240992) under its [MIT license](runtime/LICENSE). Local changes support early exit and preserve FP32 in the first learned upsampler to prevent overflow. Model and dataset terms apply separately. The SNCM loader downloads and verifies the authors' pinned training bundle before importing inference code.
