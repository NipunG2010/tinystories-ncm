# One DGX Spark session for NCM allocation

Use a private, fresh directory on one GB10. This kit measures inference
on two frozen checkpoints. It does not need Kaggle credentials, training
data or a second GPU. Keep the inputs and returned measurements private.
The generated passages are part of the audit archive.

## Launch

Build locally with `python kaggle/package_spark.py` from the research
checkout containing the verified training archives. Transfer only
`results/tinystories/spark-kit/NCM-Spark-v1.zip`. Before starting the
reservation, arrange a Linux ARM64 NVIDIA PyTorch environment with
working GB10 CUDA support, Python 3.11 or 3.12, Internet access to
Hugging Face and at least 15 GiB free after environment setup.
Preserve the vendor PyTorch installation. In a fresh directory run

```sh
unzip NCM-Spark-v1.zip
python -m pip install hydra-core==1.3.2 einops==0.8.1 transformers==4.57.3
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); print(torch.ones(16,device='cuda').sum())"
python kaggle/launch_spark.py
```

The launcher starts a 5 h 30 min watchdog including downloads and scoring.
Environment setup, packaging and copying the ZIP back take additional time.
Start promptly. If the lease includes provisioning time, leave at least
5 h 40 min when launching. The script stops after the experiment and
does not terminate the instance. Save `spark-v1.zip` and the log before
releasing the instance. A partial archive is for debugging only.

## What the test measures

The two checkpoints run sequentially. Use the same fitted predictor
matrices as the archived batch-16 FP16 experiment. Verify eager versus
graph equality and guard against draft reuse. Run one rotation of 56
development policies and a disjoint rotation of 57 calibration policies
per checkpoint. Use only GPT-2 in these two stages.

For each width k from zero through sixteen, take the sum of the top k
latent predictions divided by sixteen. Subtract its development mean
and the measured mean GPT-2 loss at that width. Subtract the width's
mean generation time multiplied by a shared price. Choose the highest
result, breaking ties toward fewer passes. The price is the smallest
nonnegative value found by bisection that meets the development mean
time of latent 8/16. As the price increases, the maximizing choice's
cost cannot increase, by adding the two optimality inequalities. This
argument concerns estimated costs. Actual synchronization, ranking even
at zero or sixteen, and dispatch can consume the entire margin.

Freeze this rule before calibration. Measure its actual calibration
time and use it to fit the best GPT-2 mixture of all 56 static controls,
including latent widths 1–15 and the original and tuned full predictors
at 8 and 12. The separate replication compares latent 12/16 to its own
mixture of 37 controls without trained rankings. Freeze both mixtures
and assignments for both checkpoints before testing.

Choose 9, 6, 3 or 1 complete rotations of 59 paths using elapsed
calibration time and the remaining clock only. Reserve 420 seconds
plus 65% above the scaled calibration time for scoring and variability.
These estimates do not guarantee completion. At one rotation, treat the
result as a pilot. Each rotation covers 944 fresh drafts per checkpoint.
The width histogram, policy rankings, times, exact output tokens, scores,
and schedules support a separate local audit.

Report the adaptive test and the latent replication separately. For each
test require full coverage, a mean time ratio in [0.98, 1.02] against its
executed schedule and positive lower marginal 95% bounds for executed
loss gain, gain at equal time and time savings at equal loss on both
checkpoints under GPT-2 and Pythia. Use 10,000 paired batch resamples
conditional on the session, gate and calibration. Record p95 latency,
repetitions and Distinct-3 separately. The gate optimizes predictability
only. The run cannot establish preserved quality or human preference.
Report failures and inspect the archive before counting any result.
