# Attention Kernel Portability

Does the fastest attention backend on one GPU stay the fastest on another?

This repository benchmarks 10 prefill and 6 KV-cache decode implementations
(FlashAttention-2 and 3, FlashInfer, cuDNN, Triton, PyTorch SDPA and others) on
six NVIDIA GPUs: A100, A10, L40, L40S, H100 and RTX 5090.

**[Paper (PDF)](paper/main.pdf)** · **[Article](https://srivatsan6923.github.io/projects/attention-kernel-portability/)** · **[Measurements (v1.3)](https://github.com/Srivatsan6923/attention-kernel-portability/releases/tag/v1.3)**

## Findings

A backend counts as the winner of a configuration only if the runner-up is at
least 10% slower and a 95% bootstrap interval on that gap stays above 1.

| | Prefill | Decode |
|---|---:|---:|
| Configurations with a clear winner | 28.6% | 34.0% |
| Winner changes between Ampere, Ada and Hopper GPUs | 27 of 64 (42%) | 29 of 289 (10%) |
| Cost of reusing another GPU's choice, median | 1.00× | 1.00× |
| Cost of reusing another GPU's choice, worst 5% | 1.61× | 1.32× |

- **Most configurations have no clear winner.** The top two backends are
  usually within a few percent of each other.
- **Prefill winners change between GPUs about four times as often as decode
  winners.** At large batch the leading decode kernels run close to the
  memory-bandwidth limit, which leaves little room for the ranking to change.
- **Short calls measure the host as well as the GPU.** Eager timings of short
  calls can be dominated by launch overhead: a batch-1 decode call on the H100
  takes about 102 µs eager and 10–13 µs in a CUDA graph. 14 of the 27 prefill
  winner changes are calls under 100 µs.

![Winner-change rate and reuse cost](figures/figB_transfer.png)

## Repository layout

```
akp/                    benchmark and analysis package
  impls.py              the attention implementations behind one interface
  bench.py, check.py    timing, correctness checks and kernel tracing
  run.py, preflight.py  sweep runner and per-GPU readiness check
  analysis.py           raw measurements -> per-configuration results
  ledger.py             the headline numbers, with intervals and coverage
  figures.py            the three figures in figures/
  vendor/               the Triton fused-attention tutorial kernel
env/                    pinned Docker image for the sweeps
scripts/                sweeps on a single GPU host, provenance and NUMA checks
  nrp/                  the same sweeps as Kubernetes jobs
tests/                  unit tests
figures/                the three main figures (PDF and PNG)
paper/main.pdf          the paper
```

## Reproduce the analysis

The measurements are in release
[v1.3](https://github.com/Srivatsan6923/attention-kernel-portability/releases/tag/v1.3)
with SHA-256 checksums. No GPU is needed for this part; it takes about two
minutes on a CPU.

```bash
pip install -e ".[dev]"
sha256sum -c SHA256SUMS.txt
unzip akp-measurements-v1.zip
python -m akp.analysis ../akp-measurements-v1/raw --out results/processed
python -m akp.ledger
python -m akp.figures results/processed --out figures
```

`python -m akp.ledger` prints every headline number with its interval and
coverage. `DATA_README.md` in the release lists the values it should print.

## Run new measurements

Use the pinned image in `env/Dockerfile`. A quick check of the pipeline on one
GPU:

```bash
pytest tests/ -q
python -m akp.preflight
python -m akp.run --grid smoke
python -m akp.analysis results/raw
```

`scripts/run_gpu.sh` runs the full sweep on a single GPU host, and the
files in `scripts/nrp/` run it as a Kubernetes job. Pin each process to the GPU's
NUMA node; on a two-socket host this cut run-to-run variation by more than
three times.

## Scope

Latency is one attention call with inputs already in place, not end-to-end
serving latency. Every comparison is a ranking within one GPU. The Python
packages are identical on every GPU, but the drivers differ (570 to 595), and
some repeats ran as parallel jobs whose host is not recorded. The Triton kernel is the fused-attention tutorial
kernel with a BF16 change; FlashAttention and FlashInfer are the unmodified
libraries.

## License

See [LICENSE](LICENSE).
