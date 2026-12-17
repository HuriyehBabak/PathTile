# PathTile: Analysis and Offline Autotuning of CUDA Kernels for Short Depthwise Conv1D

This repository contains CUDA/PyTorch implementations, benchmark scripts,
and analysis utilities for short depthwise one-dimensional convolution
(Conv1D) in S4ConvD. Saved experimental measurements are maintained
separately and are not included in the current Git checkout.

The study evaluates three training paths separately:

- Forward propagation (FWD)
- Input-gradient computation (dX)
- Weight-gradient computation (dK)

Repository: https://github.com/HuriyehBabak/PathTile

## Kernel designs and PathTile

The evaluated kernel families are **Naive, global-memory-coalesced (GMC),
Shared-memory-tiled, and Warp-tiled**. Their comparison examines changes
in execution mapping, operand staging, and reduction organization.

Warp-tiled FWD/dX maps complete `(batch, channel)` sequences to warps.
Warp-tiled dK uses batch-tile parallelism, tap packing, hierarchical
warp/block reduction, and atomic accumulation of block contributions.
The specialization targets `L <= 48` and `K <= 48` in FP32.

**PathTile selects launch configurations within the Warp-tiled family.**
It does not choose among the four kernel families.

For each GPU, PathTile uses 20 tuning shapes to select one configuration
independently for FWD, dX, and dK. These configurations are frozen before
evaluation on ten held-out shapes per GPU. Deployment performs no
shape-dependent configuration search or selection.

## Reconstruct the primary results (CPU only)

Reconstruction requires this revised source tree and two measurement archives:

- `pathtile-measurements-20261028.tar.gz`: original benchmark measurements,
  available from [release v1.0-artifact](https://github.com/HuriyehBabak/PathTile/releases/tag/v1.0-artifact).
- `pathtile-e2e-125515-logs.tar.gz`: saved measurements from the six
  paired-backend training runs (job `125515`).
  The archive includes timing logs, training histories, test
  metrics, manifests, correctness checks, and source snapshots.
  Individual predictions, raw datasets, and model checkpoints
  are excluded. Test RMSLE values are reconstructed from the
  saved per-run metric files.

  SHA-256:
  `37a162ee6299e6732766864684594fe09ad41bccc88fd0e0f388238dc22c44bc`

Use a fresh checkout and a separate Python environment. Keep the archives
and the environment outside the checkout.

From the repository root, extract the measurement inputs using their actual
local paths:

```bash
tar -xzf /path/to/pathtile-measurements-20261028.tar.gz
tar -xzf /path/to/pathtile-e2e-125515-logs.tar.gz results/end_to_end/imputed_final_125515
```

Use this revised source tree for the corrected end-to-end reconstruction.
The historical `v1.0-artifact` source tag (commit `c4fd94c`) belongs to
the earlier end-to-end artifact. The corrected training measurements are
restored under `results/end_to_end/imputed_final_125515/`.

The following commands reconstruct aggregates from saved measurements,
regenerate figures and tables, and run artifact consistency checks.
They do not repeat GPU benchmarks or independently validate the GPU
measurement procedure.

From the repository root:

```bash
python -m pip install -r artifact/analysis-requirements.txt
```

### Reproducing Figure 8

Figure 8 uses the original three-panel visualization implemented
in `scripts/rebuild_audited_e2e.py`. The main reconstruction
pipeline invokes this script using the interpreter specified
by the `FIG8_PYTHON` environment variable.

To reproduce the manuscript visualization with the tested
plotting-library versions, create a separate Python 3.13
environment outside the repository.

```bash
python3.13 -m venv --without-pip "$HOME/s4convd-fig8-env"

python -m pip --python "$HOME/s4convd-fig8-env/bin/python" install \
    numpy==2.3.5 pandas==2.2.3 matplotlib==3.10.8

export FIG8_PYTHON="$HOME/s4convd-fig8-env/bin/python"
```

The separate environment preserves the plotting configuration
used to reproduce Figure 8. The underlying measurements remain
unchanged. If `FIG8_PYTHON` is unset, the main Python interpreter
is used and visual differences may occur.

### Run the complete reconstruction

```bash
python -m scripts.rebuild_artifact --project-root .
python -m scripts.check_archive_manifest --project-root .
```

Successful completion includes:

```text
Artifact verification: PASS
Full CPU-only artifact rebuild: PASS
```

The rebuild writes a verification report to:

```text
artifact/verification_report.md
```

See `artifact/REPRODUCIBILITY.md` for measurement commands and scope,
and `artifact/ENVIRONMENT.md` for recorded software versions.

Supplementary experiments have separate measurement outputs.
A successful primary artifact rebuild should not be interpreted as
verification of those outputs unless they are explicitly covered
by its producers and checks.
## Primary performance results

The primary workload is:

```text
B=16384, H=128, L=48, K=48, FP32
```

Aggregate latency is the **sum of independently measured FWD, dX, and dK
latencies**, not a directly timed training step.

| GPU | PyTorch aggregate (ms) | PathTile aggregate (ms) | Speedup | Frozen configuration |
|---|---:|---:|---:|---|
| A100 PCIe 40 GB | 47.424 | 11.283 | 4.20x | 16 / 16 / 128 |
| RTX A6000 | 56.723 | 15.212 | 3.73x | 16 / 16 / 128 |
| V100 32 GB | 54.886 | 13.585 | 4.04x | 16 / 16 / 256 |

Configuration entries specify FWD warps per block, dX warps per block,
and dK threads per block, respectively.

Across 30 held-out shape–GPU cases, frozen PathTile configurations achieve:

- **0.312% mean configuration regret**
- 26/30 cases within 1% of the best-tested reference
- 29/30 cases within 2% of the best-tested reference

The reference selects the best measured per-shape configurations within
the same finite candidate space. It is not a global optimum over arbitrary
kernels or launch configurations.

The pooled global-static policy achieves 1.231% mean regret.
The selected GPU-dependent configuration difference is concentrated
in the dK thread-block size.

## Framework and compiler comparisons

Comparisons include PyTorch and, where supported, `torch.compile`,
Triton 3.6, and the evaluated TVM-TIRx 0.25.0.post1 implementation.

| GPU | Triton aggregate (ms) | TVM-TIRx aggregate (ms) | PathTile aggregate (ms) |
|---|---:|---:|---:|
| A100 PCIe 40 GB | 21.774 | 11.518 | 11.283 |
| RTX A6000 | 31.766 | 19.702 | 15.212 |
| V100 32 GB | Unavailable in evaluated environment | 19.918† | 13.585 |

These comparisons characterize the tested implementations and
configurations, not the general performance limits of the frameworks.

† The V100 TVM-TIRx result passed correctness and fixed-schedule checks,
but its maximum within-trial phase coefficient of variation (5.247%)
exceeded the predefined 5% diagnostic threshold. The evidence is retained
with the status `QUALIFIED_WITH_CAVEAT`.

**Timing boundary:** Primary PathTile candidate measurements exclude
compilation, allocation, validation, and dK output initialization.
The atomic dK kernel requires a zero-initialized output buffer.
Separate reduction and packing experiments report measurements that
include initialization.

## Controlled dK tap-packing ablation

A controlled experiment compares jointly processing one, two, or four
filter coefficients. Within each GPU, the variants retain the same
launch grid, thread-block size, batch-tile size, and global accumulation
strategy.

At the primary workload:

| GPU | Pack 1 kernel (ms) | Pack 2 kernel (ms) | Pack 4 kernel (ms) | Pack 4 speedup over Pack 1 |
|---|---:|---:|---:|---:|
| A100 | 9.894 | 6.185 | 4.177 | 2.37x |
| RTX A6000 | 12.687 | 7.582 | 5.478 | 2.32x |
| V100 | 14.743 | 9.059 | 6.022 | 2.45x |

Measurements use three trials, 50 warm-up executions, and 100 measured
executions. All variants pass the tested main and edge-case checks.

On RTX A6000, four-tap packing reduces:

- Executed warp instructions by approximately **58.4%**
- Shared-memory load instructions by approximately **37.3%**

Achieved occupancy remains nearly unchanged: 24.92% versus 24.87%.
These instruction counts are not measurements of physical memory traffic.

Additional checks include:

- A100 warm-up sensitivity: the speedup remains approximately 2.35x
  with 200 warm-up executions.
- RTX A6000 filter-length sweep: 1.80–2.32x kernel speedups across
  `K = 8, 13, 16, 32, 48`.
- RTX A6000 batch-size sweep: 2.32–2.49x kernel speedups across
  `B = 64, 1024, 4096, 16384`.

Four-tap packing is already part of the primary Warp-tiled implementation.
These ablation speedups are not additional gains over the headline results.

## Flash-DWC comparison

A separate experiment compares FP32 dK on RTX A6000 with Flash-DWC,
pinned to commit:

```text
74d31d8fae0fb189385c0b8bc39e11d7e81ba408
```

External repository: https://github.com/GilgameshXYZ123/Flash-DWC

The experiment evaluates `B = 64, 1024, 4096, 16384` with
`H=128` and `L=K=48`, sweeping the tested partition parameter `GZ`.

At the primary workload, the best-tested Flash-DWC configuration
with `GZ=4096` gives:

| Scope | PathTile (ms) | Flash-DWC (ms) | Flash-DWC speedup |
|---|---:|---:|---:|
| Native layout | 5.450 | 2.844 | 1.92x |
| Input reuse | 5.452 | 4.141 | 1.32x |

Both scopes include output initialization.

Native-layout timing assumes inputs are already in each implementation's
required layout. Input-reuse timing assumes a pre-existing converted input
activation and includes the required upstream-gradient and output
conversions. It excludes the cost of creating and retaining the reused
input representation.

Flash-DWC achieves lower best-tested mean latency in both scopes at all
four tested batch sizes. These results establish a performance limitation
of the evaluated PathTile dK implementation.

Numerical checks use a direct CPU FP64 reference computed from the same
FP32 inputs, with `atol=1e-3` and `rtol=5e-4`. Agreement depends on the
Flash-DWC configuration and input. The primary-workload configuration
reported above passes all three final-output checks in both scopes;
these checks do not cover every timed invocation.

The comparison covers dK on RTX A6000. It does not establish relative
FWD, dX, or complete training performance.

## End-to-end training

Three paired, serial S4ConvD training trials on RTX A6000
(job `125515`, seeds 0, 1, and 2) use the corrected
`temporal_logmse_trainmedian_v2` protocol. Each run contains five
epochs with 68 full training batches per epoch and a batch size
of 16384. Timing results summarize epochs 2–5.

Paired geometric-mean speedups over PyTorch are:

- **1.676x** for training-epoch wall time
- **1.683x** for recorded GPU-stage time

The epoch speedup corresponds to a **40.3% reduction** in training
wall time. Validation and checkpoint writing are excluded from
this timing.

Mean final test RMSLE is **0.519866** for PyTorch and **0.517397**
for Warp-tiled. The maximum absolute paired difference is
**0.003869353**. These measurements do not establish numerical
equivalence.

The RTX A6000 launch configuration matches the Default configuration.
The training comparison therefore does not isolate a separate
benefit from PathTile's offline configuration selection.

## Complementary P100 study

The Tesla P100 experiment uses an earlier implementation, a separate
Naive CUDA baseline, and a restricted profiling protocol.

Its 3.26x kernel and 1.29x epoch speedups are reported separately and
are not pooled with the primary results. Arithmetic-intensity and
effective-bandwidth estimates in that study are model-derived.

## Repository layout

- `kernels/`: CUDA/PyCUDA kernels and training integration.
- `benchmark/`: GPU measurement entry points.
- `results/`: measurements, correctness checks, and profiler outputs.
- `scripts/`: reconstruction, auditing, and verification tools.
- `paper/generate_final_figures.py`: figure and table generator.
- `paper/final_artifacts/`: generated figures and tables.
- `artifact/`: environment, provenance, and reproducibility documentation.
- `TACO_FIGURE_GUIDE.md`: manuscript figure guidance under its historical
  filename.

## Historical documentation

`EXTERNAL_BASELINES_FINALIZATION.md`, `FINAL_ARTIFACT_INTEGRATION.md`,
`PUBLICATION_FIGURE_UPGRADE.md`, `TVM_BASELINE_README.md`, and
`V100_STABILITY_REMEASUREMENT*.md` describe historical acquisition
and integration steps.

Use `artifact/REPRODUCIBILITY.md` and the corresponding measurement
metadata for the current reconstruction workflow. Historical patch
commands should not be treated as the primary reproduction procedure.