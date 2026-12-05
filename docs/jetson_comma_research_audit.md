# Comma official AI / Jetson research

Scope: disconnected offline diagnostics only. No changes to model selection, ONNX
weights, vehicle controls, services, USB-NCM or swap. No automatic package install.

Reviewed official commaai/openpilot master c06483b9696e1ba6996c3b4cd52db84259ad91a1
pins tinygrad/tinygrad 9ae5c0bd3d41b172e156ad3298b7be17d9321afe.
The pinned upstream tree contains CUDADevice and NVDevice implementations.
The Comma helper uses QCOM/USB+AMD:LLVM/CPU:LLVM/METAL; CUDA backend source
presence is not proof of Jetson compatibility. Do not retarget Chestnut PKLs.

Official model: openpilot/selfdrive/modeld/models/driving_supercombo.onnx
(Git LFS binary, 69699272 bytes, SHA256
962396e7909556af6a9c7bfb7ad6db01a8d2c8da0760379eb71efda004cb3548).
The current NEXO model is a different 60792584-byte binary.

## Read-only inventory

On the installed Jetson, with the existing SSH connection:

    cd /opt/carrot-jetlink/current
    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_research_audit

This collects package metadata in the executing interpreter, CUDA/NV backend
file presence (if tinygrad distribution metadata is available), device node names,
and selected meminfo fields. It does not import tinygrad, initialize CUDA, or
execute GPU kernels. Missing metadata does not prove a source checkout absent.

On a separate workstation with the project checkout and ONNX installed, acquire
the exact binary from the pinned official repository via Git LFS independently;
then inspect locally:

    python -m openpilot.tools.jetson.comma_research_audit --inspect-model /path/to/driving_supercombo.onnx

Reject wrong size, LFS pointers, symlinks and SHA mismatch. Inspect graph and
static tensor contract, metadata keys only; do not unpickle metadata, build,
run or publish a model. This command deliberately refuses Jetson installations.

## Memory and historical results

The existing native builder/parser checkpoint now captures a bounded
smaps_rollup read (PSS, Pss_Anon, Pss_File, Pss_Shmem where readable) and
Shmem/Cached/SReclaimable/SUnreclaim. No extra reads in the high-frequency
guard loop. RSS and PSS are overlapping observations; neither represents
complete GPU allocations, and their difference is not CUDA memory.
Missing evidence stays unavailable; no elevated access is requested.

In 7000's Offroad system diagnostic action, the inventory and saved native-140
vs native-split-140 evidence are displayed together without launching a trial.
The observed builder RSS/CMA/available-memory/time deltas are historical, not
a controlled A/B. The 2 GiB protection threshold is unchanged.

Next acceptance: confirm a reviewed Tinygrad installation and dependency
compatibility in an isolated lab environment; measure a bounded synthetic
kernel with synchronized timings, then independently review the exact official
ONNX I/O contract and compare against a CPU reference before attempting any
whole-model benchmark. No GPU backend compatibility, model numerical parity,
TensorRT-vs-Tinygrad speedup or vehicle readiness is asserted by this change.


## Python version gate and synthetic CUDA arithmetic

The exact upstream Tinygrad 9ae5c0bd3d41b172e156ad3298b7be17d9321afe
declares version 0.14.0 and requires Python >=3.11 in pyproject.toml.
The protected Jetson runtime is Python 3.10; do not upgrade it in place.
First run the new inventory (no imports of GPU libraries):

    cd /opt/carrot-jetlink/current
    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_tinygrad_smoke

The smoke tool requires a separately provisioned trusted Python >=3.11
(candidate paths are reported), and a local checkout of the reviewed
tinygrad/tinygrad repository containing the pinned commit at
/opt/carrot-jetlink/cache/nexo-comma-research/tinygrad-source.
Provision these separately on protected DATA, not on the system partition.
The tool does not install Python or packages, download sources, change
services, or alter the operational interpreter. Git archive reads the
exact pinned commit rather than the working tree; no pickle is loaded.

Only on the disconnected bench, with confirmed Offroad and external AI off:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_tinygrad_smoke --run --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

Uses the existing exclusive engine preparation lock, strict SSH guard,
Display Only config, 6.5 GiB initial RAM, 2 GiB runtime floor, 4 GiB DATA
reserve and a 180 second deadline. Isolated child uses a fixed 4096-element
FP32 arithmetic workload, 3 warmups and 10 measured results against exact
Python CPU arithmetic, with explicit CUDA device and synchronization.
Timing includes transfer, graph preparation and readback; not kernel-only.
Only a successful child with checked results records cuda_arithmetic_verified.
The saved receipt is not proof of whole-model inference, road readiness,
or a controlled TensorRT comparison. The 7000 view reads it without running
any test. Missing Python/source is reported as blocked, not CUDA failure.
