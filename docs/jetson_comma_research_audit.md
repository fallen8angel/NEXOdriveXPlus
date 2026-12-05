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
