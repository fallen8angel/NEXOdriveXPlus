# Carrot-first Light Speed 2 reuse, 2026-12-07

## Reviewed upstream and device evidence

Compare Carrot `ajouatom/openpilot` carrot-wip abbe9fa525cbd420188f91623fd11580698d7dac
with the successful Light Speed 2 release 7c6be06a5b67b49f48b4a68a5a73336ff199c529.
The following upstream blobs are unchanged between these revisions and the
existing XPlus reviewed Light2 source tree already contains the identical first four:

| Upstream path (under third_party/jetlink/jetlink unless noted) | Git blob |
| --- | --- |
| server/backends/trt/build.py | cd750be7aa5fa4639451d03346f1797950458270 |
| server/cache.py | c64100e418fd1593a60e0fb83baa1efc117b4ecb |
| server/platform.py | 9d27fcc1a30efd665c3d16f7b8f1090a7c797ab6 |
| onnx_patch.py | 9fdd469b27b4dc4595d3cccb79aa817c8c07a156 |
| tools/jetlink/prepare_cache.py (repository root) | 9578151e70fa95cf13d0cc415b47e934df5e1a27 |

Do not rewrite these implementations. Upstream platform.available_bytes excludes
swap because GPU pinned allocations cannot page out; a larger swap file is not
proof of a successful build. Upstream build_host_bundle.py exports committed
source, not a device-specific engine. The release manifest pins ONNX and runtime
bundle, not an independently authenticated plan. No actual donor engine was obtained.
The published 47-second build and 120-second stationary run in
docs/light_speed_2_model_20261105.md are upstream evidence, not XPlus acceptance.
The exact successful donor memory peak and complete runtime identity are unknown.

XPlus owner logs show aarch64, Orin Nano Super, L4T 36.4.7, TRT 10.3.0,
CUDA binding runtime 12090, driver 12060, 8 SMs, ~7.4 GiB usable RAM and MAXN_SUPER.
The original native build (83.8 s) and native separate prepatch build (84.3 s)
both stopped below the 2 GiB host memory guard; five other full builds also
stopped at that threshold. This is not an observed OOM or proof of the
maximum memory needed. No GPU parity or activation. No unchanged retry by default.
The local plan inventory has no claimed Light2 match. USB passive observation is
not high-load validation. Maintain all existing Offroad, memory and transport gates.

## Reuse an independently authenticated existing plan

Reuse the existing XPlus guarded import (adapted from upstream prepare_cache.py)
rather than adding a second cache installer. The owner or trusted producer must
supply the actual engine, its original JSON sidecar, and a producer-authenticated
provenance JSON with model_sha256, patched_sha256, producer_commit, runtime,
plan_bytes, plan_sha256 and metadata_sha256. The runtime must record device,
device_model, multiprocessors, device_memory_bytes, l4t_package, trt_version,
cuda_runtime, cuda_driver. The producer must verify the original ONNX, patched
input and plan build identity and independently communicate the digest of that
exact provenance JSON through a trusted channel. A checksum calculated from an
untrusted download is NOT authentication. The plan is executable data.
Current exact runtime identity matching is retained; small device-memory
reporting differences between boots may reject an otherwise plausible donor,
and require explicit evidence/review, not an automatic relaxation.

Keep the three files beside each other in a supported protected DATA research
inventory directory (for example cache/nexo-carrot-research), not the active
engine cache; use suffixes .plan, .json, .provenance.json. The read-only guarded
CLI --reviewed-plan-audit takes the relative .plan path and independently
obtained --provenance-sha256. It checks the metadata digests, model contract,
producer runtime fields and file size without loading CUDA or the plan. It
does not hash the plan, attest the producer, verify compatibility, or authorize
execution. Only the existing explicit --reviewed-plan research path performs
full plan hashing, exact live runtime comparison and isolated numerical replay.
Neither path changes the operational model, service, production cache or CAN.

The existing --upstream-audit now also summarizes fixed historical whole-model
receipts and reports why unchanged retries should be avoided. All reported
history is advisory. Continue split experiments only as a fallback after
upstream reuse and evidenced incompatibility review; never promote a mismatched
model or disable protection. The current change is source/metadata only.
