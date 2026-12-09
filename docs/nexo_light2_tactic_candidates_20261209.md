# Light2 bounded tactic candidate study

## Rationale and decision

The Carrot upstream builder at 40d6e529a8c6352b6ecbf15689f7b13499c74ae0
uses a TRT version/device-keyed timing cache. Its comments document a
Lebowski build changing from 254s to 173s with a warm cache; this is not
a measured Light2 hit rate or proof of lower peak memory. The 47s Light2
success has no recorded cache-hit, starting RAM or workspace evidence.

The reviewed XPlus catalog lists N16 814591107B, Light speed 792305602B,
Flip Flop 768750198B and Light speed 2 768749892B. These are ONNX file
sizes, not build-memory requirements. Do not assume N16 is a small
warm-up model or switch production model selection.

Instead reuse the existing pinned Light2 prepatch identity and the
shape-inference technique already used in carrot_external_split.py.
Extract individual exact static Conv, MatMul and Gemm nodes from the
patched graph, preserving selected original weights, shapes, dtypes,
attributes and opsets. Deduplicate by static operator signature (not
weight content), prioritize repeated signatures, and cap extraction at
12 models, 20 MiB per serialized model and 64 MiB total. Individual
tensor estimate is capped at 16 MiB. These are output/shape bounds,
not guarantees of actual TRT working memory. Unknown shapes, unsupported
types, dynamic weights and unsafe external storage are rejected.

## CPU-only workstation usage

On a separate workstation with enough RAM and ONNX installed, use an
already reviewed copy of the upstream-patched Light2 ONNX
(SHA256 9f6f01081942f93cd9175a51d69b98f44427d86f1461083e686496c21e766f96).
Run the standalone carrot_light2_seed_candidates.py with the patched
file and a new output directory as its two positional arguments.
No network, CUDA, TensorRT, live cache, service or vehicle calls occur.
It runs full-graph shape inference, which may need substantial RAM;
do not run this extraction on the vehicle Jetson. It writes standalone
ONNX research fragments and an inventory containing per-file SHA256,
size, signature, repeated-node count and explicit nonauthorization flags.
No completed inventory means no completed extraction.

A single-layer graph can choose different tactics from a fused full
network. Matching dimensions, dtype and attributes do not establish
a timing-cache hit, engine parity, or memory reduction. Actual model
extraction has not yet been run; no real candidate or seed obtained.
Local compilation passed and 13 dependency-free tests passed; two
ONNX-dependent fixture tests were skipped locally (ONNX unavailable).
The full repository CI must run before merge.

## Next gates (not implemented by this change)

1. Inspect real extracted candidates and their exact hashes off device.
2. Integrate a small-model build study into the existing guarded
   disposable worker framework, not a new unguarded GPU entry point.
   Reuse pinned native builder and private cache; preserve 6.5 GiB start
   and 2 GiB runtime guards, live Offroad/AI-off, NCM checks, shared lock,
   disk and deadline limits, and no automatic retry. Do not stop services
   or alter swap/power settings here.
3. Measure actual cache acceptance, hits where observable, elapsed time
   and peak RAM before considering one independently reviewed Light2 warm
   build. Cache acceptance alone is not evidence of a tactic hit.
4. Retain existing full-model CPU/GPU state parity for 3 and 140 frames,
   graph anchor checks, and separate paced 20 Hz and physical HUD
   acceptance. Never activate production or vehicle control from these
   research artifacts.

Do not import generated fragments into normal model/cache selection. No
existing runtime, package installer or safety logic is modified.
