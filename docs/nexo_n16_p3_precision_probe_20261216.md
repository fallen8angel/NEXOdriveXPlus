# P0/P1: candidate 114 precision diagnosis (2026-12-16)

## Physical evidence, 9f4aa241
The existing strictly attached timing seed and supervised warm build succeeded.
GPU inference provenance is true; 4 synthetic FP16 input cases executed.
CPU vs rounded FP64 oracle max 0.00048828125; GPU max 0.0068359375 on ramp
and random, above the unchanged absolute tolerance 0.005. Zeros and constant
passed. This is an observed numerical difference, not proof of FP16
accumulation, and the ORT DRM discovery warning is not evidence of GPU failure.
The full model, actual GPU accumulation type and production readiness remain
unverified.

## P0 upstream and technical reference
ajouatom/openpilot carrot-wip c05440c4f45ce72fc77c1cca6fdf06f3070c8807,
third_party/jetlink/jetlink/server/backends/trt/build.py, blob
cd750be7aa5fa4639451d03346f1797950458270: weak precision flag, strongly typed
ONNX mode where required, no specific MatMul FP32 constraint; existing vendor
builder pinned from ajouatom/carrot-jetson d0dc96fa32410403dfb2fefff3e2909c11ec109b,
blob 94bdb94b1a5d01ba2d3076618d15049d5f6c44ef. No upstream code replaced.
NVIDIA TensorRT precision control:
https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/precision-control.html
explains weak layer precision/output constraints, OBEY rather than PREFER,
TF32 disabling, and the distinction between layer output constraints and
network I/O type. Strongly typed cast-based accumulation is a separate future
option; the current reviewed 10.3 weak builder is retained.

## P1 explicit controlled research variant
Use the existing supervisor with --resume-cold, --verify-parity and the new
--probe-fp32-matmul option, pinned candidate 114. It does exactly one private
fresh-cache build, with original ONNX bytes, FP16 network IO, one MatrixMultiply
layer constrained to FP32 input/computation and FP32 layer output, TF32 and
PREFER disabled, OBEY enabled. Native flags and layer constraints are read
back before serialization. Unexpected parsed arithmetic, changed IO,
missing API or rejected constraints stop. Native actual accumulator type
is not measured; numeric results test this hypothesis, not prove causation.
FP16 global flag remains for other permitted parser layers, and original
model and default profile remain unchanged. A fresh empty timing cache is
mandatory for the changed precision; the old pinned seed is authenticated
for provenance but never attached. No new reusable seed receipt is emitted.
Original receipt, seed, prior pair and parity reports are preserved. The
new report is last-candidate-precision.json; no raw plan or cache retained.
Same four synthetic inputs, unchanged oracle, ATOL 0.005, RTOL 0; no relaxation.
Existing physical disconnect, Offroad/external AI OFF, shared lock, 6.5 GiB
entry, 2 GiB runtime floor, 32 MiB baseline, disk reserve and timeout stay.
No DM, CAN, production, HUD or updater changes. CPU test doubles are not
native TRT proof. One explicit run only, no automatic retry, no fallback.
If successful, only candidate 114 under this diagnostic profile is validated;
original FP16 comparison remains failed, no production activation. P2–P5
require separate measured acceptance, including other candidates and full model.
