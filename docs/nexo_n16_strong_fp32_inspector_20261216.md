# Candidate 114 strongly typed explicit FP32 study
Physical 562e1939: weak FP32 constraints read back but identical maximum errors
0, 0.00146484375, 0.0068359375, 0.0068359375 (2/4, tolerance 0.005).
The identical maxima do not establish identical arrays or actual accumulation.
GPU inference and memory guard passed. No production authorization.
Review: ajouatom/openpilot carrot-wip c05440c4f45ce72fc77c1cca6fdf06f3070c8807,
builder blob cd750be7aa5fa4639451d03346f1797950458270: strong typing for TRT 11,
weak on TRT 10. Retain pinned TRT 10.3 builder 94bdb94b1a5d01ba2d3076618d15049d5f6c44ef.
NVIDIA precision-control and engine-tools docs describe strong tensor types,
TF32 control, and detailed inspector. No donor source modified.
New explicit --probe-strong-fp32 (requires --verify-parity and pinned --resume-cold).
Private derived ONNX: Cast original FP16 input and weights to FP32, MatMul,
Cast to original FP16 output. Original candidate unchanged; derived CPU
reference checked against original rounded FP64 oracle for every case.
Request STRONGLY_TYPED, disable global FP16 and TF32, no weak constraints,
verify parsed MatMul FP32 tensor types. NVIDIA_TF32_OVERRIDE=0 only in child.
Detailed native engine inspector, dense linear IO, byte/stride/address checks
before enqueue, device input readback, output digests and worst-element/count.
Native accumulation still not directly measured. No change to oracle/ATOL.
Fresh disposable cache, original seed only provenance, no reusable derived
plan or cache. Separate report last-candidate-strong-precision.json.
Same memory, guard, offroad, timeout and disk limits. No automatic retry.
CPU test doubles/ONNX reference are not physical GPU evidence. Passing only
candidate 114 does not validate full model, driving, or actual GPU accumulator.
