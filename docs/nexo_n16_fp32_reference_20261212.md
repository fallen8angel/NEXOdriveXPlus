# Offline FP32 reference counterfactual

The N16 Nav first-frame device receipt at 63b06e742ee0d23369813e5f3ac759b59a177e43
measured 13,901/18,580 raw output differences above the existing absolute
0.005 tolerance. Add27-only substitution produced max error 2.1875; val471-only
0.625; combined GPU-left input 2.8125; ideal boundary storage rounding 0.0625.
The Add27 path is the priority for subsequent precision experiments, not a
proven root cause.

Reviewed upstream ajouatom/openpilot carrot-wip
a5350e34cadd2ac5c599178f620c801cc373a731 (new route-braking changes only)
and the existing CPU validation contract in tools/jetlink/validate_nav_rl_cpu.py.
The upstream CPU graph-adaptation equality test is not GPU parity. No donor
code, model, weights or control changes are imported.

This new CPU-only experiment reuses the exact accepted cut-360 receipt and
first-frame probe. It widens FP16 initializers, tensor types and explicit
half Casts in the private ORT-resolved halves, runs the two halves serially,
and reports all nine edges, six public outputs and every raw vector slice.
External FP16 weights are converted in bounded chunks to a private backing
file, retaining original values exactly. Unsupported graph structures fail
closed; the outer OFFROAD and RAM/disk guards remain active. Original
weights, original source, production runtime and acceptance tolerance are
unchanged. Relative/absolute differences here are not driving acceptance.

This is a widened *resolved* graph counterfactual, not an independently
validated FP32 implementation of the native original export. Removing half
storage changes its numerical semantics intentionally. It does not recover
the original training precision, prove all kernel accumulation precision,
or establish a canonical reference. Native graph FP32 validation, comparison
to GPU candidates, Add27 mixed-precision A/B and recurrent GPU validation
remain subsequent work. Real Jetson memory feasibility is not yet measured.

Run only parked/OFFROAD with external AI inactive:
```sh
python -m openpilot.tools.jetson.nexo_n16_trt_trial \
  --comma-ssh comma@192.168.100.127 \
  --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519 \
  --partition-gpu-parity --partition-cut 360 --carrot-builder-profile \
  --gpu-trace-left precision-fp32-reference
```
Report: nexo-n16-carrot-precision-fp32-reference-result.json and corresponding
memory JSON. No TensorRT engine is built or published in this mode.
