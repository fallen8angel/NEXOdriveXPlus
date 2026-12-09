# Synthetic TensorRT cancellation study (2026-12-09)

The installed 5c3d502c CPU-only logic passed nine owner-reported simulated
checks and the 40-second idle NCM sample showed no reported recovery,
clock rejection or connection anomaly. This does not validate GPU execution.

This follow-up adds a standalone non-vehicle Linux laboratory probe. It
reuses the earlier decision and cache-evidence helpers and Carrot's
IProgressMonitor callback semantics, FP16, optimization level 3 and strict
timing-cache attachment. It uses a fixed synthetic four-convolution network,
not Light2 or any vehicle input. The 256 MiB workspace is a laboratory
bound, not a proposed production workspace. No service or runtime integration,
live cache changes, engine files, cache files or automatic retry.

Run only on an independent laboratory machine with TensorRT 10.3.0 and
numpy, not the installed vehicle Jetson or comma. Path-marker checks reject
known vehicle layouts but cannot establish physical isolation; the operator
must independently establish that. The explicit bench flag is an attestation,
not authorization for vehicle testing. Use separate invocations:
 
    python -m openpilot.tools.jetson.carrot_light2_synthetic_cancel_probe --isolated-bench --cancel-after-steps 0
    python -m openpilot.tools.jetson.carrot_light2_synthetic_cancel_probe --isolated-bench --cancel-after-steps 1

The control requires a returned plan (discarded without loading or writing).
The cancellation run requires a synthetic callback request and a null plan;
a memory-triggered cancellation is not accepted as synthetic evidence.
An independent parent samples MemAvailable, retains the 6.5 GiB admission
and 2 GiB hard floor, enforces a 60 s deadline and discards evidence if the
worker is killed or exits abnormally. The callback uses the prior 3 GiB early
request research rule. Sampling cannot guarantee prevention of a sudden
allocation; none of these numbers prove a safe GPU memory limit.

After the synchronous build call returns, serialize a bounded in-memory
cache, compare size and SHA256, and test strict reattachment. Never serialize
during a callback. A changed or accepted blob is not proof of a tactic hit.
A null plan plus a callback request is observable evidence, not proof of
the internal reason for returning null. No file is retained for reuse.

Next gates: actual non-vehicle TRT control and cancellation observations,
cancel-to-return latency, actual partial cache retention, repeat with
independently reviewed step count if appropriate, then fusion-aware offline
graph research. No donor artifacts required. No full model build, parity,
pacing, HUD or driving acceptance is claimed by this change.
