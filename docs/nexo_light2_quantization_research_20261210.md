# Light Speed 2: independent precision research (2026-12-10)

This is a read-only, disconnected-lab research track, not a replacement
for Carrot's FP16 whole-model work. Reviewed NEXO base b4342ba0d554fae2c68cf4a0056f41a13d569614,
Carrot carrot-wip 9518ffdc5dff6e0a2c98123a93fffa33ec5b274d
(third_party/jetlink/jetlink/server/backends/trt/build.py),
carrot-jetson main d0dc96fa32410403dfb2fefff3e2909c11ec109b,
and countpia-a/openpilot carrot-sidevision head 43442680f179687b0a1f5f4da44aacb362241d57
(head identity only for the latter two). The reviewed Carrot builder keeps
FP16 and OPT3 with bounded adaptive workspace; it is not an INT8 conversion
tool. Preserve the existing upstream builder, signed releases, model defaults,
and the 6.5 GiB admission / 2 GiB runtime floor.

Reference: https://huggingface.co/karelnagel/openpilot-npu
documents QCS6490 Hexagon v68 weight conversion and held-out test drives,
not a Jetson-compatible engine. No third-party model, calibration data or
code is imported. https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/release-notes-10/10.3.0.html
notes INT8 performance regressions for some transformer models.

## Immediate deliverables

- Static inventory of the exact pinned Light2 source, with source SHA and
  file-size verification. Counts top-level standard operators and initializer
  element types, and reports Q/DQ presence and theoretical FP16/INT8 payload
  only. This is not operator compatibility or a memory forecast.
- Separate aggregate evidence comparison for FP16 and mixed FP16/INT8,
  with matching source, reference, input sequence, environment and protocol
  digests. Reports differences without a pass or readiness decision.
- Reuse existing onnx_contract, model_accuracy, carrot_external_replay and
  carrot_light2_native_evidence tools rather than building a second runtime.
  Existing parity thresholds and full-state requirements remain unchanged.
- Focused synthetic tests; the existing full Jetson test suite discovers the
  new tests. No production files or integration paths are changed.

## Offline evidence protocol

Only an independent disconnected lab computer may inspect the large ONNX
file; substantial RAM is needed even for parsing. Do not run this on the
vehicle Jetson or Comma. The inventory command never executes inference:

    python -m openpilot.tools.jetson.nexo_light2_quantization_evidence inventory /lab/verified-light2.onnx

The compare subcommand consumes two existing, bounded JSON aggregate
receipts. It never starts a benchmark or produces a candidate. Each receipt
must declare scope disconnected_lab_aggregate, production_activation_allowed
false, precision fp16 or mixed_fp16_int8, source_sha256 (pinned original),
candidate_sha256 (distinct artifact identities), input_sequence_sha256,
reference_sha256, environment_sha256 and protocol_sha256 (all exact
64-character SHA-256 digests); dataset_kind synthetic or held_out_recorded;
frames, compared_elements, outside_tolerance, deadline_misses; engine_bytes,
build_peak_rss_bytes, minimum_available_bytes, inference_p95_ms,
inference_p99_ms, inference_max_ms and max_abs_error.

    python -m openpilot.tools.jetson.nexo_light2_quantization_evidence compare /lab/fp16.json /lab/mixed.json

Protocol identity must cover equal timing scope, same hardware/software,
same cadence, reference, metric definitions and tolerance policy. An
environment digest must include relevant hardware and runtime versions.
Keep calibration and held-out sequences independent; no actual user route
data or output arrays should be committed. Comparing self-reported receipts
cannot prove their authenticity or dataset independence. Missing evidence
must not be replaced by hypothetical numbers. There are no measured mixed
precision receipts in this change.

## Deferred work and acceptance

No conversion, build, inference, calibration, automatic retry, installation,
or activation is added. Actual candidate research requires independent
lab evidence, separate review, existing full recurrent output comparison
(3-frame then 140-frame) without weakening tolerances, held-out sequence
provenance, and measured resource/timing evidence. Retain the existing
whole-model FP16 research as primary. No claims of on-road readiness or
permission to change controls, modeld, CAN, HUD, Jetlink, updater or Params.
