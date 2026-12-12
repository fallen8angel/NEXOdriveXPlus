# N16 final-output impact: first-frame offline diagnostic

## Source and model identity

Reviewed read-only ajouatom/openpilot carrot-wip at
afc25184a74d5fd6d6706c1d1fb35dbd059614ed:
`tools/jetlink/test_model_library.py`, `tools/jetlink/NAV_RL.md`,
`tools/jetlink/RESACTION.md`, `tools/jetlink/validate_nav_rl_cpu.py`,
`docs/light_speed_2_model_20261105.md` and
`third_party/jetlink/jetlink/server/backends/trt/build.py`.
No new donor source is copied; the existing bounded Carrot builder is reused.

N16 Nav (96244b1f) is NOT Light speed 2 (ea2f516f).
The existing NEXO N16 pin remains 814591107 bytes, SHA256
01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a.
Light speed 2 has SHA256 909a140019050a9d7f00db22dd4f4085928d2af9474a82244672ddab964f95a8.
The donor's NAV_RL CPU-only 140+8-frame test is not GPU parity.
Its stationary Light speed 2 timing sample is not N16 numerical acceptance.

## Diagnostic sequence

After the existing pinned CPU receipt, OFFROAD and resource admission:
1. Regenerate the one-frame original CPU journal and exact nine-edge cut-360 probe.
2. Build and replay the existing bounded weakly typed Carrot left engine only,
   with paced scratch plan writing. Close the GPU worker and delete its scratch plan.
3. Run the resolved CPU right half with the original boundary and demand exact
   original public outputs owned by this half.
4. Compare ideal FP16 storage rounding of resolved FP32 edges, measured GPU
   left edges, and at most two individually substituted failing edges.
   Record strict absolute metrics and descriptive relative L2 for every raw
   final output slice and right-owned state output; list unmeasured outputs.

This reuses the existing FP32-resolved boundary, not a new independent
full-model FP32 execution. It does not claim mathematical correctness of the
CPU tail, real camera/HUD geometry, GPU right execution, recurrent GPU parity,
or driving acceptance. Relative metrics do not change the existing absolute
0.005 / relative 0 acceptance policy. Existing gates and DM remain untouched.
A full-model independent higher-precision reference is separate future work.

Run only parked/offroad with external AI inactive and existing resource guards:

```sh
python -m openpilot.tools.jetson.nexo_n16_trt_trial \
  --comma-ssh comma@192.168.100.127 \
  --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519 \
  --partition-gpu-parity --partition-cut 360 --carrot-builder-profile \
  --gpu-trace-left final-output-impact
```

Results: `nexo-n16-carrot-final-output-impact-result.json` and
`nexo-n16-carrot-final-output-impact-memory.json` in the existing cache.
No device test results are claimed in this source change.
