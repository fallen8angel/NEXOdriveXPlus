# Light2 parser receipt contract and next evidence (2026-12-11)

The operator's fea65fd0 audit reported parser-memory as unusable, even
though the result file exists. Code inspection finds a definite schema
mismatch: nexo_n16_trt_trial.py external_parser_only writes requested_frames=0,
parser_only=True, workspace_mib/tactic_dram_mib/optimization_level=None.
The previous offline reader required three frames and tactic256. Its
synthetic test reproduced the wrong schema. Correct the reader and test
against the actual producer contract, require the completed nested
no-build evidence, and expose existing parser/heap-trim snapshots and
recomputed endpoint deltas. Do not sum RSS, PSS and shared/CMA memory.
A completed parser probe is not a completed engine build. A recorded
trim delta does not establish savings throughout a full build.

Reviewed upstream read-only: ajouatom/openpilot carrot-wip
94c18aa77129a50bcf83421853c421e00e160fae, Jetlink server/cache.py and
server/backends/trt/build.py. EngineCache keys by model digest prefix and
backend tag; the timing cache is named by device and TRT version.
Neither is an independent compatibility or provenance proof.
NEXO already has reviewed existing-plan and producer timing-cache import,
including full model identity, independent digest and runtime identity
checks. Preserve those checks, rather than duplicate or relax them.
No donor artifact or completed producer evidence supplied.

Historical opt0 tactic128/256, heap trim, opt3 cold-cache, native and
native-split all failed near the same 2 GiB guard. The minima are censored
by that guard; they cannot establish a winning setting. The three-stage
CPU experiment completed its diagnostic work but reported both recurrent
matches false. Do not repeat unchanged builds or authorize deployment.

After installation, inspect existing receipts only:
    python -m openpilot.tools.jetson.carrot_light2_native_evidence --cache-dir /opt/carrot-jetlink/cache

Check profiles.parser-memory and profiles.3-heap-trim. If the parser
record is still unusable, inspect its actual header/flags and nested
receipt before revising the contract; do not loosen identity checks.
The existing carrot_external_weights_evidence tool inventories pinned
original ONNX copies on a separate RAM-capable offline host. No model
copy, donor plan, actual CUDA process mappings, or USB SuperSpeed
validation is available in this change. Do not parse large ONNX files
on the installed Jetson merely for diagnostics.

No changes to actual builder, GPU execution, production/model activation,
vehicle control, HUD, USB, CUDA packages, cache trust or memory guards.
