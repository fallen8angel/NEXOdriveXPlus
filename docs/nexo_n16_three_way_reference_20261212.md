# Same-input N16 three-way reference diagnostic

Device c3b5f3bcc229f146e59acb8302828d4b98a341bd completed the resolved-graph
CPU FP32 widening at 22:05 KST on Dec 12, 2026, in 34.9 s; minimum available
RAM 3704193024 bytes. val_857 is a scalar -Inf, through one FP32 Cast into
12 Where masked_fill data ports. Both halves executed. All six public
outputs and 17 named raw slices were compared; 13962/18580 raw vector
elements exceeded 0.005. Relative L2 0.023073153776072514, RMSE
0.07613891283914229. Not an independent native FP32 oracle or a parity pass.

New optional precision-three-way reuses the verified cut-360 worker sequence:
original CPU journal/probe, widened left/right workers, one plain Carrot
GPU-left build/replay, one original CPU-right worker. The GPU uses the
original first-frame input digest and exact existing image adapter.
All scratch arrays are bounded and receipt-digested. CPU and GPU worker
lifetimes are sequential. Retains all nine edge comparisons against both
CPU variants, and directly compares GPU-left/original-CPU-right public
outputs with widened CPU full outputs. An original CPU-right fixed-tail
experiment substitutes widened CPU boundaries, with explicit FP16 transport
rounding and two largest failing individual edge substitutions. GPU right
half is not run. Outputs owned by the GPU left but not measured in the
existing boundary trace remain explicitly unmeasured. No claim of physical
units, parsed prediction equivalence, independent source FP32 or acceptance.
A zero synthetic frame only. Absolute threshold unchanged.

Carrot upstream carrot-wip a5350e34cadd2ac5c599178f620c801cc373a731
unchanged since previous analysis. Reuse current Carrot builder (pinned
2e8908ef8d1686d176b86c2770abd5b1b051a6a1; builder blob
cd750be7aa5fa4639451d03346f1797950458270), no new donor code.
No DM, control, HUD, 7000 server or production model changes.
Run parked, OFFROAD and external AI inactive, with existing guarded
cut-360 command and --gpu-trace-left precision-three-way.
Independent native FP32 graph/oracle remains a separate research blocker;
do not treat widened resolved graph as original training precision.
Further targeted upstream tracing, parsed output equivalence, full GPU
and recurrent validation remain pending. Never activate on vehicle.

## Native Carrot baseline review (2026-12-12)

Prefer the documented whole-model route over adding more precision probes.
The actual N16 runtime described in
[the upstream integration record](https://github.com/ajouatom/openpilot/blob/a5350e34cadd2ac5c599178f620c801cc373a731/docs/jetson_n16_integration_20261020.md)
is signed runtime abac23f644877876285a57631674ade5e901f77e. The N16 ONNX hash
and size match the NEXO trial pin. Upstream reports a three-frame finite
GPU probe and 6000 parked camera frames, not road or PKL/TRT parity.

Exact MIT Jetlink source blob IDs fetched from that runtime:

| File | Successful N16 runtime | Pinned deployment vendor | Reviewed carrot-wip |
| --- | --- | --- | --- |
| build.py | 94bdb94b1a5d01ba2d3076618d15049d5f6c44ef | same | cd750be7aa5fa4639451d03346f1797950458270 |
| onnx_patch.py | 9fdd469b27b4dc4595d3cccb79aa817c8c07a156 | d6afc28fa9cef377e2c5349082a48fa5622f2be3 | same as successful |
| engine.py | 4e713a2e3fe28edbaa783524f00e05b77bded098 | 1734bca964c72ba70cd6e4a7f839cd893baca106 | fae6aebb3c527837797a7ab10c3b5eeb659dfe42 |

Pinned vendor IDs are the existing NEXO deployment references, not newly
measured installed files. The read-only upstream audit now separately
reports installed blob equality against the successful runtime.
Latest reviewed carrot-wip a5350e34cadd2ac5c599178f620c801cc373a731
has the same three blobs as the prior openpilot reference. No new donor
implementation is justified solely by that branch head.
Source identity is not memory-fit or numerical-equivalence evidence.
Retain existing whole-model memory-guard failures and split replay
receipts; do not lower reserves, widen tolerances, repeat identical builds
or activate an unverified engine. No live inference or DM changes.
