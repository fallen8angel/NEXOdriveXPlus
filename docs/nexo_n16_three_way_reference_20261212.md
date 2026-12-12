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
