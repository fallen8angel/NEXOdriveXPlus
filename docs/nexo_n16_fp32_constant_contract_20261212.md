# FP32 reference constant contract

Device run at 9d2a4c7c20be2e9b66c7413e2d468826e32ee910 completed the original
CPU reference, nine-edge probe and widened left CPU inference. It stopped
after 31.1 s during right-half widening: Invalid FP16 constant: val_857.
Minimum available RAM was 3,540,725,760 bytes, GPU load 0%, scratch artifacts
deleted. The original predicate combines dtype and finiteness checks; the
log does not establish which value or consumer failed.

The change preserves exact signs and values for a narrowly scoped conditional
exception: inline right-half val_857 with no NaN, one infinity sign, bounded
size, no public alias, all consumers recognized at explicit ports. Where
data, Clip bounds, neutral Max/Min, or direct Add-to-Softmax zero/-inf mask
are allowed. Unknown uses, other constants, external weights and NaNs remain
blocked. All final outputs still must be finite; no acceptance thresholds,
memory or OFFROAD guards change. The actual val_857 content remains unverified
until the device reports it. Tests use synthetic graphs, not the N16 weights.

The report retains actual dtype, shape, counts of NaN/positive/negative Inf,
consumer op and input port, permitted decision, and completed left-half
receipt on failure. CPU-only failure classification replaces the misleading
GPU stage label for this mode. The same precision-fp32-reference command
may be run after verified installation, OFFROAD and external AI inactive.

Upstream ajouatom/openpilot carrot-wip a5350e34cadd2ac5c599178f620c801cc373a731
reviewed read-only; no new upstream FP32 conversion solution identified.
No production model, DM, vehicle control, HUD or communication changes.
Independent original-graph FP32 and Add27 mixed-precision improvements
remain pending the device receipt.
