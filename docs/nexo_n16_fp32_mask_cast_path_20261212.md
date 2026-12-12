# FP32 mask constant path and preflight

Device receipt d43d1a5bc25028ea3ecb8c8fd3f44480ff535914, 2026-12-12
21:20 KST: 30.9 s, minimum available RAM 3548139520 bytes. The actual
val_857 is a scalar FP16 negative infinity, no NaN, sole immediate consumer
InsertedPrecisionFreeCast_val_857 (Cast, input 0). Its target type and terminal
consumers were not in the receipt, so the final use remains unverified.

Widened CPU left boundary differences from the untouched CPU reference:
Add27 max 0.8125152587890625, RMSE 0.0350684560, 101745/131072 outside
0.005; val471 max 0.17669153213500977, RMSE 0.0113820712,
61993/131072 outside. Seven other edges exact. This is not a GPU
comparison or evidence of a common root cause.

Follow every branch of the pinned constant through bounded floating Cast,
Identity and value-preserving shape operations. Reject integer casts,
unsupported terminal consumers, public I/O escape, cycles and budget
exhaustion. A Cast alone is not permission. The existing recognized
Where/Clip/neutral extrema/attention Add-to-Softmax contracts remain.
All inline half initializers and tensor attributes are checked before any
scratch weight rewrite, with at most 16 special receipts; unsupported
constants fail closed, external half weights remain finite-checked during
streaming, and output finiteness/tolerance/OFFROAD guards are unchanged.
Relative L2 is descriptive, not an acceptance metric. Tests reproduce the
reported Cast with synthetic terminal consumers, not the actual N16 graph.

Upstream carrot-wip a5350e34cadd2ac5c599178f620c801cc373a731 unchanged
since the prior review; no upstream equivalent to this private CPU
counterfactual was identified. No donor code or model imported, no DM,
HUD, vehicle-control, communication or production changes. After
installation and parked/OFFROAD/inactive external AI checks, repeat
precision-fp32-reference once. If still rejected inspect all actual
consumer paths and constants; no acceptance relaxation or repeat of
identical failed build. Actual FP32 tail and all GPU validation remain pending.
