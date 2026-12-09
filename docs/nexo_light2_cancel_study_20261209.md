# Light2 cancellation evidence study (2026-12-09)

Carrot's pinned builder attaches a progress monitor and saves the advisory
timing cache only after a non-null serialized plan. NVIDIA documents that
returning false from step_complete requests cancellation at a step boundary:
https://docs.nvidia.com/deeplearning/tensorrt/archives/tensorrt-1030/pdf/TensorRT-Developer-Guide.pdf
This is not proof of immediate cancellation or retention of partial timings.

This change adds a CPU-only, thread-safe mock callback decision and evidence
classification, with no TensorRT imports, device execution, storage writes or
production integration. The proposed 3 GiB early request is an experimental
margin, not a measured safe value. Existing 6.5 GiB start admission and
2 GiB independent hard floor remain unchanged. Any observed guard loss or
hard-floor violation disqualifies the simulated return even after recovery.
The cache comparison requires bounded metadata, a nonempty payload and a
reported strict roundtrip; it never claims actual hits or authorizes reuse.

Next, on an isolated non-vehicle test setup, independently review a tiny
synthetic model experiment with a pinned TRT 10.3 build. Measure callback
latency, normal return, guard enforcement and whether a cache survives
cancellation. Do not serialize from a callback or concurrent builder thread.
The current code deliberately does not implement actual cache serialization
or GPU execution; there is no automatic retry and no authority to import a
research artifact into a live cache. An accepted or changed blob alone does
not establish tactic hits or reduced peak RAM.

If no donor artifacts arrive, continue the existing bounded offline
candidate-extraction research, then review bounded fusion-aware fragments.
Do not assume N16 is loaded from an error string or stop live services.
If a donor artifact arrives, use the existing independent donor verification
and reviewed-plan paths; require authenticated hashes and exact runtime
identity. Do not presume a donor cache or plan is available.

Production activation remains out of scope. Actual GPU tests, full-model
memory fit, numerical parity, pacing and HUD/vehicle acceptance are separate
gates. No donor file is required for this CPU-only study.
