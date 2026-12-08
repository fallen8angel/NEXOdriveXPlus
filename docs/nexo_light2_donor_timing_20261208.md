# Light2 independent donor timing seed (offline research only)

## Upstream comparison

Reviewed carrot-wip 40d6e529a8c6352b6ecbf15689f7b13499c74ae0 on 2026-12-08:
[TRT builder](https://github.com/ajouatom/openpilot/blob/40d6e529a8c6352b6ecbf15689f7b13499c74ae0/third_party/jetlink/jetlink/server/backends/trt/build.py) blob cd750be7aa5fa4639451d03346f1797950458270 remains the same as the pinned builder.
[Backend](https://github.com/ajouatom/openpilot/blob/40d6e529a8c6352b6ecbf15689f7b13499c74ae0/third_party/jetlink/jetlink/server/backends/trt/__init__.py) uses the native device-keyed timing cache.
[prepare_cache](https://github.com/ajouatom/openpilot/blob/40d6e529a8c6352b6ecbf15689f7b13499c74ae0/tools/jetlink/prepare_cache.py) blob 9578151e70fa95cf13d0cc415b47e934df5e1a27 writes the native cache and remembers the loaded model; do not invoke that activation-capable script in XPlus. Use the existing guarded reviewed-plan route instead. No independently authenticated donor engine or seed was obtained. No new cold build is justified by the idle NvMap observations.

## Private donor seed route

The existing local seed route expects a file in cache/engines. A donor must NOT be installed there. This change accepts a separately reviewed donor directory only in the existing explicit native-seeded OFFROAD research profile. Place a regular timing.trt10.3.0.Orin-sm87.cache and timing-provenance.json in a dedicated cache/engine-candidates/<donor-id> directory on protected DATA. The manifest must be provided and authenticated by the actual producer, not generated from guesses or from neighboring files. Obtain its SHA256 independently through a trusted channel.

Required manifest fields:
- format: integer 1; model_sha256: exact reviewed Light2 ONNX; patched_sha256: independently observed reviewed prepatch identity.
- builder_commit: reviewed 7c6be06a5b67b49f48b4a68a5a73336ff199c529; producer_commit: actual 40-character producer commit.
- fp16: true; strongly_typed: false; optimization_level: 3.
- name: timing.trt10.3.0.Orin-sm87.cache; bytes: actual file size (1 byte to 32 MiB); sha256: actual file digest.
- runtime: the exact existing runtime_identity contract: device, trt_version, device_model, l4t_package, multiprocessors, device_memory_bytes, cuda_runtime, cuda_driver. These must be measured on the producer, not inferred from the filename.

The private snapshot uses the existing no-symlink same-filesystem DATA helpers, independent manifest pin, bounded copy and SHA256. Before building, the native worker compares the actual local runtime identity with the producer receipt; any mismatch stops. Existing TensorRT cache attachment still requires a nonempty decoded seed and ignore_mismatch=False, with no automatic cold fallback. The full existing 3-to-140 recurrent parity gates, START_MIN, runtime floor, live Offroad and display-only guards remain. No actual GPU build is claimed here. Tactic hits and memory savings are unknown.

Only after independently obtaining and reviewing an actual matching donor, use the existing guarded CLI on a disconnected bench with the existing approved reverse SSH identity. Add --donor-seed-dir cache/engine-candidates/<donor-id> and --donor-provenance-sha256 <trusted-manifest-pin> to --native-seeded-builder. Do not execute with placeholder evidence or just to repeat the failed cold profile. No donor file is fetched automatically. This is an experimental route, not a production activation or a driving approval.

Separate historical receipt name native-donor-seeded-140 preserves the previous local-seed result. Existing local seed usage and protected engine directory are unchanged. The isolated fixture tests cover manifest validation, path restriction, private copy, wrong digests and runtime mismatch; full repository CI and actual target device verification remain separate.
