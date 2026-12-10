# Carrot core-only integration review (2026-12-10)

Reviewed Carrot carrot-wip 9518ffdc5dff6e0a2c98123a93fffa33ec5b274d against NEXO 097b1e05bb58260404fde955b779e6e6cb2a9f4d. The 10 vendored Light2 Python blobs match the upstream tree exactly, including ONNX patch, TRT builder, CUDA runtime wrapper and engine cache. The signed release manifest also matches. The external catalog retains N16 as its default; Light2 has no navigation model inputs. Do not copy an identical builder or change model defaults. The new offline tests cross-check source identity and the existing release/catalog contract; they do not verify a downloaded engine or replace signature validation.

## Four priorities

1. Light2 whole-model: reuse the reviewed builder and existing historical receipt audit; no new GPU run or activation. Follow docs/nexo_light2_native_evidence_20261209.md. Upstream's recorded 47-second build and 2405 stationary frames are not NEXO hardware acceptance.
2. TensorRT: preserve FP16/OPT3 research path, adaptive workspace and existing 2 GiB hard stop / 6.5 GiB admission gate. Upstream workspace is not a memory guarantee. Split CPU numerical parity failed; keep deployment on hold.
3. Jetlink: keep NEXO's existing startup wrapper, USB-NCM, protected display-only path, timing/freshness diagnostics, and recovery. No upstream transport rewrite without a reproduced defect and matching protocol evidence. The existing tests and source guards remain in force.
4. CPU placement: Carrot 083ac63f0912635449dfa3bc881099e15c502d41 is a coordinated scheduling change, not a portable one-file fix. Source-configured affinities: NEXO card=6, selfdrived=4, plannerd=7, radard_dpath=5, local modeld=7; Carrot card=5, selfdrived=7, plannerd=4, radard_dpath=4, modeld=7. NEXO has an independently supervised 7000 web server and its own model wrapper; do not replace either.

## CPU evidence only

On a stationary device with no active controls, identify the relevant process IDs from existing system tools. Run the new explicit read-only helper on Comma, from the checkout, with those positive PIDs:

    python openpilot/selfdrive/debug/nexo_core_affinity_snapshot.py PID1 PID2

Replace PID1/PID2 with actual numeric IDs. It reads per-thread allowed CPU lists and cumulative Linux schedstat counters; no scheduling, IRQ or system settings are modified. A missing file or inaccessible thread is incomplete, not a measured zero. A point-in-time snapshot is not a utilization benchmark; counters can be unavailable or reset when a process restarts. Reuse the existing live_cpu_and_temp.py and jetson_performance.py evidence for CPU load, temperature, model roundtrip and HUD timing. Compare repeatable stationary workloads before proposing any actual affinity change; verify physical data-path timing separately. No on-road experiment or safety modification is authorized by this report.

No CAN, controls, model binaries, inference runtime, HUD, updater, Params or production scheduling files are changed. No external source write. Baseline GitHub push workflows reported success before this PR; new PR CI and hardware acceptance are separate. Never infer active external AI from an engine file, a matching source hash, synthetic tests or a working HUD.
