# Jetson host evidence review — 2026-12-10

Scope: disconnected/offline analysis only. No model, engine, vehicle controls,
CAN, HUD, 7000 server, updater, kernel, services or power settings changed.
Base: acfc80b1e767be7817ee72c4e20b6335d606c58e. Do not upload raw operator logs or identifiers.

## Upstream first

Read-only review of ajouatom/openpilot carrot-wip
`94c18aa77129a50bcf83421853c421e00e160fae`:
`third_party/jetlink/jetlink/server/backends/trt/build.py` and
`docs/light_speed_2_model_20261105.md`. The builder retains TRT10 FP16
and OPT3, adaptive workspace (40% free, 256 MiB–4 GiB), device/version
timing cache and atomic plan publication. TRT11 strongly typed support is
not a reason to replace the JetPack 6/TRT10.3 path. The upstream document
records a 47 s Light2 build and a stationary 120 s sample; the successful
build's starting RAM, effective workspace and cache hit are not specified.
Do not treat stationary evidence as road acceptance.

Reuse existing carrot_external_environment, carrot_light2_native_evidence,
carrot_external_catalog.reset_evidence, nexo_memory_recovery_audit,
nexo_nvmap_operator_audit and nexo_light2_quantization_evidence. Do not
relax the 6.5 GiB admission or 2 GiB runtime floor. No new builder, precision
conversion, retry or activation path is introduced.

## Operator evidence and remaining blockers

- Prior console: two PMU timeouts and a pending GPU interrupt immediately
  before a recorded restart (last timeout to restart ~1.631 ms). The
  direction of causation and workload at the time are unknown.
- Current boot: oom_kill and allocstall counters zero; CONFIG_PSI disabled.
  These observations cannot explain a previous boot. nvmap debugfs names
  were listed but counter values were absent; do not substitute zeros.
- 5599 TCP session established, not evidence of active inference. Current
  RTC synchronized; earlier boot wall clock was stale. NCM negotiated
  480 Mbps, one earlier carrier loss and 10 comma TX drops; no cause proven.
- SSD SMART unsafe shutdown count 12; no media error reported. Preserve
  protected APP and independent DATA; do not change storage policy.
- Historical three-stage CPU diagnostic completed 780.7 s; minimum available
  memory 3,951,517,696 bytes. Two/three-stage repeated-state tolerance
  exceedances 2645/25891; neither passed. 344 and 437 are sampled mismatch
  locations, not confirmed root causes. Single-node FP32 replay did not
  establish parity. Cold512 whole build stopped at 2,118,164,480 bytes
  available under the guard. No new successful GPU plan established.

## New passive offline report

Run on a disconnected development computer with a locally saved operator
transcript from the 11-section diagnostic:

    python -m openpilot.tools.jetson.nexo_host_transcript_audit /lab/jetson-diagnostic.txt

The parser reports prior-console event ordering and relative time, cumulative
vmstat counters, explicit PSI configuration, observed nvmap pagepool values
and whether a TCP 5599 established socket appeared. Missing values remain
null; no raw messages, host addresses or logs are emitted. It cannot prove
capture authenticity, same-boot identity, continuous monitoring, workload,
GPU stability or causation. Do not use its output as an admission gate.
Existing memory and receipt tools remain the authoritative research helpers.

## Acceptance and next work

Run the new focused synthetic tests and existing full Jetson regression suite.
Pending independent offline parity and resource evidence; use existing
research tools without weakening thresholds. Preserve current production
model and fail-closed behavior. Review donor environment provenance before
any separate bench work; compare repeatable full recurrent outputs, measured
memory and timing on a disconnected lab. PMU behavior under workload, exact
shutdown provenance, USB performance, HUD rendering and management endpoint
behavior still require physical evidence. No on-road activation authorized.
