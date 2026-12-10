# Light2 phase and comma USB evidence follow-up

Base 6e931aa1c80b77a4bbca36ab3b4ec7ba0b6f8796. Reviewed read-only upstream ajouatom/openpilot carrot-wip
94c18aa77129a50bcf83421853c421e00e160fae, TRT build.py _Monitor.
Upstream reports phase_start/step_complete/phase_finish progress, not
per-phase memory. NEXO already records bounded phase-start markers in
carrot_external_trial.enable_phase_observation and supervisor memory in
nexo_n16_trt_trial and nexo_n16_diagnostics.Timeline. Its worker already
sets CUDA_MODULE_LOADING=LAZY, which is not proof of the effective CUDA
loader mode. Do not duplicate callbacks or add synchronous CUDA calls,
verbose logs, or allocator changes to this diagnostic path.

New offline phase summary consumes existing exported result and memory JSON
for workspace-140 or native-cold512-140; no new trial is needed. It groups
retained samples using the marker already embedded by the supervisor, only
if present in the result's bounded marker history. Missing markers remain
unattributed, wall and monotonic times are not directly joined, and the
last observed start is not the active phase. Retained samples are limited
to 256; earlier samples may be lost. Neither matching marker records nor
matching filenames authenticate same-trial identity. Shared RAM/RSS/CMA
are overlapping observations, not additive allocations or CUDA peaks.

Example on offline exported copies:
    python -m openpilot.tools.jetson.carrot_light2_phase_evidence native-cold512-140 \
      /lab/nexo-carrot-light-speed-2-native-cold512-140-result.json \
      /lab/nexo-carrot-light-speed-2-native-cold512-140-memory.json

Extend existing offline host transcript audit to interpret comma controller,
g1 ownership, ADB/NCM configuration links, bcdUSB and optional max_speed,
Jetson NCM path and before/after usb0 counters. For the supplied 22:53
transcript the UDC advertises 5000M, negotiates 480M, g1 owns it, ADB/NCM
links are present, max_speed is unreported, bcdUSB=0x0210 is not a proven
speed cap. TX drops remained 11 within the sample; ICMP 30/30, average
2.044ms. Jetson role switch none does not identify the active connector.
A reported cap, controller maximum and root hub speed are not proof of
physical cause or throughput. No USB role, gadget, ADB or NCM changes.

Remaining: inspect actual loaded CUDA library paths on exported diagnostics
and authorized nonvehicle lab data, obtain authentic historical external
weights source, test physical SuperSpeed cable separately with vehicle
parked, and obtain independent evidence of the memory peak. CUDA package
differences are not proven failures. No new GPU trial, builder settings,
parser lifetime, model, vehicle control, HUD, management server, updater,
or 6.5/2 GiB safeguards are changed. No automatic retry or activation.
