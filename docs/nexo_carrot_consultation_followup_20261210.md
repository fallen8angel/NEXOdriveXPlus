# Carrot upstream comparison after technical consultation (2026-12-10)

Reviewed read-only Carrot carrot-wip 94c18aa77129a50bcf83421853c421e00e160fae
and NEXO cfd415d8a8e403381c65cf810725fe421bbb1659. No private source or operator transcript sent upstream.

## Priorities and evidence

1. Whole-model FP16 first. Carrot's `docs/light_speed_2_model_20261105.md`
   records 47 s and 769895844-byte engine, not the successful host's RAM,
   exact workspace, peak RAM, cold/warm cache or build-time Xorg status.
   `third_party/jetlink/jetlink/server/backends/trt/build.py` and
   `server/platform.py` use OPT3, MemAvailable (not swap), adaptive 40%
   workspace bounded to 256 MiB–4 GiB, version/device timing cache and atomic
   plan publication. Existing NEXO carrot_external_native,
   carrot_external_timing, carrot_light2_native_evidence and
   nexo_n16_build_environment already implement research equivalents;
   no second builder. Cold512 previously stopped at the 2 GiB guard.
   6.5 GiB admission and 2 GiB runtime floor remain unchanged.
2. USB evidence, not a transport migration. Carrot
   `docs/jetlink_experiment.md` records C4–Orin Nano Super at 5 Gbit/s;
   `docs/jetlink_protocol3_compatibility.md` requires SuperSpeed on
   manual Mac/Jetson USB. `docs/jetlink_updates.md` documents the
   board/version-specific role-policy correction. NEXO's
   `docs/jetlink_ncm_review_20261020.md` documents why NCM-TCP preserves
   the existing AGNOS g1/ADB/NCM and separate display. Replacing it with
   bulk USB or changing role policy may disrupt those functions. Do not
   import role writes, gadget rebinding or service changes. Existing
   protected_ncm.usb_topology and ncm_counter_sample already collect live
   topology and counters; reuse them for observational review.
3. Failure cleanup: Carrot engine.py uses ExitStack during construction;
   review signed/pinned builder provenance and existing receipt handling,
   not runtime substitution. No verified warm-cache producer receipt,
   no evidence that USB is the cause of local engine-build failure.
4. PMU: two preserved consoles show the same timeout/interrupt before
   restart (last timeout to restart ~1.63 ms in each). This is ordering,
   not causality. No current-boot GPU errors reported. No kernel or nvmap
   changes. Existing transcript audit now accepts actual update headings
   and bare counter names as well as the original full paths.
5. Recurrence: Carrot docs/jetson_gpu_usb_review.md describes optional
   GPU finite checks; finite is not numerical parity. NEXO two- and
   three-stage recurrence mismatches remain unresolved. Retain full
   repeated-state offline verification, keep split as fallback research;
   deprioritize three-way split and INT8, without removing existing tools.
6. Boot: tools/jetlink/configure_fast_boot.py orders Xorg after power
   setup. Review existing protected dependencies before any separate
   change; no package removal, kernel boot edits, or automatic migration.

## New diagnostic output

The existing offline transcript audit now summarizes lsusb -t root speeds,
unique NCM device rows (multiple interfaces grouped by bus/device), and
the observed ancestor speed path. Multiple NCM devices or malformed trees
remain ambiguous, and absence is not physical disconnection. No device
identity, throughput, cable, role negotiation or root cause is proven by
the textual tree. The 5 Gbit/s reference is a separate upstream bulk USB
measurement, not a measured speed for this NCM installation.

Run on a disconnected development computer:
```
python -m openpilot.tools.jetson.nexo_host_transcript_audit /lab/jetson-diagnostic.txt
```

New synthetic tests cover actual heading variants, repeated CDC interfaces,
separate high-speed/superspeed buses, ambiguity, malformed indentation and
unknown observations. Full CI required before merge. No live device changes,
GPU build, precision modification, model activation, controls, HUD, management
server or updater changes. Actual engine success, parity, sustained transport
performance and physical HUD verification remain open.
