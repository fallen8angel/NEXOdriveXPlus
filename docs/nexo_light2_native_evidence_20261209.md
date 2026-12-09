# Light2 whole-model research priority (2026-12-09)

Carrot f8c42651c uses one full patched model, weak typing on TRT 10,
FP16, OPT3 and an adaptive workspace of 40% of MemAvailable, bounded
by 256 MiB and 4 GiB. The workspace is a tactic limit, not a RAM guarantee.
Its documented 7c6be06a5b installation built a 769895844-byte plan in
47.0 s. That record does not establish cold/warm cache state or peak RAM.
The current upstream builder saves timing cache after a successful build,
not after cancellation. No Jetson numerical parity threshold is documented.

Owner-reported split-three test after the USB cable replacement completed
in 780.7 s, with 3951517696 bytes minimum MemAvailable and no reported
receive errors or HUD reconnects. Two-stage and three-stage recurrent
comparisons exceeded the private tolerance at 2645 and 25891 elements.
Neither is a deployment candidate. Keep these CPU diagnostics as research.

First review the existing whole-model receipts instead of repeating a
failed build. On the installed Jetson, this command is metadata-only:

    cd /opt/carrot-jetlink/current
    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.carrot_light2_native_evidence

The report covers existing adaptive, native, split-prepatch, fixed 512 MiB,
seeded and donor-seeded builds plus the latest three-stage CPU receipt.
Missing and unusable receipts are distinct from failed builds. Requested
workspace and recorded effective workspace are separate fields. Unknown
data stays unknown; receipt digests identify the observed bytes, not their
authenticity. A receipt is historical evidence, not live preflight or
permission to retry. Do not use this command to infer GPU readiness.

Next gates, in order:

1. Review actual stored results for adaptive workspace before selecting any
   further research profile.
2. Run the existing synthetic control and cancellation probe only on an
   independent non-vehicle lab host with TRT 10.3.0. See
   nexo_light2_synthetic_cancel_20261209.md.
3. Review real cancel-to-return time and strict cache roundtrip evidence.
   A larger serialized cache alone does not prove useful tactic reuse.
4. Only after independent evidence, design a bounded lab warm/cold study.
   Never remove the existing 2 GiB hard stop or 6.5 GiB admission condition.
5. Continue whole-model research with separately reviewed memory,
   numerical parity and throughput criteria. Keep split deployment on hold.

This change adds no vehicle inference, builder, service, HUD or updater
integration. No model files, live timing cache or settings are changed.
