# N16 build host review (2026-11-30)

The installed NEXO release 8b6a8667 completed the whole parser-only probe
on a Jetson Orin Nano Super (P3767-0005, 7.4 GiB visible RAM).
The parser recognized 3146 layers. Heap trim changed process RSS by
-225280 bytes (reduction convention) and MemAvailable by zero.
The validated whole-build records stopped at the existing 2 GiB reserve.
The largest observed system-wide available-memory drop was 5753683968 bytes;
adding the unchanged guard gives 7901167616 bytes. This is not the memory
needed for a complete build. The CUDA peak is not measured.

The pinned carrot-jetson builder at d0dc96fa and the separately reviewed
openpilot builder at 2c380c9be both use weak TensorRT 10 network typing,
FP16, default opt3, a workspace limit, and timing cache saved after a successful
build. Their source blobs are different; this is a scoped configuration
comparison, not proof of full runtime equivalence. The upstream N16 integration
document reports a successful owner-device engine probe and approximately
20 Hz parked model publication; it does not specify the successful device's
memory/module identity or peak build allocation. Do not assume its engine
can be copied to this device. JetPack does not support the TensorRT hardware
compatibility mode; no plan import or transfer is approved by this report.

Read-only target report (from the installed release):

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.nexo_n16_build_host

If a separate candidate host is available, use the same version of the
fingerprint module and capture its JSON using the candidate's Python environment:

    python -m openpilot.tools.jetson.nexo_n16_parser_memory > candidate.json

Transfer only the fingerprint JSON by a trusted method and compare it with
the target:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.nexo_n16_build_host --candidate candidate.json

The comparison checks exact available identity fields and historical memory
headroom. A mismatch is a blocker to treating the candidate as identical,
not proof that all engine variants are incompatible. Even matching fields
are not proof of engine compatibility. No host purchase, build, transfer,
runtime activation, guard changes, swap changes, or vehicle use is authorized.
The previous split experiment completed 140 frames but failed the synthetic
comparator; do not promote that result or repeat the same whole-build profile.
