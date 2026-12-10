# Light2 historical tactic memory comparison (2026-12-10)

Read-only upstream review: ajouatom/openpilot carrot-wip
94c18aa77129a50bcf83421853c421e00e160fae, third_party/jetlink/jetlink/server/backends/trt/build.py.
Upstream sets WORKSPACE and optimization level and loads timing cache; no
explicit TACTIC_DRAM limit in that reviewed builder. NEXO already has opt0,
128/256 MiB TACTIC_DRAM, private timing cache and compilation-cache-disabled
research profiles. The native cold512 profile instead uses upstream opt3
with 512 MiB workspace; these are not controlled comparisons.

Operator 23:43 diagnostic: cold512 history corroborated the last observed
Measuring tactic time marker at 2,118,164,480 bytes MemAvailable (1.97 GiB).
A preceding interval shows MemAvailable -309,768,192 bytes, RSS
+304,975,872, RssAnon +301,113,344. These are overlapping observations,
not exact attribution of GPU or CPU allocations. CMA minimum 13,217,792
bytes is not proof of contiguous allocation failure. The historical
workspace profile has 228 unmatched markers; the reason is unknown.
Do not authenticate them by weakening the original matching rule.

Extend the existing offline phase tool with separately labeled embedded
marker-only and receipt-history-corroborated runs; aggregate consecutive
same-name/parent markers without bridging missing samples. The original
intervals and lowest fields remain strict. The existing native evidence
audit also inventories legacy 3-frame receipts and reports requested and
checkpoint optimization/tactic limits separately. Requested settings do
not prove actual effective config. Parser-only records require explicit
parser evidence. Compare prior runs without launching any new build.
Neither tool establishes causality, successful parity or deployment safety.

Commands on exported copies (no GPU execution):
    python -m openpilot.tools.jetson.carrot_light2_native_evidence --cache-dir /lab
    python -m openpilot.tools.jetson.carrot_light2_phase_evidence workspace-140 \
      /lab/nexo-carrot-light-speed-2-workspace-140-result.json \
      /lab/nexo-carrot-light-speed-2-workspace-140-memory.json

No change to build/optimization/tactic settings, CUDA environment, model,
cache reuse policy, USB mode, NCM, HUD, vehicle control, or 6.5/2 GiB
guards. The actual CUDA library mappings were absent in the idle process;
no evidence of mismatch. Physical USB SuperSpeed is still unverified.
