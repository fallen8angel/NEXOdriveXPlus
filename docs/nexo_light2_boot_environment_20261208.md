# Light speed 2 boot-build comparison (2026-12-08)

CarrotBot's response agrees with the reviewed upstream code, not proof of the successful donor's memory or cache state. Rechecked ajouatom/openpilot carrot-wip 0502bff33bffa1a0ab78486848ce733b3d5d2a34: tools/jetlink/update_host.py (blob 4e21560e1514e26fac9d162d70bd8ef1879ee5de) activate() requires both inference and HUD inactive; probe_release.py (bef60b446896388feac6babfddc63079260ca289) runs an independent finite three-frame probe before activating the selected release. TRT build.py cd750be7aa5fa4639451d03346f1797950458270 uses FP16 and default OPT3, Workspace = 40% of observed MemAvailable (256 MiB to 4 GiB), and device/TRT-keyed timing cache. The 47-second Light2 success report does not record actual initial RAM, cache hits or workspace. Its 5.6GB DATA figure is disk, not RAM.

XPlus already contains the upstream builder and split preprocessing, cold/warm timing experiments, guarded independent CPU/GPU replay, signed bundle and plan metadata audits. Seven recorded whole-model builds stopped at the XPlus 2 GiB reserve, not confirmed OOM. NEXO's running diagnostic environment differs from the upstream boot-time probe. Current GPU PMU timeout precedes a kernel restart in a previous console; causal direction remains unknown. Do not lower the reserve, stop protection/vehicle services or repeat a failed whole-build profile without new evidence.

New explicit Light2 build-environment audit reuses N16 read-only service and Workspace diagnostics. It observes endpoint MemAvailable/CMA/swap, cgroup MemoryCurrent of the known services, prior console classification, historical guard shortfall, and bounded identity of the exact on-device timing seed (no TensorRT import, no plan load, no cache modification). A cache hash does not prove compatible TRT contents. Endpoint memory observations are not peak or continuous samples; a guard shortfall is not additional RAM required for completion. No automatic GPU build or activation.

On installed matching version, fully Offroad with external AI OFF, vehicle not moving:
```sh
ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes jetlink@192.168.100.250 '
cd /opt/carrot-jetlink/current &&
/opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.carrot_external_trial \\
  --comma-ssh comma@192.168.100.127 \\
  --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519 \\
  --build-environment-audit
'
```
The existing guard and DATA layout check precede observation, with fresh guard, boot ID, release and NCM config rechecked at completion. Only existing guard diagnostic receipts may be written. Inspect actual service memory and seed state before designing any independent maintenance experiment. No actual memory reduction, reboot repair, TensorRT success, paced 20Hz or HUD prediction claim is made. Retain original vehicle control, safety, and existing 3/140 parity gates. Physical validation is required separately.
