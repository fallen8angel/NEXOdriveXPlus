# Light speed 2 post-build memory evidence (read-only)

The cold 512 MiB trial stopped at the existing host memory floor during tactic timing, not at a confirmed kernel OOM. Prepatch and parsing succeeded; no completed LS2 plan, independent parity or vehicle acceptance was obtained. The smaller observed group RSS is not a completed-build peak comparison. Keep existing guards and do not automatically retry.

## Upstream reuse first

The pinned [Carrot LS2 bench report](https://github.com/ajouatom/openpilot/blob/28827bbf9e561869b4d98b3ec98412140a1bc6ed/docs/light_speed_2_model_20261105.md#L65) records a 47-second Orin-sm87 TRT 10.3 FP16 build and stationary control-inactive observation. It does not establish cold-cache status, full package parity or memory headroom. Compare the existing host fingerprint and exact model/prepatch digests; seek authenticated compatible donor evidence using the existing reviewed-plan/seed verification routes. No donor artifact has been obtained or approved in this change. Do not use a different model's plan or override mismatch checks. Existing NCM diagnostics already use the live protected interface receipt rather than an old MAC-derived name.

## Explicit observation

On a disconnected bench, in the trusted installed runtime directory, execute the module without elevated permissions:

    cd /opt/carrot-jetlink/current
    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.nexo_memory_recovery_audit

The standalone command reads a bounded subset of /proc/meminfo, the NvMap client total, configured pool size and individual pagepool debug counters, if available. It does not create a CUDA context, change any kernel parameter, clear a cache, touch services, modify model settings or schedule work. Unsupported/denied/malformed fields remain null or absent. Do not grant additional privileges or alter debugfs access for this tool. The pagepool fields are based on the exposed nvmap driver names; installed kernel support is unverified. They are raw values, not a computed occupancy, and the configured maximum is not allocated RAM. NVIDIA's [memory guidance](https://developer.nvidia.com/blog/maximizing-memory-efficiency-to-run-bigger-models-on-nvidia-jetson) describes the separate NvMap client observation in a shared memory system. Record comparable same-boot samples only if a separately approved offline experiment exists; no new build is requested here.

No modification to the runtime, vehicle controls, safety, HUD, network or update logic is made. CI and actual target-device observation remain separate from isolated parser tests. The next research decision requires verified donor compatibility or a new evidenced memory hypothesis; no guard reduction or production activation.
