# N16 P1: separate stable descriptors from shared RAM observations

Physical logs on ae529666 show previous 16 KiB cap rejected another boot with CUDA device_memory_bytes 7990009856 -> 7989985280 (-24576 bytes); saved and live host MemTotal corroborate; all seven other runtime fields exact; warm headroom passed (three samples, +9330688 bytes). Old pinned checkpoint migrated successfully. This is not native TensorRT rejection; builder was not reached.

## P0 upstream review

ajouatom/openpilot carrot-wip b6abb96322397a9bb700471d68a5be33341706be, third_party/jetlink/jetlink/server/backends/trt/build.py blob cd750be7aa5fa4639451d03346f1797950458270: CUDA device name + compute capability and TRT version identify cache key; native attach uses ignore_mismatch=False. NVIDIA CUDA for Tegra (https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/) explains shared SoC DRAM; TensorRT optimization docs (https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html) require matching hardware/software and strict cache attach. Neither specifies a permissible MemTotal drift. No third-party code imported, original pinned builder retained.

## P1 private pre-admission

Keep exact GPU descriptors and software fields separate from boot-dependent reported shared memory. Only the reviewed Orin Nano Super model, Orin-sm87, 8 SM, 7–8 GiB reported total band, 4 KiB-aligned totals and maximum absolute delta 1 MiB can enter a cross-boot warm private trial. Both saved pre/post host MemTotal and live supervisor pre/recovery + worker MemTotal must agree with corresponding CUDA values. 1 MiB is a conservative engineering trial ceiling (not NVIDIA guarantee or proven physical range); tested observed 16/24 KiB and boundary/failure cases. No change to 6.5 GiB start, 2 GiB floor, 32 MiB baseline or timing cache validation. Native strict attach still mandatory, no fallback.

New local receipts record a best-effort SHA256 of device-tree board serial (never raw serial). A recorded fingerprint must match or resume fails. New receipts without a fingerprint retain exact-runtime admission only. Legacy receipts from reviewed f65af65b / ae529666 with no fingerprint may use the narrowly corroborated trial path; unique board identity is explicitly unverified, not inferred from model descriptors. Original receipt/seed pin, ownership, config hash, kernel, inventory, vendor, profile and native strict validation remain. No old receipt rewrite; reviewed predecessor source admission retained. No production, CAN, DM, HUD, updater changes.

## P2/P3 acceptance

CPU regressions simulate admission and refusal, not native GPU operation. Actual warm seed attachment/build remains disconnected bench verification, then separate numerical GPU/CPU parity and whole-model research. No production activation, automatic retry, or forced cold build.
