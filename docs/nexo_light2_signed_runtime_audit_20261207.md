# Light speed 2 upstream-first audit and next research gates

Base 4ba810e336f611f55030fed8e59d30efc6f78ecc. Owner device audit 2026-12-07: Orin Nano Super, aarch64, L4T36.4.7, TRT10.3.0, available 7261962240 bytes, swap unused. Two existing plans: other model 771100700 bytes and unknown FP16 test 57019028 bytes. Neither may be loaded as Light2. Seven whole builds stopped below 2 GiB MemAvailable; no confirmed OOM. New previous console shows PMU timeout at 322.455s immediately before kernel restart at 322.456s; direction of causality unknown. Do not change MAXN_SUPER, clocks, watchdog or firmware based on this evidence.

Reviewed current public Carrot 0502bff33bffa1a0ab78486848ce733b3d5d2a34. Exact source identities:
- docs/light_speed_2_model_20261105.md a10cce68e8b593ca7e597b3855400c70bbceb607: parked upstream engine 769895844 bytes, build 47s, 2405 stationary frames, mean model 37.569ms; not donor hardware identity or road acceptance.
- model_catalog/light-speed-2-release.json 8627113c4fc9797f2f147667851334a46c2127eb: signed 64925178-byte source/runtime bundle, not a documented prebuilt Light2 engine.
- tools/jetlink/build_host_bundle.py 6cb582a61cc6f3b73e1d1c2e85cce46add22e15e exports committed sources; tools/jetlink/update_host.py 4e21560e1514e26fac9d162d70bd8ef1879ee5de signature canonicalization and public key 6d3d804b641632b400ffa36f73d3d1ff90282a95 reused in audit only.
- tools/jetlink/prepare_cache.py 9578151e70fa95cf13d0cc415b47e934df5e1a27 validates source/spec/backend; existing XPlus isolated reviewed-plan path adds authenticated producer digest and exact host runtime.
- docs/jetson_nav_device_20261013.md ad1f6e6d9e8f76e07fd5e18d6d6c75a38ad0ed7e documents separately signed RL Nav prebuilt plan; different model, not reusable here. No documented Light2 donor download found in inspected public sources. The actual NAS Light2 archive could not be retrieved in this development session.
- Additional public heads countpia-a/openpilot 88cf5e9de86126b62a34eb5b9f91f96b44c6299c; ajouatom/carrot-jetson d0dc96fa32410403dfb2fefff3e2909c11ec109b. No unrelated changes imported.

Explicit parked command on the installed release (existing reverse SSH guard and trusted key):
```
python -m openpilot.tools.jetson.carrot_external_trial --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519 --audit-runtime-bundle
```
Uses existing protected DATA and trial lock, verifies Ed25519 and exact immutable archive hash/size, checks model/source/storage contract by streaming metadata, reports plan member inventory without extracting/loading anything. Temporary archive automatically removed, no new updater trust or runtime activation. Bound archive members/expansion, elapsed time and RAM/disk reserve; abort when live Offroad guard changes. Upstream comparison also reports bounded prior-console classification if readable; missing pstore permission remains unknown. Existing synthetic replay adds p99 and 140-frame unpaced 50ms budget; never claims paced or live vehicle throughput.

Priority: obtain compatible attested Light2 donor; inspect signed runtime; compare measured memory profiles and require new evidence before repeating whole-build trials. Keep 2 GiB reserve unchanged. Resolve host reboot independently before GPU workloads. Existing reviewed-plan guard runs isolated 3 and 140 recurrent frames and checks all outputs; do not relax tolerance or mark real GPU parity successful. Subsequent paced 20Hz and HUD-only observer must be verified separately; no production model, CAN or vehicle control changes. No physical device test in this change.
