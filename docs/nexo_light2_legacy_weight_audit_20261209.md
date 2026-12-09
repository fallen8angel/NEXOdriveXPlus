# Light2 external weights: historical evidence and next gates (2026-12-09)

The owner reported the installed NEXO host running L4T 36.4.7, kernel
5.15.148-tegra, TRT 10.3.0, MAXN_SUPER, multi-user.target with display-manager,
gdm and nxserver inactive. The headless Xorg and HUD are active. MemAvailable
was 7097996 KiB and CmaFree 222064 KiB of 262144 KiB. Six zram devices had
zero used bytes. Xorg had 71892 KiB RSS and 19800 KiB NvMap client allocation.
These are idle observations, not build-time allocation limits.

The imported legacy plan sidecar claims model 09d080f36965bb2a, external
weights, 512 MiB workspace, FP16, OPT3, independent patch process, and
215.834 s build time. Its observed plan size was 771100700 bytes. Its
imported-plan digest is a claim until independently checked. The old model
has different input and output shapes from Light2 (909a140019050a9d).
Do not load or reuse this plan as Light2.

The reported Jetlink revision was located in the original public repository:
https://github.com/zoompilot/jetlink/commit/194ff6dc71cd27282378fff155e94daa7770152b
The commit is a CoreML GPU keep-alive change, not an external-weight patch.
At that revision, jetlink/onnx_patch.py patch_file uses onnx.load and
onnx.save without requesting external data. The corresponding TRT build.py
uses patch_file and parse_from_file in the same builder process. It does
not implement the sidecar's separate patch process or external-weight
setting. Thus the exact producer modifications remain unidentified.
The public model performance documentation identifies 09d080f36965bb2a
as Cinque Terre V2:
https://zoompilot.ai/wiki/jetlink/mac-performance/

The reviewed Carrot 7c6be06a5b and f8c42651c versions of build.py,
onnx_patch.py, platform.py and cache.py are identical to each other.
The vendored reviewed native path also uses a plain onnx.save. Independent
prepatch already exists in NEXO; it does not demonstrate external storage.
No reason to replace the reviewed vendor or to repeat the failed cold512
build with unchanged conditions.

Read-only sidecar comparison on the installed host:

    cd /opt/carrot-jetlink/current
    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.carrot_light2_legacy_weight_audit

The command reads metadata and stats the legacy plan; it does not read the
plan payload, hash it, deserialize it, load the model or write any files.
It checks the historical model identity and compares the pinned Light2
contract. Metadata is not producer attestation or memory-fit evidence.

Next research gates:
1. Obtain the exact producer patch or recipe, including external data layout,
   file hashes and build host, without disclosing the private repository.
2. Review the actual Light2 source tensor storage and patch representation on
   a separate non-vehicle CPU lab host. No model rewrite on the installed host.
3. If justified, review synthetic external-data roundtrip and memory
   measurements before any whole-model research. Never assume external storage
   removes TensorRT tactic allocations.
4. Keep the earlier independent non-vehicle cancellation/cache study gates.
5. Do not stop HUD or Xorg, change CMA/NvMap, relax the 6.5 GiB admission or
   2 GiB hard floor, or enable driving inference.

No new GPU trial, ONNX rewrite, operational model or runtime change is
introduced here. Real external-data memory savings, timing cache retention
and whole-model parity remain unverified.
