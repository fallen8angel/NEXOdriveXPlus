# Cinque baseline and Light2 historical memory evidence (2026-12-10)

Upstream read-only comparison: ajouatom/openpilot carrot-wip, reviewed
94c18aa77129a50bcf83421853c421e00e160fae; NEXO cd42106e30d3fdafa35c1d38d6f27fc6e53d3e49.
The owner-provided inventory lists a 771100700-byte plan whose filename
starts 09d080f36965bb2a, and a 766040736-byte ONNX with the same prefix.
Carrot docs/jetlink_protocol3_compatibility.md identifies that full digest
as Cinque v2. This is a filename/size clue, not a verified local hash,
proof it was built on this board, or a compatible Light2 engine.
Carrot docs/light_speed_2_model_20261105.md records a different ONNX,
909a1400... (768749892 bytes) and 769895844-byte FP16 plan in 47 seconds.
A similar file size does not establish the same graph or memory needs.

Reuse the vendor cache convention from server/cache.py and the existing
bounded, streaming fingerprint routine in carrot_light2_donor_handoff.py.
New offline snapshot audit checks the known Cinque ONNX hash and byte
count, fingerprints the plan and sidecar, checks conflicting identity
claims and compares declared tensor shapes, output slices and frame skip
against the pinned Light2 contract. Claims are not provenance. No plan
deserialization, ONNX graph parsing or inference is performed.

Run only on an authorized, quiescent copy of the cache on a disconnected
development computer (copy is not created by this command):

    python -m openpilot.tools.jetson.carrot_cinque_baseline_evidence /lab/cache-copy

The owner log lists no timing cache. Do not manufacture one from a plan.
Existing donor handoff, signed descriptor and strict cache attachment
tools remain the route for independently reviewed Light2 evidence.

The existing historical native evidence reader now exposes the observed
memory checkpoints before/after timing cache attachment, the sampled
minimum, worker RSS and reported CUDA package/runtime/driver versions.
Cold512 receipt: initial MemAvailable 7167791104; before attach
5099429888; after attach 5099089920; sampled minimum 2118164480 bytes.
An empty cache attached, not proof of reusable tactics. All eight
reported whole-build attempts stopped at the 2 GiB reserve, not proven
kernel OOM. Workspace from 256 MiB to about 2.66 GiB did not solve this.
The recorded CUDA runtime 12090, driver 12060 and cuda-bindings 12.9.9
differ from the system CUDA 12.6 package number; this alone does not
prove a library mismatch or cause. Do not reinstall or change CUDA
without independent evidence. Producer peak RAM remains unknown.

Next priorities: obtain genuine build origin and sidecar for Cinque;
compare graph structure offline in an independent environment if both
verified ONNX files are available; obtain authorized Light2 producer
artifact/build receipt using existing donor tooling; compare actual
memory and package evidence before considering a new lab experiment.
No automatic retry. Keep 6.5 GiB admission, 2 GiB floor, existing
precision/recurrence validation, native fallback, HUD and NCM unchanged.
USB SuperSpeed verification is a separate parked-vehicle task.
No vehicle controls, firmware, runtime, updater or inference changes.
