# External weights follow-up (2026-12-10, independent offline research)

Owner's current installed source: 3066349a884f2e30f3beaa642f18c712c17dac29, matched on both devices.
The Cinque ONNX SHA256 matches upstream 09d080f3... and its 771100700-byte
plan hashes to 5d7a4a40ad3830fb4406694dddc1b13f1c05a8d47360586c6891bfce8f1f3ca2,
matching the local sidecar's imported_plan_sha256. This establishes
agreement with a local claim, not authenticated origin, compatibility or
inference correctness. The sidecar claims FP16, OPT3, workspace 512 MiB,
215.83409810066223 s, external_weights=true, separate patch subprocess,
and jetlink_commit 194ff6dc71cd27282378fff155e94daa7770152b. That commit
could not be resolved in the two checked repositories ajouatom/openpilot
and ajouatom/carrot-jetson. No conclusion about whether it exists elsewhere.
The glob search found no .weights, weights.bin or .onnx.data file. It was
not an exhaustive inventory of transient or differently named files.

Read-only upstream review: ajouatom/openpilot carrot-wip
94c18aa77129a50bcf83421853c421e00e160fae, onnx_patch.py blob
9fdd469b27b4dc4595d3cccb79aa817c8c07a156, TRT build.py blob
cd750be7aa5fa4639451d03346f1797950458270. The reviewed NEXO Light2
research copies have the same blob identities. patch_file uses onnx.load,
strip_tinygrad_ops, image patch, checker and onnx.save with no explicit
save_as_external_data. build_engine uses a temporary patched ONNX and
parse_from_file, not a demonstrated external-weight optimization. The
reviewed carrot-jetson onnx_patch.py at d0dc96fa32410403dfb2fefff3e2909c11ec109b
also does not establish the historical external-weight implementation.

Existing NEXO prepatch is a separate child with exact patched SHA and
hard-link verification; the cold512 profile already repeats the stated
workspace and process separation, and stopped at the 2 GiB guard.
Existing parser-only heap measurement maintains parser/network/weight
lifetimes; malloc_trim cannot free live weights. Do not duplicate these
routes or alter the builder, memory floor, parser lifetime or CUDA packages.

New baseline sidecar summary distinguishes claims from verified artifacts.
New structural audit reads only exact original model copies, inventories
serialized tensor storage markers (including nested attributes) and
compares top-level operators and input/output names. It does not resolve
external files, parse a plan, modify ONNX, run inference or claim graph
equivalence. It cannot recover a historical patched graph from the plan.

Run only on an independent offline workstation with sufficient RAM
(e.g. 16 GiB or more as a starting point, not a proven requirement).
The command reads large protobufs one at a time. Do not run it on
the installed 8 GiB Jetson, the comma, or a live vehicle cache.

    python -m openpilot.tools.jetson.carrot_external_weights_evidence \
      --cinque /lab/cinque.onnx --light2 /lab/light2.onnx

Remaining evidence: authorized original builder source and exact external
tensor manifest, before/after parser and builder RSS/CUDA allocations
from a separate non-vehicle lab, actual loaded library identity, genuine
Light2 timing seed or completed plan with independent producer provenance.
Neither workspace reduction nor different serialization is a guarantee of
lower peak build RAM. No automatically retried or authorized GPU build,
cache import or activation. Existing model, HUD, USB NCM, updater,
native fallback and all safety thresholds remain unchanged.

The observed active service is carrot-jetlink.service, not
carrot-jetlink-server.service. The 5599 listener and unchanged USB TX
drop count (107) resolve the immediate service-name and counter questions;
they do not prove inference or sustained communications performance.
