# Same-input N16 three-way reference diagnostic

Device c3b5f3bcc229f146e59acb8302828d4b98a341bd completed the resolved-graph
CPU FP32 widening at 22:05 KST on Dec 12, 2026, in 34.9 s; minimum available
RAM 3704193024 bytes. val_857 is a scalar -Inf, through one FP32 Cast into
12 Where masked_fill data ports. Both halves executed. All six public
outputs and 17 named raw slices were compared; 13962/18580 raw vector
elements exceeded 0.005. Relative L2 0.023073153776072514, RMSE
0.07613891283914229. Not an independent native FP32 oracle or a parity pass.

New optional precision-three-way reuses the verified cut-360 worker sequence:
original CPU journal/probe, widened left/right workers, one plain Carrot
GPU-left build/replay, one original CPU-right worker. The GPU uses the
original first-frame input digest and exact existing image adapter.
All scratch arrays are bounded and receipt-digested. CPU and GPU worker
lifetimes are sequential. Retains all nine edge comparisons against both
CPU variants, and directly compares GPU-left/original-CPU-right public
outputs with widened CPU full outputs. An original CPU-right fixed-tail
experiment substitutes widened CPU boundaries, with explicit FP16 transport
rounding and two largest failing individual edge substitutions. GPU right
half is not run. Outputs owned by the GPU left but not measured in the
existing boundary trace remain explicitly unmeasured. No claim of physical
units, parsed prediction equivalence, independent source FP32 or acceptance.
A zero synthetic frame only. Absolute threshold unchanged.

Carrot upstream carrot-wip a5350e34cadd2ac5c599178f620c801cc373a731
unchanged since previous analysis. Reuse current Carrot builder (pinned
2e8908ef8d1686d176b86c2770abd5b1b051a6a1; builder blob
cd750be7aa5fa4639451d03346f1797950458270), no new donor code.
No DM, control, HUD, 7000 server or production model changes.
Run parked, OFFROAD and external AI inactive, with existing guarded
cut-360 command and --gpu-trace-left precision-three-way.
Independent native FP32 graph/oracle remains a separate research blocker;
do not treat widened resolved graph as original training precision.
Further targeted upstream tracing, parsed output equivalence, full GPU
and recurrent validation remain pending. Never activate on vehicle.

## Native Carrot baseline review (2026-12-12)

Prefer the documented whole-model route over adding more precision probes.
The actual N16 runtime described in
[the upstream integration record](https://github.com/ajouatom/openpilot/blob/a5350e34cadd2ac5c599178f620c801cc373a731/docs/jetson_n16_integration_20261020.md)
is signed runtime abac23f644877876285a57631674ade5e901f77e. The N16 ONNX hash
and size match the NEXO trial pin. Upstream reports a three-frame finite
GPU probe and 6000 parked camera frames, not road or PKL/TRT parity.

Exact MIT Jetlink source blob IDs fetched from that runtime:

| File | Successful N16 runtime | Pinned deployment vendor | Reviewed carrot-wip |
| --- | --- | --- | --- |
| build.py | 94bdb94b1a5d01ba2d3076618d15049d5f6c44ef | same | cd750be7aa5fa4639451d03346f1797950458270 |
| onnx_patch.py | 9fdd469b27b4dc4595d3cccb79aa817c8c07a156 | d6afc28fa9cef377e2c5349082a48fa5622f2be3 | same as successful |
| engine.py | 4e713a2e3fe28edbaa783524f00e05b77bded098 | 1734bca964c72ba70cd6e4a7f839cd893baca106 | fae6aebb3c527837797a7ab10c3b5eeb659dfe42 |

Pinned vendor IDs are the existing NEXO deployment references, not newly
measured installed files. The read-only upstream audit now separately
reports installed blob equality against the successful runtime.
Latest reviewed carrot-wip a5350e34cadd2ac5c599178f620c801cc373a731
has the same three blobs as the prior openpilot reference. No new donor
implementation is justified solely by that branch head.
Source identity is not memory-fit or numerical-equivalence evidence.
Retain existing whole-model memory-guard failures and split replay
receipts; do not lower reserves, widen tolerances, repeat identical builds
or activate an unverified engine. No live inference or DM changes.

## Installed native-path findings (2026-12-12, e46581b8)

The device audit confirmed the pinned Jetson vendor, and the build.py blob
matched the documented successful N16 runtime. The vendor's onnx_patch.py
only supports img/big_img, whereas the successful runtime adds the stateful
image queue. NEXO's existing isolated patch_stateful_images already implements
that donor algorithm (same supported operators, floating-point Cast rules,
and UINT8-to-FP16 retyping); do not create another implementation.
The successful engine.py adds configure_state_feedback and host staging
reuse via state_buffers.feedback_sources. This is a recurrent host-copy
optimization, not evidence of changed mathematical precision or a solution
to whole-model build memory exhaustion. No live port is made.

The installed package manifest reports f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5,
distinct from the experimental N16 pin 01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a.
Manifest identity alone cannot establish the active model or engine.
The historical full replay receipt lacks failure_counts_by_output; the
audit now lists missing fields without synthesizing counts or accepting
parity. The older whole-model memory timeline remains independently
consistent: initial available 7221035008 bytes, minimum 2099941376 bytes,
2 GiB guard shortfall 47542272 bytes. Prefer reviewing this measured
guard failure and native donor differences rather than rerunning an
identical trial. Other missing receipts remain missing.
No inference implementation, active model selection, DM, HUD, CAN, memory
guard or production gate changes. Actual native whole-model parity and
hardware fit remain unverified.

## Native source equivalence gate (2026-12-13)

The successful Carrot builder (94bdb94b...) and current development builder
(cd750be7...) use the same adaptive workspace calculation, timing cache
load/save and tactic selection interface. The development version changes
atomic plan/metadata persistence, not the memory budget algorithm.
The successful runtime uses an advisory, device/TRT-specific timing cache;
the NEXO isolated whole-builder already passes a private scratch cache
path, but has no verified warm-cache reuse or measured RAM reduction.
Do not assume a cache can solve the measured 2 GiB guard abort. No production
cache access, memory guard adjustment or identical build retry is introduced.

Hosted Arm64 CI now compares the actual pinned donor patch_file with
NEXO's existing separate-process ONNX preprocessing using the exact pinned
Jetson strip_tinygrad_ops (identical implementation in the two donor files).
Both original MIT source files are fetched read-only at fixed commits and
checked against their reviewed Git blob IDs before execution. The normal
PR check verifies byte-identical patched graphs and exact CPU results over
all byte pixel values in four synthetic input cases. The optional existing
official-model ARM acceptance workflow also compares the complete 814591107
byte source's patched output digests in separate CPU workers, after verifying
the original model SHA-256. No ONNX rewrite implementation is added.
The full-model step is opt-in; a synthetic pass does not imply official
graph, recurrent GPU, memory-fit or vehicle acceptance. No production
runtime, DM, HUD, CAN, 7000 server or safety protections are changed.

Next native-route work requires a reproducible, guarded whole-engine build
environment or compatible higher-memory host, not a speculative timing-cache
or engine transfer. The upstream successful build's actual RAM peak, timing
cache warmth and hardware configuration remain undocumented in the reviewed
integration record.

### Full graph identity and parser memory checkpoints

The complete official ONNX produced 814589179 identical bytes with the
successful donor and the NEXO preprocessor on Linux x86_64. Both matched
the pinned Jetson CPU prepatch SHA-256
`b68573e1c10d72850c227266070d5f0c82b5a1d937ab5392b8180c988deb9b6a`.
The opt-in Arm64 CI run compares this identity once before cut 360 and
records each CPU patch worker's peak RSS in the artifact. Both cuts retain
their separate first-frame and recurrent comparisons.

Use the existing whole-parser-only Offroad trial to sample the same worker
immediately before and after parsing and after the heap trim. The three
samples are `before_parse`, `parser_memory_trim.before` and
`parser_memory_trim.after` in the result JSON. Compare process RSS/PSS,
system MemAvailable/CmaFree and CUDA free/total individually. Orin shares
physical RAM across these views. Each is a point sample. The probe uses the
pinned native TensorRT parser directly on the separately checked file and
does not load the Python ONNX rewriter. GPU allocation ownership and the
peak of tactic selection still require independent evidence.

### After the 5110efe4 parser probe

The reported 3,146-layer device parse cost 787 MiB of MemAvailable.
RSS grew 793 MiB, CUDA free fell 654 MiB and CmaFree fell 133 MiB.
These overlapping views of shared RAM cannot be added. Heap trim had no
material benefit. The older 1.96 GiB guard stop with zero free CMA is a
different run. Neither record identifies a failing CUDA allocation.

The successful and development Carrot build.py revisions above use weak
typing with FP16 on TRT10, default opt3 and 40% of available RAM clamped to
256 MiB–4 GiB. They pass the file to OnnxParser and keep the parser and
network alive through build_serialized_network. The plan is written via
the buffer protocol. Actual field overrides, power mode, board memory,
initial timing cache and peak memory in that successful run are unknown.
Pinned host state feedback and CUDA Graph replay apply after engine load.

The opt-in --whole-lean-builder experiment compares against the existing
--reuse-checked-prepatch --whole-no-compilation-cache opt0/tactic256 path.
Keep the same workspace (256 MiB), one builder thread, no auxiliary
streams, private cold timing cache and guards. Require the verified read-only
slot, original SHA, Offroad and external AI off. Only in the disposable
builder, supply the verified hardlink to Jetlink's local patch_file import.
A missing, duplicate or changed handoff stops the trial. No model rewrite,
heap trim, parser destruction or change of tactic sources is involved.

A Linux x86_64 import-only comparison used five fresh processes per path
with a stand-in TRT module, the pinned vendor and a sparse test file.
Median RSS after handoff was 37,888,000 versus 31,129,600 bytes. Median
PSS was 35,449,856 versus 28,709,888 bytes. The difference is smaller
than the previous device guard shortfall. Measure the device separately.

Use cache/nexo-n16-whole-lean-builder-{result,memory}.json. Compare the
builder RSS/PSS and system minima at matched phases with prior receipts.
Read before_parse, after_parse, before_serialization and after_build from
the result or its worker_result on interruption. Subphase sampling is
bounded and can miss short phases. CUDA free samples are taken outside
TensorRT callbacks. Missing checkpoints remain unknown. Require a verified
plan, load and finite outputs before considering a separate GPU parity test.
A guard stop is a failure. Preserve the evidence and avoid identical retries.

Additional read-only references (MIT, no code imported) were
fallen8angel/sunnypilot master b12d75706aeca82092dc5e26474161636e2bd9e2
(openpilot/sunnypilot/models/manager.py, cached artifact hash checks) and
fallen8angel/openpilot master 4f3eb3f8fe76d8359ff7c14a57489bf269998250
(openpilot/selfdrive/modeld/modeld.py, tinygrad input views and state queues).
NEXO already validates the staged file. The tinygrad runtime has different
buffer ownership. Jetlink references above use the original MIT sources.

## One-variable Carrot tactic comparison on the 2019 NEXO FE bench

Baseline NEXO 62e04082a80a91013ff2bc0c04eb18a576cfb84f used the checked
N16 handoff. The 243-sample capture reached the 2 GiB guard at 2,136,838,144
available bytes. The 23 PSS samples labelled Measuring tactic time gained
2,527,375,360 anonymous bytes. The first retained zero-CMA observation
still had 2,481,676,288 bytes available. Neither the allocation owner nor
the full-build peak was established. Jetlink and HUD were charged 31,887,360
bytes together in a separate idle snapshot. This is not guaranteed free
space. No timing seed was observed.

Reviewed MIT Jetlink sources, read-only

- ajouatom/openpilot abac23f644877876285a57631674ade5e901f77e, signed nav
  runtime, and carrot-wip a5350e34cadd2ac5c599178f620c801cc373a731.
  tools/jetlink/update_host.py requires stopped inference and HUD before
  activation. tools/jetlink/probe_release.py checks three recurrent frames.
  third_party/jetlink/jetlink/server/backends/trt/build.py defaults to
  optimization level 3, FP16 on TRT 10 and a dynamic workspace ceiling.
  The deployment report was added in 8c5b317348a7b8f3d565b675a57664680890f4db.
  Its exact board RAM, warm-cache state and build peak are unknown.
- ajouatom/carrot-jetson main d0dc96fa32410403dfb2fefff3e2909c11ec109b,
  same reviewed build.py blob 94bdb94b1a5d01ba2d3076618d15049d5f6c44ef.
  Reuse that installed builder. Do not run the operational updater as a test.

Read the comparison with the installed venv and current release on Jetson

    python -B -m openpilot.tools.jetson.nexo_n16_build_host --environment

One explicit Offroad experiment on a disconnected bench, external AI off.
Requires the saved opt0 failure and timeline plus the verified prepatch.
An existing opt3 result or timeline stops another run. Do not clear receipts.

    python -B -m openpilot.tools.jetson.nexo_n16_trt_trial \
      --comma-ssh comma@192.168.100.127 \
      --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519 \
      --whole-carrot-probe --split-builder --whole-lean-builder --whole-lean-opt3 \
      --workspace-mib 256 --optimization-level 3 --tactic-dram-mib 256 \
      --whole-no-compilation-cache --reuse-checked-prepatch --whole-memory-wait-s 120 --samples 3

Only optimization level changes among builder settings. Test whether the
upstream search strategy changes the observed memory trajectory. It can
also increase memory or time. No automatic boot build, service stop,
operating cache reuse, model selection or guard changes. Inspect
cache/nexo-n16-whole-lean-opt3-{result,memory}.json. Optional glibc
mallinfo2 counters describe allocator activity, not residency or CUDA
ownership. Do not add those counters to PSS or MemAvailable. The labels
are sampled, not exact tactic boundaries. Two interrupted runs do not
establish savings. A plan and three finite constant-input calls still
require a separate 140-frame recurrent parity study before further work.

## One late host heap experiment after the Opt3 guard stop

The Opt3 bench run on 067f0168c93887a697ef114f8f19e33889d91ea1
stopped at the 2 GiB reserve. Two adjacent samples 519 ms apart
showed builder RSS +1,131,233,280 bytes, anonymous RSS +1,133,826,048
and file RSS -2,592,768. MemAvailable fell by 516,161,536 bytes.
Both samples referenced the same older refit callback. They cannot establish
the allocation owner, subphase at the instant of allocation or final plan size.
The last glibc free arena sample (335,732,288 bytes) may include pages which
cannot be returned. This is a different hypothesis from trimming at parse time.

Compared the MIT Jetlink implementations in ajouatom/openpilot carrot-wip
a5350e34cadd2ac5c599178f620c801cc373a731 and ajouatom/carrot-jetson main
d0dc96fa32410403dfb2fefff3e2909c11ec109b. Both use parse_from_file,
keep parser weights alive, then write the native plan buffer directly.
The newer upstream flush, fsync and replace occur after the native build.
Keep the pinned builder and existing checked handoff. No duplicate Python
plan bytes, network changes, service stops or operational cache writes.

On an isolated Offroad bench only, after installing the protected release,
run the following from /opt/carrot-jetlink/current with external AI disabled.
The original Opt3 failed result and matching on-device timeline must still
exist. Never reconstruct or remove these files to enable another run.

    /opt/carrot-jetlink/venv/bin/python -B -m openpilot.tools.jetson.nexo_n16_trt_trial \
      --comma-ssh comma@192.168.100.127 \
      --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519 \
      --whole-carrot-probe --split-builder --whole-lean-builder --whole-lean-opt3 --whole-late-trim \
      --workspace-mib 256 --optimization-level 3 --tactic-dram-mib 256 \
      --whole-no-compilation-cache --reuse-checked-prepatch --whole-memory-wait-s 120 --samples 3

This opts into one malloc_trim(0) only inside the private builder, at
Determining refit engines under Computing profile costs, with at least
256 MiB of free glibc arena. No CUDA calls inside the progress callback.
A missing trigger, insufficient free arena or unavailable measurement
prevents loading a candidate. The supervisor reduces the poll wait to 50 ms
for up to 15 s after observing refit entry. Sampling is best effort, including
gaps during mandatory SSH checks. Compare actual timestamps and read
refit start/finish and native return markers separately. No marker means
unobserved. A missing return does not identify a particular native operation.

Only the CLI summary is shortened. Keep cache/nexo-n16-whole-late-trim-result.json
and cache/nexo-n16-whole-late-trim-memory.json. Inspect late_trim.measurement
for RSS reduction and MemAvailable change. Never add RSS and CUDA on Orin.
A positive trim return alone cannot prove a lower peak or sufficient RAM.
Even three finite synthetic calls leave 140-frame parity and 20 Hz unverified.

## 2026-12-13 • N16 post-refit comparison on an isolated bench

The baseline at 94c0dde9a665e21e57c9a50b5d44a45219b81bcb stopped below the
2 GiB floor. The rounded Jetson samples from monotonic 397.045 to 397.390
show +1198.7 MiB RSS, +1199.1 MiB anonymous RSS and -481.7 MiB MemAvailable.
CMA stayed near 5.2 MiB. These are overlapping observations. The last
tactic label does not identify the active allocation. TensorRT had finished
the progress phase "Determining refit engines" but had not reported a
native return. This phase is distinct from restoring weights at runtime.

| Reviewed source | Relevant behavior |
| --- | --- |
| ajouatom/openpilot carrot-wip a5350e34cadd2ac5c599178f620c801cc373a731 and ajouatom/carrot-jetson main d0dc96fa32410403dfb2fefff3e2909c11ec109b, Jetlink MIT | third_party/jetlink/jetlink/server/backends/trt/build.py parses from file, keeps parser-owned weights through the build and writes the returned native buffer. Subsequent file writes cannot explain the observed pre-return jump. No measured peak for this exact N16 build was available. |
| NVIDIA/TensorRT release/10.3 5b990f0a739d8faf962dfe54f4829942633c639c, Apache-2.0 | include/NvInfer.h, include/NvInferRuntime.h, python/src/infer/pyCore.cpp and python/src/parsers/pyOnnx.cpp expose STRIP_PLAN, REFIT_IDENTICAL and file-based ONNX refit. No streamed native builder output was found in these Python bindings. |

The new opt-in profile uses the existing checked prepatch handoff and
Carrot builder. No second Python ONNX graph or Python copy of the returned
plan is needed in the builder. Internal TensorRT copies are unknown.
The only builder policy change is the stripped identical-weight contract.
It may alter fusion, tactics or phase order. It may also move pressure to
load or refit. A smaller plan alone would not prove reduced peak memory.
The existing single trim at refit entry remains unchanged. Capture allocator
slack at phase finish and use a 20 ms poll wait for up to one second.
Compare sample timestamps, not an assumed sampling frequency.

Keep both previous Late Trim files. Only a matching guard stop with a
measured anonymous rise of at least 512 MiB before native return qualifies.
This threshold selects the experiment and never changes the 2 GiB floor.
Do not delete evidence or repeat a failed baseline. Run once, only with
the vehicle disconnected, Offroad confirmed and external AI disabled.

    cd /opt/carrot-jetlink/current && /opt/carrot-jetlink/venv/bin/python -B -m openpilot.tools.jetson.nexo_n16_trt_trial \
      --comma-ssh comma@192.168.100.127 \
      --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519 \
      --whole-carrot-probe --split-builder --whole-lean-builder --whole-lean-opt3 \
      --whole-late-trim --whole-strip-refit \
      --workspace-mib 256 --optimization-level 3 --tactic-dram-mib 256 \
      --whole-no-compilation-cache --reuse-checked-prepatch --whole-memory-wait-s 120 --samples 3

Inspect the private nexo-n16-whole-strip-refit-result.json and matching
-memory.json under cache. Compare refit_window, at_refit_finish, at_return,
plan_bytes in the terminal summary, and minimum available RAM across all
stages. The builder must exit before load. Require a matching plan receipt,
the same read-only prepatch SHA before and after parsing, a successful
identical_refit with zero missing weights and three finite synthetic calls.
No restored plan is reserialized or published. A passing probe does not
establish 140-frame accuracy, timing suitability or authorization for use.

## 2026-12-13 • Separate system pressure from TensorRT builder requests

At ad75e40539c4b0837caaeb052286b0b2e0005de4 the stripped builder reached
the 2 GiB guard before the specified refit callback. Between 492.86 and
494.94 s, MemAvailable fell 753.5 MiB while builder RSS fell 60.4 MiB.
The minimum observed later was 2,123,411,456 bytes. The shortfall at
interruption cannot predict the RAM needed for a completed build. The
last sampled tactic label can outlive the event. Neither a CUDA allocation
nor a CMA cause was established. Do not repeat the previous run.

| Read-only source | Review and reuse |
| --- | --- |
| ajouatom/openpilot carrot-wip 960874fd24a3322ffaa232f537b86d7abf04fa46 and ajouatom/carrot-jetson main d0dc96fa32410403dfb2fefff3e2909c11ec109b | Jetlink MIT, third_party/jetlink/jetlink/server/backends/trt/build.py and cudart.py. The builder blobs remain cd750be7aa5fa4639451d03346f1797950458270 and 94bdb94b1a5d01ba2d3076618d15049d5f6c44ef. Checked CUDA wrappers a65152a7448e4d2d0ef4fc401e887a915e70efc8 and e415fd4167a4caa5e3b94d1154cc4b9509f91840 use the same checked cudaMalloc and cudaFree calls. Use the shipped vendor. |
| NVIDIA/TensorRT release/10.3 5b990f0a739d8faf962dfe54f4829942633c639c | Apache-2.0. include/NvInferRuntimeBase.h and python/src/infer/pyCore.cpp expose builder.gpu_allocator and the synchronous IGpuAllocator bridge. Returning null on resize retains the previous allocation. include/NvInfer.h distinguishes TACTIC_DRAM from per-kernel shared memory. |
| fallen8angel/sunnypilot master b12d75706aeca82092dc5e26474161636e2bd9e2 and fallen8angel/openpilot master 4f3eb3f8fe76d8359ff7c14a57489bf269998250 | No matching Jetlink TRT builder or allocator paths in these trees. No code imported. |

Carrot normally sizes workspace from 40% of available RAM within 256 MiB
and 4 GiB and accepts only a matching timing cache. Keep this comparison
at the previous explicit 256 MiB workspace and tactic DRAM, one builder
thread, zero auxiliary streams, Opt3 and private cold timing cache.
Do not change tactic sources or filter algorithms yet. Per-kernel shared
memory is not a host RAM cap. A source mask can remove valid implementations,
and the memory samples lack layer and algorithm identities.

From a disconnected bench, Offroad and external AI disabled, keep the
previous strip-refit receipts. After updating and verifying SOURCE_COMMIT,
run this once on Jetson. No live services or caches are changed.

    cd /opt/carrot-jetlink/current && /opt/carrot-jetlink/venv/bin/python -B -m openpilot.tools.jetson.nexo_n16_trt_trial \
      --comma-ssh comma@192.168.100.127 \
      --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519 \
      --whole-carrot-probe --split-builder --whole-lean-builder --whole-lean-opt3 \
      --whole-late-trim --whole-strip-refit --whole-tactic-trace \
      --workspace-mib 256 --optimization-level 3 --tactic-dram-mib 256 \
      --whole-no-compilation-cache --reuse-checked-prepatch --whole-memory-wait-s 120 --samples 3

The first comparison requires a matched pre-refit guard stop and a retained
window of up to 2.5 seconds with at least 512 MiB of RAM loss and falling
builder RSS. Only the isolated builder uses the allocator. It can change
timings or tactic choices. Shared counters survive termination without
per-allocation file writes. No addresses are persisted. Live and peak bytes
cover this allocator only. Timing phase totals count requests completed
while a Measuring tactic time phase was open. Cumulative requested bytes
can exceed physical RAM. Compare largest_ram_drop, request_delta, RSS,
cache, anonymous memory, unreclaimable slab, swap, CMA and the optional
NvMap total separately. Missing fields remain unknown. Never add these
overlapping counters or infer a specific tactic solely from a phase name.

Inspect cache/nexo-n16-whole-tactic-trace-{result,memory}.json before
considering a second experiment. Only if the trace records another
matching pre-refit guard stop with no allocator failures, active timing,
fresh free arena of at least 256 MiB and 2–3 GiB available RAM may an
operator append --whole-pressure-trim. It keeps the same allocator, checks
live conditions again and moves the single trim earlier if eligible.
Otherwise the original refit trigger remains. Check late_trim.trim_trigger
and measurement before attributing any change. Refit milestones remain
mandatory before engine load. Never repeat a profile or delete its evidence.
Results use nexo-n16-whole-pressure-trim-{result,memory}.json. Three
finite calls do not establish parity or permit activation.

## Correlating the repeated RAM drop on Orin

The c152ed265f2c91b2d20cfdbf2714b93846cc8db3 device report stopped
before refit. A 749.6 MiB drop over 1.56 seconds coincided with a
29.2 MiB RSS increase, a 28 MiB increase in live allocator bytes and
235 timed phase starts. The scoped allocation peak was 68 MiB. The
earlier strip trial lost 753.5 MiB while RSS fell 60.4 MiB. Neither
identifies the owner. A 2 GiB stop is not proof of CMA exhaustion.

Rechecked ajouatom/openpilot carrot-wip 960874fd24a3322ffaa232f537b86d7abf04fa46
against the boot, activation, probe, platform, cache and TensorRT files
in nexo_n16_build_environment. The reviewed blobs are unchanged.
Jetlink (MIT) on ajouatom/carrot-jetson main
d0dc96fa32410403dfb2fefff3e2909c11ec109b supplies the installed
build.py, cudart.py and timing cache path. Upstream sets 40% of
available RAM for workspace bounded to 256 MiB through 4 GiB. It can
load a matching cache and probes before starting services. The NEXO
experiment leaves services running and keeps its own cold scratch
cache, fixed workspace, tactic pool and opt3 settings. The historical
probe does not document the actual cache, power mode or RAM peak.
No upstream code was vendored. The TensorRT 10.3 allocator API was
checked against NVIDIA/TensorRT release/10.3
5b990f0a739d8faf962dfe54f4829942633c639c (Apache 2.0 headers).

For a disconnected Offroad bench only, use the already approved SSH
identity and verified deployment. Keep Display Only. A matching previous
tactic trace must show a pre-refit memory stop, active measurement and a
drop of at least 512 MiB exceeding the allocator peak. This independent
experiment refuses pressure trim, duplicate evidence and missing safety
checks. Never remove previous results to run it.

    /opt/carrot-jetlink/venv/bin/python -B -m openpilot.tools.jetson.nexo_n16_trt_trial \
      --comma-ssh comma@192.168.100.127 \
      --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519 \
      --whole-carrot-probe --split-builder --whole-lean-builder --whole-lean-opt3 \
      --whole-late-trim --whole-strip-refit --whole-tactic-trace --whole-driver-trace \
      --workspace-mib 256 --optimization-level 3 --tactic-dram-mib 256 \
      --whole-no-compilation-cache --reuse-checked-prepatch --whole-memory-wait-s 120 --samples 3

Inspect cache/nexo-n16-whole-driver-trace-{result,memory}.json.
The result retains the largest observed drop even after its raw samples
roll out of the 256-row tail. The retrospective audit recomputes only
the retained tail. Compare largest_ram_drop.driver with request_delta
and delta. Between counts cover completed allocations inside Evaluating
tactic times with no Measuring tactic time open, including setup and
teardown. Outside counts cover the rest outside both. Overlapping builder
callbacks cannot identify an individual tactic or prove causation.

CUDA free space is queried through the same Jetlink runtime on allocator
threads at most once per 100 ms following a successful allocation or free.
No new context is requested by the supervisor. A delta requires distinct
samples no older than 500 ms at each endpoint and equal reported totals.
Null means insufficient evidence. Check cuda_samples and cuda_errors before
interpreting raw counters. Timing can change under instrumentation.
NvMap client totals, raw page pool counters and optional kernel fields may
be missing. Do not change debugfs permissions. Never add these views to
RSS or infer driver usage by subtraction on shared memory.

Before admission only, the idle supervisor can release its own unused
glibc pages once if free arena reaches both 32 MiB and the previous guard
shortfall. Inspect supervisor_reclaim for actual before and after readings.
This does not change the isolated builder's Late Trim trigger. It neither
drops filesystem caches nor stops any service. No estimated reclaim counts
toward the reserve. The original 2 GiB guard, STRIP_PLAN, identical refit
and synthetic replay gates remain mandatory. A successful three-frame
probe still requires separate accuracy and sequence testing.

## Clock alignment and an independent higher-headroom comparison

The 41daf0b906d38eb9b5a42a83cac7d301026a600f device log lost 618.8 MiB
of MemAvailable while scoped live allocations fell 59.5 MiB. Nearby CUDA
readings fell about 618.1 MiB. Both views share physical RAM. These
observations cannot identify a driver allocation or an individual tactic.

Read existing local receipts first from the installed release.

    /opt/carrot-jetlink/venv/bin/python -B -m openpilot.tools.jetson.nexo_n16_build_host --driver-report

This reads the retained 256-row tail and shows up to eight adjacent
intervals ranked by RAM change. The historical view may differ from the
full run's peak. Earlier logs sampled host RAM before reading the shared
counters. For their 7.63 ms forward offset the report supplies a separate
legacy_nearby_cuda_delta_bytes estimate. This field allows at most 10 ms
forward offset for unmarked historical records and never authorizes a build.
Strict deltas still require two distinct successful CUDA samples at or before
the RAM timestamps and no more than 500 ms old. New trials snapshot the
shared counters before the host timestamp and /proc reads.

Current idle observations include systemd MemoryCurrent, main PID PSS,
restart counters and optional NvMap data. DMA-BUF sysfs enumeration is
limited to 512 entries at idle checkpoints. Only buffers explicitly exported
by nvmap are counted. Exported sizes, resident pages, cgroup charges and
reclaimable RAM are different measures. Unavailable data remains unknown.
No debugfs mount, permission change, service restart or cache drop is needed.

The reviewed ajouatom/openpilot carrot-wip 960874fd24a3322ffaa232f537b86d7abf04fa46
activation gate in tools/jetlink/update_host.py requires inference and HUD
to be stopped. The natural headroom profile leaves both services running. The
installed Jetlink (MIT) builder remains pinned to ajouatom/carrot-jetson
main d0dc96fa32410403dfb2fefff3e2909c11ec109b. Apply its
tools/jetlink/install_server.sh thread settings (blob
7b26e53c75fb6ae1d2f2d97bb049cace540c8cf5) only in the private trial worker
and its child. OPENBLAS_NUM_THREADS and OMP_NUM_THREADS are set to one.
Their effect depends on loaded libraries. The original successful boot
probe's effective thread counts and service memory are unknown.

On a disconnected Offroad bench only, the optional experiment below
requires the previous matching driver trace and a verified pre-refit
guard stop. The minimum start reserve is the higher of 6656 MiB and
the prior start value, plus the greater of 64 MiB and the prior shortfall.
Two successive fresh Offroad samples must meet it. The margin is an
experimental admission condition. It does not predict the build peak.
Keep the unchanged 2 GiB stop, Display Only, STRIP_PLAN, Late Trim and
identical refit checks. A preflight block does not launch a builder.
Do not disable services or delete evidence to obtain admission.

    /opt/carrot-jetlink/venv/bin/python -B -m openpilot.tools.jetson.nexo_n16_trt_trial \
      --comma-ssh comma@192.168.100.127 \
      --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519 \
      --whole-carrot-probe --split-builder --whole-lean-builder --whole-lean-opt3 \
      --whole-late-trim --whole-strip-refit --whole-tactic-trace --whole-driver-trace --whole-headroom-probe \
      --workspace-mib 256 --optimization-level 3 --tactic-dram-mib 256 \
      --whole-no-compilation-cache --reuse-checked-prepatch --whole-memory-wait-s 120 --samples 3

The independent cache/nexo-n16-whole-headroom-{result,memory}.json files
preserve the old trace. Compare service_continuity, before_services and
after_services after cleanup. A changed PID or active unit alone does not
prove automatic recovery or physical HUD output. Compare peak timing,
allocator churn, starting headroom and RAM minima separately. The combined
trial cannot attribute a gain to thread limits alone. Three synthetic
frames cannot establish parity or permit activation.

## Optional reversible display bench after insufficient natural headroom

This is a manual experiment for a physically disconnected 2019 NEXO bench.
The previous read-only profile stays available. Do not run both profiles.
They share one guarded build slot to prevent a repeat build.

Reviewed ajouatom/openpilot carrot-wip 960874fd24a3322ffaa232f537b86d7abf04fa46
and ajouatom/carrot-jetson main d0dc96fa32410403dfb2fefff3e2909c11ec109b
(Jetlink MIT). See tools/jetlink/boot_update.py, update_host.py,
probe_release.py, install_boot_display.py and install_headless.sh.

| Stage | Carrot update gate | NEXO offline experiment |
| --- | --- | --- |
| Entry | Recover an interrupted update, otherwise stage a matching candidate before activation. | Manual transient systemd unit with update and engine locks. No boot job or change to current. |
| Pause | Stop server and HUD before activation. No evidence of stopping Xorg or the boot display for the successful N16 probe. | Keep the USB-NCM server, Wi-Fi and NCM running. Pause the independent boot screen first. Pause HUD and Xorg together because HUD requires Xorg. Reject other stop dependencies. |
| Probe | A separate jetlink user process loads or builds through EngineCache and runs three synthetic frames. | Measure first without building. An explicit second command retains STRIP_PLAN, identical refit, late trim, the original SSH checks and 2 GiB floor. The scratch builder exits before engine load. |
| Exit | A passing candidate permits the release link switch and normal service startup. | No activation. Restore displays before CPU comparison. The separate raw CPU and whole GPU workers never hold both model sessions concurrently. |

The prior handset log recorded 23 samples with 7253995520 bytes maximum
and 7330672640 bytes required. The observed service charges cannot prove
that pausing the services will return the missing 73.1 MiB.

From comma SSH, after verifying both installations, with the vehicle
disconnected, external AI disabled and Offroad confirmed, leave the terminal
connected. Expect the external screen to go blank temporarily. Do not run
while driving, during an update or when someone relies on the display.

```sh
bench() {
  ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes jetlink@192.168.100.250 \
    "cd /opt/carrot-jetlink/current && exec /opt/carrot-jetlink/venv/bin/python -B -m openpilot.tools.jetson.nexo_n16_display_bench $1"
}
bench '--measure --confirm-disconnected'
bench '--status'
```

Check the physical screen separately. Inspect the fixed final three
MemAvailable samples at each step, PID/restart continuity and restored state. The conservative
observed difference uses the quiet minimum minus the active maximum.
Other activity can affect it. A failed pause, stale boot ID, release change,
failed recovery or inadequate reserve blocks the next step. Check
`measurement_current`, `ready_for_build_check` and `running` before the
optional second command. It repeats the live checks and requires the
existing two-sample admission test plus a final reserve check.

```sh
bench '--build --confirm-disconnected'
```

On successful refit and three finite GPU outputs the same engine runs a
fresh 140-frame synthetic sequence. The compressed journal checks frame
order and inputs including the candidate's own recurrent state. The CPU
worker uses the original SHA-checked ONNX with independent state. See
whole_comparison for every output and slice (absolute tolerance 0.005,
relative tolerance 0). The original three-frame probe's activation and
operational parity flags remain false. The 900 s GPU budget and separate
3600 s CPU budget are bounded by the transient unit. Neither command writes
a plan to the operating cache. No vehicle, physical display or 20 Hz
approval follows from these checks.

If interrupted, check `bench '--status'` and
`journalctl -u nexo-n16-display-bench.service -n 40 --no-pager` on Jetson.
Normal cleanup starts all three units even on guard failure. An armed
ExecStopPost retries that fixed start if the supervisor dies. A power cut
cannot run cleanup. The next boot relies on unchanged persistent service
dependencies. A pending receipt stays unverified. Check the actual screen
and services again and repeat measurement before any build. Never disable
SSH host checks or edit the memory threshold to force a run.

### Lean relay and post-stop sampling

The physical ffa89f5dc06b1ffbaef3aaa5350ebc309f522210 run restored the
display services. Its quiet minimum was 7324278784 bytes against 7330672640
required, a 6393856 byte shortfall. Never add estimated savings to a reading.

Rechecked the upstream revisions above. In carrot-wip, boot_update.py
(f93a4ed9ab05462e2aebc4542f8abe77b6f10c68) stops the server and HUD,
update_host.py (4e21560e1514e26fac9d162d70bd8ef1879ee5de) waits up to
960 s for the probe and probe_release.py (bef60b446896388feac6babfddc63079260ca289)
runs three frames. countpia-a/openpilot carrot-sidevision
c10473a0874d75ffdbd676103193062bbee77ca4 (MIT) has the same boot_update.py
blob. These sources provide no comparable service PSS for the successful
device. The NEXO-specific SSH heartbeat remains mandatory. The launcher
executes a small isolated Python interpreter using the same PID and writer.
The supervisor keeps the guard and receives no extra build privileges.

The two pauses now have seven live-guarded observations each, one second
of sleep between checks. Times include safety probes and start when the
stop command returns. The last three quiet readings must all meet the
unchanged target and span at most 4 MiB. This extra conservative stability
criterion is experimental. It cannot authorize an early peak. The compact
terminal summary reports times in ms and available RAM in MiB. Full
receipts are in cache/nexo-n16-display-lean-{measure,build}.json. Prior
receipts remain separate. Use the same commands above. Inspect process_bytes
and retained_services before and during the pause. Rss, Pss and Private_Dirty
are individual process measurements in bytes. Permissions can prevent a
reading. Missing values do not count toward admission. Cgroup charges and
PSS overlap and must never be added.

Local x86-64 CPython 3.12 paired experiment on both revisions, five fresh
process pairs each with bytecode writes disabled and alternating run order.
Replace only the transient service command with a child importing the bench,
trial and audit and consuming two heartbeats. Read both smaps_rollup files
while the child waits. Median launcher PSS fell from 12621 to 3847 KiB.
Supervisor PSS rose from 18352 to 19099 KiB. Median paired totals fell
from 30974 to 22946 KiB. These values exclude systemd, SSH, model loading
and CUDA. They cannot predict Jetson MemAvailable or build success.

## Optional detached bench with the Jetlink server paused

On 4aa45a39307b63ca4f1d48ad14c5adfb8a34d5c1 the measured quiet
minimum fell 5517312 bytes short. Server Private_Dirty (19580 KiB) was
measured separately and cannot be credited as free RAM. The server
profile isolates the extra change in MemAvailable after the display pause.

Rechecked ajouatom/openpilot carrot-wip 960874fd24a3322ffaa232f537b86d7abf04fa46.
The stop order adapts the stopped-server and HUD prerequisite in
tools/jetlink/boot_update.py (f93a4ed9ab05462e2aebc4542f8abe77b6f10c68)
and update_host.py (4e21560e1514e26fac9d162d70bd8ef1879ee5de).
The installed Jetlink MIT vendor remains ajouatom/carrot-jetson main
d0dc96fa32410403dfb2fefff3e2909c11ec109b. Its tools/jetlink/install_server.sh
defines the enabled server. NEXO protected_ncm.py separately owns the
network worker and configures the TCP server. No vendor unit, boot setting,
release selection or model cache is modified by this option.

Use the bench function above **only on a physically detached bench**.
Keep power and SSH connected. TCP 5599, HUD data and the display will
temporarily stop. Use the first two commands only for measurement.

```sh
bench '--measure --pause-jetlink --confirm-disconnected'
bench '--status --pause-jetlink'
```

Check the physical display and the same boot and commit. Require restored,
listener_restored, network_unchanged, control_unchanged, gain_confirmed,
settled, target_observed and ready_for_build_check. Both pauses must
settle. The smallest of the last three server-off samples must exceed the
highest of the final three display-only pause samples and meet the dynamic
target. Network evidence includes the NCM worker, counters and carrier,
the Wi-Fi service and any visible wireless interfaces. This does not prove
Internet access. SSH safety checks continue. Restored TCP requires the
Jetlink MainPID on 192.168.100.250:5599. It cannot prove physical output.
The transient ExecStopPost attempts recovery even after worker death.
Power loss requires a normal boot and fresh measurements. If recovery
is unconfirmed inspect unit status and the bench journal before retrying.

Only after all checks above, the separate build command is
`bench '--build --pause-jetlink --confirm-disconnected'`. It repeats
live admission and retains the 2 GiB floor, STRIP_PLAN, Late Trim, refit,
three-frame smoke and independent 140-frame synthetic comparison. Reports
are cache/nexo-n16-display-jetlink-{measure,build}.json. The display-only
bench uses separate receipts. Neither profile enables operational inference.

### Jetlink pause v2 — bounded settling and handoff

The v1 measurement at 2c0caaeaf293e137adbf44fb3a2a730e73783183
ended at 7016.11, 7011.03 and 7008.95 MiB. The 7.16 MiB spread blocked
admission despite adequate RAM and verified service recovery. The device
did not run a build. Rechecked the same Carrot upstream revisions above.
Their stopped-service prerequisite remains unchanged. The bounded observer
is specific to NEXO's guarded trial.

Use the same detached --measure --pause-jetlink command above after
installing a verified v2 release. Receipts now use
cache/nexo-n16-display-jetlink-v2-{measure,build}.json, preserving v1.
For the display and server pauses separately, observe seven samples first.
Only unstable tails get up to eight extra samples. Samples more than 20 s
after the seventh cannot qualify, even when a blocking probe finishes late.
The final four must span at most 4 MiB without a strictly descending run.
All four server samples must meet the target. The three-sample gain metrics
are unchanged. Inspect admission_issues and stability for both phases.
Host counters are correlated observations only. No causal allocation or
actual memory improvement is established by the synthetic extension tests.

Before a separate --build, confirm same release and boot, recovery, physical
screen, network and ready_for_build_check. Do not retry a rejected build
using the old receipt. Record the new timeline, build and refit status,
GPU smoke, then the independent 140-frame comparison at atol=0.005 and
rtol=0. Keep Display Only and the 2 GiB floor.


### 2026-12-13 — Headroom admission passed; full build stopped before refit

Device on 97c7a7a657f4ea2eb496c0e580e8b0fbf34ac5bd: the v2 measurement
and live admission passed. The build stopped at 2107076608 available bytes
(38.55 MiB below the unchanged 2 GiB floor). There were 667 memory samples;
the maximum sampled builder RSS was 5129818112 bytes and minimum CMA free
was zero. The stored late_trim state was waiting_for_refit; no native
return or smoke result was observed. In the strongest measured RAM drop
interval (~1.05 s), MemAvailable fell 528113664 bytes and the aligned
CUDA-free reading fell 601600000 bytes; scoped live allocations grew only
525312 bytes. These are overlapping physical-memory observations, not
additive or proof of an allocation owner. The third interval had no
aligned CUDA measurement. Do not repeat the same build or loosen the guard.

Reviewed ajouatom/openpilot carrot-wip 960874fd24a3322ffaa232f537b86d7abf04fa46,
Jetlink MIT build.py blob cd750be7aa5fa4639451d03346f1797950458270:
workspace is 40% of free memory, bounded 256 MiB–4 GiB, Opt3, version/device
keyed timing cache, ignore_mismatch=False. Its cache load is advisory and
can fall back to cold; its save runs after a successful native build.
The pinned vendor build.py blob 94bdb94b1a5d01ba2d3076618d15049d5f6c44ef
in ajouatom/carrot-jetson d0dc96fa32410403dfb2fefff3e2909c11ec109b remains
unchanged. No measured cache hit or successful N16 cache artifact has
been established for this device. Do not use a Light2 cache merely because
the runtime key matches. No evidence supports lowering the reserve or
changing STRIP_PLAN/precision/tactics on the operating system.

The next bounded preparation step reuses the existing Light2 offline
candidate extractor rather than adding another device build or diagnostic.
N16 has separate pinned original and byte-verified patched identities.
On a separate x86-64 workstation with sufficient RAM and disk, using a
local copy of the exact checked patched graph, run:

    python -m openpilot.tools.jetson.nexo_n16_seed_candidates /path/to/checked-n16.onnx /path/to/new-n16-candidates

The tool performs CPU shape inference and extracts at most 12 static
Conv/MatMul/Gemm representatives, each bounded to 20 MiB and total serialized
artifacts to 64 MiB. The existing signature groups shape/type/attributes,
not fused tactic identity. Full shape inference may still require ample
workstation RAM. A missing static shape or unsupported graph is not a
cache miss measurement. No ONNX file, timing seed, engine or user log is
published by this change. No automatic GPU experiment is added. Actual
N16 extraction and reviewed matching seed generation, strict cache attach,
measured tactic hits and guarded comparison of memory peaks remain future
gates. The existing 3/140-frame checks and separate 20 Hz verification
remain mandatory after a successful complete engine; no operating activation.


### Hosted official candidate acceptance

The installed b5f506f70fa3b86758a804cd731522863b73e945 device reported the
exact checked prepatch SHA, normal NCM, Offroad and both display services.
Do not run candidate extraction or another engine build on that Jetson.

The research/n16-real-candidate-ci PR runs the existing public-model
download and pinned donor/vendor full-byte patch comparison on a hosted
x86-64 CPU runner. It extends the existing
tools/ci/n16_native_patch_equivalence.py with --candidate-output; the
official original and both patched SHA/size checks must pass before the
same extracted model enters the bounded candidate exporter. The
n16_x86_candidates workflow_dispatch input permits an explicitly selected
later CPU-only rerun. The default device and regular CI paths are unchanged.

A separate inventory check rehashes every candidate, checks exact names,
unique signatures, count, sizes, aggregate bytes, on-disk manifest and file
set. The hosted artifact contains only the two JSON metadata reports, not
ONNX weights, TensorRT caches or engines. The job must pass on the PR
before merging this change; a missing real candidate is not a successful
result. CPU candidate extraction does not establish that matching shapes
share a fused TensorRT tactic or that a future cache will be accepted.

The Carrot build.py timing-cache contract reviewed at carrot-wip
960874fd24a3322ffaa232f537b86d7abf04fa46 is unchanged. The existing
Light2 strict cache attach and donor-intake helpers are reference code,
not authorization to reuse Light2 seeds with N16. No cache-generation
command, new device build path, change to STRIP_PLAN, DM, safety guard,
7000 or runtime cache is introduced here. Subsequent work requires
matching Orin/TRT and model/profile identity, a separately reviewed
guarded cache producer, measured memory behavior, and full engine
validation before any integration.


The first hosted PR #251 run (49105058778, job 151051660362) passed all
37 focused fixtures, downloaded the complete model and reached extraction
after the full native patch comparison. It then failed at the extractor's
combined sparse-initializer/local-function rejection. That log does not
distinguish the two cases. The correction logs both counts and built-in
top-level operator counts separately. For N16 only, unrelated local
functions may coexist in the source: extract exclusively top-level
standard Conv/MatMul/Gemm nodes with resolved tensor declarations and
inline dense weights, no local-function body, call, overload, shadowed
standard op or custom-domain import. Keep the sparse and external storage
rejections. Each standalone graph still passes the full ONNX checker.
The Light2 default rejection is unchanged. The real hosted extraction
must succeed again before merging; no timing cache or memory saving is
established by this correction.


### Private candidate cache handoff contract

PR #251 job 151055391145 established 41 passing CPU fixtures and the
actual official graph with one local function, zero sparse initializers,
57 Conv, 45 Gemm, 188 MatMul. The 12 candidates represent 166
shape-matching nodes and total 24279731 bytes. Metadata artifact
16673340966 contains JSON only; the actual candidate ONNX files were
removed, so a separate x86 extraction is still required for GPU research.
The installed 88dd714d39750c3986f8312b7d46f78a275a7a2c version was
verified on both devices with the checked model SHA unchanged.

The new nexo_n16_candidate_cache.py isolates the next worker contract:
verify an independently pinned inventory, choose exactly one candidate,
match all eight existing runtime identity fields, match the loaded
vendor builder blob, and bind the private cache to N16 source/patched
hashes, candidate hash, inventory hash and exact Opt3 FP16 profile.
Reuse carrot_external_timing.build_cached (strict set_timing_cache,
ignore_mismatch=False), the existing verified copy routine and
bounded_vendor_builder (256 MiB workspace/tactic, one thread, zero aux,
compilation cache disabled). The latest read-only carrot-wip
960874fd24a3322ffaa232f537b86d7abf04fa46 build.py
cd750be7aa5fa4639451d03346f1797950458270 still uses the upstream cache
load/save API; the installed pinned MIT vendor blob
94bdb94b1a5d01ba2d3076618d15049d5f6c44ef is retained. A cold or warm
candidate uses a fresh scratch directory, returns only private cache
evidence, deletes its temporary plan and sidecar, and never loads a plan
or uses a production cache. Candidate cache size is bounded to 32 MiB.
Cold/warm comparisons require matching identity, exact cold seed SHA,
complete independent guard and memory evidence, and initial headroom
within 32 MiB. Sampled memory drop is not a peak guarantee.

This PR deliberately adds no runnable hardware command or automatic
trial integration. Before calling the internal worker, integrate and
test the existing external Offroad supervisor, continuous 2 GiB guard,
timeout, process-group termination, cleanup and protected path checks;
a phase callback alone cannot interrupt native TensorRT. Regenerate
the candidates from the pinned model on x86, review the inventory
digest, and use a matching isolated Orin runtime. CPU mock tests
exercise the handoff, mismatch rejection and comparison math only.
Neither GPU timing-cache generation nor measured memory reduction has
occurred. No Light2 seed, cache transfer, whole-model build, STRIP_PLAN
modification, driver-monitoring change or vehicle activation is allowed
by this PR. The candidate profile does not use STRIP_PLAN; cache
compatibility with the separate whole-model stripped profile remains
unproven.


### Disconnected single-candidate supervisor

The installed 49ecf33e0e71960ac1832aa54354a68b73d21ece release was verified
on Comma4 and Jetson: Offroad, NCM, 6.8 GiB available, no swap used, both
services active and exact checked model digest. The reviewed carrot-wip
head remains 960874fd24a3322ffaa232f537b86d7abf04fa46; use the already
pinned MIT vendor builder rather than introducing another TensorRT stack.

The explicit candidate supervisor reuses CommaGuard, the protected DATA
check, and nexo-engine-preparation.lock shared with existing experiments.
It requires a physically disconnected bench confirmation and display-only
NCM configuration; this confirmation is operator supplied, not a sensor
proof. The parent samples available RAM every 0.2 s while an independent
SSH thread refreshes the guard every 3 s with an 8 s lease. A failed or
expired guard, invalid sample, 2 GiB reserve crossing, installation
change, low disk or 180 s per phase deadline stops the isolated worker.
No sampled guard can guarantee that the next allocation will fit.
Each child uses a separate process session and Linux parent-death
protection; normal exit/error cleanup deletes temporary plans and cache
bytes. SIGTERM is handled for cleanup. A power loss or SIGKILL can leave
scratch files, never an active model. No services are stopped, no swap
or cache-drop commands are used, and no engine is deserialized.

Only one selected representative is built cold and then warm, never all
12 at once. A new 6.5 GiB admission and 32 MiB baseline matching check is
required for the warm phase. Require the actual cold cache SHA and an
atomic warm cache save. The pinned vendor's lazy patch callback receives
a read-only hardlink of the exact candidate rather than rewriting its
Gemm/MatMul shapes. The supervisor outputs metadata and sampled drop
comparison, not a production cache or a full-model engine. There is no
automatic retry or service/7000 route. Hardware execution is not yet
validated.

Re-run official x86 extraction in the PR, recording the inventory SHA
and candidate indices in the acceptance JSON. This repository is public
according to GitHub metadata; do not publish candidate weight graphs or
cache binaries to its Actions artifacts/releases. Reproduce the same
candidate directory privately on a separate x86 host, using the pinned
public source model and ONNX 1.23.0, the existing
tools/ci/n16_native_patch_equivalence.py --candidate-output workflow.
Verify its manifest digest independently against the CI receipt before
copying the directory over a private local connection. The supervisor's
input is an owner-only input-* directory under
/run/carrot-data/nexo-n16-candidate-research (outside the runtime bind).
Do not extract the full N16 graph on the vehicle Jetson. The first
hardware study is one isolated cold/warm pair, after source and deployment
review. CPU fake/real-process guard tests and x86 extraction are required
before merge; none proves TensorRT execution, cache hits, full-engine
memory fit, numerical parity, or road readiness.


### Private candidate transfer, no model distribution

PR #253 official x86 acceptance job 151074897321 succeeded with 41 CPU
fixtures and the official N16 graph. Its reviewed inventory SHA256 is
594362a09431de59413f069fabb621f96ef31975fe5e36ef2c67e89437efc871.
The exact ordered indices are 111, 114, 117, 717, 721, 724, 698, 621,
623, 682, 514, 517; total payload 24279731 bytes. This pin is independent
of the transferred bundle; a self-declared new manifest is not trusted.
Both installed devices reported 4218abab383935b22e13bf899e1aaaf8d7b4604b
with 6.8 GiB available, zero failed services, both new modules and the
checked prepatch hash unchanged. Current read-only carrot-wip reference
remains 960874fd24a3322ffaa232f537b86d7abf04fa46.

Use a separate x86-64 Linux workstation (WSL is an option; not native
Windows Python because Linux no-follow file operations are required).
Use ONNX 1.23.0 as in the reviewed CI. Copy the existing exact checked
prepatch privately to that workstation or reproduce it from the reviewed
official public source with the existing pinned native patch comparator.
No full graph shape inference on Jetson. From the checked repository:
```sh
PYTHONPATH="$PWD" python -m openpilot.tools.jetson.nexo_n16_candidate_transfer prepare /private/model.onnx /private/n16-candidates /private/n16.bundle
```
This reuses the bounded exporter and packs the exact independent inventory
without compression, archive extraction, executable content, or a new
network listener. The output is an exclusive owner-only file. Transfer
it privately over the user's existing authenticated local SSH route
(not a public release/Actions artifact); on Jetson the incoming bundle
must be outside the installed runtime. The actual workstation/Jetson
route and DATA parent permissions must be verified before use. Do not
change DATA parent ownership or permissions just to make intake work.

On the Jetson, invoke the installed transfer module in the existing
approved runtime interpreter using the verified Comma SSH credentials:
```sh
python -m openpilot.tools.jetson.nexo_n16_candidate_transfer receive /private/n16.bundle --input input-n16-reviewed --comma-ssh comma@192.168.100.127
```
The receive step uses the same protected DATA check, preparation lock,
display-only config and Offroad/SSH lease as the existing supervisor.
It bounds the total transfer, checks the independent manifest SHA and
each payload size and SHA, refuses symlinks, traversal, duplicates,
trailing bytes and overwrite, and publishes a fresh owner-only directory
only after complete verification. It does not start TensorRT or call the
supervisor. A corrupt or interrupted intake removes its temporary files.
Hard crashes may leave private scratch; no automatic deletion of existing
research inputs, models or caches. Candidate binaries are never uploaded
to public CI; the new real-model CI round trip is temporary and uploads
only the previously allowed JSON metadata.

No actual Jetson transfer, GPU cache or memory savings have been
verified by this change. A later explicitly approved disconnected
single-candidate experiment is still required. No cache sharing between
candidate and whole-model profiles is authorized; actual tactic hit
counts, compatibility and full-model memory reduction remain unproven.


### Protected research directory provisioning

The installed 541bb7d8c63668fd7e2c0608d6af5777d245f2e3 device
inspection established Python 3.10.12, jetlink UID/GID 1000, protected
read-only system, 416 GiB reported DATA free and MemAvailable 7099012
kB. /run/carrot-data is root:root 0755, and jetlink cannot write there.
The runtime cache is separately writable by jetlink. Do not widen the
DATA parent's permissions or move the research files into the runtime.

The existing privileged protected display-only installer provisions
only /run/carrot-data/nexo-n16-candidate-research, after storage checks
and package/ABI validation, never during check-only. It opens the trusted
parent and child with no-follow directory descriptors, checks same
filesystem, and creates the new directory as jetlink:jetlink 0700.
Existing correct directories are preserved without chmod/chown; unsafe
existing entries are refused, not repaired. Optional research failure
is reported by NEXO_CANDIDATE_RESEARCH without disabling the ordinary
HUD installation. The directory persists on DATA across boots; no new
boot service, privilege elevation route, or root permission for the
GPU worker is added. Transfer and supervisor now require the preexisting
private directory and verify its owner/group/mode. Candidate preparation
and intake remain CPU-only; the GPU path is unchanged. Hosted Python 3.10
contract tests complement existing Python 3.12 HUD recovery checks.
Real hardware permission verification after the next update is still
required; the actual private candidate transfer and GPU cache trial are
not part of this patch.


### Read-only private bundle audit before intake

Device output supplied for installed 18eaa867c08f87b9ec1061c806a5ba510dec65ae
confirmed matching Comma/Jetson SHA, Offroad, NCM carrier 1, parent
root:root 0755, research jetlink:jetlink 0700 and writable, all three
filesystem IDs identical, protected read-only system, 416 GiB free,
7103948 kB MemAvailable, Python 3.10.12, both services active and zero
failed units. Journal visibility was denied; service details remain
unverified. No further permission change is justified.

The current read-only carrot-wip head is
960874fd24a3322ffaa232f537b86d7abf04fa46; TRT build.py blob
cd750be7aa5fa4639451d03346f1797950458270 is unchanged. Keep the pinned
vendor and GPU supervisor untouched. This NEXO-specific transport
diagnostic reuses the existing reviewed bundle parser, independent
inventory pin and per-payload SHA256 checks, rather than inventing a
second format or network route.

After private preparation on the separate x86 workstation, run:
```sh
PYTHONPATH="$PWD" python -m openpilot.tools.jetson.nexo_n16_candidate_transfer audit-bundle /private/n16.bundle
```
Run the same command using the installed Jetson runtime interpreter on
the privately copied bundle outside the runtime. Compare both
bundle_sha256 receipts with the preparation receipt. Expected inventory
SHA256 is the existing reviewed pin, candidate count 12 and payload
24279731 bytes. The audit streams bounded chunks and creates no staging
files, changes no permissions, and does not invoke TensorRT. A failed
audit is not an intake authorization. The existing guarded receive must
still independently revalidate the bundle and publish only a fresh
private input directory. No public binary artifacts or new listeners.
This change does not transfer a real device bundle, establish numeric
parity, or authorize any GPU trial, full-model cache or driving use.


### P0: sender-bound transfer and isolated CPU operator equivalence

Installed 6bc28f31ab5e8687cc50ae21fd8bda5e4025faaf was verified from the
device log: identical Comma/Jetson SHA, Offroad, NCM carrier 1, protected
system, owner-only research directory, audit CLI available, 7094772 kB
MemAvailable, 416 GiB free and both services active with zero failed
units. The directory is empty and uptime was one minute. Neither actual
private intake nor long-duration device stability was established.

Reviewed carrot-wip 960874fd24a3322ffaa232f537b86d7abf04fa46 and its
unchanged TensorRT build.py blob cd750be7aa5fa4639451d03346f1797950458270.
Retain the existing pinned MIT vendor and protected GPU supervisor;
the following is only an offline NEXO transport/acceptance adaptation.

The existing guarded receive now returns the SHA256 and length of the
exact complete bundle read by the unpacker. Pass the sender's independent
receipt digest using --expected-bundle-sha256 to receive; a mismatch
fails before private publication. The immutable inventory pin, each
payload digest and existing guards remain mandatory, even without this
additional option. No new listener, privilege or runtime write route.

On the separate x86 Linux workstation, use the existing private prepare,
audit-bundle, authenticated transfer and guarded receive steps, then
retrieve a private copy of the received input directory to the same
workstation. Do not publish any candidate binaries. With ONNX 1.23.0 and
ONNX Runtime 1.23.2 installed, use:
```sh
PYTHONPATH="$PWD" python tools/ci/n16_candidate_cpu_equivalence.py /private/sender /private/received --report /private/p0-receipt.json
```
The two directories must match the independently reviewed manifest and
all payload hashes. Run each of the 12 isolated standard operators with
four deterministic inputs (zero, constant, ramp and seeded random).
Compare the sender ONNX reference evaluator with the received ONNX
Runtime CPU output, enforcing shape, dtype, finite values and absolute
error <= 0.005. All 48 cases must pass, no output exclusion or tolerance
adjustment. The CI exercises the official pinned x86 extraction and
temporary transfer roundtrip with this same comparison. Only JSON
metadata is published; binaries remain private or temporary.

This is isolated operator execution evidence, not full N16 numerical
parity (which still needs the separate recurrent-frame acceptance),
not physical Jetson transfer, not a cache hit measurement and not GPU
or production activation authorization. If an independent CPU reference
or backend fails, retain the failure and investigate before merging;
do not weaken acceptance to obtain a pass.


### P0 numerical discrepancy: retain the failing acceptance gate

PR #257 job 151112198202 passed official patch byte identity, all 12
candidate hashes and sender-bound private roundtrip (24,289,925 bundle
bytes, SHA256 b82cdd79017ef56ab66f1ca5dd9240e2ba94305e883a3f20c4c433eb29370c2a).
The isolated ONNX Reference vs ORT CPU comparison failed with absolute
error 0.015625 against 0.005. The old early exception did not identify
the operator or case. This magnitude can occur at one FP16 representable
step, but the cause is not yet established. The upstream carrot-wip head
da550a80520237e73314051c923a0a256195ebac changed unrelated vehicle
support; TensorRT builder blob cd750be7aa5fa4639451d03346f1797950458270
remains unchanged. No vehicle or builder code is imported.

The diagnostic revision preserves the exact original inputs, outputs,
native reference/ORT comparison and 0.005 absolute limit. It also
requires exact same-runtime sender/receiver execution, reports every
numeric failure with operator index, case, dtype and shape, and uses a
diagnostic-only FP64 copy of the same single operator to compare each
native output to the common rounded high-precision result. The copy
preserves stored weight and input values and never modifies an installed
model or candidate. A diagnostic backend failure is separately recorded;
the original failure cannot turn into a pass. All numeric cases are
reported, and CI exits nonzero if any native comparison fails or
same-runtime output differs. JSON metadata is retained even after
failure, with no candidate binaries. No change to acceptance tolerance,
GPU guards, runtime or production settings. Inspect the new evidence
before deciding whether an implementation correction is warranted.


### Correct the independent MatMul reference, not the native model

PR #257 diagnostic job 151626414614 completed all 48 cases: 47 native
comparisons passed and exactly one failed, MatMul index 724, ramp,
FP16 output shape [1,288,512]. Both original ORT CPU sessions agreed
exactly on every one of the 48 cases. Against the common FP64 result
rounded to the original output dtype, the ONNX native reference error
was 0.015625 and the actual ORT error was 0.000244140625. Of 147456
elements, 146893 native reference values and 147127 ORT values matched
the rounded reference exactly. This identifies the native reference
precision as the observed out-of-limit source, not bundle corruption.
The exact low-level rounding mechanism is not yet proven.

Read-only ONNX v1.23.0 reference/ops/op_matmul.py (blob
90b6f84d632834541d043a34346eb10cd82e59d9, Apache-2.0) delegates to NumPy
dot/matmul at the incoming dtype and casts to the ONNX output type.
No upstream code copied. Carrot head remains da550a80520237e73314051c923a0a256195ebac.
Correct the reference uniformly for all seven MatMul candidates and
all four original input cases: preserve original stored values, node,
shape and attributes, compute in FP64, round once to declared output
dtype. Use that independent output for the same absolute 0.005 gate on
BOTH unchanged native ORT sessions. Require exact sender/receiver
agreement as before. Conv and Gemm retain their previous native
reference. Native reference results and all discrepancies remain in
the report, separately from the corrected acceptance metric; no
input exclusion, output masking, tolerance change or backend fallback.
An invalid FP64 reference is a failure. Tests exercise genuine
out-of-tolerance results, including the original discrepancy magnitude.
This is a test-oracle correction, not a runtime precision change or
authorization of GPU or vehicle operation. The actual official 48-case
rerun and all required regression/build checks must pass before merge.


### One-command P0 private workstation workflow

Merged device baseline 49c8ee7c9eeca3a404cdb6dddbf549451b8c20fe:
official x86 CI 48/48, corrected max absolute error 0.001953125
(limit 0.005), exact same-runtime transfer, protected HUD release
published. Operator installation logs confirm identical Comma/Jetson
SHA, Offroad, carrier 1, owner-only research DATA, 6.8 GiB available RAM,
416 GiB DATA free, no failed services, APP ro/block RO=1 and zero used
zram. The research directory remains empty. No physical candidate
transfer or GPU trial is established.

Reviewed upstream carrot-wip da550a80520237e73314051c923a0a256195ebac
and unchanged MIT Jetlink TensorRT build.py blob
cd750be7aa5fa4639451d03346f1797950458270, countpia-a/openpilot head
c10473a0874d75ffdbd676103193062bbee77ca4 and carrot-jetson head
d0dc96fa32410403dfb2fefff3e2909c11ec109b. No new donor code needed.
Reuse existing pinned model and patch comparison, extraction, private
bundle format, protected receive and corrected CPU parity. Add only
workstation orchestration; installed model, updater, DM and GPU guards
are untouched.

On a separate x86 Linux/WSL checkout at the same merged commit as the
installed Jetson release, install the reviewed CPU dependencies in a
private virtualenv (Python 3.12, numpy, onnx==1.23.0, onnxruntime==1.23.2).
Use a new private Linux filesystem workspace, sufficient RAM and at
least 5 GiB free disk. With the vehicle parked Offroad, external AI OFF,
and an already authenticated, independently trusted SSH route from the
workstation to the Jetson (direct or existing SSH-config jump alias):
```sh
PYTHONPATH="$PWD" python tools/ci/n16_p0_private_workflow.py \
  --fetch-official --workspace "$HOME/n16-p0-private" \
  --jetson-ssh jetlink@EXISTING_TRUSTED_HOST \
  --input input-n16-p0 --confirm-offroad
```
Replace the host placeholder with the actual reachable configured host.
No new route, host key, identity key or forwarding of the SSH agent is
created. Jetson-to-Comma uses the already enrolled USB guard identity at
/opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519. If the existing route or
guard is unavailable, stop; do not bypass strict host checks or weaken
guard settings. Alternative inputs: --patched-onnx for the exact pinned
prepatch, or --model with --donor and --vendor for local pinned files.

The workflow privately downloads only the same public pinned sources
used in CI (or uses local files), compares both patches, extracts the
12 reviewed candidates, packs and audits their SHA256, streams a
bounded bundle through authenticated SSH into fresh owner-only DATA
scratch, invokes existing guarded receive with the independent sender
digest, packs the actual received directory and returns the bundle
through the same SSH session. No candidate bytes are sent to GitHub.
The workstation independently audits the returned bundle, requires
identical bundle/manifest SHA256 and exact candidate inventory, then
runs the 48 CPU comparisons with the unchanged 0.005 threshold and
exact same-runtime agreement. A new p0-receipt.json records the results.
The target SOURCE_COMMIT must match the workstation checkout before
upload, before receive and after readback. Temporary remote bundles
are removed on normal exit; a published input-* is never overwritten
or automatically removed, even if subsequent readback fails. Inspect
any interrupted run before choosing a fresh input folder.

CI uses --local-roundtrip instead of SSH and explicitly reports
physical_jetson_transfer_verified=false. The actual operator-run
SSH result is required for physical candidate acceptance. Neither path
verifies full 140-frame recurrent N16 parity, GPU build fit, timing-cache
hits or production activation. All GPU/vehicle authorization flags
remain false. No automated installation or driving activation.
