# Comma official AI / Jetson research

Scope: disconnected offline diagnostics only. No changes to model selection, ONNX
weights, vehicle controls, services, USB-NCM or swap. No automatic package install.

Reviewed official commaai/openpilot master c06483b9696e1ba6996c3b4cd52db84259ad91a1
pins tinygrad/tinygrad 9ae5c0bd3d41b172e156ad3298b7be17d9321afe.
The pinned upstream tree contains CUDADevice and NVDevice implementations.
The Comma helper uses QCOM/USB+AMD:LLVM/CPU:LLVM/METAL; CUDA backend source
presence is not proof of Jetson compatibility. Do not retarget Chestnut PKLs.

Official model: openpilot/selfdrive/modeld/models/driving_supercombo.onnx
(Git LFS binary, 69699272 bytes, SHA256
962396e7909556af6a9c7bfb7ad6db01a8d2c8da0760379eb71efda004cb3548).
The current NEXO model is a different 60792584-byte binary.

## Read-only inventory

On the installed Jetson, with the existing SSH connection:

    cd /opt/carrot-jetlink/current
    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_research_audit

This collects package metadata in the executing interpreter, CUDA/NV backend
file presence (if tinygrad distribution metadata is available), device node names,
and selected meminfo fields. It does not import tinygrad, initialize CUDA, or
execute GPU kernels. Missing metadata does not prove a source checkout absent.

On a separate workstation with the project checkout and ONNX installed, acquire
the exact binary from the pinned official repository via Git LFS independently;
then inspect locally:

    python -m openpilot.tools.jetson.comma_research_audit --inspect-model /path/to/driving_supercombo.onnx

Reject wrong size, LFS pointers, symlinks and SHA mismatch. Inspect graph and
static tensor contract, metadata keys only; do not unpickle metadata, build,
run or publish a model. This command deliberately refuses Jetson installations.

## Memory and historical results

The existing native builder/parser checkpoint now captures a bounded
smaps_rollup read (PSS, Pss_Anon, Pss_File, Pss_Shmem where readable) and
Shmem/Cached/SReclaimable/SUnreclaim. No extra reads in the high-frequency
guard loop. RSS and PSS are overlapping observations; neither represents
complete GPU allocations, and their difference is not CUDA memory.
Missing evidence stays unavailable; no elevated access is requested.

In 7000's Offroad system diagnostic action, the inventory and saved native-140
vs native-split-140 evidence are displayed together without launching a trial.
The observed builder RSS/CMA/available-memory/time deltas are historical, not
a controlled A/B. The 2 GiB protection threshold is unchanged.

Next acceptance: confirm a reviewed Tinygrad installation and dependency
compatibility in an isolated lab environment; measure a bounded synthetic
kernel with synchronized timings, then independently review the exact official
ONNX I/O contract and compare against a CPU reference before attempting any
whole-model benchmark. No GPU backend compatibility, model numerical parity,
TensorRT-vs-Tinygrad speedup or vehicle readiness is asserted by this change.


## Python version gate and synthetic CUDA arithmetic

The exact upstream Tinygrad 9ae5c0bd3d41b172e156ad3298b7be17d9321afe
declares version 0.14.0 and requires Python >=3.11 in pyproject.toml.
The protected Jetson runtime is Python 3.10; do not upgrade it in place.
First run the new inventory (no imports of GPU libraries):

    cd /opt/carrot-jetlink/current
    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_tinygrad_smoke

The smoke tool requires a separately provisioned trusted Python >=3.11
(candidate paths are reported), and a local checkout of the reviewed
tinygrad/tinygrad repository containing the pinned commit at
/opt/carrot-jetlink/cache/nexo-comma-research/tinygrad-source.
Provision these separately on protected DATA, not on the system partition.
The tool does not install Python or packages, download sources, change
services, or alter the operational interpreter. Git archive reads the
exact pinned commit rather than the working tree; no pickle is loaded.

Only on the disconnected bench, with confirmed Offroad and external AI off:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_tinygrad_smoke --run --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

Uses the existing exclusive engine preparation lock, strict SSH guard,
Display Only config, 6.5 GiB initial RAM, 2 GiB runtime floor, 4 GiB DATA
reserve and a 180 second deadline. Isolated child uses a fixed 4096-element
FP32 arithmetic workload, 3 warmups and 10 measured results against exact
Python CPU arithmetic, with explicit CUDA device and synchronization.
Timing includes transfer, graph preparation and readback; not kernel-only.
Only a successful child with checked results records cuda_arithmetic_verified.
The saved receipt is not proof of whole-model inference, road readiness,
or a controlled TensorRT comparison. The 7000 view reads it without running
any test. Missing Python/source is reported as blocked, not CUDA failure.


## Explicit DATA-only research environment acquisition

The provisioning helper uses the reviewed astral-sh/python-build-standalone
release 20261201, CPython 3.11.18 aarch64 GNU/Linux install-only archive
(49,509,723 bytes; SHA256
31f663075b70b09f97363be3caa84dee1fc394735188f9db476355fe5fada6a9).
The release asset digest and size are pinned from GitHub release metadata.
The helper verifies the archive before unpacking or executing it, validates
the interpreter version/architecture/relocation and fetches the exact pinned
Tinygrad Git commit with object validation. No apt, sudo, pip, system Python
replacement, or automatic startup action is used.

Run explicitly on the disconnected bench, after confirming Offroad,
Display Only, external AI off, and at least 6.5 GiB available RAM:

    cd /opt/carrot-jetlink/current
    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_tinygrad_provision --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

The operation requires internet access to the pinned GitHub release and
Tinygrad repository, the existing SSH guard, protected DATA and shared
engine preparation lock. It retains the 2 GiB runtime RAM floor and 4 GiB
DATA reserve, with a 900-second acquisition deadline. It stages files in
a private temporary directory, confines archive paths and links, and only
moves validated artifacts into the research directory. Ordinary failures
clean up staged files; interrupted or pre-existing installations are not
automatically overwritten. A successful receipt means acquisition only,
not CUDA or AI inference verification. The 7000 read-only diagnostic page
shows the saved preparation result separately from the smoke result.

After successful provisioning, use the separately documented synthetic
CUDA smoke command. Neither command selects a model, publishes a production
engine, changes vehicle controls, or installs a service. The full Comma
model ONNX comparison remains a separate later research task.


## Host compiler compatibility investigation

The first real synthetic trial on the Orin Nano reached an exception in
compiler_llvm.py, with ample RAM and no failed services. The earlier
400-character error summary did not retain the actual LLVM error. This
does not establish the root cause or prove CUDA execution.

The reviewed upstream Tinygrad revision selects CPU:TCC if libtcc is
available, otherwise CPU:LLVM, for its host-side HCQ runtime. The new
inventory lists candidate local LLVM, TCC, CUDA and compiler paths without
loading them. The explicit smoke probe records phase markers, renderer
identities, mapped libraries, the final exception line and a bounded
6 KiB stderr tail. It keeps the same RAM, disk, lock, deadline, SSH and
Display Only guards.

First repeat the normal guarded smoke test to obtain complete diagnostics.
Then, only on the disconnected bench, independently try the alternative:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_tinygrad_smoke --run --host-clang --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

The alternative explicitly sets HCQ_RUNTIME_DEV=CPU:CLANG and
DEV=CUDA;CPU:CLANG in the isolated child only, with a discovered local
Clang executable. CUDA remains mandatory for all tested tensors; the
actual host renderer must be ClangRenderer. Missing Clang blocks the
alternative without installing packages. It is not a CPU inference fallback,
a modification of upstream Tinygrad, or evidence that the LLVM issue is fixed.
The default and Clang receipts are separate. No automatic retry follows
a failed or interrupted guard. The 7000 diagnostic shows summary records;
the full bounded worker stderr is available in the terminal/receipt.
Whole-model verification and any compiler provisioning remain gated on
the actual bench evidence.


## Synthetic neural operations after successful Clang arithmetic

The disconnected Orin Nano bench passed the Clang CUDA arithmetic smoke
test on 2026-12-05: Python 3.11.18, Clang 14.0.0, CUDA/NVRTC 12.6.68,
SM87, 4096 FP32 values, 3 warmups, 10 measured runs, exact CPU reference,
mean 21.094 ms including setup and readback. This is a user-reported
physical-device receipt, not model inference or an official performance
benchmark. The default LLVM profile failed IR parsing on a pointer type
mismatch. The Clang result is kept locally; the new test requires that
valid receipt rather than hardcoding a successful hardware claim.

Run explicitly on the disconnected bench after updating both devices:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_tinygrad_smoke --run --host-clang --neural-ops --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

Four fixed cases: 64x96 by 96x64 matrix multiplication and a 1x4x16x16
input with 8x4x3x3 convolution weights followed by ReLU, each FP32 and
FP16. Two warmups and five measured samples per case; all outputs checked
against an independent Python CPU reference, with FP16 readback converted
to FP32 because Python 3.11 memoryview lacks half-format support.
FP32 atol/rtol 1e-5, FP16 0.004/0.004; these are synthetic test tolerances,
not driving-model acceptance criteria. Times include graph setup,
input transfer, dispatch, output conversion/readback and synchronization,
not kernel-only throughput. No TensorRT comparison is implied.

The existing strict remote guard, Display Only configuration, exclusive
engine lock, 6.5 GiB start reserve, 2 GiB floor and 4 GiB disk reserve
remain in force; the neural test has a 300-second deadline. No model,
vehicle inputs, controls, production configuration or services are changed.
Results are stored separately in nexo-comma-tinygrad-neural.json and shown
in the 7000 read-only diagnosis. A passed report requires all four cases
with zero out-of-tolerance values. The official ONNX candidate remains
unexecuted; whole-model parity, throughput and controlled TensorRT
comparison are later tasks, not established by these tests.


## Pinned official ONNX structure and operator registry audit

User-reported physical bench result on 128d65385672d7ec71149a0af48b60e2412986fd:
all four synthetic neural cases passed with zero maximum absolute error and
zero out-of-tolerance values. FP32/FP16 matmul means 53.338/62.078 ms;
FP32/FP16 convolution-ReLU means 17.285/20.583 ms. The minimum available
RAM was 7044366336 bytes; swap use and failed services were zero. These
small synthetic tests include setup and transfer, not model throughput.

After updating both devices, on the disconnected bench run explicitly:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_onnx_audit --run --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

The exact official Git LFS pointer was reviewed at the pinned Comma
commit c06483b9696e1ba6996c3b4cd52db84259ad91a1. Acquisition uses its
commit-specific media URL and verifies 69699272 bytes and SHA256
962396e7909556af6a9c7bfb7ad6db01a8d2c8da0760379eb71efda004cb3548.
Actual media delivery is not yet bench-tested. Existing verified files
are reused; incorrect files are not overwritten. The independent ONNX
checker reports interfaces, opsets, initializers and nested operator
counts; external tensors and local functions/training graphs are rejected.
The pinned Tinygrad registry is checked using its actual selector in a
separate CPU-targeted process. Registry availability is not proof of
correct execution, supported attributes, memory feasibility or GPU parity.
No model inference, pickle loading or activation occurs.

The existing Offroad/external-AI-off, Display Only, protected DATA, memory,
disk and exclusive lock guards apply with a 600-second audit deadline.
Both successful local synthetic receipts are required. The private cache
holds the verified ONNX and the separate nexo-comma-onnx-audit.json receipt;
the 7000 page only reads its summary. Full-model and partial execution
remain subsequent research, subject to the actual audit results.


## Local ONNX function inventory and in-memory expansion

The user-reported bench audit on ea45a935 verified the exact 69,699,272-byte
official ONNX SHA256 after reboot restored 6.8 GiB available RAM. The
original structural worker intentionally stopped on local functions or
training information, before registry selection. The actual type and count
of those definitions have not yet been observed.

Re-run the same explicit comma_onnx_audit command after both devices are
updated. The pinned cache is rehashed and reused without downloading again
when valid. The worker now inventories function identities, overloads,
per-function imports and primitive operators, graph call counts, and any
training graphs. External tensor checks extend into function bodies,
attribute defaults and training graphs. Training information is reported
but still blocks inference-graph expansion. Local-function dependencies
are checked for cycles and bounded expansion before invoking the official
ONNX inliner in memory with automatic opset conversion disabled. The
original and expanded checker must pass, the interface must be unchanged,
and no residual local functions/calls may remain before the expanded
primitive operator registry is audited. The expanded graph is never
published or executed; numerical equivalence and GPU compatibility remain
unverified. Expansion/checker failure retains the structural inventory and
reports an explicit review-required state. Existing guards and production
settings are unchanged. Real-model expansion is not yet bench-tested.


## Actual-weight single-node synthetic trial

The user-reported physical audit at f5a9b5fe passed the original and
expanded checker with 440 nodes, 351 initializers and all 26 operator
kinds registered. One unused org.tinygrad Contiguous definition was
present; no local calls or training graphs were observed. Input and
output contracts differ from the existing NEXO model. This is structural
evidence only, not runtime or numerical equivalence.

After updating both devices, on the disconnected bench explicitly run:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_onnx_audit --run --partial --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

The prior pinned structural and Clang/neural receipts are required and
the original model is rehashed. Select the lowest estimated MAC count
eligible FP32 Conv or Gemm with statically inferred activation/output
shapes and exact original initializer protos. Bounds: 262144 input/output
elements each, 1048576 weight elements, 32 million estimated MACs,
8 MiB partial model. No candidate means blocked rather than inventing
shapes or replacing weights. An isolated ONNX ReferenceEvaluator child
computes a finite nonzero reference from deterministic synthetic input.
The separate Tinygrad child loads the extracted one-node graph with
explicit Clang/CUDA SM87, verifies fixture hashes and compares every
output in two warmups and five measured samples, using atol 1e-4 and
rtol 1e-3 (research-only tolerance). Timings include input construction,
graph dispatch, synchronization and readback. They are not whole-model
or kernel timings. A single node can pass without establishing any
other node's runtime compatibility. All temporary tensors and partial
model files are removed; only separate receipt nexo-comma-onnx-partial.json
remains. The existing 6.5 GiB start, 2 GiB floor, 4 GiB disk, 600-second
deadline, protected DATA, Offroad/external-AI-off and lock remain intact.
No inference with actual camera frames, no vehicle control, no model
installation or selection. Physical GPU execution remains untested.


## Candidate-selection follow-up

The physical d66398a4 trial verified the cached model but found no
eligible FP32 Conv/Gemm. CPU and CUDA were not executed. Available RAM
remained above 6.5 GiB and no failed services were reported. The
specific exclusion cause was not recorded by that version.

The same --run --partial command now reports operator and dtype counts,
all Conv/Gemm/MatMul candidate decisions (including missing static
shapes, dtype, weight producer, element and MAC limits), and examples
of excluded nodes. Diagnostic evidence is saved even if no candidate
qualifies. Support FP16, bounded constant-right MatMul, and a direct
initializer or a single original standard Cast/Transpose weight
producer. Preserve the initializer bytes and original producer/operator
attributes. No guessed dimensions, reduced shape, arbitrary constant
folding, or model conversion. FP32 tolerance remains unchanged;
FP16 uses the previously reviewed synthetic tolerance of 0.004 absolute
and relative, not a production accuracy criterion. Memory, compute,
disk, deadline and external AI OFF guards are unchanged. No full
model execution, vehicle input or production activation. Actual model
eligibility and physical CUDA parity are still unverified.


## Bounded multi-case follow-up after actual single-node parity

Physical bench result at 50b77679: actual node 192 (Gemm, FP16,
input [1,2], output [1,512]) passed every comparison, 2 warmups and
5 measured samples, max absolute error 0.00048828125, zero outside
tolerance. GPU average 10.4844442 ms includes construction and
readback; CPU reference 78.187226 ms includes reference setup and
is not a comparable benchmark. Available RAM minimum 6900862976
bytes, cleanup 7183761408 bytes; swap unused and no failed services.
326 FLOAT16, 24 INT64, 1 BOOL initializers; 129 of 145 weighted
candidates eligible, only one tested. Whole model still unverified.

Next explicit disconnected-bench command:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_onnx_audit --run --suite --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

Require previous pinned structural, Clang/neural and actual single
node receipts. Seven separate bounded cases: Conv, Gemm, MatMul, Gelu,
Softmax, LayerNormalization and a connected weighted-to-activation
pair selected by a real original graph edge. Preserve weights, node
attributes, exact inferred shapes and precision. Select smallest
eligible operation or pair; no guessed input shapes, full graph or
vehicle inputs. CPU reference and Tinygrad CUDA child run separately
for each case. Activation-only cases use an element bound, not
a fabricated MAC estimate. Existing tolerances and all safety guards
are unchanged. Per-case errors, timing, and available-memory minima
are saved to a separate nexo-comma-onnx-suite.json receipt; all
seven independently validated cases must pass to mark suite complete.
A missing candidate or numerical mismatch remains explicit. A guard
trip aborts the suite even if cleanup restores memory. The 600-second
deadline is shared across the entire suite. The existing single-node
receipt and normal structural audit are not replaced. No production
engine, camera feed, vehicle-control path or runtime selection change.
Actual device suite not yet executed.


## Connected-region follow-up after seven-case bench success

Physical bench at aa9debc4 passed all seven cases, FP16 CUDA sm_87,
zero outside tolerance. Average diagnostic milliseconds:
Conv 16.8656, Gemm 10.4709, MatMul 18.7540, Gelu 13.6913,
Softmax 15.2624, LayerNormalization 16.1526, connected 10.7255.
The last case preserved actual Gemm 192 -> Sigmoid 193. Minimum
available RAM 6792220672 bytes; after cleanup 7155093504 bytes,
swap unused and no failed services. These are small synthetic fixtures
including input construction/readback, not full-model latency.

Next explicit disconnected-bench command:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_onnx_audit --run --regions --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

Require verified structural, Clang/neural, single-node and all seven
suite receipts. Search actual consecutive graph windows of 4, 8, 16
nodes and a five-node dynamic MatMul -> Softmax -> MatMul attention
path. Require real connected tensor edges, bounded static shapes,
original initializer bytes and original attributes. Multiple boundary
inputs (at most eight) are synthetic, not camera, driving or recurrent
state data. Shape/index operands must be original constants. Compare
every selected intermediate and final output against independent
ONNX CPU reference; preserve FP16/FP32 tolerances. Aggregate element,
weight, MAC, serialized-model, memory, disk and deadline guards remain
bounded. Select the lowest-work eligible compute-bearing window when
available. Abort at the first missing candidate, parity mismatch or
guard failure rather than silently expanding scope. Attention is a
bounded subregion, not complete attention or whole-model verification.
The 600-second deadline applies to all four cases. Record case timing
(including intermediate readback), rejection reasons, output errors and
minimum available memory separately; no production changes. A larger
region may have no eligible candidate under current bounds; physical
tests and candidate eligibility remain unverified.


## Exact region8 precision diagnosis

Physical bench at 459dfc26: region4 passed (419–422, five outputs,
36.818 ms mean). Region8 executed on CUDA (211–218, ten outputs,
131.652 ms mean), but only its MatMul exceeded tolerance: 322
element comparisons across seven iterations, max absolute error .25,
max tolerance ratio 6.964. The two Q/K LayerNormalization outputs
were within tolerance (max absolute errors .00390625 and .0078125).
This does not establish whether the MatMul itself or upstream rounding
is responsible. Region16 and attention were not attempted. RAM and
service guards remained healthy.

Retain all preceding receipts including the region mismatch. With
the vehicle disconnected, Display Only and external AI OFF, run:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_onnx_audit --run --precision --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

The explicit precision mode requires the exact previous region8
mismatch receipt and re-generates all fixture hashes. It isolates the
original dynamic Q/K MatMul with CPU reference operands and with
original GPU operands; compares FP16 and temporary FP32 arithmetic
against the original ONNX reference and an independent fsum dot-product
reference rounded once to FP16. Separately reconstructs both original
LayerNormalization operations in FP32 using their pinned scale, bias,
axis and epsilon, casts to FP16 and evaluates native and FP32 MatMul.
One deterministic diagnostic sample, not a performance benchmark.
A diagnosis is not a region pass; a candidate matching tolerance
must be confirmed in separate repeated region tests before wider
regions are resumed. No production changes, no tolerance relaxation,
no inferred hardware capability, no overwrite of prior evidence.
The same admission, live offroad, runtime memory and deadline gates apply.
Exact fixture and original normalization attribute checks can block
the experiment; physical execution remains unverified.


## Normalization rounding follow-up

Physical bench at 906984f4 reproduced the exact region8 mismatch in one
sample (46/648 comparisons). With CPU reference operands native MatMul
had 9 failures; FP32 MatMul had exactly zero error. With identical GPU
operands the FP32 result also matched the independent dot reference
exactly, but against original ONNX output still had 45 failures. The
previous wide normalization + FP32 MatMul had 52 failures. Thus wider
MatMul alone is insufficient. The ONNX LayerNormalization specification
describes a stash-type FP32 normalization stage and a cast before affine
scaling; the installed ONNX 1.23.0 Python reference may use different
rounding semantics. Do not equate matching this reference with proving
specification conformance. See https://onnx.ai/onnx/operators/onnx__LayerNormalization.html
and the installed reference implementation.

New disconnected-bench command:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_onnx_audit --run --rounding --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

Requires prior exact mismatch and successful precision diagnosis, as
well as all earlier structural and synthetic prerequisites. Uses the
same pinned original region and reference hashes. Three distinct
deterministic synthetic inputs (original, shifted, varied), three
repetitions each. Four predefined profiles: native; FP32 normalization
and affine with final FP16 cast; FP32 normalization and separate FP16
affine boundaries; reference-like explicit half rounding at every
stage with wide reductions. All non-native profiles use FP32 MatMul
rounded once to FP16. For the last profile record mean, centered values,
squares, variance, epsilon addition, square root, reciprocal, normalized
values, scaled values, affine output for both Q and K; compare each to
a separate numpy trace and record whether CPU trace exactly matches
the ONNX reference. Every candidate must independently meet unchanged
tolerances for all ten original outputs on all patterns and repetitions.
Exact numeric mismatch count is reported separately from tolerance.
Timing includes original runner and intermediate diagnostic readback,
not deployable inference latency. Candidates are not production fixes;
no automatic profile selection, no resumption of region16 or attention,
no alteration to pinned graph, runtime, tolerance, or control. Preserve
earlier receipts and existing memory, deadline and live guards. The
actual CUDA results and CPU trace exactness remain unverified.


## GPU-resident follow-up after exact rounding candidate

Physical bench at 3c120855 found reference_half was the only passing
profile. On three deterministic inputs and three repeats each, all ten
outputs and all twenty Q/K trace stages matched the CPU reference
exactly. Native MatMul outside tolerance counts were 138/120/93;
wide_final 156/96/96; mixed_affine 120/135/111; reference_half 0/0/0.
The successful profile is a reference-matching candidate, not proof of
ONNX spec conformance, full-model parity, or real-time performance.

Explicit disconnected-bench command:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_onnx_audit --run --resident --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

Require original failed region, precision diagnosis, and validated
exact rounding receipt. Keep original ONNX graph and independent CPU
reference. Temporarily segment only the bounded synthetic region into
native ONNX runners, explicit reference-half width-64 normalization
and FP32 dynamic FP16 MatMul rounded to FP16. Intermediate tensors
remain on CUDA between segments; no intentional host read/re-upload
of intermediate activations. Original intermediate readback and
comparison occur after the synchronized execution timer. Host dispatch
and all intermediate realization remain included in compute timing;
initial load and validation readback are separately reported. Not a
production engine or full-model latency benchmark.

Run exact 211–218 region8 first (require zero exact mismatches), then
an eligible 16-node connected window containing those eight original
nodes, then bounded five-node attention path. Each case has three
synthetic patterns, two warmups, five measured iterations per pattern,
and unchanged tolerances. Check every original intermediate. Stop on
first missing candidate, mismatch or guard failure. Keep previous
receipts separate. The existing aggregate activation, constant, MAC,
fixture bytes, live offroad, display-only, memory, deadline and disk
guards are retained. No production model or runtime patch, no camera
input, vehicle control or automatic activation. Actual 16-node and
attention candidate availability, precision and speed are unverified.
32/64-node and full-model experiments remain deferred until these
bounded cases pass.


## Source-proven negative-infinity attention mask validation

Physical bench at 5dd7f1e0: exact GPU-resident region8 passed all
21 executions (3 input patterns, 2 warmups and 5 samples each).
All ten original outputs matched exactly. Synchronized computation
means were 86.729, 101.415 and 86.301 ms; separate readback means
49.365, 50.362 and 49.566 ms. These measurements include host dispatch
and intermediate realization and are not end-to-end inference.
Region16 had five eligible windows but CPU fixture creation stopped
at "CPU intermediate contract/nonfinite: masked_fill". No region16
GPU execution or attention trial occurred. RAM and services were healthy.

The new resident trial preserves the previous receipt
nexo-comma-onnx-resident.json and writes a separate
nexo-comma-onnx-resident-mask.json. Use the same explicit disconnected
bench command (--run --resident) with unchanged prerequisites and
memory/deadline/disk/live guards.

A negative infinity is permitted only at a source-proven original
Where output: exactly one branch is an original initializer containing
only negative infinity, with matching floating dtype, Boolean condition,
compatible broadcast shape, and a single direct last-axis Softmax
consumer inside the selected region. The initializer hash is tied to the
original weight inventory. Before GPU execution, independently derive
the expected mask from the original condition and verify every position
against the CPU result, finite unmasked scores, at least one unmasked
element per row, finite Softmax and exact zero probability at masked
positions. Unsupported mask structures fail closed. No assumption about
the actual pinned model's mask structure is made before this check.

On CUDA, match negative infinity position by position against the
independent original CPU fixture. Count expected/matched masks, wrong
or missing masks, and nonzero masked Softmax probabilities separately.
NaN, positive infinity and nonfinite values elsewhere remain prohibited.
All finite comparisons retain the original atol/rtol. A mask mismatch
or nonzero masked probability prevents a region pass regardless of
finite errors. No replacing infinities with finite sentinels or
modifying original model bytes or production code. Region8 exact
revalidation remains first, followed by eligible region16 and attention.
A selected window without masks is not evidence of mask parity. The
new physical result, actual mask source contract and broader region
candidate availability remain unverified. GPU speed optimization and
32/64-node tests remain deferred until this bounded parity succeeds.


## Nested 32/64-node research after verified mask parity

Physical bench b449ef43 passed all three resident cases, with three
patterns and seven executions each (63 executions). The exact region8
outputs matched; region16 and attention were inside unchanged
tolerances. Region16 was nodes 209–224, SHA256
79f7ca7f7d436709dcfbe865e507c05ed18457ff0cc7c56182a53780408ab3ea.
Attention was nodes 218–222, SHA256
c6d895a96928a22e1fbd17e621c3315288b33873a8292ea7a50abd9cc581f2a7.
Each of these two cases retained the source-proven 220–221
Where/Softmax mask, 288 masked values per execution. Minimum available
RAM 6798336000 bytes; after cleanup 7157317632 bytes; no failed services.
The original GPU compute means (excluding readback) across patterns were
87.586/102.154/86.182 ms for region8, 111.765/111.288/112.997 ms for
region16, 25.513/23.574/23.803 ms for attention. Not full-model latency.

New explicit disconnected-bench mode, separate receipt:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_onnx_audit --run --expanded --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

Requires the exact successful masked resident receipt, all earlier
prerequisites, and pinned original ONNX/Tinygrad identity. Region32
must contain the actual successful 209–224 window. Region64 must
contain the actual passing region32 window in this run. Preserve the
original attention mask identity and count. Keep the previously
measured width-64 FP16 normalization and wide dynamic MatMul. Other
static standard affine normalization contracts (width at most 4096)
are tested natively in isolated segments, not assumed equivalent.
Compare all original intermediate outputs for all three patterns,
two warmups and five samples per pattern. Fail closed at the first
failed selection, CPU fixture, GPU mismatch or guard violation.

Separate workload admission caps (not RAM thresholds):
32 nodes: 524288 named activation elements, 4194304 weight elements,
96 million MACs, 32 MiB combined fixtures, 64 output tensors.
64 nodes: 1048576 activation elements, 8388608 weight elements,
192 million MACs, 64 MiB combined fixtures, 96 output tensors.
The previous limits remain unchanged for the legacy modes. Keep
6.5 GiB initial admission, runtime memory floor, shared 600 s
deadline, disk reserve, SSH/live offroad and display-only checks.
These chosen caps are conservative experiment bounds, not evidence
of actual memory use. Report rejection reasons, eligible candidate
costs, original whole graph operator inventory and region exit names
for future partitioning. Report a logical last-use memory estimate
at segment boundaries; it is not GPU allocator usage and does not
yet release intermediates during the all-output validation path.
Future optimization must compare any final-only/replay path
independently against the original reference.

Write nexo-comma-onnx-resident-expanded.json; preserve all earlier
receipts. No automatic full-model, 440-node, live camera, recurrent
frame or vehicle-control execution. No engine activation or
production runtime changes. The existence of eligible 32/64-node
windows and all new physical parity/performance results are
unverified until disconnected bench testing.


## Exact region32 error propagation study

Physical bench ac9ee0a2 executed 21 GPU runs of nodes 193–224
(SHA256 17b995c9a3a24cbb29fef15009e0160ed71a30373794e4fb68d0cf36f1746b19).
All 6048 expected masked positions matched and no masked Softmax
probabilities were nonzero. Finite tolerance breaches were observed
after the Q/K projection, notably at layer_norm_7, matmul and matmul_1.
The first small exact discrepancy already appeared at node193
Sigmoid (val_285). The width512 LayerNormalization and weighted
projection also differed but were within tolerance individually.
These observations do not establish which operator is causal.
Region64 was not attempted. Minimum available RAM 6803447808 bytes,
after cleanup 7154147328 bytes. No failed services.

New explicit disconnected bench command:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_onnx_audit --run --propagation --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

Preserve the failed expanded receipt and require prior successful
resident mask evidence. Reproduce the exact region model, plan and
all original CPU fixture hashes. Rerun the unchanged segmented
baseline before any candidate experiment. Isolated same-input tests
use original CPU inputs for each node 193–218 and 222, with the
original constants and independently calculated ONNX reference outputs.
These tests deliberately inject reference inputs and are diagnostic
only. Compare existing precision behavior, FP32 casts at eligible
prefix nodes (193–208) and explicit width512 half-rounding candidate.
The three connected profiles do NOT inject reference intermediates:
each original GPU node receives the preceding GPU results. Split
current, wide prefix, and wide prefix with half512 are independently
tested for all 34 original outputs, 3 patterns, 2 warmups and 5
measured runs each. Preserve the width64 and dynamic MatMul overrides,
exact mask policy and existing finite tolerances. A candidate is
admitted only if every connected pattern passes. No automatic
promotion, no region64 until subsequent independent revalidation.
Record separate compute/readback times. This is synthetic research,
not a full-model or real-time inference benchmark. Additional
node model fixture budget 16 MiB; system memory, disk, live offroad
and shared 600 s guards remain unchanged. The previous successful
and failed receipts remain untouched. No production or vehicle
control changes. Candidate correctness and performance are not yet
verified on physical hardware.


## Exact region32 prefix refinement after propagation diagnostics

Physical bench e4797c48 completed the exact propagation study, with
no candidate passing all three patterns. Original segmented baseline
and split current had 861 finite tolerance exceedances each; wide
prefix had 406 (231/28/147), and half512 had 1785 (553/581/651).
These are repeated intermediate-element counts, not independent
failure events. Mean synchronized compute times were approximately
179.79, 200.57, 196.97 and 234.13 ms respectively, not whole-model
latency. The unchanged Q/K override gave exact same-input output
in all three patterns. MatMul 207 wide was exact on identical CPU
inputs. Dynamic MatMul 218 had one exact mismatch on the shifted
pattern, within tolerance; MatMul 222 was exact. Wide norm512 reduced
local exact mismatches from 1380/1456/1372 to 58/545/85. Gemm 197
had 87/0/52 native versus 91/54/55 wide exact mismatches, so
widening every operator indiscriminately is not sufficient.
Minimum available RAM 6810116096 bytes; cleanup 7170764800 bytes.
No failed services.

New explicit disconnected bench command:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_onnx_audit --run --refine-prefix --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

Require exact successful masked suite, failed expansion and completed
propagation evidence; reproduce the original 32-node region and all
fixture and node model hashes. Preserve previous receipts.

Compare four independent connected GPU profiles on 34 outputs, all
three patterns, two warmups and five samples each:
- wide_prefix: reproduce the best previous precision profile;
- sigmoid_lut: use a general FP16 Sigmoid lookup on nodes 193/198,
  indexed by the actual GPU activation's binary16 bit representation;
- sigmoid_lut_split_gemm: also explicitly round FP32 matrix product
  to the original FP16 type before adding any original Gemm bias
  on nodes 195/197/200, only for reviewed original attributes;
- sigmoid_lut_split_gemm_norm: additionally test FP32 mean/variance
  with staged FP16 normalized/affine rounding at node206.

The lookup is an experimental operator implementation generated
using pinned ONNX CPU Sigmoid over ALL 63488 finite binary16
encodings, not a table of model fixture outputs. The remaining
2048 nonfinite bit patterns map to NaN; existing checks reject
nonfinite activations. Compare the general table against original
CPU fixtures for both Sigmoid nodes across all patterns, separately
from GPU execution. Do not admit any table candidate if these
checks fail. No oracle injection into connected execution. Eleven
target nodes also have explicitly isolated same-input diagnostics.
MatMul207 FP32, width64 Q/K reference rounding, dynamic wide
MatMul and exact original mask handling remain unchanged.
The prior inferior half512 reduction experiment is not promoted.

A candidate must pass every original intermediate and mask
comparison at unchanged tolerances. No automatic promotion or
64-node expansion. New extra fixture budget 4 MiB; existing
memory admission, runtime floor, disk reserve, shared 600 s
deadline and live offroad/external AI OFF checks remain unchanged.
Separate receipt nexo-comma-onnx-prefix-refinement.json. Report
candidate metrics in read-only management UI. CUDA lookup support,
precision improvement and actual inference latency are unverified
until bench testing. No production engine or vehicle-control changes.


## NCM stability first; independent norm512 refinement v2

Bench f00ee5ab completed the first refinement on the identical
region32, with no candidate passing all three synthetic patterns.
Wide prefix: 231/28/147 outside tolerance; sigmoid LUT: 238/21/70;
LUT split Gemm: 0/182/0; LUT split Gemm staged norm: 392/364/462.
Counts include repeated intermediate-element comparisons, not
independent error incidents. The best profile's connected mean
compute latency was approximately 210.85 ms across patterns.
The general sigmoid table matched both original sigmoid fixtures
in all three patterns. Isolated Gemm197 was exact with split rounding.
Isolated norm512 remained 58/545/85 exact mismatches with wide
arithmetic, so target its FP32 statistics and affine boundaries.
Staged half normalization is not promoted. All safety gates remain
unchanged; the whole model and real-time performance are unverified.

Use the following explicitly disconnected offroad, Display Only
bench command after checking the dedicated USB link is stable:

    /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.comma_onnx_audit --run --refine-prefix-v2 --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519

Require the completed first refinement receipt with both original
and varied clean and a shifted MatMul mismatch, along with earlier
validated receipts and exact regenerated region/fixture identities.
Compare the prior best profile and two explicit FP32 norm512
implementations (division or separately realized reciprocal multiply,
with FP32 mean, variance and affine operations, final FP16 cast).
Three patterns, two warmups and five samples per profile; compare
all 34 original intermediate outputs and exact masks. Eleven target
nodes are also checked independently on identical CPU inputs. No
connected execution uses injected CPU intermediates. Preserve the
first refinement receipt and write separate v2 evidence. A candidate
needs all existing numeric and mask gates, with no automatic
promotion, region64 expansion or production activation.

NCM bench observations included both actual USB carrier loss and
TCP refusal with carrier still present during a package update.
The latter is consistent with a temporary service restart, not proof
of a bad cable. A transient route/carrier check failure rejects
the unverified accepted session before any protocol traffic.
The device-bound listener is now retained only when the kernel
interface index is unchanged; removed/replaced interfaces still
close and reopen. No permissive route, peer or device binding
fallback, no automatic USB/gadget reset, no change to inference
or vehicle control. Protected NCM worker records observed carrier
losses, interface-index replacements, and monotonic observed
outage/ready durations, rather than using the pre-NTP wall clock.
Unchanged lease contents are not rewritten on every poll.
Counters are worker-lifetime observations at the existing polling
interval and may miss short transitions; they are not proof of
continuous physical HUD output or a hardware repair. Check the
read-only management report or /run/nexo-ncm-status.json and
perform a sustained link soak before starting AI research.


## Volatile APT pressure and display STATE wire timing

Bench 6316ea0: physical USB soak 300 sends / 299 replies (0.333%
loss), mean 2.606 ms, max 67.062 ms. No new observed carrier loss
or interface replacement. First ready 220.764 s. HUD repeatedly
timed out waiting for STATE while USB carrier stayed up. The host
logged peer reset, EOF, and idle timeout. The comma diagnostic
showed a wire send with zero bytes and a pending queue. These are
evidence of distinct network/transport symptoms, not a proven
hardware failure or a proven single root cause.

Display-only HudTx records each STATE request as queued, sent
with actual final-write monotonic time and preceding HUD sequence,
or dropped with zero bytes written. The poller starts its unchanged
500 ms reply deadline only on completed wire transmission. A fully
unsent expired STATE retries on the same socket using a new seq;
three consecutive unsent expirations or a true response timeout
still force reconnect. A partially transmitted expired message
still closes the corrupted stream, and the 300 ms HUD freshness
limit, exact acknowledgment, framing and inference isolation remain
unchanged. Queue time and response RTT are separate measurements.
No additional route fallback or gadget reset.

The 6.5 GiB research admission guard refused the v2 trial before
model execution (available approximately 6.27 GiB). Shmem was
528 MiB; /dev/shm only 136 KiB. The factory volatile tmpfs contained
343 MiB Ubuntu APT lists and about 137 MiB generated APT caches.
The protected worker now has a separate bounded periodic cache
pressure observer for configured display-only mode. If available
memory is below the unchanged 6.5 GiB reserve and at least 256 MiB
of reviewed generated/downloaded metadata resides in the exact
factory tmpfs, attempt reclamation through the live APT path only.
Require direct bind identity or matching overlay upperdir mapping,
root-owned regular files, existing nonblocking package-manager
locks, and no observed active package manager. Refuse unfamiliar
mount layouts and skip busy package managers; no forced cleanup,
APT command, package installation, timer disable, APP/SETUP write,
dpkg database change, or USB backing image deletion. The dedicated
network recovery loop does not wait for this optional worker.
No new persistent cache migration to NVMe is performed, since
changing factory /var mounts or apt policy without a verified
protected layout is not required for this bounded first step.

Read /run/nexo-apt-pressure.json to distinguish reclaimed,
not_needed, skipped, busy, and insufficient reclaimable cache.
A skip does not lower the research guard. The first-ready delay
now records accumulated observed waiting-interface, waiting-USB,
error and unobserved initial poll time. This is diagnosis, not a
claim that the 220-second delay was fixed. Read-only management
status displays these observations. Actual memory recovery and
HUD stability require device testing. Preserve previous successful
precision receipts and use the already implemented --refine-prefix-v2
only after stable link, sufficient memory and disconnected offroad
Display Only checks. No new numerical profile or speed claim until
that experiment actually executes.


## RX errors with carrier continuously up (2026-12-06 bench)

Comma 6d640fe1 and Jetson 6316ea0 were mismatched. At the time of the
bench, Jetson cdc_ncm on 5.15.148-tegra reported 10369 to 11000 RX
errors over 55 seconds (+631, about 11.5/s), with carrier 1 and zero
reported length/CRC/frame/FIFO/overrun errors. Earlier ICMP test
received 56/60 replies. STATE deadlines and TCP resets were observed;
this does not prove whether USB hardware, gadget, host controller,
driver, NTB handling or another issue is the root cause.

The verified-interface network worker now samples cumulative sysfs
statistics, computes deltas only across consecutive valid samples on
the same interface identity, and reports missing, gap and reset
states separately. The two-second network status and the read-only
7000 offroad system report distinguish carrier from data errors.
CDC-NCM NTB and USB runtime power attributes are read only when
available. No writes to MTU, NTB size, USB power, driver, configfs,
timeout or model settings. The update check warns about different
installed revisions without treating them as proof of incompatibility.

The opt-in bench sampler records NCM counters and local HUD session
events on the Jetson monotonic clock for temporal comparison, not
causal attribution. Do not treat cumulative RX errors as an ICMP
packet loss percentage. First validate a matching signed/verified
release through the existing update path, then compare two stationary
bench runs (same cable versus known-good replacement cable). Check
counter deltas, HELLO and STATE continuity, actual display separately.
Do not resume AI research on a demonstrably unstable link. No kernel,
gadget or NTB tuning should be deployed without specific evidence
and controlled bench validation.


## Matched revisions still lose packets: transport backlog follow-up

Both devices ran 6d640fe1 in the next bench; 257/300 ICMP replies,
14.33% loss. With the newly discovered cdc_ncm interface the later
sample rose from 6128 to 6958 RX errors in about 60 seconds while
carrier stayed 1. NTB RX/TX 16384, min_tx_pkt 14848, timer 400 us,
alignment/divisor 4, USB high-speed and shared hub observed. The
version mismatch is therefore not necessary for this failure.

Display-only writer now replaces an active HUD only when zero bytes
have been written, and gives a due STATE poll a bounded opportunity
after 100 ms of queue pressure by dropping only wholly unsent HUD
and optional navigation frames. No partially sent frame is abandoned
on an open TCP stream; existing 300 ms send and 500 ms receipt/lease
checks and exact acknowledgement remain. The display host explicitly
reports completed HELLO and counts recovery across its waiting state.
This is an application backlog mitigation, not a USB driver repair.
No automatic USB reset, kernel changes, NTB writes, or longer timeout.
Validate on a stationary bench and compare with a known-good cable
and alternate USB port before attempting any NTB tuning. New tests
cover zero-offset coalescing, ordered STATE priority, partial stream
protection and verified reconnection accounting.
