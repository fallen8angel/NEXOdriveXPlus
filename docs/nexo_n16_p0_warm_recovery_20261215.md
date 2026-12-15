# N16 P0: cold receipts and warm recovery

Bench reproduction on NEXO d2924e7b: candidate 114 reached warm recovery twice and failed with Warm phase comparable headroom not observed. The old report discarded cold evidence; the underlying retention cause is unknown.

The explicit disconnected private candidate supervisor now records metadata in the owner-only research DATA directory's last-candidate-pair.json before warm recovery and after termination. This is the latest experiment, not a history or a resumable seed. Temporary plan/cache bytes are still removed. Warm recovery uses the existing N16 memory snapshot and 120-second maximum wait budget, checks guard, installation and disk independently, and records first/last and extrema of observed MemAvailable. Three consecutive matching samples are required. The independent worker admission rechecks the baseline. No cache drops, swap changes, service stops, automatic retries or threshold relaxation. Start 6.5 GiB, floor 2 GiB, comparison 32 MiB. Shared RAM observations do not measure peak CUDA allocation.

Read-only upstream review: ajouatom/openpilot carrot-wip 0966542ea3697587882daf1ce0e511f6ed6db442, third_party/jetlink/jetlink/server/backends/trt/build.py blob cd750be7aa5fa4639451d03346f1797950458270 (workspace limits, strict timing-cache attachment and atomic save). No upstream code imported; no matching private recovery contract in the reviewed builder. Reuse local protected supervisor and memory snapshot. No new third-party code or license changes.

CPU regression tests are not GPU acceptance. No SSH key, runtime activation, HUD, DM or CAN changes. Next physical test only on a disconnected bench after CI/release checks, using the existing explicit identity-file argument.
