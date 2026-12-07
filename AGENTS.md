# Repository memory

# Standing AI direction: reviewed upstream external AI on 2019 Hyundai NEXO

- Highest AI priority: reproduce upstream Jetson GPU inference and verify numerical parity in isolated Offroad trials.
- The external model catalog in ajouatom/openpilot carrot-wip is the development reference.
  Preserve the original N16 cut-360, CPU/GPU parity, prepatch and bounded-memory trials.
  Review changes to the upstream selector, contracts, signed Jetson release and backend before
  adapting another candidate. The operating NEXO model, Display Only, CAN and HUD gates are independent.
  See `docs/jetson_carrot_external_ai.md` for the catalog comparison and protected offline procedure.

# Upstream reuse policy (owner direction, 2026-12-07)

- For all XPlus changes, first inspect the current Carrot implementation and reuse the verified
  model, runtime, TensorRT/Jetlink transport, optimization and update technology when compatible.
  Record exact source commit and reused file identities; make only the minimum NEXO FE adaptation.
  Implement new code only for unsupported functionality or evidenced incompatibility.
- Preserve NEXO-specific HUD, hydrogen information, 7000 protected updater and all safety gates.
  Do not weaken resource/Offroad guards or numerical acceptance to imitate upstream results.
- Light Speed 2: prioritize a compatible independently attested whole-model engine and the
  existing reviewed import path. Previous native and native-prepatch builds stopped at the
  2 GiB guard. Do not repeat an unchanged failed build without new evidence; retain custom
  2/3-stage research as fallback, not the default. See docs/nexo_carrot_cache_reuse_20261207.md.
- Each change report must separate reused upstream technology, minimal adaptations, new code,
  source/CI/deployment/device validation, remaining blockers and next priorities.

# Historical N16 baseline

- User's explicit direction (2026-11-20): For future NEXOdriveXPlus Jetson AI work,
  prioritize adapting the publicly reviewed **CarrotPilot / ajouatom/openpilot
  Jetlink N16 AI stack** to the **2019 Hyundai NEXO (FE)**. Do not propose or
  substitute a newly invented/alternative driving model by default. Recheck
  latest upstream changes before any proposed adaptation.
- Phase 1 of this plan is source-only and inactive:
  `openpilot/tools/jetson/carrot_n16_spec.json` pins the exact upstream spec,
  `nexo_n16_profile.json` records NEXO-specific display and data constraints,
  `nexo_n16_registry.py` performs optional read-only file hash verification.
  See `docs/nexo_carrot_n16_migration_20261120.md`.
- Preserve the exact existing NEXO driving model and its SHA/inputs/outputs.
  Carrot N16 is NOT drop-in compatible. Never replace `driving_supercombo.onnx`
  or production TRT caches, modeld, controls, CAN/DBC, safety policy or signed
  update trust simply to activate a Carrot model.
- Any future independent engine test requires explicit OFFROAD safety proof,
  isolated candidate storage, exact official N16 SHA, TensorRT/GPU and numeric
  validation, bounded resource/rollback checks and explicit user opt-in. Never
  infer true Offroad from P gear alone.
- For a future HUD-only observer, use NEXO's existing Comma4 camera/gear/park
  and receive-only SPAS12 signals. N16 lane/lead/plan coordinate geometry for
  this vehicle is unverified. Do not invent vehicle or navigation input mapping.
  Observation may never publish into modelV2/planning/steering/braking/CAN.
  Keep the existing P/D/R HUD, reverse-driver-camera warning, parking sensing,
  turn indicators, blind-spot cues and hydrogen fuel information unchanged.
- Report three separate states: **committed source**, **installed on Jetson**,
  and **physically verified on NEXO**. Code-level stage 1 is NOT a running AI.

- For NEXOdriveXPlus work, follow the user's standing workflow: verify the latest NEXO
  and ajouatom/openpilot, countpia-a/openpilot and ajouatom/carrot-jetson public heads/branches,
  compare actual implementations and NEXO compatibility, and work on a separate branch.
  Run unit/regression tests and the full build, inspect GitHub Actions, then merge the PR
  only when verification passes; verify final origin/NEXO SHA without force-pushing.
  Keep failing/unsafe work in its branch/PR and report blockers rather than merging it.
  For N16 CPU acceptance use absolute error <=0.005, diverse inputs and 140 independent
  recurrent frames; never exclude failed outputs, relax tolerances or claim unmeasured GPU results.
  Keep code/CI verification separate from physical Jetson/vehicle acceptance. Never auto-install
  to a vehicle or enable experimental driving control; preserve Offroad and opt-in protections.

- For long-running work, treat user questions, status checks, clarifications, and added in-scope
  requests as interruptions to answer while continuing the active work. Stop an active process or
  abandon the task only when the user explicitly asks to stop, cancel, pause, or replace it.
- Navigation deceleration behavior for the `origin/thftgr/navi-stream` branch is documented in
  `docs/carrot_navi_7713_7714_deceleration.md`.
- The 7714-only control comparison between `origin/carrot-wip` and `origin/thftgr/navi-stream` is
  documented in `docs/carrot_navi_7714_branch_comparison.md`.
- When changing the UDP 7713 legacy navigation path, TCP 7714 Carrot Navi v2 path, shared
  `CarrotServ` speed selection, or the on-road/cluster speed-source UI, update that document and
  the focused tests together.
- Both `origin/carrot-wip` and `origin/thftgr/navi-stream` evaluate a new 7714 speed item before
  assigning the current `lane_current.road_category`. A present lane item without that key becomes
  category 0. This can suppress primary SDI type 22 (`xSpdType=-1`) even though raw 7714 UI shows it;
  7713 assigns `roadcate` before `_update_sdi()` and does not have this ordering failure.
- The `origin/thftgr/navi-stream` cluster road-camera/map flicker analysis is documented in
  `docs/cluster_road_camera_map_flicker_analysis.md`. The hardware H.264 map and TICI road camera
  both use `samplerExternalOES` on texture unit 0; each external image must be rebound immediately
  before every draw, not only when its source frame changes.

# Vehicle settings snapshots

- On this Windows workstation, uploaded vehicle settings are stored under
  `W:\<branch>\<car-fingerprint> <dongle-id>\toggles-YYYYMMDD-HHMMSS.json`.
- To find a vehicle's most recent settings, first search all of `W:\` for directories whose names
  end with the exact dongle ID. Gather `toggles-*.json` from every matching directory and select the
  file with the newest timestamp encoded in its filename.
- A dongle can appear under several branch or fingerprint directories. For incident analysis,
  narrow the matches using the branch and car fingerprint from the route/upload metadata, then
  inspect the newest snapshot at or before the incident time and compare it with the newest later
  snapshot.
- Treat the JSON values as raw Params values; for example, `StoppingAccel` is stored in hundredths
  of m/s^2.

# Carrot Dashcam Upload route lookup

- When the user provides a `Carrot Dashcam Upload` block, resolve the local route before doing a
  broad search. Build the preferred log path as
  `\\DS1821P\openpilot\routes\<Car name> <DongleId>\<Result segment>\rlog.zst`.
- Decode presentation escaping before building the path: Markdown `\_` is `_`, URL `%20` is a
  space, and the result link's final directory name is the route segment.
- If the exact path is absent, search `\\DS1821P\openpilot\routes` for a vehicle directory ending
  in the exact dongle ID and then the exact result segment. Prefer `rlog.zst`; use `qlog.zst` only
  when the full log is unavailable.
- Treat Upload Time, Branch, and Commit as incident-analysis metadata, not as path components.

# User documentation policy

- Do not create or edit files under `docs/user/ko/` or `docs/user/en/` unless the user explicitly
  requests user-documentation work. User-visible code changes alone do not authorize guide edits.
- Keep setting-level explanations in the generated GitHub Wiki workflow and web-only explanations
  in the localized UI instead of duplicating them into `docs/user/` by default.
- `docs/user/docs_map.json` and `tools/docs/check_user_docs.py` are validation aids, not instructions
  to generate documentation. For an ordinary code pull request without explicitly requested docs,
  record a concrete `Docs-Not-Needed: <reason>` in the PR body when the workflow requires it.
- Do not place private, internal-only, credential-bearing, or non-public feature documentation in
  `docs/user/` or link it from the public Wiki.

# Settings Wiki authoring

- Before editing generated settings Wiki content or its generator, read
  `tools/docs/wiki_settings/AUTHORING_GUIDE.md` completely.
- In an existing generated Wiki setting page, edit only the matching `CARROT:MANUAL` region.
  Preserve every `CARROT:*` marker and never hand-edit `CARROT:AUTO` content.
- Verify behavior against the current `carrot-wip` implementation instead of inferring it from the
  parameter name. Run the Wiki validator and focused generator tests after editing.
- Generated setting pages carry the same authoring-guide URL in a hidden `CARROT:AUTHORING` marker
  so an agent working from the Wiki checkout alone can discover the canonical rules.
