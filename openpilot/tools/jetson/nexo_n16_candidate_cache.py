"""Private N16 candidate timing-cache research contract.

Internal worker for the explicit disconnected candidate supervisor only.
Never invoke this function without an independent Offroad and memory monitor.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
import sys
from types import ModuleType
from pathlib import Path
import re

from openpilot.tools.jetson import nexo_n16_seed_candidates as candidates
from openpilot.tools.jetson.carrot_external_donor_seed import RUNTIME_FIELDS, copy_verified
from openpilot.tools.jetson.carrot_external_timing import NAME, MAX_BYTES, build_cached
from openpilot.tools.jetson.nexo_n16_memory_admission import START_MIN, RUNTIME_FLOOR
from openpilot.tools.jetson.nexo_n16_trt_memory import bounded_vendor_builder

WORKSPACE = 256 << 20
PROFILE = {'fp16': True, 'strongly_typed': False, 'optimization_level': 3,
           'workspace_bytes': WORKSPACE, 'tactic_dram_bytes': 256 << 20,
           'max_threads': 1, 'max_aux_streams': 0, 'disable_compilation_cache': True,
           'strip_refit': False}
SHA = re.compile(r'[a-f0-9]{64}')
MAX_MANIFEST = 256 << 10
MAX_PLAN = 64 << 20
# Private research pre-admission only, not a native TensorRT guarantee.
# A 1 MiB ceiling bounds the boot-dependent shared RAM observation; it is
# independent of the 6.5 GiB/2 GiB reserve and the 32 MiB comparison gate.
MAX_REBOOT_MEMORY_DRIFT = 1 << 20
ORIN_NANO_MODEL = 'NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super'
HARDWARE_FIELDS = ('device', 'device_model', 'multiprocessors')
SOFTWARE_FIELDS = ('trt_version', 'l4t_package', 'cuda_runtime', 'cuda_driver')


def reported_memory_class(runtime):
  """Recognize the reviewed 8 GiB-class Orin configuration, not a board serial."""
  total = runtime['device_memory_bytes']
  if (runtime['device'] == 'Orin-sm87' and runtime['device_model'] == ORIN_NANO_MODEL
      and runtime['multiprocessors'] == 8 and (7 << 30) <= total <= (8 << 30)):
    return 'reviewed_orin_nano_8g_class'
  return None


def valid_sha(value):
  return isinstance(value, str) and SHA.fullmatch(value) is not None


def runtime_contract(runtime):
  if (not isinstance(runtime, dict) or set(runtime) != set(RUNTIME_FIELDS)
      or runtime['device'] != 'Orin-sm87' or runtime['trt_version'] != '10.3.0'
      or not isinstance(runtime['l4t_package'], str) or not runtime['l4t_package'].startswith('36.4.7-')
      or not isinstance(runtime['device_model'], str) or not runtime['device_model']
      or any(type(runtime[k]) is not int or runtime[k] <= 0 for k in RUNTIME_FIELDS[4:])):
    raise ValueError('Incomplete or incompatible Orin runtime identity')
  return dict(runtime)


def runtime_compatibility(expected, actual, *, reboot_memory_totals=None):
  """Preserve the seed's identity; admit only measured, corroborated reboot drift.

  Exact identity remains the default. The caller may supply host MemTotal
  measurements only for an authenticated private checkpoint from a different
  boot. Native TRT strict attachment remains independently mandatory.
  """
  expected = runtime_contract(expected)
  actual = runtime_contract(actual)
  differences = {key: {'expected': expected[key], 'actual': actual[key]}
                 for key in RUNTIME_FIELDS if expected[key] != actual[key]}
  delta = actual['device_memory_bytes'] - expected['device_memory_bytes']
  corroborated = (isinstance(reboot_memory_totals, (tuple, list))
      and len(reboot_memory_totals) == 2
      and all(type(value) is int and value > 0 for value in reboot_memory_totals)
      and tuple(reboot_memory_totals) == (expected['device_memory_bytes'], actual['device_memory_bytes']))
  hardware_match = all(expected[k] == actual[k] for k in HARDWARE_FIELDS)
  software_match = all(expected[k] == actual[k] for k in SOFTWARE_FIELDS)
  saved_class, current_class = reported_memory_class(expected), reported_memory_class(actual)
  class_match = saved_class is not None and saved_class == current_class
  aligned = all(r['device_memory_bytes'] % 4096 == 0 for r in (expected, actual))
  drift = (set(differences) == {'device_memory_bytes'} and hardware_match and software_match
           and class_match and corroborated and aligned and 0 < abs(delta) <= MAX_REBOOT_MEMORY_DRIFT)
  return {'compatible': not differences or drift, 'exact_match': not differences,
          'classification': ('exact_runtime' if not differences else
                             'corroborated_boot_memory_variation' if drift else 'incompatible'),
          'hardware_descriptors_match': hardware_match, 'software_versions_match': software_match,
          'saved_reported_memory_class': saved_class, 'current_reported_memory_class': current_class,
          'memory_class_match': class_match, 'page_aligned_memory_totals': aligned,
          'reboot_memory_drift_allowed': drift, 'differences': differences,
          'expected_runtime': expected, 'actual_runtime': actual,
          'device_memory_delta_bytes': delta, 'maximum_reboot_memory_delta_bytes': MAX_REBOOT_MEMORY_DRIFT,
          'host_memtotal_corroborated': corroborated,
          'host_memtotal_bytes': list(reboot_memory_totals) if corroborated else None,
          'native_cache_acceptance_required': True}


def read_inventory(directory, pin):
  if not valid_sha(pin):
    raise ValueError('Independently reviewed N16 inventory SHA256 required')
  manifest = directory / 'candidate-inventory.json'
  if (directory.is_symlink() or manifest.is_symlink() or not manifest.is_file()
      or not 0 < manifest.stat().st_size <= MAX_MANIFEST):
    raise ValueError('Invalid private candidate manifest')
  with manifest.open('rb') as stream:
    data = stream.read(MAX_MANIFEST + 1)
  if len(data) > MAX_MANIFEST or hashlib.sha256(data).hexdigest() != pin:
    raise ValueError('N16 candidate manifest SHA256 mismatch')
  report = json.loads(data)
  evidence = candidates.verify_inventory(directory, report)
  if report.get('independent_standard_ops') is not True:
    raise ValueError('Expected isolated N16 standard operators')
  return report, evidence


def prepare(directory: Path, pin, index, expected_runtime):
  """CPU-only selection. No cache, CUDA import, GPU authorization or writes."""
  report, evidence = read_inventory(directory, pin)
  if type(index) is not int:
    raise ValueError('Expected one explicit candidate index')
  rows = [row for row in report['candidates'] if row['index'] == index]
  if len(rows) != 1:
    raise ValueError('Candidate is not in the reviewed inventory')
  row = rows[0]
  return {'model_sha256': candidates.SOURCE_SHA, 'patched_sha256': candidates.PATCHED_SHA,
          'builder_blob': candidates.BUILDER, 'inventory_sha256': pin,
          'candidate': dict(row), 'runtime': runtime_contract(expected_runtime),
          'profile': dict(PROFILE), 'inventory_verified': evidence['candidate_bytes_verified'],
          'gpu_build_authorized': False, 'production_activation_allowed': False}


def binding(study):
  """A seed from another model, candidate, runtime or profile is not reusable."""
  if (study.get('model_sha256') != candidates.SOURCE_SHA
      or study.get('patched_sha256') != candidates.PATCHED_SHA
      or study.get('builder_blob') != candidates.BUILDER
      or study.get('profile') != PROFILE or not valid_sha(study.get('inventory_sha256'))
      or not valid_sha(study.get('candidate', {}).get('sha256'))):
    raise ValueError('Wrong N16 study identity')
  return {'model_sha256': candidates.SOURCE_SHA, 'patched_sha256': candidates.PATCHED_SHA,
          'builder_blob': candidates.BUILDER, 'inventory_sha256': study['inventory_sha256'],
          'candidate_sha256': study['candidate']['sha256'],
          'runtime': runtime_contract(study['runtime']), 'profile': dict(PROFILE)}


def cache_receipt(study, path, *, empty_bytes):
  if (path.name != NAME or path.is_symlink() or not path.is_file()
      or type(empty_bytes) is not int or empty_bytes <= 0
      or not empty_bytes < path.stat().st_size <= MAX_BYTES):
    raise ValueError('No usable bounded timing cache payload')
  return {'binding': binding(study), 'name': NAME, 'bytes': path.stat().st_size,
          'sha256': candidates.source_digest(path), 'empty_cache_bytes': empty_bytes,
          'tactic_hits_measured': False, 'production_activation_allowed': False}


def validate_seed(study, receipt):
  if (not isinstance(receipt, dict) or receipt.get('binding') != binding(study)
      or receipt.get('name') != NAME or not valid_sha(receipt.get('sha256'))
      or type(receipt.get('empty_cache_bytes')) is not int or receipt['empty_cache_bytes'] <= 0
      or type(receipt.get('bytes')) is not int or not receipt['empty_cache_bytes'] < receipt['bytes'] <= MAX_BYTES
      or receipt.get('production_activation_allowed') is not False
      or receipt.get('tactic_hits_measured') is not False):
    raise ValueError('Candidate timing seed identity or size mismatch')


@contextmanager
def exact_candidate_input(source, stage, digest):
  """Supply the pinned builder's lazy patch import without rewriting this graph."""
  key = 'jetlink.onnx_patch'
  if key in sys.modules:
    raise RuntimeError('Expected an isolated candidate builder without the patcher')
  source.chmod(0o400)
  consumed = False
  def link_checked(src, dst):
    nonlocal consumed
    target = Path(dst)
    if (consumed or Path(src) != source or target.name != 'patched.onnx'
        or target.parent.parent != stage or target.parent.is_symlink()
        or target.exists() or target.is_symlink() or candidates.source_digest(source) != digest):
      raise ValueError('Unexpected candidate parser handoff')
    os.link(source, target, follow_symlinks=False)
    if target.is_symlink() or candidates.source_digest(target) != digest:
      raise ValueError('Candidate parser bytes changed')
    consumed = True
    return str(target)
  adapter = ModuleType(key)
  adapter.patch_file = link_checked
  sys.modules[key] = adapter
  try:
    yield
    if not consumed:
      raise RuntimeError('Builder did not consume exact candidate bytes')
  finally:
    del sys.modules[key]


def build_private_candidate(vendor, directory, study, stage, *, guard, sample, runtime, seed_path=None, seed=None,
                            reboot_memory_totals=None, verify_parity=False, precision_probe=False, batch=False):
  """One cold OR warm build in a disposable *externally supervised* worker.

  No automatic repeat, production cache access or whole-model build.
  Only explicit reviewed warm parity may deserialize a disposable plan. The supervisor must enforce the existing continuous
  Offroad, 2 GiB reserve, timeout and process-group cleanup outside this
  blocking native call. This internal function is not a standalone runner.
  """
  if not callable(guard) or not callable(sample) or not callable(runtime):
    raise ValueError('A supervised worker and measured runtime are required')
  if guard() is not True:
    raise RuntimeError('Offroad supervisor denied candidate trial')
  if type(verify_parity) is not bool or (verify_parity and seed is None):
    raise ValueError('Parity requires explicit warm seed; no cold fallback')
  if (type(precision_probe) is not bool and precision_probe != 'strong_explicit_fp32') or (precision_probe and not verify_parity):
    raise ValueError('FP32 precision probe requires explicit private parity')
  if batch and (not verify_parity or precision_probe or reboot_memory_totals is not None):
    raise ValueError('Batch parity requires original same-session warm candidate')
  if verify_parity:
    from openpilot.tools.jetson import nexo_n16_candidate_gpu_equivalence as parity
    if batch:
      parity.require_reviewed(study, batch=True)
    else:
      parity.require_reviewed(study)
  strong_probe = precision_probe == 'strong_explicit_fp32'
  if strong_probe:
    from openpilot.tools.jetson import nexo_n16_candidate_strong_precision as precision
  elif precision_probe:
    from openpilot.tools.jetson import nexo_n16_candidate_precision as precision
  expected = binding(study)
  checked = prepare(directory, study['inventory_sha256'], study['candidate']['index'], study['runtime'])
  if checked != study:
    raise ValueError('Candidate selection changed')
  if reboot_memory_totals is not None and seed is None:
    raise ValueError('Reboot memory exception requires a private warm seed')
  admission = runtime_compatibility(expected['runtime'], runtime(), reboot_memory_totals=reboot_memory_totals)
  if admission['compatible'] is not True:
    raise ValueError('Orin runtime mismatch; no cold fallback: ' + json.dumps(admission['differences'], sort_keys=True))
  # Hash the loaded donor implementation, not merely its advertised version.
  from openpilot.tools.jetson.nexo_n16_upstream_audit import blob_id, read_bounded
  if (blob_id(read_bounded(Path(vendor.__file__))) != candidates.BUILDER
      or vendor.strongly_typed_only() is not False):
    raise ValueError('Unexpected vendor builder or precision contract')
  live = candidates.LIVE_ROOT.resolve()
  if any(p.resolve().is_relative_to(live) for p in (directory, stage)):
    raise ValueError('Use an independent scratch location, never installed DATA')
  if (seed_path is None) != (seed is None):
    raise ValueError('Warm candidate needs both a seed file and its reviewed receipt')
  if seed is not None:
    validate_seed(study, seed)
    if seed_path.is_symlink() or seed_path.resolve().is_relative_to(live):
      raise ValueError('Unsafe private seed path')
  def checkpoint(minimum=RUNTIME_FLOOR):
    if guard() is not True:
      raise RuntimeError('Offroad supervisor denied candidate trial')
    measured = sample()
    available = measured.get('MemAvailable_bytes')
    if type(available) is not int or available < minimum:
      raise RuntimeError('Candidate trial below existing memory reserve')
    return measured
  checkpoint(START_MIN)
  stage.mkdir(mode=0o700, exist_ok=False)
  row = study['candidate']
  source = stage / 'candidate.onnx'
  plan = stage / 'discard.plan'
  with (directory / row['name']).open('rb') as stream:
    copy_verified(stream, source, row)
  previous_seed = None
  build_seed = seed
  if seed is not None:
    # A changed precision profile MUST NOT reuse the old FP16 timing cache.
    # Authenticate it for baseline provenance, then discard the scratch copy.
    target = stage / ('baseline-seed.private' if precision_probe else NAME)
    with seed_path.open('rb') as stream:
      copy_verified(stream, target, seed)
    if precision_probe:
      target.unlink()
      build_seed = None
    else:
      previous_seed = target.stat()
  build_source, build_digest = source, row['sha256']
  if strong_probe:
    checkpoint()
    build_source = stage / 'explicit-fp32.onnx'
    build_digest = precision.write_derived(source, build_source)
    checkpoint()
  precision_evidence = []
  def record_precision(evidence):
    if precision_evidence or evidence != precision.EVIDENCE:
      raise ValueError('Unexpected or repeated FP32 constraint evidence')
    checkpoint()
    precision_evidence.append(evidence)
  builder_options = {'on_precision_verified': record_precision} if precision_probe else {}
  if strong_probe:
    builder_options['strong_precision'] = True
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  try:
    with exact_candidate_input(build_source, stage, build_digest), bounded_vendor_builder(
        vendor, 256, allow_low_memory=True, no_compilation_cache=True,
        verify_lean_level=3, on_verified=checkpoint, **builder_options):
      build_cached(vendor, build_source, plan, build_seed, checkpoint, verify_workspace=True,
                   fp16=not strong_probe, optimization_level=3, workspace=WORKSPACE)
    checkpoint()
    attached = read_report(stage / ('timing-cold.json' if build_seed is None else 'timing-seed.json'))
    if (attached.get('accepted') is not True
        or attached.get('initial_cache') != ('empty' if build_seed is None else 'seeded')
        or attached.get('effective_workspace_bytes') != WORKSPACE):
      raise RuntimeError('Missing strict timing-cache attachment evidence')
    if plan.is_symlink() or not plan.is_file() or not 0 < plan.stat().st_size <= MAX_PLAN:
      raise ValueError('Unexpected candidate plan')
    if previous_seed is not None and os.path.samestat(previous_seed, (stage / NAME).stat()):
      raise RuntimeError('Warm builder did not atomically save a fresh timing cache')
    # Never issue a baseline-profile cache receipt for changed precision.
    output = None if precision_probe else cache_receipt(study, stage / NAME, empty_bytes=attached['empty_cache_bytes'])
    result = {'binding': expected, 'mode': 'precision_probe' if precision_probe else ('cold' if seed is None else 'warm'),
            'accepted': True, 'input_seed_sha256': None if build_seed is None else build_seed['sha256'],
            'output_seed': output, 'candidate_build_completed': True,
            'runtime_admission': admission,
            'tactic_hits_measured': False, 'build_memory_fit_proven': False,
            'production_activation_allowed': False}
    if precision_probe:
      if precision_evidence != [precision.EVIDENCE]:
        raise RuntimeError('Missing effective FP32 MatMul constraint evidence')
      result.update(precision_evidence=precision_evidence[0], baseline_seed_sha256=seed['sha256'],
                    baseline_seed_used=False, initial_cache='empty', fresh_cache_retained=False)
      if strong_probe:
        result['derived_graph_sha256'] = build_digest
      else:
        precision.validate_probe_record(result, seed)
    if verify_parity:
      options = {'derived': build_source, 'derived_sha': build_digest} if strong_probe else {}
      if batch:
        options['batch'] = True
      result['parity'] = parity.execute_private(study, source, plan, checkpoint, **options)
      checkpoint()
    if strong_probe:
      precision.validate_probe_record(result, seed)
    return result
  finally:
    plan.unlink(missing_ok=True)
    plan.with_suffix('.json').unlink(missing_ok=True)
    if precision_probe:
      (stage / NAME).unlink(missing_ok=True)
    if strong_probe:
      build_source.unlink(missing_ok=True)


def compare_pair(study, cold, warm, cold_monitor, warm_monitor):
  """Compare independently monitored matched runs; no full-engine inference."""
  expected = binding(study)
  for record, mode, monitor in ((cold, 'cold', cold_monitor), (warm, 'warm', warm_monitor)):
    if (record.get('binding') != expected or record.get('mode') != mode
        or record.get('candidate_build_completed') is not True or record.get('accepted') is not True
        or record.get('production_activation_allowed') is not False):
      raise ValueError('Incomplete matched candidate build evidence')
    validate_seed(study, record.get('output_seed'))
    if (monitor.get('complete') is not True or monitor.get('guard_passed') is not True
        or monitor.get('binding') != expected or monitor.get('mode') != mode
        or type(monitor.get('samples')) is not int or monitor['samples'] < 2
        or type(monitor.get('initial_available_bytes')) is not int or monitor['initial_available_bytes'] < START_MIN
        or type(monitor.get('minimum_available_bytes')) is not int
        or not RUNTIME_FLOOR <= monitor['minimum_available_bytes'] <= monitor['initial_available_bytes']
        or type(monitor.get('elapsed_ms')) is not int or monitor['elapsed_ms'] <= 0):
      raise ValueError('Incomplete independent guard and memory measurements')
  if cold.get('input_seed_sha256') is not None or warm.get('input_seed_sha256') != cold['output_seed']['sha256']:
    raise ValueError('Warm build did not use the exact cold candidate seed')
  if abs(cold_monitor['initial_available_bytes'] - warm_monitor['initial_available_bytes']) > 32 << 20:
    raise ValueError('Initial memory differs by more than 32 MiB; pair not comparable')
  def drop(monitor):
    return monitor['initial_available_bytes'] - monitor['minimum_available_bytes']
  return {'scope': 'single_candidate_cold_warm', 'cold_sampled_drop_bytes': drop(cold_monitor),
          'warm_sampled_drop_bytes': drop(warm_monitor),
          'sampled_drop_reduction_bytes': drop(cold_monitor) - drop(warm_monitor),
          'elapsed_reduction_ms': cold_monitor['elapsed_ms'] - warm_monitor['elapsed_ms'],
          'tactic_hits_measured': False, 'full_build_memory_savings_proven': False,
          'production_activation_allowed': False}
