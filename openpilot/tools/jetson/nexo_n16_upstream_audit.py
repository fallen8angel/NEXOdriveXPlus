"""Read-only N16 upstream source and offline evidence audit.

No ONNX, TensorRT, vehicle data, network, or engine activation is used.
The pinned upstream review is not a production acceptance criterion.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path('/opt/carrot-jetlink')
MODEL_SHA = '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a'
UPSTREAM = '2c380c9bec3a05a547e259f0717d3f0e029b3fe1'
VENDOR = Path('carrot-server/third_party/jetlink/jetlink')
# Deployment vendor: ajouatom/carrot-jetson, not ajouatom/openpilot.
PINNED_CARROT_COMMIT = 'd0dc96fa32410403dfb2fefff3e2909c11ec109b'
BLOBS = {
  'server/backends/trt/build.py': '94bdb94b1a5d01ba2d3076618d15049d5f6c44ef',
  'onnx_patch.py': 'd6afc28fa9cef377e2c5349082a48fa5622f2be3',
  'server/backends/trt/engine.py': '1734bca964c72ba70cd6e4a7f839cd893baca106',
}
# Separate development reference: ajouatom/openpilot, carrot-wip.
OPENPILOT_BLOBS = {
  'server/backends/trt/build.py': 'cd750be7aa5fa4639451d03346f1797950458270',
  'onnx_patch.py': '9fdd469b27b4dc4595d3cccb79aa817c8c07a156',
  'server/backends/trt/engine.py': 'fae6aebb3c527837797a7ab10c3b5eeb659dfe42',
}
MAX_BYTES = 256 * 1024


# Exact blobs from the signed upstream N16 runtime documented on Oct 20.
# Distinct from the current carrot-wip development reference and Jetson package.
N16_SUCCESSFUL_RUNTIME = 'abac23f644877876285a57631674ade5e901f77e'
REVIEWED_CARROT_WIP = '960874fd24a3322ffaa232f537b86d7abf04fa46'
N16_SUCCESSFUL_BLOBS = {
  'server/backends/trt/build.py': '94bdb94b1a5d01ba2d3076618d15049d5f6c44ef',
  'onnx_patch.py': '9fdd469b27b4dc4595d3cccb79aa817c8c07a156',
  'server/backends/trt/engine.py': '4e713a2e3fe28edbaa783524f00e05b77bded098',
}


def successful_runtime_source_comparison(files):
  """Compare source identity only; never execute or approve donor code."""
  rows = {}
  for name, expected in N16_SUCCESSFUL_BLOBS.items():
    installed = files.get(name, {}).get('installed_blob')
    rows[name] = {
      'successful_runtime_blob': expected,
      'installed_blob': installed,
      'installed_matches_successful_runtime': installed == expected if installed is not None else None,
      'pinned_vendor_matches_successful_runtime': BLOBS.get(name) == expected,
      'reviewed_wip_matches_successful_runtime': OPENPILOT_BLOBS.get(name) == expected,
    }
  return {
    'repository': 'ajouatom/openpilot',
    'documented_successful_runtime_commit': N16_SUCCESSFUL_RUNTIME,
    'reviewed_wip_commit': REVIEWED_CARROT_WIP,
    'files': rows,
    'installed_three_source_blobs_match': all(
      row['installed_matches_successful_runtime'] is True for row in rows.values()),
    'recommended_route': 'review_documented_whole_model_runtime_before_new_precision_experiments',
    'source_match_proves_runtime_equivalence': False,
    'whole_model_hardware_fit_proven': False,
    'automatic_build_allowed': False,
    'production_activation_allowed': False,
  }


def read_bounded(path, limit=MAX_BYTES):
  if path.is_symlink() or not path.is_file():
    raise ValueError('missing or non-regular file')
  with path.open('rb') as stream:
    data = stream.read(limit + 1)
  if len(data) > limit:
    raise ValueError('file exceeds audit bound')
  return data


def blob_id(data):
  return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def receipt(cache, stem, target, phase):
  try:
    value = json.loads(read_bounded(cache / (stem + '-result.json')))
    if (not isinstance(value, dict) or value.get('model_sha256') != MODEL_SHA
        or value.get('trace_targets') != [target]
        or value.get('phase') != phase or value.get('state') != 'gpu_left_trace_complete'
        or value.get('partition_cut') != 360
        or value.get('vehicle_control_enabled') is not False
        or value.get('production_activation_allowed') is not False
        or value.get('production_engine_published') is not False):
      return None
    return value
  except (OSError, ValueError, TypeError):
    return None


def exact(metric):
  return (isinstance(metric, dict) and metric.get('elements') == 524288
          and type(metric.get('outside_tolerance')) is int
          and metric['outside_tolerance'] == 0
          and type(metric.get('max_abs_error')) in (int, float)
          and metric['max_abs_error'] == 0 and metric.get('passed') is True)


def mixed_conv_exact(report):
  try:
    cases = report['isolated_conv_gpu']['convmixed']['cases']
    return (len(cases) == 2 and [case['case'] for case in cases] == [0, 1]
            and all(exact(case['gpu_vs_rounded_fp32_gpu']) for case in cases))
  except (KeyError, IndexError, TypeError):
    return False


def mixed_norm_exact(report):
  try:
    data = report['isolated_norm_gpu']
    return (exact(data['convmixed']['gpu_conv_vs_rounded_conv64'])
            and exact(data['normmixed']['cases']['gpu_conv']['gpu_vs_cpu'])
            and exact(data['normmixed']['cases']['gpu_conv']['gpu_vs_rounded_ref']))
  except (KeyError, IndexError, TypeError):
    return False


FULL_RECEIPT = 'nexo-n16-split-gpu-parity-result.json'
FULL_POLICY = {'id': 'n16-synthetic-cpu-v2-absolute', 'atol': 0.005, 'rtol': 0.0,
               'vehicle_acceptance_policy': False}
BOUNDARIES = {'_to_copy', *('_to_copy_' + str(i) for i in range(1, 7)),
              'InsertedPrecisionFreeCast_add_27', 'InsertedPrecisionFreeCast_val_471'}
STATES = {'next_state_img_q', 'next_state_desire_q', 'next_state_feat_q',
          'next_state_map_features_q', 'next_state_navigation_features_q'}
SLICES = {'outputs:' + name for name in (
  'lane_lines', 'lane_lines_prob', 'road_edges', 'meta', 'desire_pred', 'pose',
  'wide_from_device_euler', 'road_transform', 'plan', 'lead', 'lead_prob',
  'desire_state', 'action', 'hidden_state', 'map_features', 'navigation_features', 'pad')}
OUTPUTS = {'outputs'} | STATES | SLICES


def finite_nonnegative(value):
  return type(value) in (int, float) and math.isfinite(value) and value >= 0


def full_replay_evidence(cache):
  """Summarize a completed saved replay. Never rerun or alter the comparator."""
  base = {'receipt_present': False, 'receipt_consistent': False,
          'reference_scope': 'synthetic_cpu_comparator_not_independent_accuracy_oracle',
          'production_activation_allowed': False, 'device_feedback_enabled': False}
  try:
    data = json.loads(read_bounded(cache / FULL_RECEIPT, limit=1024 * 1024))
    if not isinstance(data, dict):
      raise ValueError('Not a replay object')
    base['receipt_present'] = True
    if (data.get('model_sha256') != MODEL_SHA or data.get('partition_cut') != 360
        or data.get('phase') != 'offline_gpu_replay_complete'
        or data.get('state') not in ('gpu_parity_failed', 'gpu_parity_passed')
        or data.get('partition_gpu_parity') is not True
        or data.get('frames_completed') != 140 or data.get('distinct_image_frames') != 140
        or data.get('gpu_inference_verified') is not True
        or data.get('artifacts_deleted') is not True
        or data.get('policy') != FULL_POLICY
        or data.get('ssh_guard', {}).get('offroad_allowed') is not True
        or any(data.get(k) is not False for k in ('vehicle_control_enabled',
                'production_activation_allowed', 'production_engine_published'))):
      raise ValueError('Replay identity, completion or guard evidence mismatch')
    # Older receipts did not retain per-output failure counts or stage evidence.
    # Identify the missing fields without inventing counts or accepting parity.
    required = ('first_frame_boundary_max_abs_error', 'max_abs_error_by_output',
                'failure_counts_by_output', 'failed_output_count', 'split_stage_ms',
                'split_frame_ms', 'state_feedback_contract', 'engines')
    missing = [key for key in required if key not in data]
    if missing:
      return {**base, 'reason': 'Incomplete historical replay receipt',
              'missing_fields': missing, 'repeat_identical_trial_recommended': False}
    bounds = data['first_frame_boundary_max_abs_error']
    maxima = data['max_abs_error_by_output']
    counts = data['failure_counts_by_output']
    if (set(bounds) != BOUNDARIES or set(maxima) != OUTPUTS
        or not all(finite_nonnegative(v) for v in (*bounds.values(), *maxima.values()))
        or not isinstance(counts, dict)
        or any(k not in OUTPUTS | {'boundary:' + n for n in BOUNDARIES}
               or type(v) is not int or not 1 <= v <= (1 if k.startswith('boundary:') else 140)
               for k, v in counts.items())):
      raise ValueError('Incomplete or invalid output comparison evidence')
    threshold = FULL_POLICY['atol']
    expected_failed = ({'boundary:' + k for k, v in bounds.items() if v > threshold}
                       | {k for k, v in maxima.items() if v > threshold})
    total = sum(counts.values())
    if (set(counts) != expected_failed or type(data.get('failed_output_count')) is not int
        or data['failed_output_count'] != total
        or data.get('gpu_parity_verified') is not (total == 0)
        or (data['state'] == 'gpu_parity_passed') != (total == 0)):
      raise ValueError('Replay counts, maxima or verdict disagree')
    stages = data['split_stage_ms']
    names = {'left_input_ms', 'left_call_ms', 'boundary_and_right_input_ms',
             'right_call_ms', 'output_and_state_adapter_ms'}
    if set(stages) != names:
      raise ValueError('Incomplete stage timing')
    means = {name: stages[name]['mean'] for name in sorted(names)}
    full_mean = data['split_frame_ms']['mean']
    if (not all(finite_nonnegative(v) for v in (*means.values(), full_mean))
        or full_mean <= 0 or not math.isclose(sum(means.values()), full_mean, abs_tol=0.01)):
      raise ValueError('Inconsistent replay timing')
    feedback = data['state_feedback_contract']
    if (feedback.get('state') != 'bindings_inspected'
        or feedback.get('all_state_bindings_match') is not True
        or feedback.get('device_feedback_enabled') is not False
        or feedback.get('gpu_speedup_measured') is not False
        or feedback.get('production_activation_allowed') is not False
        or type(feedback.get('compatible_state_host_transfer_bytes_per_frame')) is not int
        or not 0 < feedback['compatible_state_host_transfer_bytes_per_frame'] <= 128 * 1024**2):
      raise ValueError('Feedback observation is incomplete or incompatible')
    profiles = {}
    for side in ('left', 'right'):
      engine = data['engines'][side]
      if (type(engine.get('strongly_typed')) is not bool
          or type(engine.get('tf32')) is not bool):
        raise ValueError('Missing actual builder profile')
      profiles[side] = {key: engine.get(key) for key in ('strongly_typed', 'tf32',
                                                        'workspace_mib', 'tactic_dram_mib')}
    return {**base, 'receipt_consistent': True, 'frames_completed': 140,
            'saved_comparator_passed': total == 0, 'failed_comparisons': total,
            'failed_frame_counts_by_output': counts, 'first_boundary_errors': bounds,
            'max_abs_error_by_output': maxima, 'builder_profiles': profiles,
            'split_mean_ms': full_mean, 'stage_mean_ms': means,
            'state_host_transfer_bytes_estimate': feedback['compatible_state_host_transfer_bytes_per_frame'],
            'same_engine_compatible_pairs': feedback.get('same_engine_compatible_pairs'),
            'repeat_identical_trial_recommended': False,
            'independent_reference_validated_for_whole_model': False,
            'gpu_speedup_measured': False}
  except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
    return {**base, 'reason': str(error)[:300]}


# The N16 owner-device integration was published on carrot-nav, not carrot-wip.
# This retained document is readable at the reviewed carrot-wip commit; it is
# external evidence, not an independently reproduced NEXO result.
N16_INTEGRATION_REFERENCE = {
  'repository': 'ajouatom/openpilot',
  'reviewed_commit': '2c380c9bec3a05a547e259f0717d3f0e029b3fe1',
  'document': 'docs/jetson_n16_integration_20261020.md',
  'runtime_branch_documented': 'carrot-nav',
  'model_sha256': MODEL_SHA,
  'model_bytes': 814591107,
  'documented_cpu_transform_frames': 140,
  'documented_cpu_reset_frames': 8,
  'documented_gpu_probe_frames': 3,
  'documented_parked_model_frames': 6000,
  'documented_parked_model_hz': 19.99946879,
  'independently_reproduced_here': False,
  'road_acceptance_established': False,
}
DIRECT_RECEIPT = 'nexo-n16-trial-result.json'
ACCUMULATION_RECEIPT = 'nexo-n16-carrot-precision-accumulation-result.json'
DIRECT_FLAGS = ('partition_plan_only', 'partition_extract_only', 'partition_parity_only',
                'partition_boundary_diagnose_only', 'partition_stateful_cpu_only', 'partition_gpu_parity')


# Isolated profiles retain distinct receipts; none is a live engine.
DRIVER_PROFILES = ('driver_trace', 'headroom')
TRACE_PROFILES = ('tactic_trace', 'pressure_trim', *DRIVER_PROFILES)
STRIP_PROFILES = ('strip_refit', *TRACE_PROFILES)
TRIM_PROFILES = ('late_trim', *STRIP_PROFILES)
OPT3_PROFILES = ('lean_opt3', *TRIM_PROFILES)
LEAN_PROFILES = ('lean_builder', *OPT3_PROFILES)
EXTRA_PROFILES = {
  'tactic_trace': ('nexo-n16-whole-tactic-trace', 'whole_carrot_opt3_tactic256_tactic_trace'),
  'headroom': ('nexo-n16-whole-headroom', 'whole_carrot_opt3_tactic256_headroom'),
  'driver_trace': ('nexo-n16-whole-driver-trace', 'whole_carrot_opt3_tactic256_driver_trace'),
  'pressure_trim': ('nexo-n16-whole-pressure-trim', 'whole_carrot_opt3_tactic256_pressure_trim'),
  'lean_builder': ('nexo-n16-whole-lean-builder', 'whole_carrot_opt0_tactic256_lean_builder'),
  'strip_refit': ('nexo-n16-whole-strip-refit', 'whole_carrot_opt3_tactic256_strip_refit'),
  'late_trim': ('nexo-n16-whole-late-trim', 'whole_carrot_opt3_tactic256_late_trim'),
  'lean_opt3': ('nexo-n16-whole-lean-opt3', 'whole_carrot_opt3_tactic256_lean_builder'),
  'compilation_cache': ('nexo-n16-whole-no-compilation-cache', 'whole_carrot_opt0_tactic256_no_compilation_cache'),
  'reuse_prepatch': ('nexo-n16-whole-reused-prepatch', 'whole_carrot_opt0_tactic256_no_compilation_cache'),
  'host_arena': ('nexo-n16-whole-host-arena-bound', 'whole_carrot_opt0_tactic256_host_arena_bound'),
  'tactic128': ('nexo-n16-whole-tactic128', 'whole_carrot_opt0_tactic128_reused_prepatch'),
}


def extra_profile_verified(record, profile):
  if profile not in EXTRA_PROFILES:
    return False
  if (record.get('builder_profile') != EXTRA_PROFILES[profile][1]
      or record.get('whole_carrot_probe') is not True or record.get('parser_memory_probe') is not False
      or record.get('no_compilation_cache') is not True
      or record.get('compilation_cache_disabled_verified') is not True
      or record.get('optimization_level') != (3 if profile in OPT3_PROFILES else 0) or record.get('workspace_mib') != 256
      or record.get('tactic_dram_mib') != (128 if profile == 'tactic128' else 256)
      or record.get('split_builder') is not True):
    return False
  if profile == 'compilation_cache':
    return record.get('checked_prepatch_reuse_requested') is not True and record.get('host_arena_bound_requested') is not True
  # The pre-arena release could leave the parent's reused bit false on abort.
  # Require the actual worker's two positive observations in that case.
  worker = record.get('worker_result', {})
  if not isinstance(worker, dict):
    return False
  evidence = worker if record.get('state') == 'failed' else record
  if (record.get('checked_prepatch_reuse_requested') is not True
      or evidence.get('checked_prepatch_reused') is not True
      or evidence.get('cpu_prepatch_skipped') is not True
      or record.get('engine_build_attempted') is not True
      or record.get('ssh_guard', {}).get('offroad_allowed') is not True):
    return False
  if profile in LEAN_PROFILES:
    from openpilot.tools.jetson.nexo_n16_prepatch_cache import PATCHED_SHA
    if profile in TRACE_PROFILES:
      if not all(v.get('tactic_trace_requested') is True and v.get('pressure_trim_requested') is (profile == 'pressure_trim')
                 and v.get('driver_trace_requested', False) is (profile in DRIVER_PROFILES)
                 and v.get('headroom_requested', False) is (profile == 'headroom')
                 for v in (record, evidence)):
        return False
      if record.get('state') == 'passed':
        from openpilot.tools.jetson.nexo_n16_tactic_trace import validate_trace
        try:
          validate_trace(record.get('trt_requests', {}))
        except (RuntimeError, AttributeError):
          return False
    elif any(v.get('tactic_trace_requested') or v.get('pressure_trim_requested') or v.get('driver_trace_requested') for v in (record, evidence)):
      return False
    if profile == 'headroom':
      from openpilot.tools.jetson.nexo_n16_memory_admission import START_MIN
      reserve = record.get('memory_admission', {})
      if (not isinstance(reserve, dict) or reserve.get('status') != 'start_reserve_observed'
          or type(reserve.get('samples')) is not int or reserve['samples'] < 2
          or type(reserve.get('start_reserve_bytes')) is not int
          or reserve['start_reserve_bytes'] < START_MIN + 64 * 1024**2
          or type(record.get('available_memory')) is not int
          or record['available_memory'] < reserve['start_reserve_bytes']
          or evidence.get('cpu_thread_limits') != {'OPENBLAS_NUM_THREADS': 1, 'OMP_NUM_THREADS': 1}):
        return False
    if profile in STRIP_PROFILES:
      if (record.get('strip_refit_requested') is not True or evidence.get('strip_refit_requested') is not True
          or evidence.get('strip_refit_verified') is not True):
        return False
      if record.get('state') == 'passed':
        restored = record.get('identical_refit', {})
        receipt = record.get('whole_plan_receipt', {})
        if (receipt.get('strip_refit_verified') is not True or receipt.get('builder_input_sha256') != PATCHED_SHA
            or restored.get('completed') is not True or restored.get('prepatch_sha256') != PATCHED_SHA
            or restored.get('weights_validation') is not True or restored.get('missing_weights') != 0
            or type(restored.get('refittable_weights')) is not int or restored['refittable_weights'] < 1):
          return False
    elif record.get('strip_refit_requested') or evidence.get('strip_refit_requested'):
      return False
    if profile in TRIM_PROFILES:
      marker = record.get('late_trim', {})
      if (record.get('late_trim_requested') is not True or evidence.get('late_trim_requested') is not True
          or not isinstance(marker, dict) or (record.get('state') == 'passed' and (
            marker.get('state') != 'trim_measured' or marker.get('native_return_observed') is not True
            or marker.get('plan_returned') is not True
            or marker.get('measurement', {}).get('malloc_trim_return') not in (0, 1)))):
        return False
    elif record.get('late_trim_requested') or evidence.get('late_trim_requested'):
      return False
    level = 3 if profile in OPT3_PROFILES else 0
    return (type(record.get('optimization_level')) is int
            and all(record.get(k) is False for k in DIRECT_FLAGS)
            and record.get('lean_builder') is True and record.get('host_arena_bound_requested') is not True
            and record.get('timing_cache_scope') == 'private_scratch_no_reuse'
            and record.get('gpu_parity_verified') is False and record.get('production_activation_allowed') is False
            and record.get('ssh_guard', {}).get('code') == 'SSH_VERIFIED'
            and evidence.get('serialization_entry_verified') is True
            and evidence.get('builder_input_sha256') == PATCHED_SHA
            and evidence.get('optimization_level') == level and evidence.get('lean_builder') is True
            and evidence.get('workspace_mib') == evidence.get('tactic_dram_mib') == 256
            and evidence.get('compilation_cache_disabled_verified') is True
            and (record.get('state') != 'passed' or (record.get('samples') == 3
                 and record.get('minimum_memory_available_bytes', 0) >= 2 * 1024**3))
            and (level == 0 or evidence.get('effective_optimization_level') == level))
  if profile == 'tactic128':
    return (record.get('host_arena_bound_requested') is not True
            and record.get('tactic128_effective_verified') is True
            and evidence.get('tactic128_effective_verified') is True)
  if profile == 'reuse_prepatch':
    return record.get('host_arena_bound_requested') is not True
  receipt = record.get('host_allocator')
  return (record.get('host_arena_bound_requested') is True
          and record.get('checked_prepatch_reused') is True
          and record.get('cpu_prepatch_skipped') is True
          and isinstance(receipt, dict) and receipt == evidence.get('host_allocator')
          and receipt.get('allocator') == 'glibc'
          and type(receipt.get('arena_limit_requested')) is int and receipt['arena_limit_requested'] == 1
          and receipt.get('mallopt_accepted') is True
          and receipt.get('actual_arena_count_measured') is False
          and receipt.get('memory_savings_proven') is False
          and receipt.get('scope') == 'isolated_native_builder_only')


def direct_path_evidence(cache, *, native_probe=False, low_memory=False, compilation_cache_probe=False, experiment=None):
  """Read a saved whole-model trial; distinguish build success from parity.

  Missing or incomplete evidence never authorizes another build. A historical
  allocation failure remains a blocker; idle RAM cannot prove build fit.
  """
  base = {'receipt_present': False, 'receipt_consistent': False,
          'whole_engine_synthetic_verified': False, 'whole_engine_parity_verified': False,
          'production_activation_allowed': False, 'repeat_identical_build_recommended': False}
  try:
    name = (EXTRA_PROFILES[experiment][0] + '-result.json' if experiment is not None else
            'nexo-n16-whole-no-compilation-cache-result.json' if compilation_cache_probe else
            'nexo-n16-whole-low-memory-probe-result.json' if low_memory else
            'nexo-n16-whole-carrot-probe-result.json' if native_probe else DIRECT_RECEIPT)
    data = json.loads(read_bounded(cache / name, limit=1024 * 1024))
    if not isinstance(data, dict):
      raise ValueError('Not a whole-model receipt')
    base['receipt_present'] = True
    if (data.get('model_sha256') != MODEL_SHA
        or any(data.get(k) is not False for k in DIRECT_FLAGS)
        or data.get('trace_targets') not in (None, [])
        or data.get('vehicle_control_enabled') is not False
        or data.get('production_engine_published') is not False
        or data.get('production_activation_allowed', False) is not False
        or data.get('artifacts_deleted') is not True
        or data.get('state') not in ('passed', 'failed', 'timed_out')
        or type(data.get('gpu_inference_verified')) is not bool):
      raise ValueError('Direct model, mode, guard or completion identity mismatch')
    if experiment is not None:
      if not extra_profile_verified(data, experiment):
        raise ValueError('Isolated whole-build effective profile not verified')
      low_memory = True
    if compilation_cache_probe:
      low_memory = True
      if (data.get('no_compilation_cache') is not True or data.get('parser_memory_probe') is not False
          or data.get('compilation_cache_disabled_verified') is not True):
        raise ValueError('Compilation-cache effective flag not verified')
    if (native_probe or low_memory) and (data.get('whole_carrot_probe') is not True
        or data.get('builder_profile') != (EXTRA_PROFILES[experiment][1] if experiment is not None else
                                           'whole_carrot_opt0_tactic256_no_compilation_cache' if compilation_cache_probe else
                                           'whole_carrot_opt0_tactic256' if low_memory else 'whole_carrot_opt3_bounded')
        or data.get('gpu_parity_verified') is not False
        or data.get('production_activation_allowed') is not False
        or data.get('workspace_mib') != 256 or data.get('optimization_level') != (0 if low_memory and experiment not in OPT3_PROFILES else 3)
        or data.get('tactic_dram_mib') != (128 if experiment == 'tactic128' else 256 if low_memory else 512) or data.get('split_builder') is not True
        or (data['state'] == 'passed' and (
            data.get('whole_builder_exited_before_load') is not True
            or data.get('whole_plan_built') is not True
            or data.get('whole_plan_receipt', {}).get('engine_sha256') != data.get('engine_sha256')
            or data.get('ssh_guard', {}).get('offroad_allowed') is not True))):
      raise ValueError('Native whole-model probe evidence incomplete')
    initial, minimum = data.get('available_memory'), data.get('minimum_memory_available_bytes')
    if (type(initial) is not int or type(minimum) is not int or not 0 < minimum <= initial):
      raise ValueError('Invalid direct-build memory evidence')
    workspace, opt, tactic = (data.get(k) for k in ('workspace_mib', 'optimization_level', 'tactic_dram_mib'))
    if ((workspace != 'vendor_default' and (type(workspace) is not int or not 256 <= workspace <= 1024))
        or type(opt) is not int or not 0 <= opt <= 3
        or (tactic is not None and (type(tactic) is not int or tactic <= 0))
        or type(data.get('split_builder')) is not bool):
      raise ValueError('Invalid direct builder profile')
    phase = data.get('phase')
    error = str(data.get('error') or '')[:1000]
    passed = data['state'] == 'passed'
    if passed != data['gpu_inference_verified']:
      raise ValueError('Direct trial verdict disagrees with inference evidence')
    outcome = 'build_or_validation_failed'
    latency = None
    if passed:
      times = data.get('inference_ms')
      if (phase != 'synthetic_inference' or data.get('input_count') != 11 or data.get('output_count') != 6
          or not isinstance(times, list) or not 1 <= len(times) <= 100
          or data.get('samples') != len(times) or not all(finite_nonnegative(t) for t in times)
          or not isinstance(data.get('engine_sha256'), str)
          or len(data['engine_sha256']) != 64
          or any(ch not in '0123456789abcdef' for ch in data['engine_sha256'])):
        raise ValueError('Incomplete synthetic direct inference evidence')
      outcome = 'synthetic_constant_input_only'
      latency = {'samples': len(times), 'mean': sum(times) / len(times), 'max': max(times)}
    elif 'memory reserve' in error.lower():
      outcome = 'host_memory_guard'
    elif any(s in error.lower() for s in ('out of memory', 'cudaerrormemoryallocation', 'error 12')):
      outcome = 'cuda_allocation_failed'
    elif data['state'] == 'timed_out':
      outcome = 'time_limit'
    return {**base, 'receipt_consistent': True, 'outcome': outcome, 'phase': phase,
            'error': error, 'whole_engine_synthetic_verified': passed,
            **({'late_trim': data.get('late_trim')} if experiment in TRIM_PROFILES else {}),
            **({'identical_refit': data.get('identical_refit'), 'refit_window': data.get('refit_window')}
               if experiment in STRIP_PROFILES else {}),
            'constant_input_inference_ms': latency,
            'initial_memavailable_bytes': initial, 'minimum_memavailable_bytes': minimum,
            'builder_profile': {'workspace_mib': workspace, 'optimization_level': opt,
                                'tactic_dram_mib': tactic, 'separate_patch_worker': data['split_builder']}}
  except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
    return {**base, 'reason': str(error)[:300]}


def accumulation_evidence(cache):
  """Summarize the last CPU-only storage sensitivity result, not GPU precision."""
  base = {'receipt_present': False, 'receipt_consistent': False,
          'gpu_precision_verified': False, 'production_activation_allowed': False}
  try:
    data = json.loads(read_bounded(cache / ACCUMULATION_RECEIPT, limit=1024 * 1024))
    if not isinstance(data, dict):
      raise ValueError('Not an accumulation receipt')
    base['receipt_present'] = True
    if (data.get('model_sha256') != MODEL_SHA or data.get('partition_cut') != 360
        or data.get('trace_targets') != ['precision-accumulation']
        or data.get('state') != 'cpu_precision_accumulation_complete'
        or data.get('phase') != 'offline_cpu_precision_accumulation_complete'
        or data.get('artifacts_deleted') is not True
        or any(data.get(k) is not False for k in ('engine_build_attempted', 'gpu_inference_verified',
               'gpu_parity_verified', 'vehicle_control_enabled', 'production_activation_allowed',
               'production_engine_published'))):
      raise ValueError('Accumulation trial identity or guard mismatch')
    evidence = data['precision_accumulation']
    bounds = evidence['trace_boundary_errors']
    if (evidence.get('baseline_exact') is not True or evidence.get('source_sha256') != MODEL_SHA
        or set(bounds) != BOUNDARIES or any(type(v) not in (int, float) or v != 0 for v in bounds.values())
        or evidence.get('actual_kernel_precision_measured') is not False
        or evidence.get('native_fp16_execution_verified') is not False):
      raise ValueError('Missing exact CPU anchor or unsupported GPU claim')
    nodes = {'InsertedPrecisionFreeCast_' + name for name in ('add_26', 'mul_27', 'add_27')}
    baseline = evidence['baseline_vs_observed']
    metrics = evidence['cases']['all_half_storage']['vs_observed_cpu']
    if set(baseline) != nodes or set(metrics) != nodes:
      raise ValueError('Incomplete residual observations')
    for m in baseline.values():
      if (m.get('elements') != 131072 or type(m.get('outside_tolerance')) is not int
          or m['outside_tolerance'] != 0 or type(m.get('max_abs_error')) not in (int, float)
          or m['max_abs_error'] != 0 or m.get('passed') is not True):
        raise ValueError('Residual CPU anchor changed')
    for m in metrics.values():
      if (m.get('elements') != 131072 or type(m.get('outside_tolerance')) is not int
          or not 0 <= m['outside_tolerance'] <= 131072 or not finite_nonnegative(m.get('max_abs_error'))
          or m.get('passed') is not (m['outside_tolerance'] == 0)
          or (m['max_abs_error'] > FULL_POLICY['atol']) != (m['outside_tolerance'] > 0)):
        raise ValueError('Inconsistent residual sensitivity metric')
    return {**base, 'receipt_consistent': True, 'baseline_exact': True,
            'all_half_storage_cpu_only': {n: {k: m[k] for k in ('max_abs_error', 'outside_tolerance')}
                                          for n, m in metrics.items()},
            'earlier_encoder_accumulation_measured': False}
  except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
    return {**base, 'reason': str(error)[:300]}


def largest_builder_jump(rows):
  """Compare adjacent builder samples only. Never infer ownership from a progress label."""
  best = {}
  fields = ('builder_rss_bytes', 'builder_RssAnon_bytes', 'builder_RssFile_bytes', 'MemAvailable_bytes')
  for a, b in zip(rows, rows[1:]):
    if not all(r.get('phase') == 'tensorrt_engine_build' and r.get('builder_rss_observed') is True
               and all(type(r.get(k)) is int and r[k] >= 0 for k in fields) for r in (a, b)):
      continue
    clock = 'observed_monotonic' if 'observed_monotonic' in a else 'elapsed_wall_unix'
    if not all(finite_nonnegative(r.get(clock)) for r in (a, b)):
      continue
    seconds = b[clock] - a[clock]
    growth = b['builder_rss_bytes'] - a['builder_rss_bytes']
    if seconds <= 0 or growth <= best.get('rss_growth_bytes', 0):
      continue
    hint = b.get('last_sampled_trt_subphase', {})
    heap = hint.get('host_allocator', {})
    best = {'rss_growth_bytes': growth, 'interval_ms': round(seconds * 1000, 2),
            'anonymous_growth_bytes': b['builder_RssAnon_bytes'] - a['builder_RssAnon_bytes'],
            'file_growth_bytes': b['builder_RssFile_bytes'] - a['builder_RssFile_bytes'],
            'available_before_bytes': a['MemAvailable_bytes'], 'available_after_bytes': b['MemAvailable_bytes'],
            'last_sampled_label': hint.get('name'), 'last_sampled_parent': hint.get('parent'),
            'last_sampled_free_arena_bytes': heap.get('glibc_free_arena_bytes'),
            'same_callback_sample': hint.get('observed_monotonic') is not None
                                    and hint.get('observed_monotonic') == a.get('last_sampled_trt_subphase', {}).get('observed_monotonic'),
            'sample_start_s': a[clock], 'sample_end_s': b[clock], 'clock': clock,
            'refit_finish_observed_before_pair': a.get('refit_finish_observed'),
            'refit_finish_observed_by_end': b.get('refit_finish_observed'),
            'native_return_observed_before_pair': a.get('native_return_observed'),
            'native_return_observed_by_end': b.get('native_return_observed')}
  return best


def refit_window(rows, marker):
  """Observe cumulative growth after actual refit finish, independent of stale tactic labels."""
  finish = marker.get('refit_finish_s') if isinstance(marker, dict) else None
  if not finite_nonnegative(finish):
    return {}
  window = []
  for row in rows:
    stamp = row.get('observed_monotonic')
    if not finite_nonnegative(stamp) or stamp < finish:
      continue
    if (stamp - finish > 1 or row.get('phase') != 'tensorrt_engine_build'
        or row.get('builder_rss_observed') is not True or row.get('refit_finish_observed') is not True
        or row.get('native_return_observed') is not False
        or any(type(row.get(k)) is not int or row[k] < 0 for k in (
          'builder_rss_bytes', 'builder_RssAnon_bytes', 'builder_RssFile_bytes', 'MemAvailable_bytes'))):
      break
    if window and stamp <= window[-1]['observed_monotonic']:
      return {}
    window.append(row)
  if len(window) < 2:
    return {}
  first = window[0]
  peak = max(window, key=lambda r: r['builder_rss_bytes'])
  return {'sample_count': len(window), 'start_after_finish_ms': round((first['observed_monotonic'] - finish) * 1000, 2),
          'to_peak_ms': round((peak['observed_monotonic'] - first['observed_monotonic']) * 1000, 2),
          'rss_growth_bytes': peak['builder_rss_bytes'] - first['builder_rss_bytes'],
          'anonymous_growth_bytes': peak['builder_RssAnon_bytes'] - first['builder_RssAnon_bytes'],
          'file_growth_bytes': peak['builder_RssFile_bytes'] - first['builder_RssFile_bytes'],
          'memavailable_drop_bytes': first['MemAvailable_bytes'] - peak['MemAvailable_bytes'],
          'minimum_available_bytes': min(r['MemAvailable_bytes'] for r in window),
          'allocation_cause_confirmed': False}


def tactic_pressure(rows):
  """Endpoints from retained observations only. A phase label can outlive its callback."""
  builds = [r for r in rows if r.get('phase') == 'tensorrt_engine_build' and r.get('builder_rss_observed') is True]
  tactics = [r for r in builds if r.get('last_sampled_trt_subphase', {}).get('name') == 'Measuring tactic time']
  pss = [r['builder_pss'] for r in tactics if r.get('builder_pss', {}).get('available') is True]
  heaps = [r['last_sampled_trt_subphase'] for r in tactics if 'host_allocator' in r['last_sampled_trt_subphase']]
  def changes(samples, keys):
    if len(samples) < 2:
      return {}
    return {k: samples[-1][k] - samples[0][k] for k in keys
            if all(type(x.get(k)) is int and x[k] >= 0 for x in (samples[0], samples[-1]))}
  first_zero = next((r for r in builds if r.get('CmaFree_bytes') == 0), {})
  return {'largest_builder_jump': largest_builder_jump(rows),
          'retained_samples_with_timing_label': len(tactics), 'pss_samples': len(pss),
          'first_retained_zero_cma_memavailable_bytes': first_zero.get('MemAvailable_bytes'),
          'pss_delta': changes(pss, ('Pss_bytes', 'Pss_Anon_bytes', 'Pss_File_bytes', 'Private_Dirty_bytes')),
          'glibc_delta': changes([h['host_allocator'] for h in heaps],
                                 ('glibc_in_use_bytes', 'glibc_mmap_bytes', 'glibc_free_arena_bytes')),
          'cuda_peak_measured': False, 'allocation_cause_confirmed': False}


def whole_memory_history(cache, *, native_probe=False, low_memory=False, experiment=None):
  """Read retained samples from a completed failure, never rerun the builder.

  The old receipt omitted mode flags and top-level GPU status on failures.
  Accept it only as historical RAM evidence, not as direct-path acceptance.
  """
  if experiment is not None:
    low_memory = True
  stem = (EXTRA_PROFILES[experiment][0] if experiment is not None else
          'nexo-n16-whole-low-memory-probe' if low_memory else
          'nexo-n16-whole-carrot-probe' if native_probe else 'nexo-n16-trial')
  result = {'receipt_present': False, 'memory_evidence_consistent': False,
            'builder_rss_coverage_verified': False, 'cuda_peak_measured': False,
            'required_ram_bytes_proven': False, 'production_activation_allowed': False}
  try:
    record = json.loads(read_bounded(cache / (stem + '-result.json'), limit=1024 * 1024))
    result['receipt_present'] = True
    worker = record.get('worker_result', {})
    if (record.get('model_sha256') != MODEL_SHA or record.get('state') != 'failed'
        or record.get('phase') != 'tensorrt_engine_build'
        or record.get('vehicle_control_enabled') is not False
        or record.get('production_engine_published') is not False
        or record.get('artifacts_deleted') is not True
        or record.get('production_activation_allowed', False) is not False
        or record.get('gpu_inference_verified', worker.get('gpu_inference_verified')) is not False
        or any(record.get(k, False) is not False for k in DIRECT_FLAGS)
        or record.get('whole_carrot_probe', False) is not (native_probe or low_memory)
        or (experiment is not None and not extra_profile_verified(record, experiment))
        or (low_memory and (record.get('builder_profile') != (EXTRA_PROFILES[experiment][1] if experiment is not None else 'whole_carrot_opt0_tactic256')
            or record.get('optimization_level') != (3 if experiment in OPT3_PROFILES else 0)
            or record.get('tactic_dram_mib') != (128 if experiment == 'tactic128' else 256)
            or record.get('workspace_mib') != 256))
        or 'memory reserve below 2 GiB' not in str(record.get('error'))):
      raise ValueError('No completed whole-build host-memory-guard record')
    limit = (2 if experiment in TRACE_PROFILES else 1) * 1024**2
    timeline = json.loads(read_bounded(cache / (stem + '-memory.json'), limit=limit))
    rows = timeline['samples']
    count = timeline['samples_taken']
    initial, minimum = record['available_memory'], record['minimum_memory_available_bytes']
    if (type(initial) is not int or type(minimum) is not int or not 0 < minimum < 2 * 1024**3 <= initial
        or timeline.get('schema_version') != 1
        or timeline.get('scope') != 'read_only_shared_RAM_samples_not_cuda_peak'
        or timeline.get('minimum_memavailable_bytes') != minimum
        or type(count) is not int or count != record.get('memory_timeline_samples')
        or not isinstance(rows, list) or not 1 <= len(rows) <= min(256, count)):
      raise ValueError('Whole-build memory timeline identity mismatch')
    kept = [r for r in rows if type(r.get('MemAvailable_bytes')) is int and r['MemAvailable_bytes'] >= 0]
    if not kept or any(r['MemAvailable_bytes'] < minimum for r in kept):
      raise ValueError('Retained samples disagree with reported low-water mark')
    stages = {}
    for r in kept:
      phase = r.get('phase', 'unknown')
      if not isinstance(phase, str) or len(phase) > 80:
        phase = 'unknown'
      s = stages.setdefault(phase, {'samples': 0, 'minimum_memavailable_bytes': None,
                                    'minimum_cmafree_bytes': None})
      s['samples'] += 1
      for k, field in (('minimum_memavailable_bytes', 'MemAvailable_bytes'),
                       ('minimum_cmafree_bytes', 'CmaFree_bytes')):
        val = r.get(field)
        if type(val) is int and val >= 0:
          s[k] = val if s[k] is None else min(s[k], val)
    builder_count = timeline.get('whole_builder_rss_samples', 0)
    builder_peak = timeline.get('maximum_whole_builder_rss_bytes_sampled')
    observed = ((native_probe or low_memory) and type(builder_count) is int and 0 < builder_count <= count
                and type(builder_peak) is int and builder_peak > 0)
    build_stage = timeline.get('whole_phase_memory', {}).get('tensorrt_engine_build', {})
    coverage = (observed and type(build_stage.get('samples')) is int and build_stage['samples'] > 0
                and build_stage.get('builder_rss_samples') == build_stage['samples']
                and timeline.get('group_scan_incomplete_samples') == 0)
    observed_pressure = None
    comparison = {}
    if experiment in LEAN_PROFILES:
      if (not coverage or min(r['MemAvailable_bytes'] for r in kept) != minimum
          or record['whole_memory_observations']['maximum_builder_rss_bytes_sampled'] != builder_peak
          or record['whole_memory_observations']['builder_rss_samples'] != builder_count
          or record['whole_memory_observations']['phase_memory'] != timeline['whole_phase_memory']):
        raise ValueError('Unmatched isolated builder receipt and timeline')
      observed_pressure = tactic_pressure(kept)
      if experiment in STRIP_PROFILES:
        from openpilot.tools.jetson.nexo_n16_tactic_trace import largest_drop, eligible_trim
        comparison = {'largest_ram_drop': largest_drop(rows), 'falling_rss_drop': largest_drop(rows, falling_rss=True),
                      'pressure_trim_candidate': any(eligible_trim(r) for r in kept),
                      'trt_requests': record.get('trt_requests', {})}
        if experiment in DRIVER_PROFILES:
          from openpilot.tools.jetson.nexo_n16_driver_trace import interval_evidence
          comparison['driver_intervals'] = interval_evidence(rows, comparison['largest_ram_drop'])
      if not any(r.get('builder_rss_observed') is True and r.get('phase') == 'tensorrt_engine_build'
                 and r['MemAvailable_bytes'] < 2 * 1024**3 for r in kept):
        raise ValueError('Missing sampled memory guard stop in the builder phase')
    progress = worker.get('progress')
    if not finite_nonnegative(progress) or progress > 1:
      progress = None
    return {**result, **comparison, 'memory_evidence_consistent': True, 'initial_memavailable_bytes': initial,
            'minimum_memavailable_bytes': minimum, 'observed_shared_memory_drop_bytes': initial - minimum,
            'guard_floor_bytes': 2 * 1024**3, 'observed_floor_shortfall_bytes': 2 * 1024**3 - minimum,
            'elapsed_s': record.get('elapsed_s'), 'builder_root_progress_fraction_not_completion': progress,
            'tactic_pressure': observed_pressure,
            'refit_window': refit_window(rows, record.get('late_trim', {})),
            'samples_taken': count, 'samples_retained': len(rows), 'history_truncated': len(rows) < count,
            'retained_phase_memory': stages,
            'all_phase_memory': timeline.get('whole_phase_memory', {}),
            'builder_rss_coverage_verified': coverage, 'builder_rss_observed': observed,
            'builder_rss_samples': builder_count if type(builder_count) is int else 0,
            'maximum_builder_rss_bytes_sampled': builder_peak if observed else None,
            'legacy_reported_group_rss_bytes_not_verified_builder_peak': record.get('maximum_worker_rss_bytes_observed'),
            'timing_cache_reuse_verified': False,
            'repeat_identical_build_recommended': False}
  except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
    return {**result, 'reason': str(error)[:300]}


def check_lean_comparison(cache):
  # Called under the preparation lock. Preserve completed or interrupted evidence.
  stem = EXTRA_PROFILES['lean_opt3'][0]
  for suffix in ('-result.json', '-memory.json'):
    path = cache / (stem + suffix)
    if path.exists() or path.is_symlink():
      raise RuntimeError('Lean Opt3 evidence already exists. Inspect --environment before further research')
  baseline = whole_memory_history(cache, experiment='lean_builder')
  if not baseline['memory_evidence_consistent'] or not baseline['tactic_pressure']['retained_samples_with_timing_label']:
    raise RuntimeError('Lean Opt3 needs the matching checked opt0 tactic guard report and memory timeline')


def check_late_trim(cache):
  """Under the preparation lock, require a real reason for a different trial."""
  stem = EXTRA_PROFILES['late_trim'][0]
  for suffix in ('-result.json', '-memory.json'):
    path = cache / (stem + suffix)
    if path.exists() or path.is_symlink():
      raise RuntimeError('Late trim evidence already exists. No automatic retry')
  baseline = whole_memory_history(cache, experiment='lean_opt3')
  jump = baseline.get('tactic_pressure', {}).get('largest_builder_jump', {})
  free = jump.get('last_sampled_free_arena_bytes')
  if not (baseline['memory_evidence_consistent'] and jump.get('last_sampled_label') == 'Determining refit engines'
          and jump.get('last_sampled_parent') == 'Computing profile costs'
          and 0 < jump['interval_ms'] <= 1000 and jump['anonymous_growth_bytes'] >= 512 * 1024**2
          and jump['available_before_bytes'] >= 2 * 1024**3 > jump['available_after_bytes']
          and type(free) is int and free >= max(256 * 1024**2, baseline['observed_floor_shortfall_bytes'])):
    raise RuntimeError('Late trim requires a verified Opt3 guard stop with a refit label and free arena evidence')


def check_strip_refit(cache):
  """Only a measured post-refit spike in the previous private Opt3 trial warrants this comparison."""
  stem = EXTRA_PROFILES['strip_refit'][0]
  for suffix in ('-result.json', '-memory.json'):
    path = cache / (stem + suffix)
    if path.exists() or path.is_symlink():
      raise RuntimeError('Strip/refit evidence already exists. Do not repeat this trial')
  history = whole_memory_history(cache, experiment='late_trim')
  window = history.get('refit_window', {})
  marker = direct_path_evidence(cache, experiment='late_trim').get('late_trim', {})
  if not (history['memory_evidence_consistent'] and isinstance(marker, dict) and marker.get('state') == 'trim_measured'
          and isinstance(marker.get('measurement'), dict)
          and marker.get('native_return_observed') is False
          and marker.get('measurement', {}).get('malloc_trim_return') == 1
          and window.get('anonymous_growth_bytes', 0) >= 512 * 1024**2
          and window['minimum_available_bytes'] < 2 * 1024**3):
    raise RuntimeError('Strip/refit requires the matching Late Trim guard stop and post-refit anonymous growth')


def check_tactic_trace(cache, pressure_trim=False, driver_trace=False, headroom=False):
  """Do not spend a second build unless the matched prior result supports the next variable."""
  if (pressure_trim and driver_trace) or (headroom and not driver_trace):
    raise ValueError('Independent allocation experiments only')
  profile = 'driver_trace' if driver_trace else 'pressure_trim' if pressure_trim else 'tactic_trace'
  previous = 'tactic_trace' if pressure_trim or driver_trace else 'strip_refit'
  if headroom:
    profile, previous = 'headroom', 'driver_trace'
  for suffix in ('-result.json', '-memory.json'):
    path = cache / (EXTRA_PROFILES[profile][0] + suffix)
    if path.exists() or path.is_symlink():
      raise RuntimeError('Allocation experiment evidence already exists. Do not repeat this trial')
  history = whole_memory_history(cache, experiment=previous)
  direct = direct_path_evidence(cache, experiment=previous)
  marker = direct.get('late_trim') or {}
  if not (history.get('memory_evidence_consistent') and direct.get('outcome') == 'host_memory_guard'
          and marker.get('state') == 'waiting_for_refit' and marker.get('native_return_observed') is False):
    raise RuntimeError('Requires a matching pre-refit memory guard stop for ' + previous)
  window = history.get('largest_ram_drop' if pressure_trim or driver_trace else 'falling_rss_drop', {})
  if driver_trace:
    calls = history.get('trt_requests', {})
    peak = calls.get('peak_bytes') if isinstance(calls, dict) else None
    drop = window.get('available_drop_bytes', 0)
    if not (drop >= 512 * 1024**2 and type(peak) is int and 0 < peak < drop
            and calls.get('failures') == 0 and type(calls.get('tactic_starts')) is int and calls['tactic_starts'] > 0
            and window.get('request_delta', {}).get('tactic_starts', 0) > 0):
      raise RuntimeError('No verified drop beyond the observed allocator peak during tactic evaluation')
  elif pressure_trim:
    calls = history.get('trt_requests', {})
    if not (history.get('pressure_trim_candidate') and isinstance(calls, dict)
            and type(calls.get('allocations')) is int and calls['allocations'] > 0
            and type(calls.get('tactic_starts')) is int and calls['tactic_starts'] > 0 and calls.get('failures') == 0):
      raise RuntimeError('No verified tactic pressure with sufficient free arena')
  elif not (window.get('available_drop_bytes', 0) >= 512 * 1024**2 and window['delta']['builder_rss_bytes'] < 0):
    raise RuntimeError('No observed rapid RAM drop with falling builder RSS')
  result = {'profile': previous, 'minimum_available_bytes': history['minimum_memavailable_bytes'],
            'largest_ram_drop': window}
  if headroom:
    from openpilot.tools.jetson.nexo_n16_memory_admission import headroom_target
    if (type(calls.get('cuda_samples')) is not int or calls['cuda_samples'] < 2 or calls.get('cuda_errors') != 0
        or window.get('driver', {}).get('counter_delta', {}).get('between_allocations', 0) <= 0):
      raise RuntimeError('Prior driver trace lacks CUDA or tactic evaluation evidence')
    result['target_bytes'] = headroom_target(history['initial_memavailable_bytes'], history['minimum_memavailable_bytes'])
  return result


def parser_memory_evidence(cache):
  """A completed heap-trim probe is not a successful engine or portability test."""
  base = {'receipt_present': False, 'receipt_consistent': False,
          'full_build_memory_savings_proven': False, 'engine_transfer_approved': False,
          'production_activation_allowed': False}
  try:
    data = json.loads(read_bounded(cache / 'nexo-n16-whole-parser-memory-probe-result.json',
                                   limit=1024 * 1024))
    base['receipt_present'] = True
    if (data.get('model_sha256') != MODEL_SHA
        or data.get('state') != 'parser_memory_probe_complete' or data.get('phase') != data['state']
        or data.get('parser_memory_probe') is not True or data.get('whole_carrot_probe') is not True
        or data.get('workspace_mib') != 256 or data.get('optimization_level') != 0 or data.get('tactic_dram_mib') != 256
        or data.get('artifacts_deleted') is not True or data.get('ssh_guard', {}).get('offroad_allowed') is not True
        or any(data.get(k) is not False for k in ('engine_build_attempted', 'gpu_inference_verified',
               'gpu_parity_verified', 'vehicle_control_enabled', 'production_engine_published',
               'production_activation_allowed'))):
      raise ValueError('Parser-only receipt identity or safety mismatch')
    evidence = data['parser_memory_trim']
    before, after = evidence['before'], evidence['after']
    for snapshot in (before, after):
      if any(type(snapshot.get(k)) is not int or snapshot[k] < 0 for k in ('VmRSS_bytes', 'MemAvailable_bytes')):
        raise ValueError('Parser memory sample missing')
    rss = before['VmRSS_bytes'] - after['VmRSS_bytes']
    available = after['MemAvailable_bytes'] - before['MemAvailable_bytes']
    if (type(evidence.get('malloc_trim_return')) is not int or evidence['malloc_trim_return'] not in (0, 1)
        or evidence.get('rss_reduction_bytes') != rss or evidence.get('memavailable_change_bytes') != available
        or evidence.get('live_weights_modified') is not False or evidence.get('cuda_peak_measured') is not False
        or evidence.get('full_build_memory_savings_proven') is not False
        or data.get('host_fingerprint', {}).get('engine_transfer_approved') is not False):
      raise ValueError('Inconsistent parser heap-trim measurement')
    return {**base, 'receipt_consistent': True, 'rss_reduction_bytes': rss,
            'memavailable_change_bytes': available, 'malloc_trim_return': evidence['malloc_trim_return'],
            'heap_reclaim_observed': rss > 0 and available > 0 and evidence['malloc_trim_return'] == 1,
            'host_fingerprint': data['host_fingerprint']}
  except (OSError, ValueError, TypeError, AttributeError, KeyError):
    return base


def compare_isolated_memory(reuse, arena):
  """Independent sampled failures, not controlled benchmark or full-build peak."""
  base = {'comparison_available': False, 'matched_conditions_verified': False,
          'memory_savings_proven': False, 'required_ram_bytes_proven': False,
          'repeat_identical_build_recommended': False}
  if not all(r.get('memory_evidence_consistent') is True for r in (reuse, arena)):
    return base
  def delta(key):
    a, b = reuse.get(key), arena.get(key)
    return b - a if type(a) is int and type(b) is int else None
  return {**base, 'comparison_available': True,
          'arena_minus_reuse_initial_available_bytes': delta('initial_memavailable_bytes'),
          'arena_minus_reuse_minimum_available_bytes': delta('minimum_memavailable_bytes'),
          'arena_minus_reuse_observed_drop_bytes': delta('observed_shared_memory_drop_bytes'),
          'arena_minus_reuse_sampled_builder_rss_bytes': delta('maximum_builder_rss_bytes_sampled'),
          'both_stopped_at_existing_memory_guard': True}


def native_route_benchmark(cache, vendor_verified, split):
  """Route comparison from real saved evidence; never builds or changes settings."""
  legacy_direct = direct_path_evidence(cache)
  native_direct = direct_path_evidence(cache, native_probe=True)
  low_direct = direct_path_evidence(cache, low_memory=True)
  cache_direct = direct_path_evidence(cache, compilation_cache_probe=True)
  reuse_direct = direct_path_evidence(cache, experiment='reuse_prepatch')
  arena_direct = direct_path_evidence(cache, experiment='host_arena')
  tighter_direct = direct_path_evidence(cache, experiment='tactic128')
  direct = (tighter_direct if tighter_direct['receipt_consistent'] else
            arena_direct if arena_direct['receipt_consistent'] else
            reuse_direct if reuse_direct['receipt_consistent'] else
            cache_direct if cache_direct['receipt_consistent'] else
            low_direct if low_direct['receipt_present'] else
            native_direct if native_direct['receipt_present'] else legacy_direct)
  lean = {p: direct_path_evidence(cache, experiment=p) for p in LEAN_PROFILES}
  latest_lean = next((v for v in reversed(lean.values()) if v['receipt_present']), None)
  if latest_lean:
    direct = latest_lean
  accumulation = accumulation_evidence(cache)
  legacy_memory = whole_memory_history(cache)
  native_memory = whole_memory_history(cache, native_probe=True)
  low_memory = whole_memory_history(cache, low_memory=True)
  parser_memory = parser_memory_evidence(cache)
  extra_memory = {profile: whole_memory_history(cache, experiment=profile) for profile in EXTRA_PROFILES}
  comparison = compare_isolated_memory(extra_memory['reuse_prepatch'], extra_memory['host_arena'])
  # The upstream document's producer rate, direct constant-input latency and
  # split recurrent frame latency measure different things. Do not ratio them.
  if not vendor_verified:
    next_step = 'verify_installed_carrot_vendor_identity'
  elif direct['whole_engine_synthetic_verified']:
    next_step = 'design_guarded_whole_model_recurrent_parity_without_activation'
  elif any(lean[k]['receipt_present'] for k in TRACE_PROFILES):
    next_step = 'inspect_tactic_allocator_and_host_deltas_no_automatic_retry'
  elif lean['strip_refit']['receipt_present']:
    next_step = 'inspect_stripped_plan_and_identical_refit_no_automatic_retry'
  elif lean['late_trim']['receipt_present']:
    next_step = 'inspect_late_trim_and_native_return_no_automatic_retry'
  elif latest_lean:
    next_step = ('inspect_opt3_evidence_no_automatic_retry' if lean['lean_opt3']['receipt_present'] else
                 'review_lean_tactic_pressure_before_opt3' if extra_memory['lean_builder']['memory_evidence_consistent']
                 else 'verify_lean_builder_receipt_and_timeline')
  elif tighter_direct['receipt_present']:
    next_step = ('review_tactic128_result_no_identical_retry' if tighter_direct['receipt_consistent'] else
                 'review_tactic128_effective_profile_failure_no_identical_retry')
  elif arena_direct['receipt_present']:
    next_step = ('qualify_higher_memory_host_or_distinct_build_strategy_no_identical_retry'
                 if extra_memory['host_arena']['memory_evidence_consistent'] else
                 'recover_verified_host_arena_receipt_and_timeline_no_identical_retry')
  elif reuse_direct['receipt_present']:
    next_step = 'review_checked_prepatch_reuse_and_host_memory_no_identical_retry'
  elif cache_direct['receipt_present']:
    next_step = 'review_compilation_cache_experiment_no_identical_retry'
  elif parser_memory['receipt_consistent']:
    next_step = ('review_measured_heap_reclaim_before_designing_distinct_guarded_build'
                 if parser_memory['heap_reclaim_observed'] else
                 'evaluate_compatible_higher_memory_build_host_no_identical_retry')
  elif low_direct['receipt_present']:
    next_step = 'review_low_memory_probe_and_compatible_higher_memory_build_environment_no_automatic_retry'
  elif native_memory['memory_evidence_consistent']:
    next_step = 'compare_compatible_higher_memory_build_environment_or_new_bounded_strategy_no_identical_retry'
  elif legacy_memory['memory_evidence_consistent']:
    # The older direct receipt may lack current schema fields, while its
    # independent memory timeline still establishes a guard-triggered abort.
    next_step = 'review_verified_legacy_memory_guard_and_native_source_differences_no_identical_retry'
  elif direct['receipt_consistent']:
    next_step = 'review_whole_engine_build_failure_and_memory_budget_before_new_experiment'
  else:
    next_step = 'recover_direct_build_receipt_and_memory_timeline_before_new_experiment'
  return {
    'upstream_documented_evidence': dict(N16_INTEGRATION_REFERENCE),
    'upstream_direct_builder': {'network': 'weak_typed_trt10', 'fp16': True, 'optimization_level': 3,
                                'workspace_fraction': 0.4, 'workspace_min_mib': 256,
                                'workspace_max_mib': 4096, 'timing_cache': True},
    'nexo_direct': direct, 'nexo_legacy_direct': legacy_direct, 'nexo_native_probe': native_direct,
    'nexo_low_memory_probe': low_direct, 'parser_memory_probe': parser_memory,
    'nexo_no_compilation_cache': cache_direct,
    'nexo_reuse_checked_prepatch': reuse_direct, 'nexo_host_arena_bound': arena_direct,
    'host_allocator_comparison': comparison,
    'nexo_tactic128': tighter_direct, 'lean_trials': lean,
    'nexo_split': split, 'nexo_cpu_storage_sensitivity': accumulation,
    'whole_model_memory_history': {'legacy': legacy_memory, 'native_probe': native_memory,
                                   'low_memory_probe': low_memory, **extra_memory},
    'low_memory_experiment': {'profile': 'whole_carrot_opt0_tactic256', 'minimum_initial_ram_bytes': 6979321856,
                              'guard_floor_bytes': 2147483648, 'automatic_retry': False,
                              'timing_cache_reuse_verified': False, 'hardware_fit_proven': False},
    'stateful_image_patch': {'deployment_vendor_has_native_n16_patch': False,
                             'reviewed_openpilot_has_native_n16_patch': True,
                             'nexo_isolated_port_exists': True,
                             'runtime_port_equivalence_measured_by_this_audit': False},
    'latency_comparable': False,
    'timing_reason': 'constant inputs vs recurrent frame vs published stream; no matched workload',
    'preferred_research_route': 'native_whole_model_with_existing_offroad_memory_guards',
    'next_step': next_step, 'automatic_build_allowed': False,
    'repeat_identical_build_recommended': False, 'production_activation_allowed': False,
  }


def package_model_identity(package_sha):
  """Manifest identity is not the active model or measured engine identity."""
  valid = (isinstance(package_sha, str) and len(package_sha) == 64
           and all(ch in '0123456789abcdef' for ch in package_sha))
  return {
    'manifest_model_sha256': package_sha if valid else None,
    'experimental_n16_sha256': MODEL_SHA,
    'manifest_matches_experimental_n16': package_sha == MODEL_SHA if valid else None,
    'active_model_verified': False,
    'engine_model_verified': False,
    'model_selection_change_allowed': False,
  }


def audit(root=ROOT):
  release = root / 'current'
  vendor = release / VENDOR
  try:
    manifest = json.loads(read_bounded(release / 'NEXO_RUNTIME.json'))
    if not isinstance(manifest, dict):
      manifest = {}
  except (OSError, ValueError, TypeError):
    manifest = {}
  installed_commit = manifest.get('carrot_commit')
  package_model = manifest.get('model')
  package_sha = package_model.get('sha256') if isinstance(package_model, dict) else None
  files = {}
  for name, expected in BLOBS.items():
    try:
      actual = blob_id(read_bounded(vendor / name))
      files[name] = {'expected_blob': expected, 'installed_blob': actual,
                     'matches': actual == expected,
                     'openpilot_reference_blob': OPENPILOT_BLOBS.get(name),
                     'matches_openpilot_reference': actual == OPENPILOT_BLOBS.get(name)}
    except (OSError, ValueError) as error:
      files[name] = {'expected_blob': expected, 'matches': None, 'matches_openpilot_reference': None, 'error': str(error)}
  cache = root / 'cache'
  conv = receipt(cache, 'nexo-n16-mixed-conv', 'conv-mixed', 'offline_gpu_isolated_conv_complete')
  norm = receipt(cache, 'nexo-n16-isolated-layernorm', 'layernorm-isolated', 'offline_gpu_isolated_norm_complete')
  exact_vendor = all(v['matches'] is True for v in files.values())
  manifest_matches = installed_commit == PINNED_CARROT_COMMIT
  split = full_replay_evidence(cache)
  return {
    'scope': 'read_only_offline_evidence_not_vehicle_approval',
    'upstream_commit': UPSTREAM, 'model_sha256': MODEL_SHA,
    'experiment_model_sha256': MODEL_SHA, 'installed_package_model_sha256': package_sha,
    'package_model_identity': package_model_identity(package_sha),
    'vendor_reference_repository': 'ajouatom/carrot-jetson',
    'vendor_reference_commit': PINNED_CARROT_COMMIT,
    'installed_carrot_commit': installed_commit,
    'vendor_manifest_matches_reference': manifest_matches,
    'vendor_files': files, 'vendor_sources_exact': exact_vendor,
    'vendor_reference_verified': exact_vendor and manifest_matches,
    'openpilot_reference_repository': 'ajouatom/openpilot',
    'openpilot_reference_sources_exact': all(v['matches_openpilot_reference'] is True for v in files.values()),
    'mixed_conv_receipt_present': conv is not None,
    'mixed_conv_two_case_rounding_exact': mixed_conv_exact(conv),
    'mixed_norm_receipt_present': norm is not None,
    'mixed_norm_gpu_handoff_exact': mixed_norm_exact(norm),
    'upstream_trt10_profile': 'weak typing, FP16 flag, opt3; no automatic LayerNorm FP32 rewrite in patch_file',
    'upstream_layernorm_fp32_scope': 'CoreML-oriented optional helper, not default TensorRT patch',
    'whole_replay_evidence': split,
    'successful_n16_runtime_comparison': successful_runtime_source_comparison(files),
    'native_route_benchmark': native_route_benchmark(cache, exact_vendor and manifest_matches, split),
    'whole_model_parity_verified_by_this_audit': False,
    'production_activation_allowed': False,
  }


if __name__ == '__main__':
  print(json.dumps(audit(), ensure_ascii=False, indent=2))
