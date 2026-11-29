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
UPSTREAM = 'befd9965645cd86682f801e350a85a1c74e2d3e9'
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
  return {
    'scope': 'read_only_offline_evidence_not_vehicle_approval',
    'upstream_commit': UPSTREAM, 'model_sha256': MODEL_SHA,
    'experiment_model_sha256': MODEL_SHA, 'installed_package_model_sha256': package_sha,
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
    'whole_replay_evidence': full_replay_evidence(cache),
    'whole_model_parity_verified_by_this_audit': False,
    'production_activation_allowed': False,
  }


if __name__ == '__main__':
  print(json.dumps(audit(), ensure_ascii=False, indent=2))
