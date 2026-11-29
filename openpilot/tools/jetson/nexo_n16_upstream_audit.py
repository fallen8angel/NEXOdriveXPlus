"""Read-only N16 upstream source and offline evidence audit.

No ONNX, TensorRT, vehicle data, network, or engine activation is used.
The pinned upstream review is not a production acceptance criterion.
"""
from __future__ import annotations

import hashlib
import json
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


def read_bounded(path):
  if path.is_symlink() or not path.is_file():
    raise ValueError('missing or non-regular file')
  with path.open('rb') as stream:
    data = stream.read(MAX_BYTES + 1)
  if len(data) > MAX_BYTES:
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
    'whole_model_parity_verified_by_this_audit': False,
    'production_activation_allowed': False,
  }


if __name__ == '__main__':
  print(json.dumps(audit(), ensure_ascii=False, indent=2))
