"""Compare a copied Cinque cache with the reviewed Light2 model contract.

Read-only, offline fingerprinting. Never deserialize an executable engine,
parse ONNX, import CUDA, change caches or authorize a build or activation.
"""
import argparse
import json
import math
import re
import os
from pathlib import Path

from openpilot.tools.jetson.carrot_light2_donor_handoff import fingerprint, identity
from openpilot.tools.jetson.carrot_external_catalog import candidate

CINQUE_SHA = '09d080f36965bb2a0790500452bd328aa03c484d0222aa79d1ad9f021a522aec'
CINQUE_BYTES = 766040736
TAG = '.trt10.3.0.Orin-sm87'
MAX_ARTIFACT = 2 << 30
MAX_META = 1 << 20
CONTRACT_FIELDS = ('input_shapes', 'output_shapes', 'output_slices', 'frame_skip')


def snapshot_files(root, directory, files):
  rows, meta = {}, None
  try:
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
  except FileNotFoundError:
    return {name: {'status': 'missing'} for name in files}, None
  try:
    before = identity(os.fstat(fd))
    for name, is_meta in files.items():
      try:
        value = fingerprint(fd, name, MAX_META if is_meta else MAX_ARTIFACT, json_data=is_meta)
        if is_meta:
          value, meta = value
        rows[name] = {'status': 'observed', **value}
      except FileNotFoundError:
        rows[name] = {'status': 'missing'}
      except (OSError, ValueError, TypeError, RecursionError, OverflowError):
        rows[name] = {'status': 'unusable'}
    if identity(os.fstat(fd)) != before or identity(os.stat(directory, dir_fd=root, follow_symlinks=False)) != before:
      raise ValueError('Snapshot directory changed during audit')
  finally:
    os.close(fd)
  return rows, meta


def build_claims(meta):
  """Keep historical sidecar claims separate from authenticated build evidence."""
  meta = meta if isinstance(meta, dict) else {}
  seconds = meta.get('build_seconds')
  workspace = meta.get('workspace_bytes')
  commit = meta.get('jetlink_commit')
  note = meta.get('note')
  return {
    'external_weights_claim': meta.get('external_weights') if type(meta.get('external_weights')) is bool else None,
    'workspace_bytes_claim': workspace if type(workspace) is int and 0 < workspace <= 16 << 30 else None,
    'build_seconds_claim': seconds if type(seconds) in (int, float) and 0 < seconds <= 86400 and math.isfinite(seconds) else None,
    'jetlink_commit_claim': commit if isinstance(commit, str) and re.fullmatch('[0-9a-f]{40}', commit) else None,
    'separate_patch_process_note_claim': None if not isinstance(note, str) else 'separate onnx patch subprocess' in note.lower(),
    'external_weights_implementation_verified': False,
    'producer_authenticated': False,
    'peak_memory_verified': False,
  }


def compare_contract(meta, light2):
  spec = meta.get('spec') if isinstance(meta, dict) else None
  spec = spec if isinstance(spec, dict) else {}
  sha_claims = [value for value in (meta.get('source_sha256'), spec.get('sha256'))
                if value is not None] if isinstance(meta, dict) else []
  claims_match = None if not sha_claims else all(value == CINQUE_SHA for value in sha_claims)
  return {
    'sidecar_cinque_identity_claim_matches': claims_match,
    'sidecar_model_size_claim_matches': None if 'nbytes' not in spec else (
      type(spec['nbytes']) is int and spec['nbytes'] == CINQUE_BYTES),
    'contract_field_matches': {key: None if key not in spec else spec[key] == light2[key]
                               for key in CONTRACT_FIELDS},
    'contract_source': 'untrusted_cinque_sidecar_vs_pinned_light2_contract',
    'backend_claim': 'trt' if isinstance(meta, dict) and meta.get('backend') == 'trt' else None,
    'fp16_claim': meta.get('fp16') if isinstance(meta, dict) and type(meta.get('fp16')) is bool else None,
    'optimization_level_claim': meta.get('optimization_level') if isinstance(meta, dict)
      and type(meta.get('optimization_level')) is int and 0 <= meta['optimization_level'] <= 5 else None,
    'runtime_tag_claim_matches': None if not isinstance(meta, dict) or not all(
      key in meta for key in ('device', 'trt_version')) else (
        meta['device'] == 'Orin-sm87' and meta['trt_version'] == '10.3.0'),
    'historical_build_claims': build_claims(meta),
    'onnx_graph_comparison_performed': False,
    'build_host_verified': False, 'build_peak_memory_verified': False,
    'numerical_equivalence_verified': False,
  }


def audit(snapshot):
  _, light2 = candidate('light-speed-2')
  if light2['sha256'] == CINQUE_SHA:
    raise ValueError('Different model identities required')
  stem = CINQUE_SHA[:16]
  plan_name, meta_name = stem + TAG + '.plan', stem + TAG + '.json'
  onnx_name = stem + '.onnx'
  root = os.open(snapshot, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
  try:
    before = identity(os.fstat(root))
    engines, meta = snapshot_files(root, 'engines', {plan_name: False, meta_name: True})
    models, _ = snapshot_files(root, 'models', {onnx_name: False})
    if identity(os.fstat(root)) != before:
      raise ValueError('Snapshot root changed during audit')
  finally:
    os.close(root)
  onnx, engine = models[onnx_name], engines[plan_name]
  model_verified = None if onnx['status'] != 'observed' else (
    onnx['sha256'] == CINQUE_SHA and onnx['bytes'] == CINQUE_BYTES)
  declared_plan = meta.get('imported_plan_sha256') if isinstance(meta, dict) else None
  plan_claim_match = None if declared_plan is None or engine['status'] != 'observed' else (
    declared_plan == engine['sha256'])
  return {
    'scope': 'offline_quiescent_cache_snapshot_only',
    'cinque_model_sha256': CINQUE_SHA, 'light2_model_sha256': light2['sha256'],
    'different_model_identities': True,
    'artifacts': {**engines, **models},
    'cinque_onnx_hash_and_size_verified': model_verified,
    'engine_digest_matches_sidecar_claim': plan_claim_match,
    'sidecar_comparison': compare_contract(meta, light2),
    'engine_origin_verified': False, 'engine_compatibility_verified': False,
    'light2_plan_eligible': False, 'deserialized': False,
    'gpu_build_authorized': False, 'automatic_retry_allowed': False,
    'production_activation_allowed': False,
  }


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('snapshot', type=Path,
                      help='Quiescent offline copy of cache containing engines/ and models/')
  args = parser.parse_args()
  print(json.dumps(audit(args.snapshot), indent=2, allow_nan=False))


if __name__ == '__main__':
  main()
