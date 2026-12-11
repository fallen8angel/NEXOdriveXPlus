import json

import pytest

from openpilot.tools.jetson import carrot_light2_legacy_weight_audit as audit


def legacy():
  return {
    'backend': 'trt', 'trt_version': '10.3.0', 'device': 'Orin-sm87',
    'source_sha256': audit.LEGACY_SHA, 'jetlink_commit': audit.LEGACY_JETLINK,
    'imported_plan_sha256': 'a' * 64, 'external_weights': True,
    'workspace_bytes': 512 << 20, 'fp16': True, 'optimization_level': 3,
    'spec': {'sha256': audit.LEGACY_SHA, 'nbytes': 766040736,
             'input_shapes': {'img': [1, 12, 128, 256]},
             'output_shapes': {'outputs': [1, 18452]},
             'output_slices': {'plan': [917, 1907]}},
  }


def candidate():
  return {'sha256': 'b' * 64, 'nbytes': 768749892,
          'input_shapes': {'new_img': [2, 6, 128, 256]},
          'output_shapes': {'outputs': [1, 18452], 'next_state_feat_q': [128, 1, 16384]},
          'output_slices': {'plan': [917, 1907]}}


def test_claims_are_not_proof():
  row = audit.summarize(legacy(), candidate(), 771100700)
  assert row['legacy_external_weights_claim'] is True
  assert row['same_model'] is False
  assert row['same_input_shapes'] is False
  assert row['same_output_shapes'] is False
  assert row['same_output_slices'] is True
  assert not row['legacy_build_provenance_verified']
  assert not row['legacy_plan_digest_verified']
  assert not row['external_weight_layout_verified']
  assert not row['external_weight_memory_benefit_verified']
  assert not row['seed_reuse_authorized']
  assert not row['production_activation_allowed']


@pytest.mark.parametrize('key,value', [
  ('source_sha256', 'bad'), ('spec', {}), ('backend', 'ort'),
  ('device', 'other'), ('trt_version', '11.0'),
])
def test_reject_mismatched_sidecar(key, value):
  meta = legacy()
  meta[key] = value
  with pytest.raises(ValueError):
    audit.summarize(meta, candidate(), 1)


def test_unknown_external_weights_remains_unknown():
  meta = legacy()
  meta['external_weights'] = 'true'
  assert audit.summarize(meta, candidate(), 1)['legacy_external_weights_claim'] is None


def test_matching_candidate_is_rejected():
  spec = candidate()
  spec['sha256'] = audit.LEGACY_SHA
  with pytest.raises(ValueError):
    audit.summarize(legacy(), spec, 1)


def test_read_only_inventory_and_symlink_rejection(tmp_path):
  root = tmp_path / 'root'
  engines = root / 'cache/engines'
  engines.mkdir(parents=True)
  assert audit.audit(root, candidate())['status'] == 'missing'
  sidecar = engines / (audit.LEGACY_STEM + '.json')
  plan = engines / (audit.LEGACY_STEM + '.plan')
  sidecar.write_text(json.dumps(legacy()))
  plan.write_bytes(b'not an executable engine')
  before = sidecar.read_bytes(), plan.read_bytes()
  row = audit.audit(root, candidate())
  assert row['status'] == 'observed'
  assert row['legacy_plan_bytes_observed'] == len(before[1])
  assert not row['plan_deserialized']
  assert (sidecar.read_bytes(), plan.read_bytes()) == before
  plan.unlink()
  plan.symlink_to(sidecar)
  assert audit.audit(root, candidate())['status'] == 'unusable'
