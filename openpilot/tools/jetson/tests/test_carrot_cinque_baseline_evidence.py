import hashlib
import json

import pytest

from openpilot.tools.jetson import carrot_cinque_baseline_evidence as evidence


def fixture(tmp_path, monkeypatch):
  model = b'model fixture'
  plan = b'plan fixture'
  sha = hashlib.sha256(model).hexdigest()
  monkeypatch.setattr(evidence, 'CINQUE_SHA', sha)
  monkeypatch.setattr(evidence, 'CINQUE_BYTES', len(model))
  spec = {'sha256': '9'*64, 'input_shapes': {'a': [1, 2]},
          'output_shapes': {'b': [1, 4]}, 'output_slices': {'b': [0, 4]}, 'frame_skip': 4}
  monkeypatch.setattr(evidence, 'candidate', lambda _: ({}, spec))
  engines, models = tmp_path / 'engines', tmp_path / 'models'
  engines.mkdir()
  models.mkdir()
  onnx = models / (sha[:16] + '.onnx')
  engine = engines / (sha[:16] + evidence.TAG + '.plan')
  meta = engine.with_suffix('.json')
  onnx.write_bytes(model)
  engine.write_bytes(plan)
  data = {'source_sha256': sha, 'backend': 'trt', 'fp16': True,
          'optimization_level': 3, 'trt_version': '10.3.0', 'device': 'Orin-sm87',
          'imported_plan_sha256': hashlib.sha256(plan).hexdigest(),
          'spec': {**spec, 'sha256': sha, 'nbytes': len(model), 'frame_skip': 2}}
  meta.write_text(json.dumps(data))
  return onnx, engine, meta, data


def test_hash_and_contract_are_not_compatibility(tmp_path, monkeypatch):
  onnx, engine, meta, _ = fixture(tmp_path, monkeypatch)
  before = {p: p.read_bytes() for p in (onnx, engine, meta)}
  result = evidence.audit(tmp_path)
  assert result['cinque_onnx_hash_and_size_verified'] is True
  assert result['engine_digest_matches_sidecar_claim'] is True
  c = result['sidecar_comparison']
  assert c['sidecar_cinque_identity_claim_matches'] is True
  assert c['contract_field_matches']['input_shapes'] is True
  assert c['contract_field_matches']['frame_skip'] is False
  assert not c['onnx_graph_comparison_performed']
  for key in ('engine_origin_verified', 'engine_compatibility_verified',
              'light2_plan_eligible', 'deserialized', 'gpu_build_authorized',
              'automatic_retry_allowed', 'production_activation_allowed'):
    assert result[key] is False
  assert {p: p.read_bytes() for p in before} == before


@pytest.mark.parametrize('fault', ['model', 'plan', 'conflicting_claim', 'missing_meta', 'symlink'])
def test_bad_or_missing_evidence(tmp_path, monkeypatch, fault):
  onnx, engine, meta, data = fixture(tmp_path, monkeypatch)
  if fault == 'model':
    onnx.write_bytes(b'other')
  elif fault == 'plan':
    engine.write_bytes(b'other')
  elif fault == 'conflicting_claim':
    data['spec']['sha256'] = '9'*64
    meta.write_text(json.dumps(data))
  elif fault == 'missing_meta':
    meta.unlink()
  else:
    engine.rename(engine.with_suffix('.other'))
    engine.symlink_to(engine.with_suffix('.other'))
  r = evidence.audit(tmp_path)
  assert not r['light2_plan_eligible']
  if fault == 'model':
    assert r['cinque_onnx_hash_and_size_verified'] is False
  elif fault == 'plan':
    assert r['engine_digest_matches_sidecar_claim'] is False
  elif fault == 'conflicting_claim':
    assert r['sidecar_comparison']['sidecar_cinque_identity_claim_matches'] is False
  elif fault == 'missing_meta':
    assert r['sidecar_comparison']['contract_field_matches']['input_shapes'] is None
    assert r['engine_digest_matches_sidecar_claim'] is None
  else:
    assert r['artifacts'][engine.name]['status'] == 'unusable'
    assert r['engine_digest_matches_sidecar_claim'] is None


def test_symlink_directory_rejected(tmp_path, monkeypatch):
  fixture(tmp_path, monkeypatch)
  (tmp_path / 'engines').rename(tmp_path / 'other')
  (tmp_path / 'engines').symlink_to(tmp_path / 'other', target_is_directory=True)
  with pytest.raises(OSError):
    evidence.audit(tmp_path)


def test_historical_build_claims_not_verified():
  claims = evidence.build_claims({
    'external_weights': True, 'workspace_bytes': 512 << 20, 'build_seconds': 215.834,
    'jetlink_commit': '194ff6dc71cd27282378fff155e94daa7770152b',
    'note': 'Separate ONNX patch subprocess to release parser heap before TensorRT build; workspace reduced to 512 MiB',
  })
  assert claims['external_weights_claim'] is True
  assert claims['workspace_bytes_claim'] == 512 << 20
  assert claims['build_seconds_claim'] == 215.834
  assert claims['separate_patch_process_note_claim'] is True
  assert not claims['external_weights_implementation_verified']
  assert not claims['producer_authenticated']
  assert not claims['peak_memory_verified']


def test_malformed_claims_do_not_become_build_facts():
  claims = evidence.build_claims({
    'external_weights': 'true', 'workspace_bytes': True, 'build_seconds': float('nan'),
    'jetlink_commit': 'unknown', 'note': 7,
  })
  for key in ('external_weights_claim', 'workspace_bytes_claim', 'build_seconds_claim',
              'jetlink_commit_claim', 'separate_patch_process_note_claim'):
    assert claims[key] is None
