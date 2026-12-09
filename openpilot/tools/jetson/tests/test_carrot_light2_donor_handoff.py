import json

import pytest

from openpilot.tools.jetson import carrot_light2_donor_handoff as handoff


@pytest.fixture
def snapshot(tmp_path):
  meta = {'spec': {'sha256': handoff.MODEL, 'nbytes': 768749892}, 'backend': 'trt', 'fp16': True,
          'strongly_typed': False, 'optimization_level': 3, 'device': 'Orin-sm87', 'trt_version': '10.3.0'}
  (tmp_path / handoff.PLAN).write_bytes(b'fixture plan')
  (tmp_path / handoff.META).write_text(json.dumps(meta))
  (tmp_path / handoff.TIMING).write_bytes(b'fixture timing')
  rows, meta = handoff.inventory(tmp_path)
  evidence = {'state': 'completed_build', 'model_sha256': handoff.MODEL, 'patched_sha256': handoff.PATCH,
              'producer_commit': '1' * 40, 'builder_commit': handoff.BUILDER, 'artifacts': rows,
              'runtime': {'device': 'Orin-sm87', 'trt_version': '10.3.0', 'device_model': 'fixture Nano',
                          'l4t_package': '36.4.7-fixture', 'multiprocessors': 8, 'device_memory_bytes': 8000000000,
                          'cuda_runtime': 12090, 'cuda_driver': 12060}}
  return tmp_path, rows, meta, evidence


@pytest.mark.parametrize('kind', ['plan', 'timing'])
def test_manifest_matches_consumer_contract(snapshot, kind):
  root, rows, meta, evidence = snapshot
  result = handoff.manifests(rows, meta, evidence, kind)
  assert result['model_sha256'] == handoff.MODEL and result['runtime'] == evidence['runtime']
  if kind == 'plan':
    assert result['plan_sha256'] == rows[handoff.PLAN]['sha256']
    assert result['metadata_sha256'] == rows[handoff.META]['sha256']
  else:
    assert result['format'] == 1 and result['sha256'] == rows[handoff.TIMING]['sha256']
    assert result['name'] == handoff.TIMING
  assert handoff.inventory(root) == (rows, meta)


@pytest.mark.parametrize('key,value', [('state', 'failed'), ('model_sha256', '0'*64),
  ('patched_sha256', None), ('builder_commit', '0'*40), ('producer_commit', 'unknown'),
  ('runtime', {}), ('artifacts', {})])
def test_evidence_is_required(snapshot, key, value):
  _, rows, meta, evidence = snapshot
  with pytest.raises(ValueError):
    handoff.manifests(rows, meta, {**evidence, key: value}, 'plan')


@pytest.mark.parametrize('name', [handoff.PLAN, handoff.META, handoff.TIMING])
def test_changed_artifact_rejected(snapshot, name):
  root, _, meta, evidence = snapshot
  if name == handoff.META:
    (root / name).write_text(json.dumps({**meta, 'extra': True}))
  else:
    (root / name).write_bytes(b'changed')
  rows, meta = handoff.inventory(root)
  with pytest.raises(ValueError):
    handoff.manifests(rows, meta, evidence, 'timing')


def test_missing_timing_does_not_block_plan(snapshot):
  root, _, _, evidence = snapshot
  (root / handoff.TIMING).unlink()
  rows, meta = handoff.inventory(root)
  assert rows[handoff.TIMING] is None
  assert handoff.manifests(rows, meta, evidence, 'plan')['plan_bytes'] > 0
  with pytest.raises(ValueError):
    handoff.manifests(rows, meta, evidence, 'timing')


@pytest.mark.parametrize('name', [handoff.PLAN, handoff.META, handoff.TIMING])
def test_symlinks_rejected(snapshot, name):
  root, _, _, _ = snapshot
  target = root / 'outside'
  (root / name).rename(target)
  (root / name).symlink_to(target)
  with pytest.raises(OSError):
    handoff.inventory(root)
