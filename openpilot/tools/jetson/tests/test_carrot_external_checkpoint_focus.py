"""CPU-only checkpoint identity and focused arithmetic regression tests."""
import json

import numpy as np
import pytest

from openpilot.tools.jetson import carrot_external_checkpoint as checkpoint
from openpilot.tools.jetson import carrot_external_focus as focus
from openpilot.tools.jetson.nexo_n16_diagnostics import save_json


def test_completed_leaf_receipts_are_bound_to_release_runtime_and_dependencies(tmp_path):
  cache, release, stage = (tmp_path / n for n in ('cache', 'release', 'stage'))
  for path in (cache, release, stage):
    path.mkdir()
  (release / 'SOURCE_COMMIT').write_text('a' * 40)
  role = 'split_refine_probe_427_437'
  for name in checkpoint.dependencies(role):
    if name.startswith('split_') and name.endswith('.json'):
      save_json(stage / name, {'state': 'measured', 'control_exact': True, 'process_peak_rss_bytes': 100})
    else:
      (stage / name).write_bytes(name.encode())
  runtime = {'ort_binary_sha256': 'b' * 64, 'ort': 'fixture'}
  save_json(stage / 'cpu_reference.json', {'cpu_runtime_identity': runtime})
  identity = {'model_sha256': 'c' * 64, 'frames': 3}
  result = {'state': 'measured', 'controls_exact': True, 'metric': {'outside_tolerance': 42},
            'gpu_build_authorized': False}
  first = checkpoint.Checkpoint(cache, release, stage, identity)
  assert first.get(role) is None
  first.put(role, result)
  assert first.summary()['new_saved_roles'] == [role]
  second = checkpoint.Checkpoint(cache, release, stage, identity)
  assert second.get(role) == result
  assert second.summary()['reused_roles'] == [role]
  save_json(stage / 'split_refine_anchor_427.json',
            {'state': 'measured', 'control_exact': True, 'process_peak_rss_bytes': 999})
  assert second.get(role) == result
  assert checkpoint.Checkpoint(cache, release, stage, {**identity, 'frames': 140}).get(role) is None
  save_json(stage / 'cpu_reference.json', {'cpu_runtime_identity': {**runtime, 'ort': 'changed'}})
  assert second.get(role) is None
  save_json(stage / 'cpu_reference.json', {'cpu_runtime_identity': runtime})
  (stage / 'refine-427-right.onnx').write_bytes(b'changed artifact')
  assert second.get(role) is None
  (stage / 'refine-427-right.onnx').write_bytes(b'refine-427-right.onnx')
  assert second.get(role) == result
  (release / 'SOURCE_COMMIT').write_text('d' * 40)
  assert checkpoint.Checkpoint(cache, release, stage, identity).get(role) is None


def test_checkpoint_refuses_untrusted_or_tampered_evidence(tmp_path):
  (tmp_path / 'SOURCE_COMMIT').write_text('a' * 40)
  cp = checkpoint.Checkpoint(tmp_path, tmp_path, tmp_path, {})
  role = 'split_refine_probe_427_437'
  cp.key = lambda _role: 'key'
  cp.put(role, {'state': 'measured', 'controls_exact': False, 'gpu_build_authorized': False})
  assert not cp.path.exists()
  result = {'state': 'measured', 'controls_exact': True, 'gpu_build_authorized': False}
  cp.put(role, result)
  payload = json.loads(cp.path.read_text())
  payload['entries'][role]['result']['state'] = 'forged'
  save_json(cp.path, payload)
  other = checkpoint.Checkpoint(tmp_path, tmp_path, tmp_path, {})
  other.key = lambda _role: 'key'
  assert other.get(role) is None
  assert not checkpoint.dependencies('split_build_left')


def test_explicit_fp32_add_then_fp16_rounding_is_measured_not_assumed():
  a = np.array([1., 0.25], dtype=np.float16)
  b = np.array([0.125, 0.5], dtype=np.float16)
  exact = np.array([1.125, 0.75], dtype=np.float16)
  assert focus.add_rounding((a, b), exact)['outside_tolerance'] == 0
  observed = exact.copy()
  observed[0] = np.float16(1.25)
  assert focus.add_rounding((a, b), observed)['outside_tolerance'] == 1
  with pytest.raises(ValueError, match='FP16'):
    focus.add_rounding((a.astype(np.float32), b), exact)
