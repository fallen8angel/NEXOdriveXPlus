import hashlib
import json
import shutil

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from openpilot.tools.jetson import nexo_n16_candidate_transfer as transfer
from tools.ci import n16_candidate_cpu_equivalence as parity


@pytest.fixture
def pair(tmp_path):
  before = tmp_path / 'before'
  before.mkdir()
  name = 'tactic-0111.onnx'
  graph = helper.make_graph([helper.make_node('MatMul', ['x', 'w'], ['y'])], 'fixture',
    [helper.make_tensor_value_info('x', TensorProto.FLOAT, [2, 3])],
    [helper.make_tensor_value_info('y', TensorProto.FLOAT, [2, 2])],
    [numpy_helper.from_array(np.arange(6, dtype=np.float32).reshape(3, 2), name='w')])
  raw = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 20)],
                          ir_version=10).SerializeToString()
  (before / name).write_bytes(raw)
  report = {'scope': 'offline_tactic_candidate_extraction', 'source_model_sha256': transfer.candidates.SOURCE_SHA,
            'patched_model_sha256': transfer.candidates.PATCHED_SHA, 'builder_reference': transfer.candidates.BUILDER,
            'independent_standard_ops': True, 'shape_similarity_only': True,
            'candidates': [{'index': 111, 'name': name, 'bytes': len(raw),
                            'sha256': hashlib.sha256(raw).hexdigest(), 'signature': '1' * 64,
                            'op': 'MatMul', 'matching_nodes': 2}],
            'total_artifact_bytes': len(raw)}
  for key in ('timing_cache_generated', 'tactic_hits_measured', 'build_memory_fit_proven',
              'gpu_build_authorized', 'production_activation_allowed'):
    report[key] = False
  manifest = json.dumps(report).encode()
  (before / 'candidate-inventory.json').write_bytes(manifest)
  after = tmp_path / 'after'
  shutil.copytree(before, after)
  return before, after, hashlib.sha256(manifest).hexdigest()


def test_independent_reference_and_received_cpu(pair):
  before, after, pin = pair
  result = parity.verify(before, after, pin)
  assert result['candidate_cpu_equivalence_verified'] is True
  assert result['case_count'] == 4
  assert result['max_abs_error'] <= 0.005
  assert result['gpu_equivalence_verified'] is False
  assert result['full_model_equivalence_verified'] is False
  assert result['production_activation_allowed'] is False


def test_tamper_and_same_directory_rejected(pair):
  before, after, pin = pair
  with pytest.raises(ValueError, match='Separate'):
    parity.verify(before, before, pin)
  path = after / 'tactic-0111.onnx'
  path.write_bytes(path.read_bytes() + b'x')
  with pytest.raises(ValueError, match='SHA256'):
    parity.verify(before, after, pin)


@pytest.mark.parametrize('other', [np.array([0.006], dtype=np.float32),
                                  np.array([np.nan], dtype=np.float32),
                                  np.array([0], dtype=np.float16),
                                  np.array([[0]], dtype=np.float32)])
def test_comparator_rejects_bad_output(other):
  with pytest.raises(ValueError):
    parity.compare_values(np.zeros(1, dtype=np.float32), other, [1], np.dtype('float32'))
