import hashlib

import pytest

from openpilot.tools.jetson import comma_onnx_audit as audit


def test_pinned_download_destination():
  audit.check_url(audit.MODEL_URL)
  assert audit.COMMA_COMMIT in audit.MODEL_URL
  for url in ('http://media.githubusercontent.com/test', 'https://example.org/model',
              'https://user@media.githubusercontent.com/model', 'https://media.githubusercontent.com:444/model'):
    with pytest.raises(ValueError):
      audit.check_url(url)


def test_exact_identity(tmp_path, monkeypatch):
  raw = b'fixture'
  monkeypatch.setattr(audit, 'COMMA_BYTES', len(raw))
  monkeypatch.setattr(audit, 'COMMA_SHA', hashlib.sha256(raw).hexdigest())
  p = tmp_path / 'candidate.onnx'
  p.write_bytes(raw)
  audit.hash_file(p, lambda: None)
  p.write_bytes(b'invalid')
  with pytest.raises(ValueError, match='SHA256'):
    audit.hash_file(p, lambda: None)
  link = tmp_path / 'link'
  link.symlink_to(p)
  with pytest.raises(ValueError):
    audit.hash_file(link, lambda: None)


def test_registry_evidence_and_gate():
  op = dict(domain='ai.onnx', op='Conv', version=17, count=2)
  contract = dict(operators=[op], node_count=2)
  assert audit.validate_registry(contract, [dict(op, registered=True)]) == []
  assert audit.validate_registry(contract, [dict(op, registered=False)])[0]['op'] == 'Conv'
  with pytest.raises(ValueError):
    audit.validate_registry(contract, [dict(op, count=1, registered=True)])
  with pytest.raises(ValueError):
    audit.validate_registry(contract, [dict(op, registered='yes')])
  assert not audit.neural_ready({}, {})


def test_workers_syntax():
  compile(audit.INSPECT, '<inspect>', 'exec')
  compile(audit.REGISTRY, '<registry>', 'exec')


def run_inspector(tmp_path, model):
  import json
  import subprocess
  import sys
  raw = model.SerializeToString()
  p = tmp_path / 'fixture.onnx'
  p.write_bytes(raw)
  proc = subprocess.run([sys.executable, '-I', '-B', '-c', audit.INSPECT, str(p),
                         str(len(raw)), hashlib.sha256(raw).hexdigest()],
                        capture_output=True, text=True, timeout=30, check=True)
  assert p.read_bytes() == raw
  return json.loads(proc.stdout)


def fixture_with_local_function():
  onnx = pytest.importorskip('onnx')
  h = onnx.helper
  standard = h.make_opsetid('', 18)
  custom = h.make_opsetid('test.local', 1)
  fn = h.make_function('test.local', 'LocalRelu', ['X'], ['Y'],
                       [h.make_node('Relu', ['X'], ['Y'])], [standard])
  graph = h.make_graph([h.make_node('LocalRelu', ['x'], ['y'], domain='test.local')],
                       'local', [h.make_tensor_value_info('x', onnx.TensorProto.FLOAT, [1,2])],
                       [h.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [1,2])])
  return h.make_model(graph, opset_imports=[standard,custom], functions=[fn])


def test_local_function_inventory_and_inline(tmp_path):
  report = run_inspector(tmp_path, fixture_with_local_function())
  assert report['original_checker_passed'] is True
  assert report['local_function_count'] == 1
  assert report['local_functions'][0]['name'] == 'LocalRelu'
  assert report['original_local_calls'][0]['count'] == 1
  assert report['training_info_count'] == 0
  assert report['local_functions_inlined'] is True
  assert report['expanded_checker_passed'] is True
  assert report['registry_graph_ready'] is True
  assert report['operators'] == [dict(domain='ai.onnx',op='Relu',version=18,count=1)]
  assert report['inputs'][0]['shape'] == [1,2]


def test_training_graph_inventory_is_not_inference(tmp_path):
  onnx = pytest.importorskip('onnx')
  model = fixture_with_local_function()
  training = model.training_info.add()
  training.algorithm.CopyFrom(onnx.helper.make_graph([], 'training', [], []))
  report = run_inspector(tmp_path, model)
  assert report['training_info_count'] == 1
  assert 'algorithm' in report['training_graphs'][0]
  assert report['registry_graph_ready'] is False
  assert report['local_functions_inlined'] is False
  assert report['structure_error']
