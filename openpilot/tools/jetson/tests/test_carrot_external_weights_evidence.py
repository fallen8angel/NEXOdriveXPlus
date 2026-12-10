import hashlib

import pytest

from openpilot.tools.jetson import carrot_external_weights_evidence as evidence


def test_verified_bytes_rejects_mismatch_and_symlink(tmp_path):
  p = tmp_path / 'model.onnx'
  raw = b'fixture'
  p.write_bytes(raw)
  digest = hashlib.sha256(raw).hexdigest()
  assert evidence.verified_bytes(p, digest, len(raw)) == raw
  with pytest.raises(ValueError):
    evidence.verified_bytes(p, '0'*64, len(raw))
  with pytest.raises(ValueError):
    evidence.verified_bytes(p, digest, len(raw) + 1)
  link = tmp_path / 'link'
  link.symlink_to(p)
  with pytest.raises(OSError):
    evidence.verified_bytes(link, digest, len(raw))


def test_external_metadata_is_counted_without_file_resolution(tmp_path):
  onnx = pytest.importorskip('onnx')
  from onnx import helper, TensorProto
  t = helper.make_tensor('w', TensorProto.FLOAT, [1], [1.0])
  del t.float_data[:]
  t.data_location = TensorProto.EXTERNAL
  item = t.external_data.add()
  item.key, item.value = 'location', 'nonexistent-weights.bin'
  g = helper.make_graph([helper.make_node('Identity', ['w'], ['out'])], 'fixture', [],
                        [helper.make_tensor_value_info('out', TensorProto.FLOAT, [1])], [t])
  raw = helper.make_model(g).SerializeToString()
  p = tmp_path / 'fixture.onnx'
  p.write_bytes(raw)
  result = evidence.inspect(p, hashlib.sha256(raw).hexdigest(), len(raw))
  assert result['identity_verified']
  assert result['tensor_protos'] == 1
  assert result['external_marked_tensor_protos'] == 1
  assert result['external_metadata_tensor_protos'] == 1
  assert result['external_marker_metadata_disagreements'] == 0
  assert result['external_data_files_read'] is False
  assert result['graph_checker_run'] is False
  assert 'nonexistent-weights.bin' not in str(result)
  assert not (tmp_path / 'nonexistent-weights.bin').exists()


def test_nested_tensor_attributes_counted():
  onnx = pytest.importorskip('onnx')
  from onnx import helper, TensorProto
  t = helper.make_tensor('scalar', TensorProto.FLOAT, [1], [1.0])
  inner = helper.make_graph([helper.make_node('Constant', [], ['x'], value=t)], 'nested', [],
                            [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1])])
  outer = helper.make_graph([helper.make_node('If', ['condition'], ['out'], then_branch=inner, else_branch=inner)],
                            'outer', [helper.make_tensor_value_info('condition', TensorProto.BOOL, [])],
                            [helper.make_tensor_value_info('out', TensorProto.FLOAT, [1])])
  result = evidence.graph_inventory(helper.make_model(outer), onnx)
  assert result['tensor_protos'] == 2
  assert result['top_level_nodes'] == 1
  assert result['external_marked_tensor_protos'] == 0


def test_audit_does_not_authorize_reuse(monkeypatch):
  monkeypatch.setattr(evidence, 'candidate', lambda _: ({}, {'sha256': '9'*64, 'nbytes': 8}))
  calls = []
  def inspect(path, digest, size):
    calls.append((path, digest, size))
    return {'top_level_operators': [], 'input_names': [path], 'output_names': ['out']}
  monkeypatch.setattr(evidence, 'inspect', inspect)
  result = evidence.audit('cinque', 'light2')
  assert len(calls) == 2
  assert result['same_input_names'] is False
  assert result['same_output_names'] is True
  for key in ('external_weights_build_path_verified', 'tensor_payload_equivalence_verified',
              'actual_builder_memory_savings_verified', 'engine_compatibility_verified',
              'gpu_build_authorized', 'automatic_retry_allowed', 'production_activation_allowed'):
    assert result[key] is False
