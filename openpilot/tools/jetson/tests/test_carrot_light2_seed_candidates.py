from pathlib import Path

import pytest

from openpilot.tools.jetson import carrot_light2_seed_candidates as seed


@pytest.mark.parametrize('dtype,shape,size', [(1, [1, 8], 32), (10, [2, 3, 4], 48)])
def test_tensor_bytes(dtype, shape, size):
  assert seed.tensor_bytes(dtype, shape) == size


@pytest.mark.parametrize('dtype,shape', [(7, [1]), (10, []), (10, [0]), (1, [True]),
  (10, [-1]), (10, [1, 1 << 24]), (1, [1] * 9), (10, ['N'])])
def test_reject_unsupported_tensor(dtype, shape):
  with pytest.raises(ValueError):
    seed.tensor_bytes(dtype, shape)


def test_selection_repetition_and_limits():
  rows = [{'index': i, 'signature': str(i), 'estimated_bytes': 16 << 20} for i in range(20)]
  rows += [{'index': 30, 'signature': '7', 'estimated_bytes': 16 << 20}]
  result = seed.select(rows)
  assert [r['index'] for r in result] == [7, 0, 1, 2]
  assert result[0]['matching_nodes'] == 2
  assert sum(r['estimated_bytes'] for r in result) <= seed.MAX_TOTAL


def test_selection_bounds():
  rows = [{'index': i, 'signature': str(i), 'estimated_bytes': 1} for i in range(25)]
  rows.insert(0, {'index': 30, 'signature': 'large', 'estimated_bytes': seed.MAX_ARTIFACT + 1})
  assert len(seed.select(rows)) == seed.MAX_CANDIDATES
  assert all(r['signature'] != 'large' for r in seed.select(rows))


def test_source_symlink_and_identity(tmp_path):
  p = tmp_path / 'file'
  p.write_bytes(b'abc')
  assert seed.source_digest(p) == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
  link = tmp_path / 'link'
  link.symlink_to(p)
  with pytest.raises(OSError):
    seed.source_digest(link)


def test_export_rejects_wrong_source(tmp_path):
  pytest.importorskip('onnx')
  source = tmp_path / 'wrong.onnx'
  source.write_bytes(b'wrong')
  output = tmp_path / 'result'
  with pytest.raises(ValueError, match='pinned'):
    seed.export(source, output)
  assert not output.exists()


def test_real_onnx_extraction(tmp_path, monkeypatch):
  onnx = pytest.importorskip('onnx')
  h = onnx.helper
  t = onnx.TensorProto.FLOAT
  x = h.make_tensor_value_info('x', t, [1, 4])
  y = h.make_tensor_value_info('y', t, [1, 4])
  z = h.make_tensor_value_info('z', t, [1, 4])
  w = h.make_tensor('w', t, [4, 4], [0.125] * 16)
  nodes = [h.make_node('MatMul', ['x', 'w'], ['y']), h.make_node('MatMul', ['y', 'w'], ['z'])]
  model = h.make_model(h.make_graph(nodes, 'fixture', [x], [z], [w], value_info=[y]),
                       opset_imports=[h.make_opsetid('', 17)])
  source = tmp_path / 'fixture.onnx'
  onnx.save(model, str(source))
  monkeypatch.setattr(seed, 'PATCHED_SHA', seed.source_digest(source))
  output = tmp_path / 'result'
  report = seed.export(source, output)
  assert len(report['candidates']) == 1
  candidate = report['candidates'][0]
  assert candidate['matching_nodes'] == 2
  assert seed.source_digest(output / candidate['name']) == candidate['sha256']
  onnx.checker.check_model(str(output / candidate['name']), full_check=True)
  assert report['gpu_build_authorized'] is False and report['timing_cache_generated'] is False
  with pytest.raises(FileExistsError):
    seed.export(source, output)
