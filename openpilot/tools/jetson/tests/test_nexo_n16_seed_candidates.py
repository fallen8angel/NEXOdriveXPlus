import json

import pytest

from openpilot.tools.jetson import nexo_n16_seed_candidates as seed
from openpilot.tools.jetson import carrot_light2_seed_candidates as shared


@pytest.fixture(autouse=True)
def workstation(monkeypatch):
  monkeypatch.setattr(seed.platform, 'machine', lambda: 'x86_64')


def test_model_identity_and_dispatch(tmp_path, monkeypatch):
  seen = {}
  def export(source, output, **kwargs):
    seen.update(source=source, output=output, **kwargs)
    return {'gpu_build_authorized': False}
  monkeypatch.setattr(seed, '_export_pinned', export)
  source, output = tmp_path / 'model.onnx', tmp_path / 'out'
  assert seed.export(source, output) == {'gpu_build_authorized': False}
  assert seen == dict(source=source, output=output, source_sha=seed.SOURCE_SHA,
                      patched_sha=seed.PATCHED_SHA, builder_reference=seed.BUILDER,
                      model_label='N16', independent_standard_ops=True)
  assert seed.SOURCE_SHA != shared.SOURCE_SHA
  assert seed.PATCHED_SHA != shared.PATCHED_SHA


def test_reject_wrong_graph_without_importing_onnx(tmp_path):
  source = tmp_path / 'wrong.onnx'
  source.write_bytes(b'wrong')
  output = tmp_path / 'out'
  with pytest.raises(ValueError, match='pinned upstream-patched N16'):
    seed.export(source, output)
  assert not output.exists()


def test_reject_jetson(tmp_path, monkeypatch):
  monkeypatch.setattr(seed.platform, 'machine', lambda: 'aarch64')
  with pytest.raises(RuntimeError, match='never the Jetson'):
    seed.export(tmp_path / 'model', tmp_path / 'out')


def test_reject_live_runtime_and_symlink(tmp_path, monkeypatch):
  live = tmp_path / 'runtime'
  live.mkdir()
  monkeypatch.setattr(seed, 'LIVE_ROOT', live)
  alias = tmp_path / 'alias'
  alias.symlink_to(live, target_is_directory=True)
  for source, output in ((live / 'model', tmp_path / 'out'),
                         (tmp_path / 'model', alias / 'out')):
    with pytest.raises(ValueError, match='installed runtime'):
      seed.export(source, output)


def test_n16_shared_extractor_fixture(tmp_path, monkeypatch):
  onnx = pytest.importorskip('onnx')
  h = onnx.helper
  dtype = onnx.TensorProto.FLOAT
  x = h.make_tensor_value_info('x', dtype, [1, 4])
  y = h.make_tensor_value_info('y', dtype, [1, 4])
  z = h.make_tensor_value_info('z', dtype, [1, 4])
  w = h.make_tensor('w', dtype, [4, 4], [0.125] * 16)
  model = h.make_model(h.make_graph(
    [h.make_node('MatMul', ['x', 'w'], ['y']), h.make_node('MatMul', ['y', 'w'], ['z'])],
    'fixture', [x], [z], [w], value_info=[y]), opset_imports=[h.make_opsetid('', 17)])
  source = tmp_path / 'fixture.onnx'
  onnx.save(model, str(source))
  monkeypatch.setattr(seed, 'PATCHED_SHA', shared.source_digest(source))
  output = tmp_path / 'out'
  report = seed.export(source, output)
  assert report['source_model_sha256'] == seed.SOURCE_SHA
  assert report['patched_model_sha256'] == seed.PATCHED_SHA
  assert report['builder_reference'] == seed.BUILDER
  assert len(report['candidates']) == 1
  assert seed.verify_inventory(output, report)['candidate_count'] == 1
  row = report['candidates'][0]
  assert row['matching_nodes'] == 2
  assert shared.source_digest(output / row['name']) == row['sha256']
  onnx.checker.check_model(str(output / row['name']), full_check=True)
  for key in ('timing_cache_generated', 'tactic_hits_measured', 'build_memory_fit_proven',
              'gpu_build_authorized', 'production_activation_allowed'):
    assert report[key] is False
  with pytest.raises(FileExistsError):
    seed.export(source, output)


def make_inventory(tmp_path):
  directory = tmp_path / 'candidates'
  directory.mkdir()
  candidate = directory / 'tactic-0001.onnx'
  candidate.write_bytes(b'fixture')
  report = {'scope': 'offline_tactic_candidate_extraction',
            'source_model_sha256': seed.SOURCE_SHA, 'patched_model_sha256': seed.PATCHED_SHA,
            'builder_reference': seed.BUILDER, 'shape_similarity_only': True,
            'candidates': [{'index': 1, 'name': candidate.name, 'op': 'MatMul',
                            'bytes': 7, 'sha256': shared.source_digest(candidate),
                            'signature': 'a' * 64, 'matching_nodes': 3}],
            'total_artifact_bytes': 7}
  for key in ('timing_cache_generated', 'tactic_hits_measured', 'build_memory_fit_proven',
              'gpu_build_authorized', 'production_activation_allowed'):
    report[key] = False
  (directory / 'candidate-inventory.json').write_text(json.dumps(report))
  return directory, candidate, report


def test_verified_inventory_is_not_gpu_authorization(tmp_path):
  directory, _, report = make_inventory(tmp_path)
  result = seed.verify_inventory(directory, report)
  assert result['candidate_bytes_verified'] is True
  assert result['candidate_count'] == 1
  assert result['matching_shape_nodes'] == 3
  assert result['total_artifact_bytes'] == 7
  assert result['tactic_hits_measured'] is False
  assert result['gpu_build_authorized'] is False
  assert result['production_activation_allowed'] is False


@pytest.mark.parametrize('field,value', [('source_model_sha256', 'wrong'),
  ('patched_model_sha256', 'wrong'), ('builder_reference', 'wrong'),
  ('timing_cache_generated', True), ('production_activation_allowed', True)])
def test_inventory_wrong_identity_or_scope(tmp_path, field, value):
  directory, _, report = make_inventory(tmp_path)
  report[field] = value
  with pytest.raises(ValueError, match='identity or scope'):
    seed.verify_inventory(directory, report)


@pytest.mark.parametrize('field,value', [('name', '../tactic-0001.onnx'),
  ('bytes', True), ('bytes', 20 * 2**20 + 1), ('sha256', 'wrong'),
  ('signature', 'wrong'), ('matching_nodes', 0), ('op', 'Loop')])
def test_inventory_reject_invalid_row(tmp_path, field, value):
  directory, _, report = make_inventory(tmp_path)
  report['candidates'][0][field] = value
  with pytest.raises(ValueError, match='metadata'):
    seed.verify_inventory(directory, report)


def test_inventory_reject_changed_bytes(tmp_path):
  directory, candidate, report = make_inventory(tmp_path)
  candidate.write_bytes(b'changed')
  with pytest.raises(ValueError, match='bytes or SHA256'):
    seed.verify_inventory(directory, report)


def test_inventory_reject_symlink(tmp_path):
  directory, candidate, report = make_inventory(tmp_path)
  target = tmp_path / 'external'
  candidate.rename(target)
  candidate.symlink_to(target)
  with pytest.raises(ValueError, match='bytes or SHA256'):
    seed.verify_inventory(directory, report)


def test_inventory_reject_extra_file(tmp_path):
  directory, _, report = make_inventory(tmp_path)
  (directory / 'extra.onnx').write_bytes(b'extra')
  with pytest.raises(ValueError, match='file set'):
    seed.verify_inventory(directory, report)


def test_inventory_reject_manifest_difference(tmp_path):
  directory, _, report = make_inventory(tmp_path)
  report['candidates'][0]['matching_nodes'] = 4
  with pytest.raises(ValueError, match='manifest mismatch'):
    seed.verify_inventory(directory, report)


def function_fixture():
  onnx = pytest.importorskip('onnx')
  h = onnx.helper
  dtype = onnx.TensorProto.FLOAT
  x = h.make_tensor_value_info('x', dtype, [1, 4])
  y = h.make_tensor_value_info('y', dtype, [1, 4])
  z = h.make_tensor_value_info('z', dtype, [1, 4])
  w = h.make_tensor('w', dtype, [4, 4], [0.125] * 16)
  fn = h.make_function('research.fixture', 'Copy', ['a'], ['b'],
    [h.make_node('Identity', ['a'], ['b'])], [h.make_opsetid('', 17)])
  graph = h.make_graph([h.make_node('Copy', ['x'], ['y'], domain='research.fixture'),
                        h.make_node('MatMul', ['y', 'w'], ['z'])],
                       'fixture', [x], [z], [w], value_info=[y])
  return h.make_model(graph, functions=[fn],
                      opset_imports=[h.make_opsetid('', 17), h.make_opsetid('research.fixture', 1)])


def test_local_functions_only_n16_independent_standard_ops(tmp_path, monkeypatch):
  onnx = pytest.importorskip('onnx')
  model = function_fixture()
  onnx.checker.check_model(model, full_check=True)
  with pytest.raises(ValueError, match='local functions'):
    shared.graph_candidates(model)
  source = tmp_path / 'with-functions.onnx'
  onnx.save(model, str(source))
  original = shared.source_digest(source)
  monkeypatch.setattr(seed, 'PATCHED_SHA', original)
  output = tmp_path / 'out'
  report = seed.export(source, output)
  assert shared.source_digest(source) == original
  assert report['independent_standard_ops'] is True
  assert report['source_graph_structure']['local_function_count'] == 1
  assert report['source_graph_structure']['sparse_initializer_count'] == 0
  assert seed.verify_inventory(output, report)['candidate_count'] == 1
  row = report['candidates'][0]
  assert row['index'] == 1 and row['op'] == 'MatMul'
  small = onnx.load(str(output / row['name']), load_external_data=False)
  assert not small.functions and len(small.graph.node) == 1
  assert small.graph.node[0].domain == ''
  assert [(v.domain, v.version) for v in small.opset_import] == [('', 17)]
  onnx.checker.check_model(small, full_check=True)


def test_reject_shadowed_standard_operator():
  model = function_fixture()
  model.functions[0].domain = ''
  model.functions[0].name = 'MatMul'
  with pytest.raises(ValueError, match='shadows'):
    shared.graph_candidates(model, independent_standard_ops=True)


def test_sparse_initializer_guard_not_bypassed():
  model = function_fixture()
  model.graph.sparse_initializer.add()
  with pytest.raises(ValueError, match='sparse initializer storage'):
    shared.graph_candidates(model, independent_standard_ops=True)


def test_external_initializer_guard_not_bypassed():
  model = function_fixture()
  model.graph.initializer[0].data_location = 1
  with pytest.raises(ValueError, match='initializer storage'):
    shared.graph_candidates(model, independent_standard_ops=True)
