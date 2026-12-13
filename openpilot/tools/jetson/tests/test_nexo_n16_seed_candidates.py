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
                      model_label='N16')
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
  row = report['candidates'][0]
  assert row['matching_nodes'] == 2
  assert shared.source_digest(output / row['name']) == row['sha256']
  onnx.checker.check_model(str(output / row['name']), full_check=True)
  for key in ('timing_cache_generated', 'tactic_hits_measured', 'build_memory_fit_proven',
              'gpu_build_authorized', 'production_activation_allowed'):
    assert report[key] is False
  with pytest.raises(FileExistsError):
    seed.export(source, output)
