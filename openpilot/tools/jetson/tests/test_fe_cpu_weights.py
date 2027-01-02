"""Temporary workstation CPU plans must be isolated from the FE reference and GPU path."""
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.jetson import model_accuracy, nexo_n16_cpu_precision
from openpilot.tools.nexo_usb import fe_continuous, fe_cpu_weights as trial


def fixture_model(weights):
  onnx = pytest.importorskip('onnx')
  tensor = onnx.numpy_helper.from_array(weights, name='w')
  onnx.external_data_helper.set_external_data(tensor, 'weights.bin', offset=2, length=weights.nbytes)
  tensor.ClearField('raw_data')
  name = 'InsertedPrecisionFreeCast_w'
  cast = onnx.helper.make_node('Cast', ['w'], [name], name=name, saturate=1, to=onnx.TensorProto.FLOAT)
  dynamic = onnx.helper.make_node('Cast', ['input'], ['converted'], to=onnx.TensorProto.FLOAT)
  return onnx.helper.make_model(onnx.helper.make_graph([cast, dynamic], 'trial', [], [], [tensor]))


def test_split_weight_and_retain_dynamic_cast():
  w = np.tile(np.array([0., -0., 2**-24, -65504], dtype='<f2'), 10000)
  model = fixture_model(w)
  src = BytesIO(b'xx' + w.tobytes())
  dest = BytesIO()
  assert trial._expand(model, src, dest) == (1, w.size * 4)
  assert dest.getvalue() == w.astype('<f4').tobytes()
  assert src.getvalue() == b'xx' + w.tobytes()
  assert [list(n.input) for n in model.graph.node] == [['input']]
  tensor, = model.graph.initializer
  assert tensor.name == 'InsertedPrecisionFreeCast_w' and tensor.data_type == tensor.FLOAT
  assert not tensor.HasField('raw_data')
  assert {x.key: x.value for x in tensor.external_data} == dict(location='expanded.bin', offset='0', length=str(w.size * 4))


@pytest.mark.parametrize('bad', ['dtype', 'location', 'truncated', 'nan', 'inf', 'public', 'duplicate', 'unused', 'cast', 'negative'])
def test_weight_refusals(bad):
  w = np.ones(4, dtype='<f2')
  model = fixture_model(w)
  graph = model.graph
  t = graph.initializer[0]
  if bad == 'dtype':
    t.data_type = t.FLOAT
  elif bad == 'location':
    t.external_data[0].value = 'other'
  elif bad == 'negative':
    t.dims[:] = [-2, -2]
  elif bad in ('nan', 'inf'):
    w[0] = float(bad)
  elif bad == 'public':
    graph.input.add(name='w')
  elif bad == 'duplicate':
    graph.node.append(graph.node[0])
  elif bad == 'unused':
    del graph.node[0]
  elif bad == 'cast':
    graph.node[0].output[0] = 'other'
  source = b'xx' + w.tobytes()
  with pytest.raises(ValueError):
    trial._expand(model, BytesIO(source[:-1] if bad == 'truncated' else source), BytesIO())


@pytest.mark.parametrize(('arch', 'separate'), [('aarch64', True), ('x86_64', False)])
def test_no_other_target_or_shared_mode(monkeypatch, arch, separate):
  monkeypatch.setattr(fe_continuous.platform, 'machine', lambda: arch)
  with pytest.raises(ValueError, match='serial workstation'):
    fe_continuous.run_cpu(None, None, None, 500, separate=separate, weight_trial=True)


def test_unpinned_model_rejected(monkeypatch, tmp_path):
  model = tmp_path/'unrelated.onnx'
  model.write_bytes(b'not FE')
  monkeypatch.setattr(trial.platform, 'machine', lambda: 'x86_64')
  with pytest.raises(ValueError, match='workstation candidate'), trial.weight_trial(model):
    pytest.fail('must not start')


@pytest.mark.parametrize('failure', ['plan', 'weights', 'inference', 'layout', 'none'])
def test_cleanup_and_identity(monkeypatch, tmp_path, failure):
  onnx = pytest.importorskip('onnx')
  ort = pytest.importorskip('onnxruntime')
  candidate = tmp_path/'pinned.onnx'
  candidate.write_bytes(b'pinned')
  plans = []

  def export(model, *, save_plan):
    assert model == candidate
    plans.append(save_plan)
    (save_plan.parent/'weights.bin').write_bytes(b'xx' + np.ones(4, dtype='<f2').tobytes())
    save_plan.write_bytes(fixture_model(np.ones(4, dtype='<f2')).SerializeToString())

  monkeypatch.setattr(trial.platform, 'machine', lambda: 'x86_64')
  monkeypatch.setattr(trial.fe, 'CANDIDATE', trial.digest(candidate))
  monkeypatch.setattr(trial.fe, 'require_reserve', lambda: None)
  monkeypatch.setattr(trial, 'VERSION', ort.__version__)
  monkeypatch.setattr(nexo_n16_cpu_precision, 'cpu_session', export)
  if failure != 'layout':
    monkeypatch.setattr(trial, '_LAYOUT', (1, 16))

  def play():
    with trial.weight_trial(candidate) as (plan, record):
      dest = plan.parent/'expanded.bin'
      assert record['cpu_plan_sha256'] == trial.digest(plan)
      assert record['cpu_weights_sha256'] == trial.digest(dest)
      assert onnx.load(plan).graph.initializer[0].raw_data == np.ones(4, dtype='<f4').tobytes()
      if failure == 'inference':
        raise ValueError('interrupted')
      if failure in ('plan', 'weights'):
        (plan if failure == 'plan' else dest).write_bytes(b'bad')

  if failure == 'none':
    play()
  else:
    with pytest.raises(ValueError, match={'inference': 'interrupted', 'layout': 'cast layout'}.get(failure, 'trial changed')):
      play()
  assert len(plans) == 1 and not plans[0].parent.exists()
  assert candidate.read_bytes() == b'pinned'


def test_live_prepacking_option_required(monkeypatch):
  ort = pytest.importorskip('onnxruntime')

  def wrong_configuration(path, sess_options, providers):
    assert sess_options.get_session_config_entry('session.disable_prepacking') == '1'
    return SimpleNamespace(get_session_options=lambda: SimpleNamespace(get_session_config_entry=lambda _: '0'))

  monkeypatch.setattr(ort, 'InferenceSession', wrong_configuration)
  with pytest.raises(ValueError, match='prepacking still enabled'):
    model_accuracy.CPUReference(Path('unused'), disable_prepacking=True)


@pytest.mark.parametrize('failure', ['setting', 'providers', 'outputs', 'inputs'])
def test_failed_session_checks_release_native_handle(monkeypatch, failure):
  ort = pytest.importorskip('onnxruntime')

  def rejected(*args):
    raise RuntimeError('live session query')

  session = SimpleNamespace(get_session_options=lambda: SimpleNamespace(get_session_config_entry=rejected),
                            get_providers=lambda: ['CPUExecutionProvider'], get_outputs=list, get_inputs=list)
  if failure != 'setting':
    setattr(session, 'get_' + failure, rejected)
  monkeypatch.setattr(ort, 'InferenceSession', lambda *a, **kw: session)
  cpu = model_accuracy.CPUReference.__new__(model_accuracy.CPUReference)
  with pytest.raises(RuntimeError, match='live session query'):
    cpu.__init__(Path('unused'), disable_prepacking=failure == 'setting')
  assert cpu.session is None
