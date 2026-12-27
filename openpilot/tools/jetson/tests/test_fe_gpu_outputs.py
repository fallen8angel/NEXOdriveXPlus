"""Independent FE input and pinned-host replay checks. No CUDA or vehicle."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.jetson import fe_gelu as fe, model_accuracy
from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA


@pytest.mark.parametrize('fault', ['valid', 'missing', 'tail', 'hidden', 'detached'])
@pytest.mark.parametrize('stage', ['first', 'raw', 'repeat'])
def test_pinned_output_must_be_refreshed_on_every_call(monkeypatch, stage, fault):
  # A stale zero is bit-identical to the expected value. Check the final repeat
  # too, where a later frame cannot reveal a missing host transfer.
  data = np.zeros((1, 2576), np.float16)
  source = np.ones((1, 1), np.float16)
  target = np.empty_like(source)
  groups = ['static'] * 8 + ['recurrent'] * 140
  baseline = (dict(sha256=MODEL_SHA), SimpleNamespace(sha256=MODEL_SHA), {},
              tuple((group, data.tobytes()) for group in groups))
  calls = []

  def sequence(contract, spec, step, *, original):
    assert not original
    for group in groups:
      step(group, {'img': source})

  def invoke(raw=False):
    current = ('first', 'raw', 'repeat')[len(calls) % 3]
    assert (current == 'raw') is raw and np.array_equal(target, source)
    calls.append(current)
    failure = fault if current == stage and len(calls) > 441 else 'valid'
    if failure == 'detached':
      return {'outputs': np.zeros_like(data)}
    if failure == 'hidden':
      data[:, :1064] = data[:, 1065:] = 0
    elif failure == 'tail':
      data[:, :-1] = 0
    elif failure != 'missing':
      data.fill(0)
    return {'outputs': data}

  engine = SimpleNamespace(inputs={'img': target}, host_input=lambda name: target, graph_exec=object(),
                           outputs={'outputs': SimpleNamespace(host=data)}, run=invoke, run_without_graph=lambda: invoke(True))
  monkeypatch.setattr(fe, '_sequence', sequence)
  if fault == 'valid':
    assert fe.gpu_check({}, engine, baseline=baseline)['bit_exact']
    assert len(calls) == 444
  else:
    with pytest.raises(ValueError, match='finite|pinned'):
      fe.gpu_check({}, engine, baseline=baseline)
    assert calls[-1] == stage


@pytest.mark.parametrize('original', [True, False])
def test_fe_static_inputs_keep_exact_bits_without_loading_onnx(monkeypatch, original):
  shapes = dict(img=(1, 12, 128, 256), big_img=(1, 12, 128, 256), action_t=(1, 2), traffic_convention=(1, 2),
                desire_pulse=(1, 25, 8), features_buffer=(1, 24, 512))
  contract = dict(inputs=[dict(name=name, shape=shape, dtype='UINT8' if name in ('img', 'big_img') else 'FLOAT16')
                          for name, shape in shapes.items()])
  expected = []
  for i in range(8):
    case = model_accuracy.feeds_for_case(contract, i)
    if not original:
      for name in ('img', 'big_img'):
        case[name] = case[name].astype(np.float16)
    expected.append(model_accuracy.input_digest(case))

  observed = []
  def step(group, values):
    assert group == 'static'
    observed.append(model_accuracy.input_digest(values))

  monkeypatch.setitem(sys.modules, 'onnx', None)
  monkeypatch.setattr(fe, 'recurrent_buffers', lambda *a, **kw: (None, None))
  monkeypatch.setattr(fe, 'recurrent_stimuli', lambda *a: ())
  fe._sequence(contract, SimpleNamespace(packed_nelem=12), step, original=original)
  assert observed == expected


@pytest.mark.parametrize('name, dtype', [('img', 'FLOAT16'), ('big_img', 'INT8'), ('features_buffer', 'FLOAT')])
def test_fe_static_inputs_reject_wrong_source_type(name, dtype):
  contract = dict(inputs=[dict(name=name, shape=(1, 2), dtype=dtype)])
  with pytest.raises(ValueError, match='dtype'):
    model_accuracy.feeds_for_case(contract, 0, bounded_memory=True)
