"""Independent FE input and pinned-host replay checks. No CUDA or vehicle."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.jetson import fe_gelu as fe, model_accuracy
from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA


@pytest.mark.parametrize('fault', ['valid', 'missing', 'tail', 'hidden', 'detached', 'device', 'device_tail', 'device_hidden',
                                   'new_graph', 'stream', 'binding', 'ptr', 'input', 'context', 'registration', 'input_bit'])
@pytest.mark.parametrize('stage', ['first', 'raw', 'repeat'])
def test_pinned_output_must_be_refreshed_on_every_call(monkeypatch, stage, fault):
  # A stale zero is bit-identical to the expected value. Check the final repeat
  # too, where a later frame cannot reveal a missing host transfer.
  data = np.zeros((1, 2576), np.float16)
  device = np.zeros_like(data)
  source = np.array([[1., 0.]], np.float16)
  target = np.empty_like(source)
  groups = ['static'] * 8 + ['recurrent'] * 140
  baseline = (dict(sha256=MODEL_SHA), SimpleNamespace(sha256=MODEL_SHA), {},
              tuple((group, data.tobytes()) for group in groups))
  calls = []

  def upload(dst, src, size, stream):
    assert (dst, src, size, stream) == (device.ctypes.data, data.ctypes.data, data.nbytes, 7)
    assert np.isnan(data).all()
    np.copyto(device, data)

  cuda = SimpleNamespace(memcpy_h2d_async=upload)
  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt', SimpleNamespace(cudart=cuda))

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
    if failure == 'new_graph':
      engine.graph_exec = object()  # Still truthy, same output bytes.
    elif failure == 'stream':
      engine.stream = 8
    elif failure == 'binding':
      engine.outputs['outputs'] = SimpleNamespace(**vars(output))
    elif failure == 'ptr':
      output.device_ptr += 256
    elif failure == 'input_bit':
      target[0, -1] = -0.
    elif failure == 'input':
      engine.host_input = lambda name: target.copy()
    elif failure == 'context':
      engine.context = SimpleNamespace(**vars(engine.context))
    elif failure == 'registration':
      engine.context.get_tensor_address = lambda name: device.ctypes.data if name == 'outputs' else 257
    # Even a complete D2H transfer must not reuse the previous GPU result.
    if failure.startswith('device'):
      if failure == 'device_tail':
        device[:, :-1] = 0
      if failure == 'device_hidden':
        device[:, :1064] = device[:, 1065:] = 0
      np.copyto(data, device)
      return {'outputs': data}
    device.fill(0)
    if failure == 'hidden':
      data[:, :1064] = data[:, 1065:] = 0
    elif failure == 'tail':
      data[:, :-1] = 0
    elif failure != 'missing':
      data.fill(0)
    return {'outputs': data}

  output = SimpleNamespace(host=data, host_ptr=data.ctypes.data, device_ptr=device.ctypes.data, nbytes=data.nbytes)
  image = SimpleNamespace(host=target, host_ptr=target.ctypes.data, device_ptr=1, nbytes=target.nbytes)
  engine = SimpleNamespace(inputs={'img': image}, host_input=lambda name: target, graph_exec=object(), stream=7,
                           context=SimpleNamespace(get_tensor_address=lambda name: device.ctypes.data if name == 'outputs' else 1),
                           outputs={'outputs': output}, run=invoke, run_without_graph=lambda: invoke(True))
  monkeypatch.setattr(fe, '_sequence', sequence)
  if fault == 'valid':
    assert fe.gpu_check({}, engine, baseline=baseline)['bit_exact']
    assert len(calls) == 444
  else:
    with pytest.raises(ValueError, match='finite|pinned'):
      fe.gpu_check({}, engine, baseline=baseline)
    assert calls[-1] == stage


@pytest.mark.parametrize('fault', ['alias', 'dtype', 'strided', 'shape'])
def test_pinned_input_audit_requires_independent_dense_fe_arrays(fault):
  source = np.zeros((2, 2), np.float16)
  target = {'alias': source.view(), 'dtype': source.copy().view(np.uint16),
            'strided': source.copy().T, 'shape': source.copy().reshape(1, 4)}[fault]
  engine = SimpleNamespace(inputs={'img': SimpleNamespace(host=target)})
  with pytest.raises(ValueError, match='pinned'):
    fe.verify_pinned_inputs(engine, {'img': source})


@pytest.mark.parametrize('swap', ['between', 'final', 'last_input'])
def test_paced_replay_keeps_previously_checked_bindings(monkeypatch, swap):
  host = np.zeros((1, 2576), np.float16)
  output = SimpleNamespace(host=host, host_ptr=host.ctypes.data, device_ptr=1, nbytes=host.nbytes)
  target = np.zeros((1, 1), np.float16)
  feeds = {'img': target.copy()}
  image = SimpleNamespace(host=target, host_ptr=target.ctypes.data, device_ptr=2, nbytes=target.nbytes)
  calls = 0
  now = 1

  def sleep(seconds):
    nonlocal now
    now += round(seconds * 1e9)

  def run():
    nonlocal calls, now
    calls += 1
    now += 1_000_000
    if calls == 9001:
      if swap == 'last_input':
        target[0, 0] = -0.
      else:
        engine.graph_exec = object()
    host.fill(0)
    return {'outputs': host}

  engine = SimpleNamespace(inputs={'img': image}, outputs={'outputs': output}, stream=7, graph_exec=object(), run=run,
                           host_input=lambda name: target, context=SimpleNamespace(get_tensor_address=lambda name: 1 if name == 'outputs' else 2))
  replay, _ = fe.pinned_replay(engine)
  if swap == 'between':
    output.host_ptr += 256
  groups = ['static'] * 8 + ['recurrent'] * 140
  baseline = (dict(sha256=MODEL_SHA), SimpleNamespace(sha256=MODEL_SHA), {},
              tuple((group, host.tobytes()) for group in groups))

  def sequence(contract, spec, step, *, original):
    for group in groups:
      step(group, feeds)

  monkeypatch.setattr(fe, '_sequence', sequence)
  monkeypatch.setattr(fe, 'reset_gpu_output', lambda e: host)
  with pytest.raises(ValueError, match='pinned'):
    fe.paced_replay(baseline, replay, clock=lambda: now, sleep=sleep)
  assert calls == (0 if swap == 'between' else 9001)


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
