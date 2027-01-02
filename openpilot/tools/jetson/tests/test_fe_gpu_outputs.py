"""Independent FE input and pinned-host replay checks. No CUDA or vehicle."""
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

from openpilot.tools.jetson import fe_gelu as fe, model_accuracy
from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA


def history(feeds):
  frames = [fe._input_hash(feeds)] * 148
  return dict(machine=fe.platform.machine(), frame_hashes=frames, inputs_sha256=fe._history_hash(frames))


def test_hash_binds_each_tensor_shape_and_the_exact_exported_image_values():
  image = np.arange(65537, dtype=np.uint8)
  state = np.zeros((1, 512), np.float16)
  original = dict(img=image, big_img=image[::-1].copy(), features_buffer=state)
  converted = dict(features_buffer=state.copy(), big_img=original['big_img'].astype(np.float16), img=image.astype(np.float16))
  digest = fe._input_hash(original, original=True)
  assert fe._input_hash(converted) == digest
  for key in converted:
    value = converted[key]
    assert fe._input_hash({**converted, key: value[None]}) != digest
    value.view(np.uint16).flat[-1] ^= 1
    assert fe._input_hash(converted) != digest
    value.view(np.uint16).flat[-1] ^= 1
  with pytest.raises(ValueError, match='format'):
    fe._input_hash(original)


@pytest.mark.parametrize('frame', [0, 7, 8, 147])
def test_identical_outputs_cannot_conceal_a_different_input_history(monkeypatch, frame):
  from openpilot.tools.jetson.tests.test_fe_parity import evidence
  out = np.zeros((1, 2576), np.float16)
  feeds = {'features_buffer': np.zeros((1, 512), np.float16)}
  groups = ['static'] * 8 + ['recurrent'] * 140
  ref = dict(evidence()['reference'], **history(feeds))
  baseline = (dict(sha256=MODEL_SHA), SimpleNamespace(sha256=MODEL_SHA), ref, tuple((group, out.tobytes()) for group in groups))

  def sequence(contract, spec, step, *, original):
    for i, group in enumerate(groups):
      feeds['features_buffer'][0, -1] = -0. if i == frame else 0.
      step(group, feeds)

  monkeypatch.setattr(fe, '_sequence', sequence)
  report = fe.compare(baseline, lambda _: {'outputs': out})
  assert report['reference_outputs_sha256'] == report['candidate_outputs_sha256']
  assert report['inputs_sha256'] != ref['inputs_sha256'] and 'frame_hashes' not in report['reference']
  assert not report['bit_exact'] and not fe.accepted(dict(report, bit_exact=True))


def test_compare_cannot_adopt_a_rewritten_input_digest(monkeypatch):
  feeds = {'img': np.zeros(1, np.float16)}
  ref = history(feeds)
  out = np.zeros((1, 2576), np.float16)
  groups = ['static'] * 8 + ['recurrent'] * 140
  baseline = dict(sha256=MODEL_SHA), SimpleNamespace(sha256=MODEL_SHA), ref, [(group, out.tobytes()) for group in groups]

  def sequence(contract, spec, step, *, original):
    for index, group in enumerate(groups):
      if index == 147:
        feeds['img'][0] = -0.
        ref['frame_hashes'][index] = fe._input_hash(feeds)
        ref['inputs_sha256'] = fe._history_hash(ref['frame_hashes'])
      step(group, feeds)

  monkeypatch.setattr(fe, '_sequence', sequence)
  report = fe.compare(baseline, lambda _: {'outputs': out})
  assert report['inputs_sha256'] == ref['inputs_sha256'] != report['reference']['inputs_sha256']
  assert not report['bit_exact']


@pytest.mark.parametrize('payload', [bytearray(5152), memoryview(bytearray(5152)).toreadonly(), bytes(5151)])
def test_check_reference_before_first_slot(payload):
  outputs = [('static' if i < 8 else 'recurrent', bytes(5152)) for i in range(148)]
  outputs[-1] = ('recurrent', payload)
  baseline = dict(sha256=MODEL_SHA), SimpleNamespace(sha256=MODEL_SHA), history({'img': np.zeros(1, np.float16)}), outputs
  with pytest.raises(ValueError, match='reference output'):
    fe.paced_replay(baseline, None, clock=lambda: pytest.fail('started replay'), plan_sha256='f' * 64)


class InputTransfers:
  """Separate host and device images. A skipped transfer can leave the previous correct value."""
  def __init__(self, engine, upload, monkeypatch):
    self.engine, self.fault = engine, None
    self.by_device = {b.device_ptr: (b, b.host.copy()) for b in engine.inputs.values()}
    self.device_output = np.zeros_like(engine.outputs['outputs'].host)
    self._rt = SimpleNamespace(cudaMemsetAsync=self.clear)
    self.memcpy_h2d_async = upload
    self.pending = []
    monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt', SimpleNamespace(cudart=self))

  def check(self, status):
    if status != (0,):
      raise RuntimeError('device reset failed')

  def clear(self, ptr, value, count, stream):
    if value == 0xfe:
      assert count == 1 and stream == self.engine.stream
      for base, (binding, device) in self.by_device.items():
        if base <= ptr < base + binding.nbytes:
          assert binding.host.view(np.uint8).flat[ptr-base] == 0xff
          device.view(np.uint8).flat[ptr-base] = value
          return (0,)
      raise AssertionError('Out-of-bounds FE reset')
    binding, device = self.by_device[ptr]
    assert count == binding.nbytes and stream == self.engine.stream and value == 255
    device.view(np.uint8).fill(value)
    return (0,)

  def enqueue(self, fault=None):
    assert not self.pending
    self.fault = fault
    for binding, device in self.by_device.values():
      if fault != 'missing_h2d':
        np.copyto(device, binding.host)
      if fault == 'device_input_bit':
        device.view(np.uint16).flat[-1] ^= 0x8000

  def memcpy_d2h_async(self, dst, src, size, stream):
    output = self.engine.outputs['outputs']
    binding, device = (output, self.device_output) if src == output.device_ptr else self.by_device[src]
    assert (dst, size, stream) == (binding.host_ptr, binding.nbytes, self.engine.stream)
    self.pending.append((binding.host, device))

  def stream_sync(self, stream):
    assert stream == self.engine.stream and len(self.pending) == len(self.by_device) + 1
    for host, device in self.pending:
      if self.fault == 'audit_output_byte' and device is self.device_output:
        host[:, :-1] = device[:, :-1]
        host.view(np.uint8)[0, -1] = device.view(np.uint8)[0, -1]
      elif self.fault == 'partial_d2h':
        target, value = host.view(np.uint8).ravel(), device.view(np.uint8).ravel()
        target[:-2], target[-1] = value[:-2], value[-1]  # One missing low byte of +0.
      elif self.fault != 'missing_d2h':
        np.copyto(host, device)
    self.pending.clear()
    if self.fault == 'late_address':
      self.engine.context.get_tensor_address = lambda name: 0


def test_pinned_cudart_preserves_wide_addresses_and_stream(monkeypatch):
  # Run the pinned wrapper over a fake cuda-python provider, not a CUDA device.
  if not os.environ.get('CARROT_JETSON'):
    pytest.skip('pinned Jetlink source unavailable')
  stream, in_ptr, out_ptr = (1 << 39) + 7, (1 << 38) + 512, (1 << 37) + 256
  calls = []
  data = np.array([[0, 0x8000, 0x3bff]], np.uint16).view(np.float16)
  value = data.copy()
  out = np.zeros((1, 2576), np.float16)
  source = SimpleNamespace(host=data, device_ptr=np.uint64(in_ptr), host_ptr=data.ctypes.data, nbytes=data.nbytes)
  dest = SimpleNamespace(host=out, device_ptr=out_ptr, host_ptr=out.ctypes.data, nbytes=out.nbytes)
  engine = SimpleNamespace(inputs={'features_buffer': source}, outputs={'outputs': dest}, stream=stream)

  def record(*args):
    calls.append(args)
    return (0,)

  def synchronize(active):
    assert np.all(data.view(np.uint16) != value.view(np.uint16))
    assert np.all(out.view(np.uint16) == 0xffff)
    out.fill(0)
    np.copyto(data, value)
    return record(active)

  provider = SimpleNamespace(cudaError_t=SimpleNamespace(cudaSuccess=0),
                             cudaMemcpyKind=SimpleNamespace(cudaMemcpyHostToDevice=1, cudaMemcpyDeviceToHost=2),
                             cudaMemsetAsync=record, cudaMemcpyAsync=record, cudaStreamSynchronize=synchronize)
  monkeypatch.setitem(sys.modules, 'cuda.bindings', SimpleNamespace(runtime=provider))
  path = Path(os.environ['CARROT_JETSON'])/'third_party/jetlink/jetlink/server/backends/trt/cudart.py'
  spec = importlib.util.spec_from_file_location('fe_pinned_cudart', path)
  vendor = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(vendor)
  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt', SimpleNamespace(cudart=vendor))
  fe.reset_gpu_buffers(engine)
  out.fill(0)
  fe.verify_device_inputs(engine, {'features_buffer': value}, lambda: None)
  assert type(calls[1][0]) is int
  assert calls == [(in_ptr, 255, data.nbytes, stream), (in_ptr + 4, 254, 1, stream),
                   (out_ptr, dest.host_ptr, out.nbytes, 1, stream),
                   (source.host_ptr, in_ptr, data.nbytes, 2, stream), (dest.host_ptr, out_ptr, out.nbytes, 2, stream), (stream,)]


def test_reset_disagrees_with_each_byte_of_every_finite_fp16_reference(monkeypatch):
  from openpilot.tools.jetson.tests.test_fe_bindings import fe_engine
  engine, _ = fe_engine()
  engine.stream = 7
  host = engine.outputs['outputs'].host
  tx = InputTransfers(engine, lambda *_: np.copyto(tx.device_output, host), monkeypatch)
  bits = np.arange(1 << 16, dtype=np.uint16)
  finite = bits[np.isfinite(bits.view(np.float16))]
  assert len(finite) == 63488
  for start in range(0, len(finite), host.size):
    expected = np.resize(finite[start:start + host.size], host.shape)
    fe.reset_gpu_buffers(engine, expected.tobytes())
    for array in (host, tx.device_output):
      assert np.isnan(array).all()
      assert np.all(array.view(np.uint8) != expected.view(np.uint8))
  with pytest.raises(ValueError, match='reference'):
    fe.reset_gpu_buffers(engine, expected.tobytes()[:-1])


@pytest.mark.parametrize('pinned', [False, True])
@pytest.mark.parametrize('word', [0, 6144, 12287])
@pytest.mark.parametrize('raw', [False, True])
def test_skipped_low_byte_in_recurrent_h2d(monkeypatch, word, raw, pinned):
  from openpilot.tools.jetson.tests.test_fe_bindings import fe_engine
  engine, _ = fe_engine()
  engine.stream, engine.graph_exec = 7, object()
  out = engine.outputs['outputs'].host
  binding = engine.inputs['features_buffer']
  feeds = {name: np.zeros_like(item.host) for name, item in engine.inputs.items()}
  feeds['features_buffer'].view(np.uint16).flat[word] = 0x3bff  # finite, low byte matches memset(0xff)
  uploads = []
  if pinned:
    engine.fe_reset_mask = np.empty(binding.host.shape, dtype=np.uint16)
    engine._fe_reset_ptr = engine.fe_reset_mask.ctypes.data

  def upload(dst, src, size, stream):
    if dst == binding.device_ptr:
      assert (src, size, stream) == (engine._fe_reset_ptr, 24576, 7)
      uploads.append(src)
      np.copyto(device.view(np.uint16), engine.fe_reset_mask)
    else:
      np.copyto(tx.device_output, out)

  tx = InputTransfers(engine, upload, monkeypatch)
  device = tx.by_device[binding.device_ptr][1]
  omit = False

  def run():
    offset = 2 * word
    bits = device.view(np.uint8).ravel()
    previous = bits[offset]
    tx.enqueue()
    if omit:
      bits[offset] = previous
    tx.device_output.fill(0)
    out.fill(0)
    return {'outputs': out}

  engine.run = engine.run_without_graph = run
  replay, _ = fe.pinned_replay(engine)
  replay(feeds, raw=raw, expected=bytes(out.nbytes))
  omit = True
  with pytest.raises(ValueError, match='pinned input changed.*features_buffer'):
    replay(feeds, raw=raw, expected=bytes(out.nbytes))
  assert replay.io_readbacks() == 1
  assert uploads == ([engine._fe_reset_ptr] * 2 if pinned else [])


@pytest.mark.parametrize('fault', ['host', 'swap', 'address', 'shape', 'readonly', 'feed'])
def test_feature_mask_preserves_pinned_ownership(monkeypatch, fault):
  from openpilot.tools.jetson.tests.test_fe_bindings import fe_engine
  engine, _ = fe_engine()
  engine.stream, engine.graph_exec = 7, None
  binding = engine.inputs['features_buffer']
  mask = binding.host.view(np.uint16) if fault == 'host' else np.zeros_like(binding.host, dtype=np.uint16)
  engine.fe_reset_mask, engine._fe_reset_ptr = mask, mask.ctypes.data
  feeds = {k: b.host.copy() for k, b in engine.inputs.items()}
  engine.run = lambda: pytest.fail('unsafe inference')
  InputTransfers(engine, lambda *_: pytest.fail('unsafe transfer'), monkeypatch)
  with pytest.raises(ValueError, match='reset mask'):
    replay, _ = fe.pinned_replay(engine)
    if fault == 'swap':
      engine.fe_reset_mask = mask.copy()
      engine._fe_reset_ptr = engine.fe_reset_mask.ctypes.data
    elif fault == 'address':
      engine._fe_reset_ptr += 2
    elif fault == 'shape':
      engine.fe_reset_mask = mask.reshape(-1)
    elif fault == 'readonly':
      mask.flags.writeable = False
    elif fault == 'feed':
      feeds['features_buffer'] = mask.view(np.float16)
    replay(feeds)


def test_pinned_feature_mask_differs_in_both_bytes_for_every_finite_fp16(monkeypatch):
  from openpilot.tools.jetson.tests.test_fe_bindings import fe_engine
  engine, _ = fe_engine()
  engine.stream = 7
  feature = engine.inputs['features_buffer']
  bits = feature.host.view(np.uint16)
  engine.fe_reset_mask = np.empty_like(bits)
  engine._fe_reset_ptr = engine.fe_reset_mask.ctypes.data

  def upload(dst, src, size, stream):
    if dst == feature.device_ptr:
      assert (src, size, stream) == (engine._fe_reset_ptr, feature.nbytes, engine.stream)
      np.copyto(device.view(np.uint16), engine.fe_reset_mask)

  tx = InputTransfers(engine, upload, monkeypatch)
  device = tx.by_device[feature.device_ptr][1]
  words = np.arange(65536, dtype=np.uint16)
  finite = words[np.isfinite(words.view(np.float16))]
  assert finite.size == 63488
  for start in range(0, finite.size, bits.size):
    bits[:] = np.resize(finite[start:start + bits.size], bits.shape)
    device.fill(0)
    fe.reset_gpu_buffers(engine)
    assert np.isnan(device).all()
    assert np.all(device.view(np.uint8) != bits.view(np.uint8))


def test_fe_image_reset_cannot_match_any_uint8_pixel_byte():
  values = np.arange(256, dtype=np.uint8)
  image = fe._convert_image(values, np.empty(256, dtype=np.float16))
  assert np.array_equal(image, values.astype(np.float16))
  assert not (image.view(np.uint8) == 0xff).any()


def hide_tail(host, device):
  # Same address, shape, dtype and byte count. A collapsed NumPy view
  # hides the wrong sign bit from both copy() and tobytes().
  device.fill(0)
  device[0, -2] = -0.
  np.copyto(host, device)
  with warnings.catch_warnings():
    warnings.filterwarnings('ignore', 'Setting the strides', DeprecationWarning)
    host.strides = (0, 0)
  assert not host.view(np.uint16).any() and device.view(np.uint16)[0, -2] == 0x8000


@pytest.mark.parametrize('fault', ['valid', 'missing', 'tail', 'hidden', 'detached', 'device', 'device_tail', 'device_hidden', 'skipped_device_byte',
                                   'new_graph', 'stream', 'binding', 'ptr', 'input', 'context', 'registration', 'input_bit',
                                   'missing_h2d', 'missing_d2h', 'device_input_bit', 'partial_d2h', 'late_address',
                                   'lost_output_byte', 'audit_output_byte', 'changed_after_snapshot', 'collapsed_output', 'drift'])
@pytest.mark.parametrize('stage', ['first', 'raw', 'repeat'])
def test_pinned_output_must_be_refreshed_on_every_call(monkeypatch, stage, fault):
  # A stale zero is bit-identical to the expected value. Check the final repeat
  # too, where a later frame cannot reveal a missing host transfer.
  data = np.zeros((1, 2576), np.float16)
  device = np.zeros_like(data)
  source = np.array([[1., 0.]], np.float16)
  target = np.empty_like(source)
  groups = ['static'] * 8 + ['recurrent'] * 140
  baseline = (dict(sha256=MODEL_SHA), SimpleNamespace(sha256=MODEL_SHA), history({'img': source}),
              tuple((group, data.tobytes()) for group in groups))
  calls = []

  def upload(dst, src, size, stream):
    assert (dst, src, size, stream) == (device.ctypes.data, data.ctypes.data, data.nbytes, 7)
    assert np.isnan(data).all()
    np.copyto(device, data)

  def sequence(contract, spec, step, *, original):
    assert not original
    for group in groups:
      step(group, {'img': source})

  def invoke(raw=False):
    current = ('first', 'raw', 'repeat')[len(calls) % 3]
    assert (current == 'raw') is raw and np.array_equal(target, source)
    calls.append(current)
    failure = fault if current == stage and len(calls) > 441 else 'valid'
    transfers.enqueue(failure)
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
    if failure in ('device', 'device_tail', 'device_hidden'):
      if failure == 'device_tail':
        device[:, :-1] = 0
      if failure == 'device_hidden':
        device[:, :1064] = device[:, 1065:] = 0
      np.copyto(data, device)
      return {'outputs': data}
    if failure == 'skipped_device_byte':
      # A finite +0 reply with the low byte of the final lane never written.
      # Both D2H reads will see the same device allocation.
      device.view(np.uint8)[:, :-2] = 0
      device.view(np.uint8)[0, -1] = 0
      np.copyto(data, device)
      return {'outputs': data}
    device.fill(0)
    if failure == 'lost_output_byte':
      # Copy the high byte of 0x0001 but leave the sentinel low byte.
      device.view(np.uint16)[0, -1] = 1
      data.view(np.uint8)[0, :-2] = 0
      data.view(np.uint8)[0, -1] = 0
      assert data.view(np.uint8)[0, -2] == 0xff
    elif failure == 'collapsed_output':
      hide_tail(data, device)
    elif failure == 'hidden':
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
  transfers = InputTransfers(engine, upload, monkeypatch)
  transfers.device_output = device
  if fault == 'changed_after_snapshot':
    original = fe.gpu_snapshot

    def late_write(*args):
      value = original(*args)
      if len(calls) > 441 and calls[-1] == stage:
        # A late device write and its host copy agree with each other, but
        # neither agrees with the result returned at stream completion.
        data[0, -1] = device[0, -1] = -0.
      return value

    monkeypatch.setattr(fe, 'gpu_snapshot', late_write)
  monkeypatch.setattr(fe, '_sequence', sequence)
  if fault == 'drift':
    # Change the queue between the synchronized calls on frame 148.
    # Upload and readback agree with the new bits, and all predictions match.
    record = fe.record
    stop = {'first': 441, 'raw': 442, 'repeat': 443}[stage]

    def change_after_comparison(*args):
      record(*args)
      if len(calls) == stop:
        source[0, -1] = -0.

    monkeypatch.setattr(fe, 'record', change_after_comparison)
    with pytest.raises(ValueError, match='input history'):
      fe.gpu_check({}, engine, baseline=baseline)
    assert len(calls) == stop
  elif fault == 'skipped_device_byte':
    report = fe.gpu_check({}, engine, baseline=baseline)
    group = {'first': 'recurrent', 'raw': 'raw_vs_replay', 'repeat': 'repeat_vs_replay'}[stage]
    assert not report['bit_exact'] and report[group]['different_values'] == 1
    assert report[group]['first_index'] == 2575
  elif fault == 'valid':
    checks = []
    report = fe.gpu_check({}, engine, baseline=baseline, check_room=lambda: checks.append(len(calls)))
    assert checks == [count for i in range(444) for count in (i, i, i + 1)]
    assert report['bit_exact']
    for key in ('input_hash_ms', 'input_setup_ms', 'engine_sync_ms', 'readback_check_ms'):
      stage_times = report[key]
      assert stage_times['samples'] == 148
      assert 0 <= stage_times['p95'] <= stage_times['maximum'] <= report['candidate_call_ms']['maximum']
    assert len(calls) == report['io_readbacks'] == 444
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


@pytest.mark.parametrize('swap', ['between', 'final', 'last_input', 'last_feed', 'last_source_removed', 'missing_h2d', 'missing_d2h', 'device_input_bit',
                                  'late_sync', 'skipped_device_byte', 'lost_output_byte', 'audit_output_byte', 'changed_after_snapshot',
                                  'collapsed_output', 'setup_late', 'setup_backward', 'setup_sync_error', 'setup_last', 'valid'])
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
    transfers.enqueue(swap if calls == 9001 else None)
    if calls == 9001 and swap == 'skipped_device_byte':
      transfers.device_output.view(np.uint8)[:, :-2] = 0
      transfers.device_output.view(np.uint8)[0, -1] = 0
      np.copyto(host, transfers.device_output)
      return {'outputs': host}
    transfers.device_output.fill(0)
    if calls == 9001:
      if swap == 'last_input':
        target[0, 0] = -0.
      elif swap == 'last_source_removed':
        # The input was hashed before enqueue. Removing its source must
        # not silence the final readback of a different device value.
        transfers.by_device[image.device_ptr][1][0, 0] = -0.
        feeds.clear()
      elif swap == 'lost_output_byte':
        transfers.device_output.view(np.uint16)[0, -1] = 1
      elif swap == 'final':
        engine.graph_exec = object()
    host.fill(0)
    if calls == 9001 and swap == 'collapsed_output':
      hide_tail(host, transfers.device_output)
    return {'outputs': host}

  engine = SimpleNamespace(inputs={'img': image}, outputs={'outputs': output}, stream=7, graph_exec=object(), run=run,
                           host_input=lambda name: target, context=SimpleNamespace(get_tensor_address=lambda name: 1 if name == 'outputs' else 2))
  replay, _ = fe.pinned_replay(engine)
  if swap == 'between':
    output.host_ptr += 256
  groups = ['static'] * 8 + ['recurrent'] * 140
  baseline = (dict(sha256=MODEL_SHA), SimpleNamespace(sha256=MODEL_SHA), history(feeds),
              tuple((group, host.tobytes()) for group in groups))

  def sequence(contract, spec, step, *, original):
    for group in groups:
      if swap == 'last_feed' and calls == 9000:
        feeds['img'][0, 0] = -0.
      step(group, feeds)

  monkeypatch.setattr(fe, '_sequence', sequence)

  completed = 9000 if swap == 'setup_last' else 1

  def upload(*_):
    nonlocal now
    np.copyto(transfers.device_output, host)
    if calls == completed and swap.startswith('setup_'):
      now += -1 if swap == 'setup_backward' else fe.PERIOD_NS

  transfers = InputTransfers(engine, upload, monkeypatch)
  if swap.startswith('setup_'):
    drained = []
    sync = transfers.stream_sync

    def drain(stream):
      if transfers.pending:
        return sync(stream)
      drained.append(stream)
      if swap == 'setup_sync_error':
        raise RuntimeError('injected reset synchronization failure')

    transfers.stream_sync = drain
    if swap == 'setup_sync_error':
      with pytest.raises(RuntimeError, match='reset synchronization failure'):
        fe.paced_replay(baseline, replay, clock=lambda: now, sleep=sleep, plan_sha256='f'*64)
    else:
      report = fe.paced_replay(baseline, replay, clock=lambda: now, sleep=sleep, plan_sha256='f'*64)
      assert report['timing_failure_frame'] == completed + 1 and report['late'] == 1 and not fe.paced_passed(report)
      assert report['io_readbacks'] == report['outputs']['frames'] == completed
      assert report['launch_offset_ns'] == (-1 if swap == 'setup_backward' else fe.PERIOD_NS)
      assert 'returned_offset_ns' not in report and 'end_offset_ns' not in report
    assert calls == completed and drained == [engine.stream]
    return
  if swap == 'changed_after_snapshot':
    original = fe.gpu_snapshot

    def late_write(*args):
      value = original(*args)
      if calls == 9001:
        host.view(np.uint16)[0, -1] = transfers.device_output.view(np.uint16)[0, -1] = 1
      return value

    monkeypatch.setattr(fe, 'gpu_snapshot', late_write)
  if swap == 'last_feed':
    with pytest.raises(ValueError, match='history'):
      fe.paced_replay(baseline, replay, clock=lambda: now, sleep=sleep, plan_sha256='f'*64)
    assert calls == 9000  # Reject the altered input before dispatching the final frame.
    return
  if swap == 'valid':
    report = fe.paced_replay(baseline, replay, clock=lambda: now, sleep=sleep, plan_sha256='f'*64)
    assert fe.paced_passed(report) and calls == report['io_readbacks'] == 9001 and not transfers.pending
    return
  if swap == 'skipped_device_byte':
    report = fe.paced_replay(baseline, replay, clock=lambda: now, sleep=sleep, plan_sha256='f'*64)
    assert calls == 9001 and not fe.paced_passed(report)
    assert report['outputs']['first_difference'] == 9001 and report['outputs']['first_index'] == 2575
    return
  if swap == 'late_sync':
    sync = transfers.stream_sync

    def delayed_sync(stream):
      nonlocal now
      sync(stream)
      if calls == 9001:
        now += 49_000_000  # 1 ms for the engine plus 49 ms for the readback.

    transfers.stream_sync = delayed_sync
    report = fe.paced_replay(baseline, replay, clock=lambda: now, sleep=sleep, plan_sha256='f'*64)
    assert not fe.paced_passed(report) and calls == 9001 and report['late'] == 1 and report['max_slot_ns'] == 50_000_000
    return
  with pytest.raises(ValueError, match='pinned'):
    fe.paced_replay(baseline, replay, clock=lambda: now, sleep=sleep, plan_sha256='f'*64)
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


@pytest.mark.parametrize('width', [2, 4, 256])
def test_every_fp16_lane_is_checked_for_bit_changes(width):
  values = np.zeros((2, width), np.float16)
  host = values.copy()
  engine = SimpleNamespace(inputs={'img': SimpleNamespace(host=host)})
  fe.verify_pinned_inputs(engine, {'img': values})
  bits = host.view(np.uint16)
  for index in range(width):
    bits[-1, index] ^= 0x8000
    with pytest.raises(ValueError, match='pinned input'):
      fe.verify_pinned_inputs(engine, {'img': values})
    bits[-1, index] ^= 0x8000


@pytest.mark.parametrize('image', ['img', 'big_img'])
@pytest.mark.parametrize('layout', ['dense', 'strided', 'odd', 'uint8'])
def test_packed_input_verification_still_rejects_each_byte_in_the_last_word(monkeypatch, image, layout):
  from openpilot.tools.jetson.engine_candidates import load_verified_inputs
  shape = (2, 7 if layout == 'odd' else 8)
  target = np.empty(shape, dtype=np.float16, order='F' if layout == 'strided' else 'C')
  source = np.zeros(shape, dtype=np.uint8 if layout == 'uint8' else np.float16)
  engine = SimpleNamespace(inputs={image: None}, host_input=lambda _: target)
  assert load_verified_inputs(engine, {image: source}) == [image]
  copy = np.copyto

  for byte in range(8):
    def faulty_copy(dst, src, index=byte):
      copy(dst, src)
      dst.view(np.uint16).flat[-1 - index // 2] ^= 0x8000 if index % 2 else 1

    monkeypatch.setattr(np, 'copyto', faulty_copy)
    with pytest.raises(ValueError, match='GPU input transfer'):
      load_verified_inputs(engine, {image: source})


@pytest.mark.parametrize('camera', ['img', 'big_img'])
@pytest.mark.parametrize('native', [True, False])
def test_full_camera_bit_check_including_nul_and_last_byte(monkeypatch, camera, native):
  from openpilot.tools.jetson import engine_candidates as checks
  if native:
    if checks._camera_compare() is None:
      pytest.skip('host memcmp unavailable')
    original = np.array_equal

    def small_only(left, right):
      assert left.nbytes < 786432  # No per-camera Boolean array on this path.
      return original(left, right)

    monkeypatch.setattr(np, 'array_equal', small_only)
  else:
    monkeypatch.setattr(checks, '_camera_compare', lambda: None)
  values = np.resize(np.arange(65536, dtype=np.uint16), (1, 12, 128, 256)).view(np.float16)
  host = np.empty_like(values)
  engine = SimpleNamespace(inputs={camera: SimpleNamespace(host=host)}, host_input=lambda _: host)
  feeds = {camera: values}
  assert checks.load_verified_inputs(engine, feeds) == [camera]
  fe.verify_pinned_inputs(engine, feeds)
  bits = host.view(np.uint8).ravel()
  for offset in (0, 1, 65535, 65536, len(bits)//2, len(bits)-2, len(bits)-1):
    bits[offset] ^= 128
    with pytest.raises(ValueError, match='pinned input changed'):
      fe.verify_pinned_inputs(engine, feeds)
    bits[offset] ^= 128
  values.flags.writeable = False  # An immutable source must never be exposed as writable.
  monkeypatch.undo()
  fe.verify_pinned_inputs(engine, feeds)
  bits[-1] ^= 1
  with pytest.raises(ValueError, match='pinned input changed'):
    fe.verify_pinned_inputs(engine, feeds)


@pytest.mark.parametrize('dest', ['big_img', 'features_buffer', 'action_t'])
@pytest.mark.parametrize('reverse', [False, True])
def test_other_pinned_image_cannot_overwrite_an_independent_feed(monkeypatch, dest, reverse):
  from openpilot.tools.jetson.tests.test_fe_bindings import fe_engine
  engine, _ = fe_engine()
  engine.stream, engine.graph_exec = 7, object()
  feeds = {name: np.zeros_like(b.host) for name, b in engine.inputs.items()}
  source = engine.inputs['img'].host
  source.flat[-1] = -0.
  feeds[dest] = source.ravel()[-feeds[dest].size:].reshape(feeds[dest].shape)
  if reverse:
    feeds = dict(reversed(feeds.items()))
  digest = fe._input_hash(feeds)
  transfers = InputTransfers(engine, lambda *_: None, monkeypatch)
  calls = []

  def run():
    calls.append(True)
    transfers.enqueue()
    host = engine.outputs['outputs'].host
    host.fill(0)
    return {'outputs': host}

  engine.run = run
  replay, _ = fe.pinned_replay(engine)
  with pytest.raises(ValueError, match='pinned'):
    replay(feeds)
  assert not calls and fe._input_hash(feeds) == digest


@pytest.mark.parametrize('name', ['desire_pulse', 'traffic_convention', 'action_t'])
@pytest.mark.parametrize('raw', [False, True])
def test_output_buffer_cannot_double_as_replay_stimulus(monkeypatch, name, raw):
  from openpilot.tools.jetson.tests.test_fe_bindings import fe_engine
  engine, _ = fe_engine()
  engine.stream, engine.graph_exec = 7, object()
  feeds = {k: np.zeros_like(b.host) for k, b in engine.inputs.items()}
  output = engine.outputs['outputs'].host
  # Both outputs and the relevant input are +0. The output sentinel
  # overwrites the stimulus, but the normal reply restores its exact bits.
  feeds[name] = output.ravel()[-feeds[name].size:].reshape(feeds[name].shape)
  engine.inputs['img'].host.fill(1)
  transfers = InputTransfers(engine, lambda *_: None, monkeypatch)
  calls = []

  def invoke():
    calls.append(True)
    transfers.enqueue()
    transfers.device_output.fill(0)
    output.fill(0)
    return {'outputs': output}

  engine.run = engine.run_without_graph = invoke
  replay, _ = fe.pinned_replay(engine)
  with pytest.raises(ValueError, match='pinned'):
    replay(feeds, raw=raw)
  assert not calls and np.all(engine.inputs['img'].host == 1)


@pytest.mark.parametrize('name', ['img', 'big_img'])
def test_fingerprinted_camera_stays_read_only_without_a_pixel_mask(monkeypatch, name):
  from openpilot.tools.jetson import engine_candidates as checks
  values = np.zeros((1, 12, 128, 256), np.float16)
  host = values.copy()
  protected = fe._readonly_feeds({name: values})
  image = protected[name]
  assert np.shares_memory(image, values)
  with pytest.raises(TypeError):
    protected[name] = host
  with pytest.raises(ValueError):
    image.flags.writeable = True
  if checks._camera_compare() is not None:
    monkeypatch.setattr(np, 'array_equal', lambda *_: pytest.fail('unexpected full-frame Boolean mask'))
  assert checks.same_input_bits(name, host, image)
  host.view(np.uint8).flat[-1] ^= 1
  assert not checks.same_input_bits(name, host, image)
  assert not image.flags.writeable
  monkeypatch.undo()
  # A read-only slice can be contiguous while its owner begins elsewhere.
  owner = np.zeros(values.size + 1, np.float16)
  owner[-1] = -0.
  suffix = np.asarray(memoryview(owner)[1:].toreadonly()).reshape(values.shape)
  assert not checks.same_input_bits(name, values, suffix)
  assert checks.same_input_bits(name, owner[1:].reshape(values.shape), suffix)


@pytest.mark.parametrize('fault', ['clean', 'inference', 'host', 'first', 'sixth', 'output', 'reverse', 'sync', 'error', 'drain_error'])
def test_paced_readback_stops_submitting_and_drains_pending_gpu_copies(monkeypatch, fault):
  from openpilot.tools.jetson.tests.test_fe_bindings import fe_engine
  engine, _ = fe_engine()
  engine.stream = 7
  engine.graph_exec = object()
  output = engine.outputs['outputs'].host
  feeds = {name: np.zeros_like(b.host) for name, b in engine.inputs.items()}
  transfers = InputTransfers(engine, lambda *args: None, monkeypatch)
  now = 1
  submitted, drained = [], []
  enqueue, check = transfers.memcpy_d2h_async, fe.verify_pinned_inputs

  def infer():
    nonlocal now
    now += fe.PERIOD_NS if fault == 'inference' else 1_000_000
    transfers.enqueue()
    output.fill(0)
    return {'outputs': output}

  def host_check(*args):
    nonlocal now
    check(*args)
    if fault == 'host':
      now += 49_000_000

  def copy(dst, src, size, stream):
    nonlocal now
    enqueue(dst, src, size, stream)
    submitted.append(src)
    if len(submitted) == 2 and fault in ('error', 'drain_error'):
      raise RuntimeError('injected enqueue failure')
    if len(submitted) == {'first': 1, 'sixth': 6, 'output': 7}.get(fault):
      now += 49_000_000
    if fault == 'reverse' and len(submitted) == 2:
      now -= 1

  def drain(stream):
    nonlocal now
    drained.append((stream, len(transfers.pending)))
    if fault == 'drain_error':
      raise RuntimeError('injected drain failure')
    for host, device in transfers.pending:
      np.copyto(host, device)
    transfers.pending.clear()
    if fault == 'sync':
      now += 49_000_000

  engine.run, transfers.memcpy_d2h_async, transfers.stream_sync = infer, copy, drain
  monkeypatch.setattr(fe, 'verify_pinned_inputs', host_check)
  run, _ = fe.pinned_replay(engine)

  def replay():
    return fe._paced_frames(None, run, lambda step: step(feeds, fe._input_hash(feeds), bytes(output.nbytes)), 1,
                            clock=lambda: now, sleep=None, observe=None, jetlink=False)[0]

  if fault in ('error', 'drain_error'):
    with pytest.raises(RuntimeError, match='drain failure' if fault == 'drain_error' else 'enqueue failure'):
      replay()
    assert run.io_readbacks() == 0 and drained == [(7, 2)]
    return
  result = replay()
  expected = {'inference': 0, 'host': 0, 'first': 1, 'reverse': 2, 'sixth': 6}.get(fault, 7)
  assert len(submitted) == expected and not transfers.pending
  assert drained == ([(7, expected)] if expected else [])
  if fault == 'clean':
    assert result['late'] == 0 and result['io_readbacks'] == 1 and result['outputs']['different_values'] == 0
    return
  assert result['late'] == result['timing_failure_frame'] == 1
  assert result['engine_done_offset_ns'] == (fe.PERIOD_NS if fault == 'inference' else 1_000_000)
  if fault == 'host':
    assert result['readback_start_offset_ns'] == fe.PERIOD_NS
  if expected:
    assert result['readback_submitted'] == expected
    if fault == 'sync':
      assert result['readback_sync_offset_ns'] == fe.PERIOD_NS
    else:
      assert result['readback_submit_offset_ns'] == (999_999 if fault == 'reverse' else fe.PERIOD_NS)
  if fault != 'sync':
    assert result['io_readbacks'] == 0 and 'outputs' not in result


@pytest.mark.parametrize('fault', ['ok', 'strided', 'negative_zero', 'last_bit', 'nan', 'both_inf', 'dtype', 'rank', 'extra', 'missing'])
def test_record_checks_the_full_reference_even_on_matching_bytes(fault):
  actual = np.zeros((1, 2576), np.float16)
  reference = actual.copy()
  if fault == 'strided':
    reference = np.zeros((1, 5152), np.float16)[:, ::2]
  elif fault == 'negative_zero':
    reference[0, 1575] = -0.
  elif fault == 'last_bit':
    reference.view(np.uint16)[0, -1] = 1
  elif fault == 'nan':
    reference[0, -1] = np.nan
  elif fault == 'both_inf':
    actual[0, -1] = reference[0, -1] = np.inf
  elif fault == 'dtype':
    reference = reference.view(np.uint16)
  elif fault == 'rank':
    reference = reference[0]
  expected = {} if fault == 'missing' else {'outputs': reference}
  if fault == 'extra':
    expected['other'] = reference
  report = {}
  if fault in ('nan', 'both_inf', 'dtype', 'rank', 'extra', 'missing'):
    with pytest.raises(ValueError, match='shape/dtype/finite'):
      fe.record(report, 'outputs', {'outputs': actual}, expected)
    assert not report
    return
  fe.record(report, 'outputs', {'outputs': actual}, expected)
  row = report['outputs']
  assert row['elements'] == 2576 and row['frames'] == 1
  assert row['different_values'] == int(fault in ('negative_zero', 'last_bit'))
  assert row.get('first_index') == {'negative_zero': 1575, 'last_bit': 2575}.get(fault)
  assert row.get('signed_zeros', 0) == int(fault == 'negative_zero')


@pytest.mark.parametrize('invalid', [bytes(5151), bytes(5153), bytearray(5152), memoryview(bytes(5152))], ids=['short', 'long', 'writable', 'view'])
def test_frozen_reference_is_one_immutable_output(invalid):
  with pytest.raises(ValueError, match='Invalid FE reference output'):
    fe._frozen_output(invalid)


@pytest.mark.parametrize('fault', ['none', 'offset', 'stride', 'signed_zero', 'last', 'both_inf'])
def test_frozen_reference_compares_exact_logical_words(monkeypatch, fault):
  actual = np.zeros((1, 2576), np.float16)
  data = actual.tobytes()
  if fault == 'both_inf':
    actual[0, 1064] = np.inf
    data = actual.tobytes()
  expected = fe._frozen_output(data)
  assert expected['outputs'].base is data and not expected['outputs'].flags.writeable
  if fault == 'offset':
    # The underlying bytes have a matching prefix, but the selected row does not.
    expected['outputs'] = np.ndarray((1, 2576), np.float16, buffer=data + b'\x01\x01', offset=2)
  elif fault == 'stride':
    actual = np.zeros((1, 5152), np.float16)[:, ::2]
    actual[0, 2575] = 1.
  else:
    monkeypatch.setattr(np, 'array_equal', lambda *a: pytest.fail('allocated a full output comparison mask'))
    if fault == 'signed_zero':
      actual[0, 1575] = -0.
    elif fault == 'last':
      actual.view(np.uint16)[0, -1] = 1
  report = {}
  if fault == 'both_inf':
    with pytest.raises(ValueError, match='finite'):
      fe.record(report, 'outputs', {'outputs': actual}, expected)
    assert not report
    return
  fe.record(report, 'outputs', {'outputs': actual}, expected)
  row = report['outputs']
  assert row['elements'] == 2576 and row['different_values'] == int(fault != 'none')
  assert row.get('first_index') == {'none': None, 'signed_zero': 1575}.get(fault, 2575)
  assert row.get('hidden_differences', 0) == row.get('signed_zeros', 0) == int(fault == 'signed_zero')


@pytest.mark.parametrize('bit_generator,pending', [(np.random.PCG64, False), (np.random.PCG64, True), (np.random.Philox, False)])
def test_static_camera_generation_preserves_draws(bit_generator, pending):
  # Advancing by the right number of uint64 words is insufficient when a
  # half-word is already pending or the generator has a separate word buffer.
  for index in range(2, 8):
    rng = np.random.Generator(bit_generator(20261118 + index))
    oracle = np.random.Generator(bit_generator(20261118 + index))
    if pending:
      assert rng.integers(0, 256) == oracle.integers(0, 256)
    for shape in ((1, 12, 128, 256), (65537,)):
      expected = oracle.integers(0, 256, shape).astype(np.uint8)
      actual = model_accuracy.random_image(rng, shape, np.uint8, candidate=True)
      assert actual.shape == shape and actual.dtype == expected.dtype and actual.tobytes() == expected.tobytes()
      if bit_generator is np.random.PCG64:
        assert rng.bit_generator.state == oracle.bit_generator.state
      assert rng.bytes(256) == oracle.bytes(256)


@pytest.mark.parametrize('jetlink', [False, True])
def test_static_candidate_reuses_only_jetlink_pair_table(monkeypatch, jetlink):
  # The fixed controls have no live queue, but the Jetlink path already
  # owns the paired conversion table used in the ensuing recurrent slots.
  contract = {'inputs': [dict(name=k, shape=(1, 12, 128, 256), dtype='UINT8') for k in ('img', 'big_img')]}
  paired, calls, seen = fe._paired_image_lut, [], []

  def record():
    calls.append(len(seen))
    return paired()

  def step(group, values):
    assert group == 'static'
    original = model_accuracy.feeds_for_case(contract, len(seen), bounded_memory=True)
    for name in ('img', 'big_img'):
      assert values[name].dtype == np.float16
      assert values[name].tobytes() == original[name].astype(np.float16).tobytes()
    seen.append(group)

  monkeypatch.setattr(fe, '_paired_image_lut', record)
  monkeypatch.setattr(fe, 'recurrent_buffers', lambda *a, **kw: (None, None))
  monkeypatch.setattr(fe, 'recurrent_stimuli', lambda *a: ())
  fe._sequence(contract, SimpleNamespace(packed_nelem=12), step, original=False, jetlink=jetlink)
  assert len(seen) == 8
  assert calls == ([i for i in range(8) for _ in range(2)] if jetlink else [])
