"""Temporary FE plan bytes and lifetime, using the pinned Jetlink class with simulated CUDA."""
import hashlib
import mmap
import os
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson.tests.test_trt_observation import runtime  # noqa: F401


@pytest.mark.parametrize('case', ('valid', 'empty', 'fifo', 'symlink', 'alias', 'wrong_hash', 'swapped', 'changed', 'error', 'null'))
def test_fe_plan_buffer(runtime, case):  # noqa: F811
  r, seen = runtime, []
  path = r.plan
  data = path.read_bytes()
  if case == 'empty':
    data = b''
    path.write_bytes(data)
  elif case == 'fifo':
    path.unlink()
    os.mkfifo(path)
  elif case in ('symlink', 'alias'):
    original = path.rename(path.with_suffix('.orig'))
    if case == 'symlink':
      path.symlink_to(original)
    else:
      os.link(original, path)
  expected = hashlib.sha256(data).hexdigest()
  if case == 'wrong_hash':
    path.write_bytes(data[::-1])
  native = r.vendor.trt.Runtime(None)

  def deserialize(raw):
    seen.append(raw)
    assert isinstance(raw, mmap.mmap)
    with memoryview(raw) as view:
      assert view.readonly and view.c_contiguous and view == data
    if case == 'swapped':
      path.rename(path.with_suffix('.old'))
      path.write_bytes(data)
    if case == 'changed':
      path.chmod(0o400)
    if case == 'error':
      raise RuntimeError('injected load failure')
    return None if case == 'null' else native.deserialize_cuda_engine(raw)

  r.vendor.trt.Runtime = lambda logger: SimpleNamespace(deserialize_cuda_engine=deserialize)
  if case == 'valid':
    engine = r.checked(path, expected_plan_sha256=expected)
    assert seen[0].closed
    engine.close()
  else:
    with pytest.raises((OSError, ValueError, RuntimeError)):
      r.checked(path, expected_plan_sha256=expected)
    assert not r.events
  assert len(seen) == int(case in ('valid', 'swapped', 'changed', 'error', 'null'))
  assert all(raw.closed for raw in seen) and not r.live


@pytest.mark.parametrize('blocked', ('plan', 'deserialized', 'context', None))
def test_fe_load_checkpoints_before_next_allocation(runtime, blocked):  # noqa: F811
  r = runtime
  native = r.vendor.trt.Runtime(None)
  mappings = []

  def deserialize(raw):
    r.events.append('deserialize')
    mappings.append(raw)
    return native.deserialize_cuda_engine(raw)

  def observe(step):
    if mappings:
      assert mappings[-1].closed is (step == 'context')
    r.events.append('sample_' + step)
    if step == blocked:
      raise MemoryError('injected low RAM')

  r.vendor.trt.Runtime = lambda logger: SimpleNamespace(deserialize_cuda_engine=deserialize)
  expected = hashlib.sha256(r.plan.read_bytes()).hexdigest()
  order = ['sample_plan', 'deserialize', 'sample_deserialized', 'context', 'sample_context', 'stream_create']
  if blocked:
    with pytest.raises(MemoryError, match='injected'):
      r.checked(r.plan, expected_plan_sha256=expected, on_fe_load=observe)
    assert r.events == order[:order.index('sample_' + blocked)+1]
  else:
    engine = r.checked(r.plan, expected_plan_sha256=expected, on_fe_load=observe)
    assert r.events[:len(order)] == order
    engine.close()
  assert all(raw.closed for raw in mappings) and not r.live


@pytest.mark.parametrize('fault', ('ok', 'low_context', 'low_buffers', 'stream_pressure', 'lost_sample', 'negative', 'missing',
                                    'boolean', 'duplicate', 'oversize', 'dtype', 'direction', 'late_pressure', 'low_reset', 'reset_alloc',
                                    'vectorized', 'nonlinear', 'host_location', 'wide', 'components', 'padded', 'wrong_shape',
                                    'shift_reset', 'lose_reset', 'replace_host', 'shift_device', 'lost_binding', 'lose_stream'))
def test_fe_budget_before_native_allocations(runtime, monkeypatch, fault):  # noqa: F811
  from openpilot.tools.jetson import nexo_n16_candidate_supervisor as supervisor, trt_observation
  from openpilot.tools.jetson.tests.test_fe_bindings import fe_engine

  r = runtime
  verified, attrs = fe_engine()
  native = verified.engine
  trt = r.vendor.trt
  trt.TensorIOMode = attrs.TensorIOMode
  trt.float16 = attrs.float16
  trt.TensorFormat, trt.TensorLocation = attrs.TensorFormat, attrs.TensorLocation
  r.vendor.TRT_TO_NP[attrs.float16] = r.vendor.np.float16
  make_context = trt.Runtime(None).deserialize_cuda_engine(b'').create_execution_context

  def context_factory():
    result = make_context()
    result.get_tensor_strides = verified.context.get_tensor_strides
    result.get_tensor_shape = verified.context.get_tensor_shape
    return result

  native.create_execution_context = context_factory
  trt.Runtime = lambda logger: SimpleNamespace(deserialize_cuda_engine=lambda data: native)
  plan = hashlib.sha256(r.plan.read_bytes()).hexdigest()
  spec = SimpleNamespace(input_shapes={k: b.shape for k, b in verified.inputs.items()}, output_shapes={'outputs': (1, 2576)})
  scratch = verified.inputs['features_buffer'].nbytes
  buffers = 2 * sum(b.nbytes for b in verified.bindings.values()) + scratch
  context = 128 << 20
  floor = supervisor.RUNTIME_FLOOR
  native.device_memory_size_v2 = context
  if fault == 'reset_alloc':
    r.state['failure'] = ('host_alloc', 8)
  if fault == 'negative':
    native.device_memory_size_v2 = -1
  elif fault == 'boolean':
    native.device_memory_size_v2 = True
  elif fault == 'missing':
    del native.device_memory_size_v2
  elif fault == 'duplicate':
    native.get_tensor_name = lambda i: 'img'
  elif fault == 'oversize':
    native.get_tensor_shape = lambda n: (1, 1 << 22)
  elif fault == 'dtype':
    native.get_tensor_dtype = lambda n: 'HALF'
  elif fault == 'direction':
    native.get_tensor_mode = lambda n: 'in'
  elif fault == 'vectorized':
    native.get_tensor_vectorized_dim = lambda n: 1
  elif fault == 'nonlinear':
    native.get_tensor_format = lambda n: 'chw4'
  elif fault == 'host_location':
    native.get_tensor_location = lambda n: 'host'
  elif fault == 'wide':
    native.get_tensor_bytes_per_component = lambda n: 4
  elif fault == 'components':
    native.get_tensor_components_per_element = lambda n: 2
  elif fault == 'padded':
    verified.context.get_tensor_strides = lambda n: (1, 1, 256, 2)
  elif fault == 'wrong_shape':
    verified.context.get_tensor_shape = lambda n: (1, 2)

  def available():
    if 'context' not in r.events:
      return None if fault == 'lost_sample' else floor + buffers + context - int(fault == 'low_context')
    if fault == 'low_buffers' or (fault == 'stream_pressure' and 'stream_create' in r.events):
      return floor + buffers - 1
    if fault == 'late_pressure' and 'malloc' in r.events:
      return floor
    if fault == 'low_reset' and r.events.count('bind') == 7:
      return floor + scratch - 1
    return floor + buffers

  monkeypatch.setattr(supervisor, 'available', available)
  checked = trt_observation.engine_class(r.vendor, fe_spec=spec)
  if fault in ('ok', 'shift_reset', 'lose_reset', 'replace_host', 'shift_device', 'lost_binding', 'lose_stream'):
    engine = checked(r.plan, expected_plan_sha256=plan)
    assert r.events.count('bind') == 7 and r.events.count('host_alloc') == 8
    assert engine.fe_reset_mask.nbytes == scratch == 24576
    assert engine.fe_reset_mask.ctypes.data == engine._fe_reset_ptr
    if fault != 'ok':
      from openpilot.tools.jetson import fe_gelu
      engine.context.get_tensor_address = lambda name: engine.bindings[name].device_ptr
      verify = fe_gelu.binding_guard(engine)
      verify()
      if fault == 'replace_host':
        engine.outputs['outputs'].host_ptr = engine.inputs['img'].host_ptr
      elif fault == 'shift_device':
        engine.inputs['img'].device_ptr += 256
      elif fault == 'lost_binding':
        del engine.inputs['features_buffer'], engine.bindings['features_buffer']
      elif fault == 'lose_stream':
        engine.stream = None
      else:
        engine._fe_reset_ptr = engine._fe_reset_ptr + 2 if fault == 'shift_reset' else None
      with pytest.raises(ValueError, match='reset mask' if fault.endswith('_reset') else 'FE pinned replay'):
        verify()
    engine.close()
    engine.close()
    assert r.events.count('host_free') == 8 and r.events.index('sync') < r.events.index('host_free')
    assert r.events.count('free') == 7 and r.events.count('stream_destroy') == 1
    assert engine.fe_reset_mask is None and not engine.cleanup_errors
  elif fault == 'reset_alloc':
    with pytest.raises(RuntimeError, match='host_alloc'):
      checked(r.plan, expected_plan_sha256=plan)
    assert r.events.count('host_free') == 7 and r.events.count('free') == 7
  else:
    with pytest.raises((MemoryError, ValueError)):
      checked(r.plan, expected_plan_sha256=plan)
    if fault == 'low_reset':
      assert r.events.count('host_alloc') == 7 and r.events.count('host_free') == 7
    elif fault == 'late_pressure':
      assert r.events.count('malloc') == 1 and 'host_alloc' not in r.events
    elif fault == 'stream_pressure':
      assert r.events == ['context', 'stream_create', 'stream_destroy']
    elif fault in ('low_buffers', 'padded', 'wrong_shape'):
      assert r.events == ['context']
    else:
      assert not r.events
  assert not r.live
