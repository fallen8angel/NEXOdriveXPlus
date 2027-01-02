"""Temporary FE plan bytes and lifetime, using the pinned Jetlink class with simulated CUDA."""
import hashlib
import mmap
import os
from pathlib import Path
import subprocess
import sys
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


@pytest.mark.parametrize('fault', ('changed', 'replaced', 'truncated', 'linked', 'lost'))
def test_plan_change_at_memory_checkpoint_never_reaches_deserializer(runtime, fault):  # noqa: F811
  r = runtime
  original = r.plan.read_bytes()

  def observe(step):
    if step != 'plan':
      return
    if fault == 'changed':
      with r.plan.open('r+b') as output:
        output.write(bytes([original[0] ^ 1]))
    elif fault == 'replaced':
      r.plan.rename(r.plan.with_suffix('.saved'))
      r.plan.write_bytes(original)
    elif fault == 'truncated':
      r.plan.write_bytes(b'')
    elif fault == 'linked':
      os.link(r.plan, r.plan.with_suffix('.alias'))
    elif fault == 'lost':
      r.plan.unlink()

  def deserialize(raw):
    # Never read a potentially truncated map, even in this mock.
    pytest.fail('Changed plan reached TensorRT deserialization')

  r.vendor.trt.Runtime = lambda logger: SimpleNamespace(deserialize_cuda_engine=deserialize)
  with pytest.raises((OSError, ValueError)):
    r.checked(r.plan, expected_plan_sha256=hashlib.sha256(original).hexdigest(), on_fe_load=observe)
  assert not r.events and not r.live


@pytest.mark.parametrize('step', ('plan', 'deserialized'))
def test_existing_shared_map_cannot_change_plan_at_load_checkpoint(runtime, step):  # noqa: F811
  r, calls = runtime, []
  data = r.plan.read_bytes()
  native = r.vendor.trt.Runtime(None)

  def deserialize(raw):
    calls.append('deserialize')
    return native.deserialize_cuda_engine(raw)

  r.vendor.trt.Runtime = lambda logger: SimpleNamespace(deserialize_cuda_engine=deserialize)
  with r.plan.open('r+b') as output, mmap.mmap(output.fileno(), 0) as writer:
    writer[0] = data[0]  # Further writes to the dirty page need not update ctime.
    def observe(current):
      if current == step:
        writer[0] ^= 1
    with pytest.raises(ValueError, match='FE plan'):
      r.checked(r.plan, expected_plan_sha256=hashlib.sha256(data).hexdigest(), on_fe_load=observe)
  assert len(calls) == int(step == 'deserialized') and not r.events and not r.live


def test_plan_incomplete_write_rejected_by_fresh_process(tmp_path):
  from openpilot.tools.jetson import trt_observation
  previous, stage = tmp_path / 'previous.plan', tmp_path / 'trial.plan'
  data = b'simulated FE plan'
  previous.write_bytes(data)
  # Stop a disposable writer after only the first bytes have reached the file.
  writer = "import os, sys; f = open(sys.argv[1], 'xb', buffering=0); f.write(b'simulated'); os._exit(41)"
  python = [sys.executable, '-ISB', '-c']
  assert subprocess.run([*python, writer, str(stage)], timeout=10).returncode == 41
  reader = """
import runpy, sys
from types import SimpleNamespace
load = runpy.run_path(sys.argv[1])['_load_fe_plan']
def deserialize(raw):
  print('deserialized')
  return object()
try:
  load(SimpleNamespace(deserialize_cuda_engine=deserialize), sys.argv[2], sys.argv[3])
except ValueError:
  print('rejected')
"""
  for path, status in ((stage, 'rejected'), (previous, 'deserialized')):
    result = subprocess.run([*python, reader, trt_observation.__file__, str(path), hashlib.sha256(data).hexdigest()],
                            capture_output=True, check=True, text=True, timeout=10)
    assert result.stdout.strip() == status
  assert previous.read_bytes() == data and stage.read_bytes() == b'simulated'


@pytest.mark.parametrize('boundary', ['plugins', 'set_device', 'runtime'])
@pytest.mark.parametrize('fault', ['current', 'sampled', 'missing', 'exact'])
def test_fe_reserve_before_runtime_creation(runtime, monkeypatch, boundary, fault):  # noqa: F811
  from openpilot.tools.jetson import engine_experiments, nexo_n16_candidate_supervisor as supervisor, trt_observation
  floor = supervisor.RUNTIME_FLOOR
  r = runtime
  steps = ['plugins', 'set_device', 'runtime', 'plan']
  # With no explicit CUDA device the FE worker enters Runtime directly after plugin initialization.
  device = 0 if boundary == 'set_device' else None
  if device is None:
    steps.remove('set_device')
  samples = engine_experiments._BuildSamples()
  samples.update(samples=1, host_memavailable_min_bytes=3 << 30)

  def available():
    if steps[len(r.events)] == boundary:
      if fault == 'sampled':
        samples.update(samples=2, host_memavailable_min_bytes=floor - 1024)
      elif fault == 'missing':
        return {}
      else:
        return dict(MemAvailable_bytes=floor - 1024 * (fault == 'current'))
    return dict(MemAvailable_bytes=3 << 30)

  def observe(step):
    r.events.append(step)
    raise MemoryError('end of test')

  observe.fe_load_samples = samples
  r.vendor.trt.init_libnvinfer_plugins = lambda *args: r.events.append('plugins') or True
  r.vendor.trt.Runtime = lambda logger: r.events.append('runtime')
  monkeypatch.setattr(engine_experiments, 'fe_host_memory', available)
  checked = trt_observation.engine_class(r.vendor, fe_spec=object())
  with pytest.raises(MemoryError, match='end of test' if fault == 'exact' else '2 GiB'):
    checked(r.plan, device=device, expected_plan_sha256=hashlib.sha256(r.plan.read_bytes()).hexdigest(), on_fe_load=observe)
  assert r.events == (steps if fault == 'exact' else steps[:steps.index(boundary)])
  assert not r.live
  if fault == 'missing':
    assert samples['incomplete'] is True
  else:
    assert samples['host_memavailable_min_bytes'] == floor - 1024 * (fault != 'exact')


@pytest.mark.parametrize('status', [False, None, 1])
def test_fe_failed_plugins_stop_before_runtime(runtime, monkeypatch, status):  # noqa: F811
  from openpilot.tools.jetson import engine_experiments, trt_observation
  r = runtime
  monkeypatch.setattr(engine_experiments, 'fe_host_memory', lambda: dict(MemAvailable_bytes=3 << 30))
  r.vendor.trt.init_libnvinfer_plugins = lambda *args: r.events.append('plugins') or status
  r.vendor.trt.Runtime = lambda logger: pytest.fail('Runtime entered after plugin initialization failed')
  checked = trt_observation.engine_class(r.vendor, fe_spec=object())
  with pytest.raises(RuntimeError, match='plugin initialization failed'):
    checked(r.plan, expected_plan_sha256=hashlib.sha256(r.plan.read_bytes()).hexdigest())
  assert r.events == ['plugins'] and not r.live


@pytest.mark.parametrize('spare', ('unknown', 'floor', 'short', 'exact'))
def test_fe_plan_reserve_before_map_and_hash(runtime, monkeypatch, spare):  # noqa: F811
  from openpilot.tools.jetson import engine_experiments, nexo_n16_candidate_supervisor as supervisor, trt_observation

  r = runtime
  data = b'x' * (mmap.PAGESIZE + 1)
  r.plan.write_bytes(data)
  margin = {'floor': 0, 'short': 2 * mmap.PAGESIZE - 1, 'exact': 2 * mmap.PAGESIZE}
  sample = {} if spare == 'unknown' else dict(MemAvailable_bytes=supervisor.RUNTIME_FLOOR + margin[spare])
  monkeypatch.setattr(engine_experiments, 'fe_host_memory', lambda: sample)

  def mapped(*args, **kwargs):
    r.events.append('map')
    return mmap.mmap(*args, **kwargs)

  monkeypatch.setattr(trt_observation, 'mmap', SimpleNamespace(mmap=mapped, ACCESS_READ=mmap.ACCESS_READ, PAGESIZE=mmap.PAGESIZE))
  def observe(step):
    r.events.append(step)
    raise MemoryError('stop after digest')

  checked = trt_observation.engine_class(r.vendor, fe_spec=object())
  with pytest.raises(MemoryError, match='stop after digest' if spare == 'exact' else '2 GiB'):
    checked(r.plan, expected_plan_sha256=hashlib.sha256(data).hexdigest(), on_fe_load=observe)
  assert r.events == (['map', 'plan'] if spare == 'exact' else [])
  assert not r.live


@pytest.mark.parametrize('fault', ('short', 'missing', 'exact', 'recovered'))
def test_pending_allocation_uses_ram_after_inflight_sample(monkeypatch, fault):
  from openpilot.tools.jetson import engine_experiments, nexo_n16_candidate_supervisor as supervisor, trt_observation

  floor, context = supervisor.RUNTIME_FLOOR, 128 << 20
  samples = engine_experiments._BuildSamples()
  samples.update(samples=1, host_memavailable_min_bytes=3 << 30)
  available = 3 << 30

  class InflightSample:
    # Finish the periodic read precisely when the allocator waits on it.
    def acquire(self, timeout):
      nonlocal available
      samples.update(samples=2, host_memavailable_min_bytes=floor + context - 1024)
      available = {'short': floor + context - 1024, 'missing': None,
                   'exact': floor + context, 'recovered': 3 << 30}[fault]
      return True

    def release(self):
      pass

  samples.read_lock = InflightSample()
  monkeypatch.setattr(engine_experiments, 'fe_host_memory', lambda: dict(MemAvailable_bytes=available))
  if fault in ('short', 'missing'):
    with pytest.raises(MemoryError, match='2 GiB'):
      trt_observation._reserve_fe_load(context, samples)
  else:
    trt_observation._reserve_fe_load(context, samples)
  assert samples['samples'] == 2 and samples['host_memavailable_min_bytes'] == floor + context - 1024
  assert samples.get('incomplete', False) is (fault == 'missing')


@pytest.mark.parametrize('boundary', (2, 3), ids=['before_deserialize', 'before_unmap'])
@pytest.mark.parametrize('fault', ('sampled', 'lost', 'current', 'exact', 'timeout', 'replaced'))
def test_reserve_after_last_plan_hash(runtime, monkeypatch, fault, boundary):  # noqa: F811
  from openpilot.tools.jetson import engine_experiments, nexo_n16_candidate_supervisor as supervisor, trt_observation
  floor = supervisor.RUNTIME_FLOOR
  expected = hashlib.sha256(runtime.plan.read_bytes()).hexdigest()
  events, maps = runtime.events, []
  before = ['hash', 'plan', 'hash']
  after = before + ['deserialize', 'deserialized', 'hash']
  stop = before if boundary == 2 else after
  samples = engine_experiments._BuildSamples()
  samples.update(samples=1, host_memavailable_min_bytes=3 << 30)

  def read():
    if events.count('hash') == boundary and not maps[-1].closed:
      return dict(MemAvailable_bytes=floor - 1024 * (fault == 'current'))
    return dict(MemAvailable_bytes=3 << 30)

  def digest(view):
    events.append('hash')
    maps.append(view)
    if events.count('hash') == boundary:
      samples.update(samples=2, incomplete=fault == 'lost', host_memavailable_min_bytes=floor - 1024 * (fault == 'sampled'))
    return hashlib.sha256(view)

  def observe(step):
    events.append(step)

  def deserialize(view):
    events.append('deserialize')
    return object()

  def budget():
    if events.count('hash') == boundary:
      if fault == 'timeout':
        raise TimeoutError('expired during plan hash')
      if fault == 'replaced':
        # A wait on the sampler can overlap a byte-identical replacement.
        old = runtime.plan.rename(runtime.plan.with_suffix('.old'))
        runtime.plan.write_bytes(old.read_bytes())

  observe.fe_load_samples = samples
  observe.check_budget = budget
  monkeypatch.setattr(engine_experiments, 'fe_host_memory', read)
  monkeypatch.setattr(trt_observation, 'hashlib', SimpleNamespace(sha256=digest))
  native = SimpleNamespace(deserialize_cuda_engine=deserialize)
  if fault == 'exact':
    trt_observation._load_fe_plan(native, runtime.plan, expected, observe, reserve_map=True)
    assert events == after
  elif fault == 'replaced':
    with pytest.raises(ValueError, match='metadata changed'):
      trt_observation._load_fe_plan(native, runtime.plan, expected, observe, reserve_map=True)
    assert events == stop
  elif fault == 'timeout':
    with pytest.raises(TimeoutError, match='plan hash'):
      trt_observation._load_fe_plan(native, runtime.plan, expected, observe, reserve_map=True)
    assert events == stop
  else:
    with pytest.raises(MemoryError, match='2 GiB'):
      trt_observation._load_fe_plan(native, runtime.plan, expected, observe, reserve_map=True)
    assert events == stop
    if fault == 'current':
      # The diagnostic survives recovery but does not supply either of
      # the two required sampler reads.
      assert samples['samples'] == 2 and samples['host_memavailable_min_bytes'] == floor - 1024
  assert all(m.closed for m in maps) and not runtime.live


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


@pytest.mark.parametrize('fault', ('ok', 'timeout_bind', 'timeout_mask', 'low_context', 'low_buffers', 'stream_pressure', 'lost_sample', 'negative', 'missing',
                                    *(f'interrupted_{stage}_{when}_{issue}' for stage in ('stream', 'device', 'host', 'mask')
                                      for when in ('before', 'after') for issue in ('oom', 'cancel', 'exit')),
                                    *(f'allocated_{kind}_{count}_{issue}' for kind, count in (
                                      ('malloc', 1), ('malloc', 7), ('host', 1), ('host', 7), ('host', 8))
                                      for issue in ('low', 'short', 'missing', 'timeout', 'exact')),
                                    'aux_missing', 'aux_active', 'aux_negative', 'aux_boolean', 'aux_float',
                                    'boolean', 'duplicate', 'oversize', 'dtype', 'direction', 'late_pressure', 'low_reset', 'low_output', 'reset_alloc',
                                    'sampled_layout', 'sampled_stream', 'sampled_device', 'sampled_host', 'sampled_mask', 'sampled_lost', 'sampled_exact',
                                    'stream_null', 'stream_default', 'stream_legacy', 'stream_thread', 'stream_negative',
                                    'stream_overflow', 'stream_float', 'stream_text', 'stream_wrapped', 'stream_wrapped_default', 'stream_abort',
                                    'context_units', 'stream_duplicate', 'pinned_units', 'mask_duplicate',
                                    'alias_device', 'alias_host', 'alias_mask', 'interior_mask', 'null_host', 'float_host',
                                    'host_on_device', 'device_on_host', 'mask_on_device', 'bind_none', 'bind_zero', 'bind_one',
                                    'address_shift', 'address_lost', 'address_float', 'address_output',
                                    'vectorized', 'nonlinear', 'host_location', 'wide', 'components', 'padded', 'wrong_shape',
                                    'count_float', 'shape_bool', 'shape_float', 'output_shape_float',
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
    register = result.set_tensor_address
    addresses = {}
    def bind(name, address):
      ok = register(name, address)
      if fault == 'address_shift' or (fault == 'address_output' and name == 'outputs'):
        address += 256
      elif fault == 'address_lost':
        address = None
      elif fault == 'address_float':
        address = float(address)
      addresses[name] = address
      return ok
    result.set_tensor_address = bind
    result.get_tensor_address = addresses.__getitem__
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
  if fault != 'aux_missing':
    native.num_aux_streams = {'aux_active': 1, 'aux_negative': -1, 'aux_boolean': False, 'aux_float': 0.}.get(fault, 0)
  invalid_streams = {'stream_null': None, 'stream_default': 0, 'stream_legacy': 1, 'stream_thread': 2,
                     'stream_negative': -1, 'stream_overflow': 1 << 64, 'stream_float': 7.0, 'stream_text': '7'}
  if fault in invalid_streams or fault in ('stream_wrapped', 'stream_wrapped_default', 'stream_abort'):
    class Stream:
      def __int__(self):
        if fault == 'stream_abort':
          raise KeyboardInterrupt
        return 0 if fault == 'stream_wrapped_default' else 7

    token = invalid_streams.get(fault, Stream())
    def create_stream():
      r.events.append('stream_create')
      if fault in ('stream_wrapped', 'stream_abort'):
        r.live['stream'] = token
      return token
    monkeypatch.setattr(r.vendor.cudart, 'stream_create', create_stream)
  if fault.startswith('bind_'):
    r.state['address_ok'] = {'bind_none': None, 'bind_zero': 0, 'bind_one': 1}[fault]
  if fault == 'reset_alloc':
    r.state['failure'] = ('host_alloc', 8)
  invalid_buffers = {'alias_device': ('malloc', 2), 'alias_host': ('host_alloc', 2), 'alias_mask': ('host_alloc', 8),
                     'interior_mask': ('host_alloc', 8), 'null_host': ('host_alloc', 1), 'float_host': ('host_alloc', 1),
                     'host_on_device': ('host_alloc', 1), 'device_on_host': ('malloc', 2), 'mask_on_device': ('host_alloc', 8)}
  if fault in invalid_buffers:
    kind, when = invalid_buffers[fault]
    allocate = getattr(r.vendor.cudart, kind)
    def invalid_address(size):
      if r.events.count(kind) + 1 != when:
        return allocate(size)
      # Do not construct a ctypes view of a bogus address even on regression.
      monkeypatch.setattr(r.vendor, '_np_from_ptr', lambda *args: pytest.fail('Unvalidated pointer reached raw host view'))
      if fault == 'float_host':
        return 1.5
      if fault == 'null_host':
        return 0
      owner = {'host_on_device': 'malloc', 'device_on_host': 'host_alloc', 'mask_on_device': 'malloc'}.get(fault, kind)
      offset = 2 if fault in ('interior_mask', 'mask_on_device') else 0
      return next(ptr for ptr, obj in r.live.items() if ptr != 'stream' and obj[0] == owner) + offset
    monkeypatch.setattr(r.vendor.cudart, kind, invalid_address)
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
  elif fault == 'count_float':
    native.num_io_tensors = 7.0
  elif fault in ('shape_bool', 'shape_float', 'output_shape_float'):
    # Python equality alone accepts True for a batch of one and 2576.0 for an output width.
    target = 'outputs' if fault == 'output_shape_float' else 'img'
    shape = verified.context.get_tensor_shape
    changed = list(shape(target))
    if fault == 'shape_bool':
      changed[0] = True
    else:
      changed[-1] = float(changed[-1])
    verified.context.get_tensor_shape = lambda n: changed if n == target else shape(n)

  def available():
    if 'context' not in r.events:
      return None if fault == 'lost_sample' else floor + buffers + context - int(fault == 'low_context')
    if fault == 'low_buffers' or (fault == 'stream_pressure' and 'stream_create' in r.events):
      return floor + buffers - 1
    if fault == 'late_pressure' and 'malloc' in r.events:
      return floor
    if fault == 'low_output' and r.events.count('bind') == 7:
      return floor + scratch + verified.outputs['outputs'].nbytes - 1
    if fault == 'low_reset' and r.events.count('host_alloc') == 7:
      return floor + scratch - 1
    return floor + buffers

  if fault in ('context_units', 'stream_duplicate', 'pinned_units', 'mask_duplicate'):
    read = Path.read_text
    def probe(path, *args, **kwargs):
      if str(path) != '/proc/meminfo':
        return read(path, *args, **kwargs)
      sample = 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB'
      if fault == 'context_units' or (fault == 'pinned_units' and 'malloc' in r.events):
        return sample.removesuffix('kB') + 'bytes'
      if ((fault == 'stream_duplicate' and 'stream_create' in r.events)
          or (fault == 'mask_duplicate' and r.events.count('host_alloc') == 7)):
        return 'MemAvailable: 1024 kB\n' + sample
      return sample
    monkeypatch.setattr(Path, 'read_text', probe)
  else:
    monkeypatch.setattr('openpilot.tools.jetson.engine_experiments._host_memory',
                        lambda: dict(MemTotal_bytes=8 << 30, MemAvailable_bytes=available()))
  checked = trt_observation.engine_class(r.vendor, fe_spec=spec)
  if fault.startswith('interrupted_'):
    _, stage, when, issue = fault.split('_')
    kind, release, occurrence = {'stream': ('stream_create', 'stream_destroy', 1), 'device': ('malloc', 'free', 7),
                                 'host': ('host_alloc', 'host_free', 7), 'mask': ('host_alloc', 'host_free', 8)}[stage]
    error = {'oom': MemoryError, 'cancel': KeyboardInterrupt, 'exit': SystemExit}[issue]('interrupted allocation')
    allocate = getattr(r.vendor.cudart, kind)
    orphaned, errors = [], []

    def interrupted(*args):
      if r.events.count(kind) + 1 != occurrence:
        return allocate(*args)
      if when == 'after':
        orphaned.append(allocate(*args))  # Only the fake runtime knows the unreturned handle.
      raise error

    def observe(step):
      r.events.append(step)

    observe.report_cleanup = errors.extend
    monkeypatch.setattr(r.vendor.cudart, kind, interrupted)
    with pytest.raises(type(error)) as caught:
      checked(r.plan, expected_plan_sha256=plan, on_fe_load=observe)
    assert caught.value is error
    assert r.events.count(release) == occurrence - 1 and len(r.live) == len(orphaned)
    if orphaned:
      getattr(r.vendor.cudart, release)(orphaned[0])
    assert not r.live
    assert errors == [f'FE CUDA allocation unconfirmed: {type(error).__name__}']
  elif fault.startswith('allocated_'):
    # Simulate a dip that is already gone after registration or host view
    # creation. The last host allocation is the independent FE audit mask.
    import ctypes
    from openpilot.tools.jetson import engine_experiments
    _, kind, index, issue = fault.split('_')
    occurrence = int(index)
    event = 'malloc' if kind == 'malloc' else 'host_alloc'
    original_view = r.vendor._np_from_ptr
    def view(*args):
      r.events.append('view')
      return original_view(*args)
    monkeypatch.setattr(r.vendor, '_np_from_ptr', view)
    def at_boundary():
      return r.events[-1:] == [event] and r.events.count(event) == occurrence
    def free():
      if not at_boundary():
        return dict(MemAvailable_bytes=3 << 30)
      pending = buffers - sum(ctypes.sizeof(item[1]) for key, item in r.live.items() if key != 'stream')
      if issue == 'missing':
        return {}
      return dict(MemAvailable_bytes=floor - 1024 if issue == 'low' else floor + pending - int(issue == 'short'))
    monkeypatch.setattr(engine_experiments, 'fe_host_memory', free)
    def observe(step):
      r.events.append(step)
    def budget():
      if issue == 'timeout' and r.events.count(event) >= occurrence:
        raise TimeoutError('insufficient replay budget')
    observe.check_budget = budget
    if issue == 'exact':
      checked(r.plan, expected_plan_sha256=plan, on_fe_load=observe).close()
      assert r.events.count('bind') == 7 and r.events.count('view') == 8
    else:
      with pytest.raises(TimeoutError if issue == 'timeout' else MemoryError):
        checked(r.plan, expected_plan_sha256=plan, on_fe_load=observe).close()
      assert r.events.count(event) == occurrence
      assert r.events.count('bind' if kind == 'malloc' else 'view') == occurrence - 1
    assert r.events.count('malloc') == r.events.count('free')
    assert r.events.count('host_alloc') == r.events.count('host_free')
    assert r.events.count('stream_create') == r.events.count('stream_destroy') == 1
  elif fault in ('timeout_bind', 'timeout_mask'):
    def observe(step):
      r.events.append(step)
    def budget():
      if (r.events.count('bind') == 1 if fault == 'timeout_bind' else r.events.count('host_alloc') == 7):
        raise TimeoutError('insufficient replay budget')
    observe.check_budget = budget
    with pytest.raises(TimeoutError, match='replay budget'):
      checked(r.plan, expected_plan_sha256=plan, on_fe_load=observe)
    devices, hosts = (1, 0) if fault == 'timeout_bind' else (7, 7)
    assert r.events.count('malloc') == r.events.count('free') == devices
    assert r.events.count('host_alloc') == r.events.count('host_free') == hosts
    assert r.events.count('stream_create') == r.events.count('stream_destroy') == 1
  elif fault.startswith('sampled_'):
    # Synchronous reads have recovered. Only the separate sampler saw pressure.
    from openpilot.tools.jetson.engine_experiments import _BuildSamples
    samples = _BuildSamples()
    samples.update(samples=1, host_memavailable_min_bytes=3 << 30)
    def observe(step):
      if step == 'context':
        samples.update(samples=2, host_memavailable_min_bytes=floor)
    observe.fe_load_samples = samples
    where, occurrence = {'sampled_layout': ('get_tensor_strides', 7),
                         'sampled_stream': ('stream_create', 1), 'sampled_device': ('malloc', 1),
                         'sampled_host': ('host_alloc', 1), 'sampled_mask': ('host_alloc', 7),
                         'sampled_lost': ('malloc', 1), 'sampled_exact': ('host_alloc', 7)}[fault]
    owner = verified.context if fault == 'sampled_layout' else r.vendor.cudart
    original = getattr(owner, where)
    calls = 0
    def inject(*args):
      nonlocal calls
      value = original(*args)
      calls += 1
      if calls == occurrence:
        if fault == 'sampled_lost':
          samples['incomplete'] = True
        elif fault != 'sampled_exact':
          samples.update(samples=3, host_memavailable_min_bytes=floor - 1024)
      return value
    monkeypatch.setattr(owner, where, inject)
    if fault == 'sampled_exact':
      engine = checked(r.plan, expected_plan_sha256=plan, on_fe_load=observe)
      engine.close()
      assert r.events.count('host_alloc') == 8 and r.events.count('malloc') == 7
    else:
      with pytest.raises(MemoryError, match='2 GiB'):
        checked(r.plan, expected_plan_sha256=plan, on_fe_load=observe)
      expected = {'get_tensor_strides': (0, 0), 'stream_create': (0, 0), 'malloc': (1, 0), 'host_alloc': (occurrence, occurrence)}[where]
      assert (r.events.count('malloc'), r.events.count('host_alloc')) == expected
    assert r.events.count('malloc') == r.events.count('free')
    assert r.events.count('host_alloc') == r.events.count('host_free')
    assert r.events.count('stream_create') == r.events.count('stream_destroy') == int(fault != 'sampled_layout')
  elif fault == 'stream_abort':
    with pytest.raises(KeyboardInterrupt):
      checked(r.plan, expected_plan_sha256=plan)
    assert r.events == ['context', 'stream_create', 'stream_destroy']
  elif fault in invalid_streams or fault == 'stream_wrapped_default':
    with pytest.raises(ValueError, match='FE CUDA stream'):
      checked(r.plan, expected_plan_sha256=plan)
    assert r.events == ['context', 'stream_create']
  elif fault in ('ok', 'stream_wrapped', 'shift_reset', 'lose_reset', 'replace_host', 'shift_device', 'lost_binding', 'lose_stream'):
    engine = checked(r.plan, expected_plan_sha256=plan)
    assert r.events.count('bind') == 7 and r.events.count('host_alloc') == 8
    assert engine.fe_reset_mask.nbytes == scratch == 24576
    assert engine.fe_reset_mask.ctypes.data == engine._fe_reset_ptr
    if fault == 'stream_wrapped':
      assert engine.stream is token
    elif fault != 'ok':
      from openpilot.tools.jetson import fe_gelu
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
  elif fault.startswith('aux_'):
    with pytest.raises(ValueError, match='auxiliary stream'):
      checked(r.plan, expected_plan_sha256=plan)
    assert not r.events  # No context, stream or CUDA allocation.
  elif fault.startswith(('bind_', 'address_')):
    with pytest.raises(RuntimeError, match='failed to bind'):
      checked(r.plan, expected_plan_sha256=plan)
    attempted = 7 if fault == 'address_output' else 1
    assert r.events.count('bind') == attempted
    assert r.events.count('host_alloc') == r.events.count('host_free') == attempted - 1
    assert r.events.count('malloc') == r.events.count('free') == attempted
    assert r.events.count('stream_destroy') == 1
  elif fault == 'reset_alloc':
    with pytest.raises(RuntimeError, match='host_alloc'):
      checked(r.plan, expected_plan_sha256=plan)
    assert r.events.count('host_free') == 7 and r.events.count('free') == 7
  elif fault in invalid_buffers:
    with pytest.raises(ValueError, match='FE allocation'):
      checked(r.plan, expected_plan_sha256=plan)
    assert r.events.count(kind) == when - 1
    assert r.events.count('malloc') == r.events.count('free')
    assert r.events.count('host_alloc') == r.events.count('host_free')
    assert r.events.count('stream_destroy') == 1
  else:
    with pytest.raises((MemoryError, ValueError)):
      checked(r.plan, expected_plan_sha256=plan)
    if fault in ('low_reset', 'mask_duplicate'):
      assert r.events.count('host_alloc') == 7 and r.events.count('host_free') == 7
    elif fault == 'low_output':
      assert r.events.count('host_alloc') == r.events.count('host_free') == 6
      assert r.events.count('malloc') == r.events.count('free') == 7
    elif fault in ('late_pressure', 'pinned_units'):
      assert r.events.count('malloc') == 1 and 'host_alloc' not in r.events
    elif fault in ('stream_pressure', 'stream_duplicate'):
      assert r.events == ['context', 'stream_create', 'stream_destroy']
    elif fault in ('low_buffers', 'padded', 'wrong_shape', 'shape_bool', 'shape_float', 'output_shape_float'):
      assert r.events == ['context']
    else:
      assert not r.events
  assert not r.live
