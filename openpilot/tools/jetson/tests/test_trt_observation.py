"""Real pinned engine with fake CUDA allocations, never a GPU success claim."""
import ctypes
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.jetson import trt_observation as recovery


@pytest.fixture
def runtime(monkeypatch, tmp_path):
  path = Path(os.environ['CARROT_JETSON']) / 'third_party/jetlink/jetlink/server/backends/trt/engine.py'
  events, live, counts = [], {}, {}
  state = {'failure': None, 'execute': True, 'capturing': False, 'address_ok': True, 'shape': (1, 2)}
  def event(name):
    events.append(name)
    counts[name] = counts.get(name, 0) + 1
    if state['failure'] == (name, counts[name]):
      raise RuntimeError('injected ' + name)
  class Cuda:
    def set_device(self, device):
      event('set_device')
    def stream_create(self):
      event('stream_create')
      live['stream'] = 7
      return 7
    def stream_destroy(self, stream):
      event('stream_destroy')
      assert live.pop('stream') == stream
    def allocate(self, size, kind):
      event(kind)
      buffer = ctypes.create_string_buffer(size)
      address = ctypes.addressof(buffer)
      live[address] = kind, buffer
      return address
    def malloc(self, size):
      return self.allocate(size, 'malloc')
    def host_alloc(self, size):
      return self.allocate(size, 'host_alloc')
    def free(self, address):
      event('free')
      assert live.pop(address)[0] == 'malloc'
    def host_free(self, address):
      event('host_free')
      assert live.pop(address)[0] == 'host_alloc'
    def memcpy_h2d_async(self, dst, src, size, stream):
      event('h2d')
      ctypes.memmove(dst, src, size)
    def memcpy_d2h_async(self, dst, src, size, stream):
      event('d2h')
      ctypes.memmove(dst, src, size)
    def stream_sync(self, stream):
      event('sync')
      assert live['stream'] == stream
    def stream_begin_capture(self, stream):
      event('begin')
      state['capturing'] = True
    def stream_end_capture(self, stream):
      state['capturing'] = False
      event('end')
      live['graph'] = 8
      return 8
    def graph_instantiate(self, graph):
      event('instantiate')
      live['exec'] = 9
      return 9
    def graph_destroy(self, graph):
      event('graph_destroy')
      live.pop('graph')
    def graph_exec_destroy(self, graph):
      event('exec_destroy')
      assert live.pop('exec') == graph
  cuda = Cuda()
  addresses = {}
  class Context:
    def set_tensor_address(self, name, address):
      event('bind')
      addresses[name] = address
      return state['address_ok']
    def execute_async_v3(self, stream):
      event('execute')
      if state['execute']:
        ctypes.memmove(addresses['outputs'], addresses['img'], 4)
      return state['execute']
  class Engine:
    num_io_tensors = 2
    def create_execution_context(self):
      event('context')
      return Context()
    def get_tensor_name(self, index):
      return ('img', 'outputs')[index]
    def get_tensor_shape(self, name):
      return state['shape']
    def get_tensor_dtype(self, name):
      return 'HALF'
    def get_tensor_mode(self, name):
      return 'INPUT' if name == 'img' else 'OUTPUT'
  class Logger:
    WARNING = 2
    def __init__(self, severity):
      pass
  trt = SimpleNamespace(__version__='10.3.0', Logger=Logger, TensorIOMode=SimpleNamespace(INPUT='INPUT'),
    DataType=SimpleNamespace(**{name: name for name in ('FLOAT', 'HALF', 'INT8', 'INT32', 'INT64', 'BOOL', 'UINT8')}),
    Runtime=lambda logger: SimpleNamespace(deserialize_cuda_engine=lambda raw: Engine()))
  monkeypatch.setitem(sys.modules, 'tensorrt', trt)
  # Import the actual engine while keeping the fake CUDA binding process local.
  package = SimpleNamespace(cudart=cuda)
  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt', package)
  spec = importlib.util.spec_from_file_location('nexo_observation_vendor', path)
  vendor = importlib.util.module_from_spec(spec)
  monkeypatch.setitem(sys.modules, spec.name, vendor)
  spec.loader.exec_module(vendor)
  package.engine = vendor
  plan = tmp_path / 'test.plan'
  plan.write_bytes(b'simulated engine bytes')
  checked = recovery.engine_class(vendor)
  return SimpleNamespace(vendor=vendor, checked=checked, state=state, events=events, live=live, plan=plan)


@pytest.mark.parametrize('failure', [('stream_create', 1), ('malloc', 1), ('host_alloc', 1),
  ('malloc', 2), ('host_alloc', 2), ('bind', 1), ('bind', 2)])
def test_partial_initialization_releases_every_acquired_resource(runtime, failure):
  r = runtime
  r.state['failure'] = failure
  with pytest.raises(RuntimeError, match='injected ' + failure[0]):
    r.checked(r.plan)
  assert r.live == {}


def test_failed_binding_is_rejected_and_fully_recovered(runtime):
  runtime.state['address_ok'] = False
  with pytest.raises(RuntimeError, match='failed to bind'):
    runtime.checked(runtime.plan)
  assert runtime.live == {}


@pytest.mark.parametrize('stage', ['begin', 'execute', 'end', 'instantiate'])
def test_failed_capture_ends_capture_and_can_run_plain_inference(runtime, stage):
  r = runtime
  engine = r.checked(r.plan)
  r.state['failure'] = (stage, 1)
  assert engine.capture_graph() is False
  assert r.state['capturing'] is False and engine.graph_exec is None
  assert 'graph' not in r.live and 'exec' not in r.live
  r.state['failure'] = None
  engine.host_input('img')[:] = [[1.5, -2.]]
  np.testing.assert_array_equal(engine.run()['outputs'], [[1.5, -2.]])
  engine.close()
  assert r.live == {}


def test_normal_run_inherits_pinned_execution_and_close_is_ordered_and_idempotent(runtime):
  r = runtime
  engine = r.checked(r.plan)
  assert r.checked.run is r.vendor.TrtEngine.run
  assert r.checked._enqueue is r.vendor.TrtEngine._enqueue
  engine.host_input('img')[:] = [[3., 4.]]
  np.testing.assert_array_equal(engine.run()['outputs'], [[3., 4.]])
  assert engine.capture_graph()
  engine.close()
  assert r.events.index('exec_destroy') < r.events.index('free')
  assert r.live == {}
  events = list(r.events)
  engine.close()
  assert r.events == events
  recovery.verify_cleanup(engine)



def test_uncaptured_probe_bypasses_cuda_graph_without_touching_engine_identity(runtime):
  r = runtime
  engine = r.checked(r.plan)
  engine.host_input('img')[:] = [[1.25, -2.5]]
  np.testing.assert_array_equal(engine.run_without_graph()['outputs'], [[1.25, -2.5]])
  assert 'begin' not in r.events and engine.graph_exec is None
  assert engine.capture_graph() is True
  graph_exec = engine.graph_exec
  engine.host_input('img')[:] = [[3.25, 4.5]]
  np.testing.assert_array_equal(engine.run_without_graph()['outputs'], [[3.25, 4.5]])
  assert engine.graph_exec == graph_exec
  engine.close()
  recovery.verify_cleanup(engine)
  assert r.live == {}


@pytest.mark.parametrize('corruption', ['stream', 'graph_exec', 'both_lost'])
def test_release_original_stream_and_graph_after_failed_binding_audit(runtime, corruption):
  engine = runtime.checked(runtime.plan)
  assert engine.capture_graph()
  if corruption == 'both_lost':
    engine.stream = engine.graph_exec = None
  else:
    setattr(engine, corruption, 123)
  engine.close()
  engine.close()
  recovery.verify_cleanup(engine)
  assert runtime.events.count('sync') == runtime.events.count('exec_destroy') == runtime.events.count('stream_destroy') == 1
  assert runtime.events.index('sync') < runtime.events.index('exec_destroy') < runtime.events.index('free')
  assert not runtime.live


def test_one_release_failure_does_not_skip_other_resources(runtime, caplog):
  r = runtime
  engine = r.checked(r.plan)
  r.state['failure'] = ('free', 1)
  engine.close()
  assert len(r.live) == 1 and next(iter(r.live.values()))[0] == 'malloc'
  assert r.events.count('host_free') == 2 and 'stream_destroy' in r.events
  assert 'CUDA cleanup failed' in caplog.text
  with pytest.raises(RuntimeError, match='CUDA resource cleanup failed'):
    recovery.verify_cleanup(engine)


def test_unknown_engine_bytes_are_rejected_before_cuda(runtime, tmp_path, monkeypatch):
  path = tmp_path / 'other.py'
  path.write_text('different engine')
  monkeypatch.setattr(runtime.vendor, '__file__', str(path))
  with pytest.raises(ValueError, match='pinned Carrot'):
    recovery.engine_class(runtime.vendor)
  assert not runtime.events


def test_unknown_tensorrt_version_is_rejected_before_cuda(runtime, monkeypatch):
  monkeypatch.setattr(runtime.vendor.trt, '__version__', '10.4.0')
  with pytest.raises(ValueError, match='TensorRT 10.3.0'):
    recovery.engine_class(runtime.vendor)
  assert not runtime.events


def test_backport_is_limited_to_validation_backend_load(runtime):
  original_engine = runtime.vendor.TrtEngine
  class Base:
    device = 0
    def build(self, *args, **kwargs):
      return 'original builder'
    def tag(self):
      return 'original cache identity'
  checked = recovery.backend_class(Base)
  assert checked.build is Base.build and checked.tag is Base.tag
  engine = checked().load(runtime.plan)
  assert engine.safety_profile == recovery.PROFILE
  assert runtime.vendor.TrtEngine is original_engine
  engine.close()
  assert not runtime.live


@pytest.mark.parametrize('stage', ('graph', 'exec'))
@pytest.mark.parametrize('bad', (None, 0, -1, 1 << 64, True, 3.5, '8', np.bool_(True)))
def test_fe_warm_rejects_invalid_graph_handles(runtime, stage, bad):
  r = runtime
  cuda = r.vendor.cudart
  cuda.check = lambda status: None
  cuda._rt = SimpleNamespace(cudaGraphDestroy=cuda.graph_destroy, cudaGraphExecDestroy=cuda.graph_exec_destroy)
  cuda.graph_launch = lambda graph, stream: r.events.append('launch')
  end_capture, instantiate = cuda.stream_end_capture, cuda.graph_instantiate
  if stage == 'graph':
    def end(stream):
      r.state['capturing'] = False
      return bad
    cuda.stream_end_capture = end
  else:
    cuda.graph_instantiate = lambda graph: bad
  engine = recovery.engine_class(r.vendor, checked_graph_release=True)(r.plan)
  try:
    with pytest.raises(ValueError, match='FE CUDA graph'):
      engine.warm()
    assert engine.graph_exec is None and not r.state['capturing']
    cuda.stream_end_capture, cuda.graph_instantiate = end_capture, instantiate
    with pytest.raises(RuntimeError, match='fresh engine'):
      engine.capture_graph()
    assert r.events.count('begin') == 1
  finally:
    engine.close()
  recovery.verify_cleanup(engine)
  assert 'instantiate' not in r.events and 'launch' not in r.events and 'exec_destroy' not in r.events
  assert r.events.count('graph_destroy') == int(stage == 'exec')
  assert not r.live


@pytest.mark.parametrize('cancelled', (False, True))
def test_fe_interrupted_capture_records_failed_end_before_benchmark(runtime, cancelled):
  r = runtime
  cuda = r.vendor.cudart
  cuda.check = lambda status: None
  cuda._rt = SimpleNamespace(cudaGraphDestroy=cuda.graph_destroy, cudaGraphExecDestroy=cuda.graph_exec_destroy)
  engine = recovery.engine_class(r.vendor, checked_graph_release=True)(r.plan)
  execute = engine.context.execute_async_v3

  def interrupted(stream):
    if r.state['capturing']:
      if cancelled:
        raise KeyboardInterrupt
      raise RuntimeError('capture enqueue failed')
    return execute(stream)

  engine.context.execute_async_v3 = interrupted
  r.state['failure'] = ('end', 1)
  try:
    if cancelled:
      with pytest.raises(KeyboardInterrupt):
        engine.warm()
    else:
      assert engine.warm() == 'cuda graph unavailable, enqueueing per frame'
    with pytest.raises(RuntimeError, match='stream_end_capture'):
      recovery.verify_cleanup(engine)
  finally:
    engine.close()
  with pytest.raises(RuntimeError, match='stream_end_capture'):
    recovery.verify_cleanup(engine)
  assert r.events.count('end') == 1 and 'instantiate' not in r.events
  assert not r.live and not r.state['capturing']


def test_fe_interrupted_capture_never_destroys_wrapped_null(runtime):
  class NullGraph:
    def __int__(self):
      return 0

  cuda = runtime.vendor.cudart
  cuda.check = lambda status: None
  cuda._rt = SimpleNamespace(cudaGraphDestroy=cuda.graph_destroy, cudaGraphExecDestroy=cuda.graph_exec_destroy)
  def end(stream):
    runtime.state['capturing'] = False
    return NullGraph()
  cuda.stream_end_capture = end
  runtime.state['failure'] = ('execute', 1)
  engine = recovery.engine_class(runtime.vendor, checked_graph_release=True)(runtime.plan)
  try:
    assert not engine.capture_graph()
  finally:
    engine.close()
  with pytest.raises(RuntimeError, match='Invalid FE CUDA graph after interrupted capture'):
    recovery.verify_cleanup(engine)
  assert 'graph_destroy' not in runtime.events and not runtime.live and not runtime.state['capturing']


@pytest.mark.parametrize('failure', ['none', 'begin', 'execute', 'end', 'instantiate'])
def test_fe_graph_capture_uses_cuda_python_thread_local_enum(runtime, failure):
  """The 12.9 binding reads mode.value before it even calls CUDA."""
  from enum import Enum

  class Mode(Enum):
    cudaStreamCaptureModeThreadLocal = 1

  r = runtime
  cuda = r.vendor.cudart
  begin = cuda.stream_begin_capture
  calls = []

  def capture(stream, mode):
    calls.append((stream, mode))
    assert mode.value == 1
    if failure == 'begin':
      return (4,)
    begin(stream)
    return (0,)

  def check(status):
    if status != (0,):
      raise RuntimeError('simulated CUDA failure')

  cuda.check = check
  cuda._rt = SimpleNamespace(cudaStreamCaptureMode=Mode, cudaStreamBeginCapture=capture,
                             cudaGraphDestroy=lambda graph: (cuda.graph_destroy(graph) or 0,),
                             cudaGraphExecDestroy=lambda graph: (cuda.graph_exec_destroy(graph) or 0,))
  cuda.stream_begin_capture = lambda stream: check(capture(stream, 1))  # Pinned wrapper.
  engine = recovery.engine_class(r.vendor, checked_graph_release=True)(r.plan)
  if failure not in ('none', 'begin'):
    r.state['failure'] = (failure, 1)
  captured = engine.capture_graph()
  assert calls == [(engine.stream, Mode.cudaStreamCaptureModeThreadLocal)]
  assert captured is (failure == 'none') and (engine.graph_exec is not None) is captured
  assert not r.state['capturing'] and r.events.count('end') == int(failure != 'begin')
  if not captured:
    r.state['failure'] = None
    engine.host_input('img')[:] = [[2., -3.]]
    np.testing.assert_array_equal(engine.run()['outputs'], [[2., -3.]])
  engine.close()
  recovery.verify_cleanup(engine)
  assert not r.live


@pytest.mark.parametrize('failure', ['none', 'sync', 'exec_destroy', 'host_free'])
def test_retained_wrapper_releases_native_owners_after_stream_teardown(runtime, failure):
  """The FE worker still holds its wrapper while reporting memory_after."""
  import weakref
  r = runtime
  wrapped = r.vendor.trt.Runtime

  class Runtime:
    def __init__(self, logger):
      self.deserialize_cuda_engine = wrapped(logger).deserialize_cuda_engine

  r.vendor.trt.Runtime = Runtime
  engine = r.checked(r.plan)
  assert engine.capture_graph()
  refs = [weakref.finalize(getattr(engine, name), r.events.append, 'release_' + name)
          for name in ('context', 'engine', 'runtime')]
  if failure != 'none':
    r.state['failure'] = (failure, 1)
  engine.close()
  engine.close()
  assert not any(ref.alive for ref in refs)
  assert r.events[-4:] == ['stream_destroy', 'release_context', 'release_engine', 'release_runtime']
  assert engine.context is engine.engine is engine.runtime is None
  if failure == 'none':
    recovery.verify_cleanup(engine)
    assert not r.live
  else:
    with pytest.raises(RuntimeError, match='CUDA resource cleanup failed'):
      recovery.verify_cleanup(engine)


@pytest.mark.parametrize('failed_registration', range(1, 7))
@pytest.mark.parametrize('fault, after', [(MemoryError, False), (KeyboardInterrupt, False), (MemoryError, True), (KeyboardInterrupt, True)])
def test_interrupted_registration_cannot_orphan_cuda(runtime, monkeypatch, failed_registration, fault, after):
  # Stream, GPU/host storage for each tensor, then the executable graph.
  registered = 0

  class Stack(recovery.ExitStack):
    def callback(self, *args, **kwargs):
      nonlocal registered
      registered += 1
      if registered != failed_registration:
        return super().callback(*args, **kwargs)
      if after:
        super().callback(*args, **kwargs)
      raise fault('injected cleanup registration')

  monkeypatch.setattr(recovery, 'ExitStack', Stack)
  with pytest.raises(fault, match='cleanup registration'):
    engine = runtime.checked(runtime.plan)
    try:
      engine.capture_graph()
    finally:
      engine.close()
  assert not runtime.live
  assert runtime.events.count('stream_create') == runtime.events.count('stream_destroy')
  assert runtime.events.count('instantiate') == runtime.events.count('exec_destroy')
  assert runtime.events.count('malloc') == runtime.events.count('free')
  assert runtime.events.count('host_alloc') == runtime.events.count('host_free')


@pytest.mark.parametrize('stage', ('capture', 'sync'))
def test_interrupt_propagates_after_cuda_cleanup(runtime, monkeypatch, stage):
  engine = runtime.checked(runtime.plan)

  def abort(*args):
    raise KeyboardInterrupt('injected cancellation')

  if stage == 'capture':
    monkeypatch.setattr(engine, '_enqueue', abort)
    with pytest.raises(KeyboardInterrupt, match='injected cancellation'):
      engine.capture_graph()
    engine.close()
    assert runtime.events.count('end') == runtime.events.count('graph_destroy') == 1
    assert runtime.events.index('end') < runtime.events.index('sync')
  else:
    assert engine.capture_graph()
    cuda = runtime.vendor.cudart
    sync = cuda.stream_sync

    def interrupted_wait(stream):
      monkeypatch.setattr(cuda, 'stream_sync', sync)
      abort()

    monkeypatch.setattr(cuda, 'stream_sync', interrupted_wait)
    with pytest.raises(KeyboardInterrupt, match='injected cancellation'):
      engine.close()
    assert runtime.events.index('sync') < runtime.events.index('exec_destroy') < runtime.events.index('host_free')
  assert not runtime.state['capturing'] and not runtime.live
  assert engine.context is engine.engine is engine.runtime is None
  engine.close()
  assert runtime.events.count('stream_destroy') == 1


@pytest.mark.parametrize('step', ('plan', 'deserialized', 'context', 'bind', 'bind_cause', 'bind_context', 'bind_hidden', 'bind_cycle'))
def test_failed_load_drops_native_owners_even_with_retained_traceback(runtime, step):
  import weakref
  r = runtime
  native = r.vendor.trt.Runtime(None)
  refs = []

  def fail_binding(context):
    raise ValueError('injected binding fault')

  def bind(context, name, address):
    try:
      fail_binding(context)
    except ValueError as error:
      if step == 'bind_context':
        raise RuntimeError('failed to bind')  # noqa: B904 - exercise implicit chaining
      if step == 'bind_hidden':
        raise RuntimeError('failed to bind') from None
      cause = error
    if step == 'bind_cycle':
      cause.__cause__ = cause
    raise RuntimeError('failed to bind') from cause

  class Runtime:
    def __init__(self, logger):
      refs.append(weakref.finalize(self, r.events.append, 'release_runtime'))

    def deserialize_cuda_engine(self, raw):
      engine = native.deserialize_cuda_engine(raw)
      refs.append(weakref.finalize(engine, r.events.append, 'release_engine'))
      create = type(engine).create_execution_context

      def context(owner):
        result = create(owner)
        refs.append(weakref.finalize(result, r.events.append, 'release_context'))
        if step.startswith('bind_'):
          type(result).set_tensor_address = bind
        return result

      type(engine).create_execution_context = context
      return engine

  def observe(point):
    if point == step:
      raise MemoryError('injected low RAM')

  r.vendor.trt.Runtime = Runtime
  r.state['address_ok'] = step != 'bind'
  plan_hash = hashlib.sha256(r.plan.read_bytes()).hexdigest()
  with pytest.raises(RuntimeError if step.startswith('bind') else MemoryError, match='failed to bind|low RAM') as caught:
    r.checked(r.plan, expected_plan_sha256=plan_hash, on_fe_load=observe)
  if step.startswith('bind_'):
    assert str(caught.value.__cause__ or caught.value.__context__) == 'injected binding fault'
  assert caught.value.__traceback__ is not None and not r.live
  assert not any(ref.alive for ref in refs)
  expected = ['release_context', 'release_engine', 'release_runtime']
  assert r.events[-len(refs):] == expected[-len(refs):]


def test_load_preserves_unrelated_caller_traceback(runtime):
  def previous_attempt(marker):
    raise ValueError('outer attempt')

  runtime.state['address_ok'] = False
  try:
    previous_attempt('unchanged')
  except ValueError as previous:
    with pytest.raises(RuntimeError, match='failed to bind') as caught:
      runtime.checked(runtime.plan)
    assert caught.value.__context__ is previous
    assert previous.__traceback__.tb_next.tb_frame.f_locals['marker'] == 'unchanged'
    assert not runtime.live


@pytest.mark.parametrize('stage', ('graph', 'exec'))
@pytest.mark.parametrize('failure', [None, MemoryError, TimeoutError, ValueError, KeyboardInterrupt])
def test_fe_rejected_graph_is_never_available_to_retries(runtime, stage, failure):
  r = runtime
  cuda = r.vendor.cudart
  cuda.check = lambda status: None
  cuda._rt = SimpleNamespace(cudaGraphDestroy=cuda.graph_destroy, cudaGraphExecDestroy=cuda.graph_exec_destroy)
  cuda.graph_launch = lambda graph, stream: r.events.append('launch')
  engine = recovery.engine_class(r.vendor, checked_graph_release=True)(r.plan)

  def check():
    if ('exec' in r.live) == (stage == 'exec') and failure is not None:
      raise failure('injected capture rejection')

  engine._fe_capture_guard = check
  try:
    if failure is None:
      assert engine.capture_graph() and engine.capture_graph()
      assert engine.graph_exec == r.live['exec']
    else:
      with pytest.raises(failure, match='capture rejection'):
        engine.capture_graph()
      # The disposable warmup removes its callback even on failure.
      del engine._fe_capture_guard
      with pytest.raises(RuntimeError, match='fresh engine'):
        engine.capture_graph()
      assert engine.graph_exec is None
    assert r.events.count('begin') == 1
    assert r.events.count('instantiate') == int(failure is None or stage == 'exec')
    assert r.events.count('graph_destroy') == 1 and 'launch' not in r.events
  finally:
    engine.close()
    engine.close()
  recovery.verify_cleanup(engine)
  assert r.events.count('exec_destroy') == r.events.count('instantiate') and not r.live


@pytest.mark.parametrize('stage', ('enqueue', 'instantiate'))
@pytest.mark.parametrize('fault', [MemoryError, KeyboardInterrupt, SystemExit, RuntimeError])
def test_fe_native_capture_retry_after_failure(runtime, monkeypatch, stage, fault):
  cuda = runtime.vendor.cudart
  cuda.check = lambda status: None
  cuda._rt = SimpleNamespace(cudaGraphDestroy=cuda.graph_destroy, cudaGraphExecDestroy=cuda.graph_exec_destroy)
  engine = recovery.engine_class(runtime.vendor, checked_graph_release=True)(runtime.plan)

  def fail(*args):
    raise fault('native capture failed')

  try:
    with monkeypatch.context() as patch:
      if stage == 'enqueue':
        patch.setattr(engine, '_enqueue', fail)
      else:
        patch.setattr(cuda, 'graph_instantiate', fail)
      if fault is RuntimeError:
        assert not engine.capture_graph()
      else:
        with pytest.raises(fault, match='native capture failed'):
          engine.capture_graph()
    assert not runtime.state['capturing'] and engine.graph_exec is None
    assert 'graph' not in runtime.live and 'exec' not in runtime.live
    if fault is RuntimeError:
      assert engine.capture_graph()
    else:
      with pytest.raises(RuntimeError, match='fresh engine'):
        engine.capture_graph()
      assert runtime.events.count('begin') == 1
  finally:
    engine.close()
    engine.close()
  recovery.verify_cleanup(engine)
  assert not runtime.live


@pytest.mark.parametrize('stage', ['stream_begin_capture', 'memcpy_h2d_async', 'stream_end_capture', 'graph_instantiate'])
@pytest.mark.parametrize('status', ['cudaErrorMemoryAllocation: out of memory', 'cudaErrorStreamCaptureUnsupported: not supported'])
def test_fe_cuda_allocation_failure_never_selects_plain_fallback(runtime, stage, status):
  # Jetlink's cudart.check raises CudaError(RuntimeError), not Python MemoryError.
  class CudaError(RuntimeError):
    pass

  cuda = runtime.vendor.cudart
  cuda.CudaError = CudaError
  cuda.check = lambda status: None
  cuda._rt = SimpleNamespace(cudaGraphDestroy=cuda.graph_destroy, cudaGraphExecDestroy=cuda.graph_exec_destroy)
  original = getattr(cuda, stage)
  error = CudaError(status)

  def fail(*args):
    if stage == 'memcpy_h2d_async' and not runtime.state['capturing']:
      return original(*args)  # The first plain warmup succeeds.
    if stage == 'stream_end_capture':
      runtime.state['capturing'] = False
    raise error

  setattr(cuda, stage, fail)
  engine = recovery.engine_class(runtime.vendor, checked_graph_release=True)(runtime.plan)
  try:
    if status.startswith('cudaErrorMemoryAllocation'):
      with pytest.raises(CudaError) as exc:
        engine.warm()
      assert exc.value is error
      with pytest.raises(RuntimeError, match='fresh engine'):
        engine.capture_graph()
    else:
      assert engine.warm() == 'cuda graph unavailable, enqueueing per frame'
    assert engine.graph_exec is None and not runtime.state['capturing']
  finally:
    engine.close()
  recovery.verify_cleanup(engine)
  assert not runtime.live


@pytest.mark.parametrize('stage', ['capture', 'fallback', 'interrupted'])
def test_fe_cleanup_failure_blocks_reusing_graph_or_recapturing(runtime, stage):
  cuda = runtime.vendor.cudart
  cuda.check = lambda status: None

  def destroy(handle):
    cuda.graph_destroy(handle)
    raise RuntimeError('unconfirmed graph release')

  cuda._rt = SimpleNamespace(cudaGraphDestroy=destroy, cudaGraphExecDestroy=cuda.graph_exec_destroy)
  engine = recovery.engine_class(runtime.vendor, checked_graph_release=True)(runtime.plan)
  if stage != 'capture':
    runtime.state['failure'] = ('execute' if stage == 'interrupted' else 'instantiate', 1)
  try:
    # The observer checks temporary graph release even after successful
    # instantiation. Never report an old handle as a valid later capture.
    assert engine.capture_graph() is (stage == 'capture')
    with pytest.raises(RuntimeError, match='graph_destroy'):
      engine.capture_graph()
    assert runtime.events.count('begin') == 1
  finally:
    engine.close()
    engine.close()
  with pytest.raises(RuntimeError, match='graph_destroy'):
    recovery.verify_cleanup(engine)
  assert runtime.events.count('exec_destroy') == int(stage == 'capture')
  assert not runtime.live


@pytest.mark.parametrize('stage', ['end', 'destroy_after_enqueue', 'destroy_after_instantiate', 'destroy_after_success'])
@pytest.mark.parametrize('cancel', [KeyboardInterrupt, SystemExit])
def test_fe_cancelled_graph_teardown_cannot_approve_cleanup_or_retry(runtime, stage, cancel):
  cuda = runtime.vendor.cudart
  cuda.check = lambda status: None

  def destroy(graph):
    cuda._rt.cudaGraphDestroy = cuda.graph_destroy
    cuda.graph_destroy(graph)
    raise cancel('graph teardown interrupted')

  original_end = cuda.stream_end_capture

  def end(stream):
    cuda.stream_end_capture = original_end
    # Native capture has stopped but no handle was returned to the caller.
    runtime.state['capturing'] = False
    runtime.events.append('end')
    raise cancel('graph teardown interrupted')

  cuda._rt = SimpleNamespace(cudaGraphDestroy=destroy, cudaGraphExecDestroy=cuda.graph_exec_destroy)
  if stage == 'end':
    cuda.stream_end_capture = end
    cuda._rt.cudaGraphDestroy = cuda.graph_destroy
  if stage != 'destroy_after_success':
    runtime.state['failure'] = ('instantiate' if stage == 'destroy_after_instantiate' else 'execute', 1)
  engine = recovery.engine_class(runtime.vendor, checked_graph_release=True)(runtime.plan)
  try:
    with pytest.raises(cancel, match='graph teardown interrupted'):
      engine.capture_graph()
    assert engine.graph_exec is None
    with pytest.raises(RuntimeError, match='CUDA resource cleanup failed'):
      engine.capture_graph()
    assert runtime.events.count('begin') == runtime.events.count('end') == 1
  finally:
    engine.close()
    engine.close()
  with pytest.raises(RuntimeError, match=cancel.__name__):
    recovery.verify_cleanup(engine)
  assert runtime.events.count('graph_destroy') == int(stage != 'end')
  assert runtime.events.count('exec_destroy') == int(stage == 'destroy_after_success')
  assert not runtime.live and not runtime.state['capturing']


@pytest.mark.parametrize('fault', [MemoryError, KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize('completed', [False, True])
def test_fe_interrupted_end_after_successful_enqueue(runtime, fault, completed):
  cuda = runtime.vendor.cudart
  cuda.check = lambda status: None
  cuda._rt = SimpleNamespace(cudaGraphDestroy=cuda.graph_destroy, cudaGraphExecDestroy=cuda.graph_exec_destroy)
  end, orphaned = cuda.stream_end_capture, []
  interruption = fault('end capture interrupted')

  def interrupt(stream):
    if completed:
      orphaned.append(end(stream))  # Only the fake runtime knows the graph handle.
    else:
      runtime.state['capturing'] = False
      runtime.events.append('end')
    raise interruption

  cuda.stream_end_capture = interrupt
  engine = recovery.engine_class(runtime.vendor, checked_graph_release=True)(runtime.plan)
  try:
    with pytest.raises(fault) as stopped:
      engine.capture_graph()
    assert stopped.value is interruption and engine.graph_exec is None
    with pytest.raises(RuntimeError):
      engine.capture_graph()
  finally:
    engine.close()
    engine.close()
  assert runtime.events.count('begin') == runtime.events.count('end') == 1
  assert 'instantiate' not in runtime.events and 'graph_destroy' not in runtime.events
  if completed:
    cuda.graph_destroy(orphaned[0])
  assert not runtime.live
  with pytest.raises(RuntimeError, match=fault.__name__):
    recovery.verify_cleanup(engine)


@pytest.mark.parametrize('stage', ['stream_destroy', 'free', 'host_free', 'graph_exec_destroy'])
@pytest.mark.parametrize('cancel', [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize('completed', [False, True])
def test_fe_cancelled_release_is_not_approved_or_retried(runtime, stage, cancel, completed):
  cuda = runtime.vendor.cudart
  cuda.check = lambda status: None
  original = getattr(cuda, stage)
  calls = []

  def interrupted(handle):
    calls.append(handle)
    if completed or len(calls) > 1:
      original(handle)
    if len(calls) == 1:
      raise cancel('native release interrupted')

  setattr(cuda, stage, interrupted)
  cuda._rt = SimpleNamespace(cudaGraphDestroy=cuda.graph_destroy, cudaGraphExecDestroy=cuda.graph_exec_destroy)
  engine = recovery.engine_class(runtime.vendor, checked_graph_release=True)(runtime.plan)
  assert engine.capture_graph()
  with pytest.raises(cancel, match='native release interrupted'):
    engine.close()
  engine.close()
  # The original call may already have freed its handle. Do not retry it.
  assert len(calls) == len(set(calls)) == (2 if stage in ('free', 'host_free') else 1)
  assert engine.context is engine.engine is engine.runtime is None
  assert len(runtime.live) == int(not completed)
  if not completed:
    original(calls[0])  # Only the fake CUDA oracle knows it is still live.
  assert not runtime.live
  with pytest.raises(RuntimeError, match=cancel.__name__):
    recovery.verify_cleanup(engine)


@pytest.mark.parametrize('cancel', [KeyboardInterrupt, SystemExit])
def test_fe_interrupted_constructor_rollback_reports_cleanup(runtime, cancel):
  cuda = runtime.vendor.cudart
  cuda.check = lambda status: None
  cuda._rt = SimpleNamespace(cudaGraphDestroy=cuda.graph_destroy, cudaGraphExecDestroy=cuda.graph_exec_destroy)
  release = cuda.stream_destroy
  errors = []

  def interrupted(stream):
    release(stream)
    raise cancel('rollback interrupted')

  cuda.stream_destroy = interrupted
  runtime.state['failure'] = ('bind', 2)

  def observe(step):
    pass
  observe.report_cleanup = errors.extend
  checked = recovery.engine_class(runtime.vendor, checked_graph_release=True)
  with pytest.raises(cancel, match='rollback interrupted'):
    checked(runtime.plan, expected_plan_sha256=hashlib.sha256(runtime.plan.read_bytes()).hexdigest(), on_fe_load=observe)
  assert not runtime.live and runtime.events.count('stream_destroy') == 1
  assert len(errors) == 1 and cancel.__name__ in errors[0]


def test_failed_graph_retries_do_not_grow_cleanup_list(runtime, monkeypatch):
  engine = runtime.checked(runtime.plan)
  cuda = runtime.vendor.cudart
  instantiate = cuda.graph_instantiate
  registrations = []
  register = engine._cleanup.callback

  def track(*args):
    registrations.append(1)
    return register(*args)

  monkeypatch.setattr(engine._cleanup, 'callback', track)

  def unavailable(graph):
    raise RuntimeError('simulated failure')

  monkeypatch.setattr(cuda, 'graph_instantiate', unavailable)
  try:
    for _ in range(32):
      assert not engine.capture_graph()
      assert 'graph' not in runtime.live and 'exec' not in runtime.live
    assert not registrations
    monkeypatch.setattr(cuda, 'graph_instantiate', instantiate)
    assert engine.capture_graph()
  finally:
    engine.close()
  recovery.verify_cleanup(engine)
  assert not runtime.live


@pytest.mark.parametrize('fault', (KeyboardInterrupt, MemoryError))
@pytest.mark.parametrize('after', (False, True))
def test_interrupted_cleanup_handoff_releases_acquired_buffers(runtime, fault, after):
  # Interrupt on either side of publishing the cleanup stack on the wrapper.
  class Interrupted(runtime.checked):
    def __setattr__(self, name, value):
      if name != '_cleanup':
        return super().__setattr__(name, value)
      if after:
        super().__setattr__(name, value)
      raise fault('interrupted cleanup handoff')

  with pytest.raises(fault, match='interrupted cleanup handoff'):
    Interrupted(runtime.plan)
  assert not runtime.live
  for create, destroy in (('stream_create', 'stream_destroy'), ('malloc', 'free'), ('host_alloc', 'host_free')):
    assert runtime.events.count(create) == runtime.events.count(destroy)


@pytest.mark.parametrize('failure', [('bind', 2), ('host_alloc', 2), ('malloc', 2)])
def test_failed_wrapper_cannot_expose_released_pinned_views(runtime, failure):
  # A retained initialization traceback includes the partially constructed wrapper.
  engine = runtime.checked.__new__(runtime.checked)
  runtime.state['failure'] = failure
  with pytest.raises(RuntimeError, match='injected'):
    engine.__init__(runtime.plan)
  assert not runtime.live
  assert not engine.bindings and not engine.inputs and not engine.outputs
  assert engine.stream is None
  before = list(runtime.events)
  engine.close()
  assert runtime.events == before
