"""Carrot CUDA resource recovery, limited to explicit Offroad validation.

Adapted from ajouatom/openpilot baab16bb9666, jetlink TensorRT engine.
The pinned run/enqueue/math and model contract remain inherited unchanged.
Never installed into the normal native_host or modeld backend.

Copyright (c) 2026 Zeph Leggett

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from contextlib import ExitStack
import hashlib
import logging
import math
import mmap
import os
from pathlib import Path
import stat
from traceback import clear_frames

ENGINE_SHA = '3bda5e88432cceda3af13fb4a83873befceb006b6dd76ce308c64e660e2f9648'
PROFILE = 'carrot-offroad-cuda-recovery-v1'


def _release(errors, function, value):
  try:
    function(value)
  except Exception as error:
    # One failed release must not hide the original failure or skip the rest.
    logging.getLogger(__name__).warning('CUDA cleanup failed: %s', type(error).__name__)
    errors.append(f"{getattr(function, '__name__', 'release')}: {type(error).__name__}")


class _InvalidGraph(ValueError):
  pass


def _valid_cuda_handle(handle, *, reserved=0):
  # cuda-bindings 12.9 can represent a null pointer as a non-None
  # cudaGraph_t or cudaGraphExec_t object. Keep the native object for CUDA.
  import numpy as np
  try:
    if not hasattr(handle, '__int__') or isinstance(handle, (bool, np.bool_, float, np.floating)):
      return False
    return reserved < int(handle) < 1 << 64
  except (TypeError, ValueError, OverflowError):
    return False


def _reserve_release(cleanup, errors, release, *, fe_ranges=None, fe_stream=False, fe_graph=False):
  # Reserve the cleanup entry first. Cancellation or OOM can happen on
  # either side of ExitStack.callback's insertion, even after it succeeded.
  value = None

  def dispose():
    if value is not None:
      _release(errors, release, value)

  def acquire(allocate, *args):
    nonlocal value
    if value is not None:
      raise RuntimeError('CUDA resource already acquired')
    try:
      value = allocate(*args)
    except (MemoryError, KeyboardInterrupt, SystemExit) as error:
      # The native allocation may have completed before Jetlink returned
      # its handle. Only roll back known resources and flag the FE load.
      if value is None and (fe_stream or fe_ranges is not None):
        errors.append(f'FE CUDA allocation unconfirmed: {type(error).__name__}')
      raise
    if fe_graph and not _valid_cuda_handle(value):
      value = None
      raise _InvalidGraph('Invalid FE CUDA graph executable')
    if fe_stream:
      # Preserve the native cudaStream_t object for cleanup even if
      # cancellation interrupts handle inspection. CUDA reserves 0, 1
      # (legacy) and 2 (per-thread) for default streams we must not own.
      if not _valid_cuda_handle(value, reserved=2):
        value = None
        raise ValueError('Invalid or reserved FE CUDA stream')
    if fe_ranges is not None:
      # The later binding audit cannot undo two frees of the same address.
      # Reject aliases before creating a raw NumPy view or registering a tensor.
      size, = args
      start = value if type(value) is int else 0
      if not 0 < start <= (1 << 64) - size or any(start < end and start + size > base for base, end in fe_ranges):
        value = None  # No independent allocation to release.
        raise ValueError('Invalid or overlapping FE allocation')
      fe_ranges.append((start, start + size))
    return value

  cleanup.callback(dispose)
  return acquire


def verify_cleanup(engine):
  if getattr(engine, 'cleanup_errors', None):
    raise RuntimeError('CUDA resource cleanup failed: ' + ', '.join(engine.cleanup_errors))


def _clear_load_frames(error):
  # A wrapped CUDA failure can keep a child context alive through either
  # chain, even with "raise ... from None". Do not clear an unrelated
  # traceback from the caller's previous attempt.
  loader = error.__traceback__.tb_frame
  pending, seen = [error], set()
  while pending:
    current = pending.pop()
    if current is None or id(current) in seen:
      continue
    seen.add(id(current))
    tb = current.__traceback__
    frame = tb.tb_frame if tb is not None else None
    while frame is not None and frame is not loader:
      frame = frame.f_back
    if frame is loader:
      clear_frames(tb)
      pending.extend((current.__cause__, current.__context__))


def fe_plan_identity(info):
  if not (stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size and info.st_uid == os.geteuid()):
    raise ValueError('Expected an exclusive, nonempty FE plan')
  return info.st_dev, info.st_ino, info.st_ctime_ns, info.st_size


def _load_fe_plan(runtime, path, expected, on_fe_load=None, *, reserve_map=False):
  """Use TensorRT 10.3's synchronous buffer overload on the private, completed FE plan."""
  def opener(name, flags):
    return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

  with open(path, 'rb', opener=opener) as source:
    before = os.fstat(source.fileno())
    identity = fe_plan_identity(before)

    def verify_metadata():
      current = os.stat(path, follow_symlinks=False)
      if fe_plan_identity(current) != identity:
        raise ValueError('FE plan metadata changed during load')

    def verify(view):
      verify_metadata()
      # The read-only map still shares pages. A write via an already dirty
      # mapping can change bytes without advancing the file timestamps.
      if hashlib.sha256(view).hexdigest() != expected:
        raise ValueError('FE plan digest mismatch during load')
      verify_metadata()

    if reserve_map:
      # Hashing reads every page before the first post-hash checkpoint.
      # Budget a cold mapping, including the last partial page, on Orin.
      pages = (before.st_size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
      _reserve_fe_step(pages * mmap.PAGESIZE, on_fe_load)
      verify_metadata()
    with mmap.mmap(source.fileno(), before.st_size, access=mmap.ACCESS_READ) as view:
      verify(view)
      if on_fe_load is not None:
        on_fe_load('plan')
        # Reject replacement or truncation during sampling before native code
        # sees the buffer. Keep the original post-hash memory checkpoint.
        verify(view)
      if reserve_map:
        # A full-plan digest can release the GIL. Honor a new sampler low
        # or failed read before crossing the native deserialization boundary.
        _reserve_fe_step(0, on_fe_load)
        verify_metadata()
      engine = runtime.deserialize_cuda_engine(view)
      if engine is not None and on_fe_load is not None:
        # Account for simultaneous plan and engine residency before unmapping.
        on_fe_load('deserialized')
      verify(view)
      if reserve_map:
        # Hashing can fault plan pages back in alongside the loaded engine.
        # Check before unmapping can hide a transient low or lost sample.
        _reserve_fe_step(0, on_fe_load)
        verify_metadata()
    return engine


def _reserve_fe_load(pending, samples=None, *, trial=None):
  """Orin shares RAM. Count the remaining device and pinned-host allocations separately."""
  from openpilot.tools.jetson.engine_experiments import _sampled_ram, _trial_available, fe_host_memory
  from openpilot.tools.jetson.nexo_n16_candidate_supervisor import RUNTIME_FLOOR
  # Outside the builder and loader windows no sampler remains to spot
  # a changed RAM total. Check the same live read that funds the buffer.
  if trial is not None and samples is None:
    free = minimum = _trial_available(trial, fe_host_memory())
  else:
    free, minimum = _sampled_ram(samples, 1, read=fe_host_memory)
  # Only the current reading pays for pending allocations. A historical
  # low-water mark need only preserve the existing runtime floor.
  if type(free) is not int or not RUNTIME_FLOOR + pending <= free <= 16 << 30:
    raise MemoryError('FE load would exhaust the 2 GiB reserve or available RAM is unknown')
  if minimum is None or minimum < RUNTIME_FLOOR:
    raise MemoryError('FE sampled load reserve below 2 GiB or unknown')


def _reserve_fe_step(pending, on_fe_load):
  # A full-plan hash, address registration or pending sampler read can
  # consume the remaining watchdog margin between named load checkpoints.
  _reserve_fe_load(pending, getattr(on_fe_load, 'fe_load_samples', None))
  check_budget = getattr(on_fe_load, 'check_budget', None)
  if check_budget is not None:
    check_budget()


def _init_fe_plugins(initialize, logger, namespace):
  # TensorRT 10.3 binds the native bool result directly. A missing return
  # or a truthy integer cannot certify the builder or the reloaded runtime.
  if initialize(logger, namespace) is not True:
    raise RuntimeError('FE TensorRT plugin initialization failed')
  return True


def _fe_load_layout(native, trt, spec, on_fe_load=None):
  """Use the independently checked Jetlink ModelSpec before allocating a context or buffers."""
  from openpilot.tools.jetson.nexo_n16_candidate_strong_precision import check_scalar_storage
  # The FE builder sets max_aux_streams=0. Confirm the reloaded TRT 10.3
  # engine also uses only the caller's stream before creating its context.
  auxiliary = getattr(native, 'num_aux_streams', None)
  if type(auxiliary) is not int or auxiliary != 0:
    raise ValueError('Unexpected FE auxiliary stream count')
  shapes = {**spec.input_shapes, **spec.output_shapes}
  count = getattr(native, 'num_io_tensors', None)
  if len(spec.input_shapes) != 6 or len(spec.output_shapes) != 1 or len(shapes) != 7 or type(count) is not int or count != 7:
    raise ValueError('Unexpected FE load tensor count')
  layout = {}
  for i in range(7):
    name = native.get_tensor_name(i)
    if name in layout or name not in shapes:
      raise ValueError('Unexpected FE load tensor name')
    shape = tuple(native.get_tensor_shape(name))
    mode = trt.TensorIOMode.INPUT if name in spec.input_shapes else trt.TensorIOMode.OUTPUT
    if (not shape or any(type(d) is not int or d <= 0 for d in shape) or shape != tuple(shapes[name])
        or native.get_tensor_dtype(name) != trt.float16 or native.get_tensor_mode(name) != mode):
      raise ValueError('Unexpected FE load tensor layout')
    check_scalar_storage(native, trt, name, 2)
    layout[name] = shape
  # TensorRT 10.3 reports the context device allocation. This is only a
  # lower bound. Keep the synchronous, periodic and final checks as well.
  context = getattr(native, 'device_memory_size_v2', None)
  if type(context) is not int or context < 0:
    raise ValueError('Unknown FE execution context size')
  buffers = sum(2 * math.prod(shape) * 2 for shape in layout.values())  # FP16, two copies
  # One pinned host mask for the recurrent H2D audit. No device allocation.
  buffers += 2 * math.prod(layout['features_buffer'])
  _reserve_fe_step(context + buffers, on_fe_load)
  return layout, buffers


def engine_class(vendor, *, checked_graph_release=False, fe_spec=None):
  """Adapt the isolated loader and cleanup; refuse an unknown engine or TensorRT ABI."""
  if (vendor.trt.__version__ != '10.3.0'
      or hashlib.sha256(Path(vendor.__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != ENGINE_SHA):
    raise ValueError('Observation runtime requires the pinned Carrot engine and TensorRT 10.3.0')
  cuda, trt, np = vendor.cudart, vendor.trt, vendor.np
  begin_capture = cuda.stream_begin_capture
  if checked_graph_release:
    # The pinned Jetlink wrappers intentionally suppress graph teardown errors.
    # FE must see failures, even when inference itself completed successfully.
    rt = getattr(cuda, '_rt', None)
    if not all(callable(getattr(obj, name, None)) for obj, name in (
        (cuda, 'check'), (rt, 'cudaGraphDestroy'), (rt, 'cudaGraphExecDestroy'))):
      raise RuntimeError('Checked CUDA graph cleanup unavailable')

    # ajouatom/openpilot carrot-wip 3fc06b7a, trt/cudart.py (MIT).
    # cuda-bindings 12.9 reads mode.value. The pinned wrapper passes a raw
    # integer and silently falls back to per-frame enqueue on every warmup.
    if hasattr(rt, 'cudaStreamCaptureMode'):
      mode = rt.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal

      def begin_capture(stream):
        cuda.check(rt.cudaStreamBeginCapture(stream, mode))

    def graph_destroy(graph):
      cuda.check(rt.cudaGraphDestroy(graph))

    def graph_exec_destroy(graph):
      cuda.check(rt.cudaGraphExecDestroy(graph))
  else:
    graph_destroy, graph_exec_destroy = cuda.graph_destroy, cuda.graph_exec_destroy

  class ObservationEngine(vendor.TrtEngine):
    safety_profile = PROFILE

    def __init__(self, plan_path, log_severity=trt.Logger.WARNING, device=None, *, expected_plan_sha256=None, on_fe_load=None):
      # Publish the sole cleanup stack before acquiring anything. Moving
      # callbacks with pop_all() can strand them if the handoff is interrupted.
      self._cleanup, self._owned_stream = ExitStack(), None
      self.bindings, self.inputs, self.outputs = {}, {}, {}
      self.cleanup_errors = []
      try:
        self._initialize(plan_path, log_severity, device, expected_plan_sha256, on_fe_load)
      except BaseException as error:
        # The caller may keep the exception across retries. Release references
        # held by completed load frames (including the mapped plan loader)
        # before dropping the native context, engine and runtime in that order.
        try:
          _clear_load_frames(error)
        finally:
          try:
            self.close()
          finally:
            # A failed constructor never hands the wrapper to run_trial.
            # Forward release diagnostics even if rollback was interrupted.
            report_cleanup = getattr(on_fe_load, 'report_cleanup', None)
            if self.cleanup_errors and report_cleanup is not None:
              report_cleanup(self.cleanup_errors)
        raise

    def _initialize(self, plan_path, log_severity, device, expected_plan_sha256, on_fe_load):
      if fe_spec is not None and expected_plan_sha256 is None:
        raise ValueError('FE load requires a verified plan')
      self.logger = trt.Logger(log_severity)
      # Plugin and device initialization can consume unified RAM before
      # the first mapped-plan check. Do not enter the next native call
      # after an observed low, even when the current reading recovers.
      initialize = getattr(trt, 'init_libnvinfer_plugins', None)
      if initialize is not None:
        if fe_spec is not None:
          _reserve_fe_step(0, on_fe_load)
          _init_fe_plugins(initialize, self.logger, '')
        else:
          initialize(self.logger, '')
      if device is not None:
        if fe_spec is not None:
          _reserve_fe_step(0, on_fe_load)
        cuda.set_device(device)
      if fe_spec is not None:
        _reserve_fe_step(0, on_fe_load)
      self.runtime = trt.Runtime(self.logger)
      if expected_plan_sha256 is not None:
        self.engine = _load_fe_plan(self.runtime, plan_path, expected_plan_sha256, on_fe_load, reserve_map=fe_spec is not None)
      else:
        with open(plan_path, 'rb') as source:
          self.engine = self.runtime.deserialize_cuda_engine(source.read())
      if self.engine is None:
        raise RuntimeError(f'failed to deserialize engine {plan_path}')
      layout, pending = (None, 0) if fe_spec is None else _fe_load_layout(self.engine, trt, fe_spec, on_fe_load)
      self.context = self.engine.create_execution_context()
      if self.context is None:
        raise RuntimeError('failed to create TensorRT execution context')
      if expected_plan_sha256 is not None and on_fe_load is not None:
        on_fe_load('context')
      if fe_spec is not None:
        from openpilot.tools.jetson.nexo_n16_candidate_strong_precision import check_dense_strides
        _reserve_fe_step(pending, on_fe_load)
        # Abort before the first CUDA buffer allocation if the context needs
        # padded storage. Keep the independent post-registration audit too.
        for name, shape in layout.items():
          # Require the same integer dimensions as the reloaded engine.
          # Numeric equality alone lets booleans and floats through.
          actual = tuple(self.context.get_tensor_shape(name))
          if any(type(d) is not int for d in actual) or actual != shape:
            raise ValueError('Unexpected FE execution context shape')
          check_dense_strides(self.context, name, shape)
      self.graph_exec, self.stream = None, None
      self._fe_reset_ptr = self.fe_reset_mask = None
      self._allocate(layout, pending, on_fe_load)

    def _allocate(self, layout, pending, on_fe_load):
      # On Orin, cudaMalloc and cudaHostAlloc share one unified virtual
      # address space. Separate allocations must not alias across kinds.
      cleanup = self._cleanup
      ranges = [] if fe_spec is not None else None
      stream = _reserve_release(cleanup, self.cleanup_errors, cuda.stream_destroy, fe_stream=fe_spec is not None)
      if fe_spec is not None:
        # Context shape and stride queries run after the previous check.
        _reserve_fe_step(pending, on_fe_load)
      self.stream = stream(cuda.stream_create)
      names = layout if fe_spec is not None else (self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors))
      for name in names:
        shape = layout[name] if fe_spec is not None else tuple(self.engine.get_tensor_shape(name))
        if any(d <= 0 for d in shape):
          raise RuntimeError(f'tensor {name} requires a static positive shape: {shape}')
        dtype = np.dtype(np.float16 if fe_spec is not None else vendor.TRT_TO_NP[self.engine.get_tensor_dtype(name)])
        size = int(np.prod(shape)) * dtype.itemsize
        if fe_spec is not None:
          _reserve_fe_step(pending, on_fe_load)
          pending -= size
        device_ptr = _reserve_release(cleanup, self.cleanup_errors, cuda.free, fe_ranges=ranges)(cuda.malloc, size)
        if fe_spec is not None:
          # Both CUDA allocations consume unified RAM. Recheck what remains
          # before binding a new pointer or exposing its host view.
          _reserve_fe_step(pending, on_fe_load)
          # TensorRT stores only the device address. Confirm it before
          # pinning the matching host buffer, then recheck all seven at warmup.
          registered = (self.context.get_tensor_address(name)
                        if self.context.set_tensor_address(name, device_ptr) is True else None)
          if (isinstance(registered, bool) or not isinstance(registered, (int, np.integer))
              or int(registered) != device_ptr):
            raise RuntimeError(f'failed to bind TensorRT tensor {name}')
          _reserve_fe_step(pending, on_fe_load)
          pending -= size
        host_ptr = _reserve_release(cleanup, self.cleanup_errors, cuda.host_free, fe_ranges=ranges)(cuda.host_alloc, size)
        if fe_spec is not None:
          _reserve_fe_step(pending, on_fe_load)
        self.bindings[name] = vendor.Binding(name, shape, dtype, size, int(device_ptr), int(host_ptr),
          vendor._np_from_ptr(int(host_ptr), shape, dtype), self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT)
        if fe_spec is None and self.context.set_tensor_address(name, int(device_ptr)) is False:
          raise RuntimeError(f'failed to bind TensorRT tensor {name}')
      self.inputs = {n: b for n, b in self.bindings.items() if b.is_input}
      self.outputs = {n: b for n, b in self.bindings.items() if not b.is_input}
      if fe_spec is not None:
        features = self.inputs['features_buffer']
        if pending != features.nbytes:
          raise ValueError('Unexpected FE reset mask size')
        _reserve_fe_step(pending, on_fe_load)
        address = int(_reserve_release(cleanup, self.cleanup_errors, cuda.host_free, fe_ranges=ranges)(cuda.host_alloc, pending))
        # No next allocation follows the audit mask, but the reserve still applies.
        _reserve_fe_step(0, on_fe_load)
        self._fe_reset_ptr = address
        self.fe_reset_mask = vendor._np_from_ptr(address, features.shape, np.uint16)
      # Reserve one graph release across all failed capture attempts.
      self._instantiate = _reserve_release(cleanup, self.cleanup_errors, graph_exec_destroy, fe_graph=checked_graph_release)
      self.last_gpu_us = 0
      # A failed binding audit may leave public handles aliased or missing.
      self._owned_stream = self.stream

    def capture_graph(self):
      if checked_graph_release:
        # Check before the cached-handle shortcut as well as a new capture.
        verify_cleanup(self)
      if self.graph_exec is not None:
        return True
      if self._instantiate is None:
        raise RuntimeError('CUDA graph capture requires a fresh engine')
      # The FE warmup owns these checks. Capture may consume RAM even
      # before graph instantiation, and both graphs coexist until destroy.
      guard = getattr(self, '_fe_capture_guard', None)
      capturing, ending, graph, checking = False, False, None, False
      try:
        begin_capture(self.stream)
        capturing = True
        self._enqueue()
        capturing, ending = False, True  # Never issue EndCapture twice.
        graph = cuda.stream_end_capture(self.stream)
        ending = False
        if checked_graph_release and not _valid_cuda_handle(graph):
          graph = None
          raise _InvalidGraph('Invalid FE CUDA graph')
        if guard is not None:
          checking = True
          guard()
          checking = False
        # The cleanup stack owns the executable immediately. A rejected
        # graph must never be published or treated as a successful retry.
        executable = self._instantiate(cuda.graph_instantiate, graph)
        self._instantiate = None
        if guard is not None:
          checking = True
          guard()
          checking = False
      except (MemoryError, _InvalidGraph, KeyboardInterrupt, SystemExit) as error:
        # A failed native allocation, invalid handle or cancellation can
        # precede either admission guard. Only ordinary CUDA errors retry.
        if checked_graph_release:
          self._instantiate = None
          if ending:
            # Native capture can finish before Python receives the handle.
            # No graph can be safely destroyed or certified in that case.
            self.cleanup_errors.append(f'CUDA graph teardown: {type(error).__name__}')
        raise
      except Exception as error:
        if checking:
          raise  # An FE admission failure must never select plain fallback.
        if checked_graph_release and isinstance(error, getattr(cuda, 'CudaError', ())):
          # Jetlink reports native allocation failure as CudaError. Treat
          # it like MemoryError, even if MemAvailable has already recovered.
          from openpilot.tools.jetson.trt_diagnostics import classify_failure
          if classify_failure(error, ())['memory_failure_observed']:
            self._instantiate = None
            raise
        self.graph_exec = None
        return False  # Subsequent real synchronized inference must still pass.
      finally:
        # checked_warm removes its guard on exit. A rejection before
        # instantiation must also prevent a later unguarded capture.
        if checking:
          self._instantiate = None
        # An interrupted enqueue must also end capture before close synchronizes.
        try:
          if capturing:
            try:
              graph = cuda.stream_end_capture(self.stream)
              if checked_graph_release and not _valid_cuda_handle(graph):
                graph = None
                self.cleanup_errors.append('Invalid FE CUDA graph after interrupted capture')
            except Exception as error:
              # A failed enqueue may fall back to plain inference, but FE
              # must also prove that its interrupted capture was cleaned up.
              if checked_graph_release:
                self.cleanup_errors.append(f'stream_end_capture: {type(error).__name__}')
          if graph is not None:
            _release(self.cleanup_errors, graph_destroy, graph)
        except (KeyboardInterrupt, SystemExit) as error:
          # An interrupted native teardown has no reliable completion
          # signal. Preserve cancellation and refuse to reuse this engine.
          if checked_graph_release:
            self.cleanup_errors.append(f'CUDA graph teardown: {type(error).__name__}')
          raise
      self.graph_exec = executable
      return True

    def run_without_graph(self):
      """Isolated Offroad-only baseline: execute the same plan without CUDA Graph replay.

      This method is intentionally absent from the pinned production TrtEngine.
      The caller must copy output views before the next GPU invocation.
      """
      self._enqueue()
      cuda.stream_sync(self.stream)
      return {name: binding.host for name, binding in self.outputs.items()}

    def close(self):
      # Capture/inference failures can leave work in flight. Finish it before
      # freeing buffers, then release graph ownership before its allocations.
      try:
        with self._cleanup:  # Graph, buffers, then stream, even on cancellation.
          if self._owned_stream is not None:
            try:
              _release(self.cleanup_errors, cuda.stream_sync, self._owned_stream)
            except (KeyboardInterrupt, SystemExit):
              # Cancellation may precede the native wait. Only sync can safely
              # be repeated. Drain once more before releasing pinned buffers.
              _release(self.cleanup_errors, cuda.stream_sync, self._owned_stream)
              raise
      except (KeyboardInterrupt, SystemExit) as error:
        # ExitStack drains the remaining callbacks. An interrupted native
        # release may already have run, so neither retry nor certify it.
        if checked_graph_release or fe_spec is not None:
          self.cleanup_errors.append(f'FE CUDA close: {type(error).__name__}')
        raise
      finally:
        self._instantiate = self._owned_stream = self.graph_exec = self.stream = None
        self._fe_reset_ptr = self.fe_reset_mask = None
        self.bindings.clear()
        self.inputs.clear()
        self.outputs.clear()
        # Carrot 82116f90, trt/engine.py. The worker retains this wrapper
        # through memory_after. Drop the TensorRT child before its parents.
        self.context = None
        self.engine = None
        self.runtime = None

  return ObservationEngine


def backend_class(base):
  from jetlink.server.backends.trt import engine
  checked = engine_class(engine)

  class ObservationBackend(base):
    def load(self, artifact, report=None):
      return checked(str(artifact), device=self.device if self.device else None)

  return ObservationBackend
