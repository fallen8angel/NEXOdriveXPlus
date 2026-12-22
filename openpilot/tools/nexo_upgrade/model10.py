"""Offline 1.0 local-model interface for FE replay. Never registered with modeld or the manager."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from threading import Lock

import numpy as np


def _new_local(cam_w, cam_h):
  from openpilot.selfdrive.modeld.modeld_local import ModelState as NativeState
  return NativeState(cam_w, cam_h, usbgpu=False)


class _Enqueue:
  """Own the dispatch point on a private instance. No changes to the native class or JIT."""
  def __init__(self, policy):
    self.policy = policy
    self.callback = None
    self.called = False

  def __call__(self, **inputs):
    if self.called:
      raise RuntimeError('Repeated policy dispatch')
    result = self.policy(**inputs)
    self.called = True
    if self.callback is not None:
      self.callback()
    return result


class ModelState:
  """1.0 caller, existing FE queues and local output parser. No Chestnut or Jetlink selection."""
  def __init__(self, cam_w: int, cam_h: int, chestnut: bool):
    if chestnut is not False:
      raise ValueError('Only the native FE local model is supported')
    self.chestnut = False
    local = _new_local(cam_w, cam_h)
    if local.signal_shadow is not None or local.WARP_DEV != 'QCOM' or local.QUEUE_DEV != 'QCOM':
      raise ValueError('Isolated local QCOM replay required')
    self._local = local
    self.vision_input_names = tuple(local.vision_input_names)
    if len(self.vision_input_names) != 2 or set(self.vision_input_names) != {'img', 'big_img'}:
      raise ValueError('Unexpected vision inputs')
    self._dispatch = _Enqueue(local.run_policy)
    local.run_policy = self._dispatch
    self._lock = Lock()
    self._started = False
    self._failed = False

  @contextmanager
  def _exclusive(self):
    if not self._lock.acquire(blocking=False):
      raise RuntimeError('Overlapping model calls')
    try:
      if self._failed:
        raise RuntimeError('Discard the failed replay instance')
      yield
    except BaseException:
      # An exception after warp or enqueue can leave only part of a history updated.
      self._failed = True
      raise
    finally:
      self._dispatch.callback = None
      self._lock.release()

  def _step(self, bufs, transforms, inputs, callback, prepare_only):
    # The native QCOM warp uses a raw pointer. Missing keys could reuse a previous image.
    if set(bufs) != set(self.vision_input_names) or set(transforms) != set(bufs):
      raise ValueError('Both camera frames and transforms are required')
    for name, frame in bufs.items():
      view = memoryview(frame.data)
      if not view.c_contiguous or view.itemsize != 1 or view.nbytes != self._local.frame_buf_params[name][3]:
        raise ValueError(f'Invalid NV12 buffer for {name}')
    self._dispatch.called = False
    self._dispatch.callback = callback
    result = self._local.run(bufs, transforms, inputs, prepare_only=prepare_only)
    if self._dispatch.called == prepare_only or (result is None) != prepare_only:
      raise RuntimeError('Native policy dispatch contract changed')
    return result

  def run(self, bufs, transforms, inputs, after_enqueue: Callable[[], None] | None = None, *, prepare_only: bool = False):
    # Never guess whether a positional bool is a callback or an old dropped-frame flag.
    if after_enqueue is not None and not callable(after_enqueue):
      raise TypeError('Pass the legacy frame flag by name: prepare_only')
    if type(prepare_only) is not bool or (prepare_only and after_enqueue is not None):
      raise ValueError('A preparation-only frame cannot enqueue a callback')
    with self._exclusive():
      self._started = True
      return self._step(bufs, transforms, inputs, after_enqueue, prepare_only)

  def warmup(self):
    """One dummy dispatch before replay. Reuse the FE reset mechanism for all four histories."""
    with self._exclusive():
      if self._started:
        raise RuntimeError('Warmup must precede the first frame')
      self._started = True
      local = self._local
      names = {'img_q', 'big_img_q', 'feat_q', 'desire_q'}
      if {k for k in local.input_queues if k.endswith('_q')} != names or local.full_frames or local._blob_cache:
        raise RuntimeError('Expected fresh FE input queues')
      frames = {k: np.zeros(local.frame_buf_params[k][3], np.uint8) for k in self.vision_input_names}
      transforms = {k: np.eye(3, dtype=np.float32) for k in self.vision_input_names}
      inputs = {'desire_pulse': np.zeros_like(local.prev_desire), 'traffic_convention': np.zeros(2, np.float32),
                'action_t': np.zeros(2, np.float32)}
      self._step(frames, transforms, inputs, None, False)
      # The local packed inputs are views. Preserve their backing buffers and the JIT bindings.
      for array in local.npy.values():
        array.fill(0)
      local.prev_desire.fill(0)
      for name in sorted(names):
        tensor = local.input_queues[name]
        tensor._buffer().copyin(memoryview(bytearray(tensor.numel() * tensor.dtype.itemsize)))
      # Tensor.from_blob uses the address of each temporary camera image.
      local.full_frames.clear()
      local._blob_cache.clear()
