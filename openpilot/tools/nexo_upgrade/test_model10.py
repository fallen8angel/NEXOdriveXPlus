"""Run the checked-out FE frame loop with CPU queues and a deterministic stand-in policy."""
import __future__
import ast
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tinygrad import Tensor

from openpilot.tools.nexo_upgrade import compat, model10

ROOT = Path(__file__).resolve().parents[3]


def load_fe(file, names, scope, cls=None):
  # Extract only FE code from this commit. Do not initialize IPC, camera drivers or the model manager.
  source = compat.git(ROOT, 'show', 'HEAD:'+compat.MODEL+file)
  body = ast.parse(source).body
  if cls:
    body, = [n.body for n in body if isinstance(n, ast.ClassDef) and n.name == cls]
  selected = [n for n in body if (isinstance(n, ast.FunctionDef) and n.name in names) or
              (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))]
  assert len(selected) == len(names)
  exec(compile(ast.Module(body=selected, type_ignores=[]), file, 'exec', flags=__future__.annotations.compiler_flag), scope)
  return scope


@pytest.fixture(scope='module')
def native():
  scope = load_fe('compile_modeld.py', {'WARP_INPUTS', 'POLICY_INPUTS', 'get_policy_npy_shapes', 'make_input_queues', 'make_warp_input_queues'},
                  {'Tensor': Tensor, 'np': np, 'math': math})
  queues = scope['make_input_queues']
  reader = SimpleNamespace(from_blob=lambda ptr, shape, dtype, device: Tensor.from_blob(ptr, shape, dtype=dtype, device='CPU'))
  methods = load_fe('modeld_local.py', {'run', 'slice_outputs'}, {**scope, 'Tensor': reader, 'SEND_RAW_PRED': False}, 'ModelState')

  class Local:
    run = methods['run']
    slice_outputs = methods['slice_outputs']
    WARP_DEV = QUEUE_DEV = 'QCOM'  # exercise the integrated memory branch with host addresses only
    signal_shadow = None
    vision_input_names = ('img', 'big_img')
    frame_buf_params = dict.fromkeys(vision_input_names, (4, 4, 2, 24))
    output_slices = {'hidden_state': slice(0, 2)}

    def __init__(self):
      shapes = {'img': (1, 12, 2, 4), 'features_buffer': (1, 24, 2), 'desire_pulse': (1, 25, 8),
                'traffic_convention': (1, 2), 'action_t': (1, 2)}
      self.input_queues, self.npy = queues(shapes, 4, 'CPU')
      self.prev_desire = np.zeros(8, np.float32)
      self.parser = SimpleNamespace(parse_outputs=lambda d: d)
      self.full_frames, self._blob_cache, self.trace = {}, {}, []

    def warp(self, frame, big_frame, **kwargs):
      self.trace.append('warp')
      return np.array([frame.numpy()[0], big_frame.numpy()[0]], np.float32)

    def run_policy(self, warped, **kwargs):
      self.trace.append('enqueue')
      for name, tensor in kwargs.items():
        if name.endswith('_q'):
          tensor._buffer().copyin(memoryview(bytearray([7]) * (tensor.numel() * tensor.dtype.itemsize)))

      def read():
        self.trace.append('read')
        return self.npy['prev_feat'] + warped + self.npy['desire'][1] + 1
      return (SimpleNamespace(numpy=read),)
  return Local


@pytest.fixture
def replay(native, monkeypatch):
  local = native()
  monkeypatch.setattr(model10, '_new_local', lambda width, height: local)
  return model10.ModelState(4, 4, False), local


def frame(i):
  images = {name: np.full(24, (i+j) % 256, np.uint8) for j, name in enumerate(('img', 'big_img'))}
  transforms = {name: np.eye(3, dtype=np.float32) for name in images}
  controls = {'desire_pulse': np.eye(8, dtype=np.float32)[(i//2) % 8], 'traffic_convention': np.ones(2), 'action_t': np.ones(2)}
  return images, transforms, controls


def test_1_0_api():
  api = compat.model_api(Path(model10.__file__).read_text())
  assert api == {'__init__': ['cam_w', 'cam_h', 'chestnut'], 'run': ['bufs', 'transforms', 'inputs', 'after_enqueue']}


def test_warmup_and_140_frame_replay(replay, native):
  adapter, local = replay
  baseline = native()
  before = {k: id(t) for k, t in local.input_queues.items()}
  adapter.warmup()
  assert not local._blob_cache and not local.full_frames
  assert not any(v.any() for v in local.npy.values()) and not local.prev_desire.any()
  for key, tensor in local.input_queues.items():
    assert id(tensor) == before[key]
    if key.endswith('_q'):
      assert not tensor.numpy().any()
  assert local.trace == ['warp', 'enqueue', 'read']
  for i in range(140):
    local.trace.clear()
    skip = i % 20 == 7
    expected = baseline.run(*frame(i), skip)
    if skip:
      assert adapter.run(*frame(i), prepare_only=True) is expected is None
      assert local.trace == ['warp']
    else:
      result = adapter.run(*frame(i), lambda: local.trace.append('callback'))
      assert local.trace == ['warp', 'enqueue', 'callback', 'read']
      np.testing.assert_array_equal(result['hidden_state'], expected['hidden_state'])
    for name, values in local.npy.items():
      np.testing.assert_array_equal(values, baseline.npy[name])
  with pytest.raises(RuntimeError, match='Warmup'):
    adapter.warmup()


def test_ambiguous_inputs_rejected_before_dispatch(replay):
  adapter, local = replay
  with pytest.raises(TypeError):
    adapter.run(*frame(0), False)
  with pytest.raises(ValueError):
    adapter.run(*frame(0), lambda: None, prepare_only=True)
  with pytest.raises(ValueError):
    model10.ModelState(4, 4, True)
  assert not local.trace


@pytest.mark.parametrize('mode', ['missing', 'short', 'stride'])
def test_frame_incomplete(replay, mode):
  adapter, local = replay
  images, tfm, inputs = frame(0)
  if mode == 'missing':
    images.pop('img')
  else:
    images['img'] = images['img'][:-1] if mode == 'short' else np.zeros(48, np.uint8)[::2]
  with pytest.raises(ValueError):
    adapter.run(images, tfm, inputs)
  assert not local.trace


def test_callback_failure_cannot_reuse_partial_state(replay):
  adapter, local = replay
  with pytest.raises(RuntimeError, match='Overlapping'):
    adapter.run(*frame(0), lambda: adapter.run(*frame(1)))
  assert local.trace == ['warp', 'enqueue']
  with pytest.raises(RuntimeError, match='Discard'):
    adapter.run(*frame(2))


@pytest.mark.parametrize('active', [False, True])
def test_preserve_fe_jetlink_failure_policy(native, active, tmp_path):
  fault = tmp_path / 'fault'
  log = SimpleNamespace(warning=lambda *args: None)
  scope = load_fe('jetlink/model.py', {'run', '_reset_small'}, {'np': np, 'time': time, 'FAULT': fault, 'cloudlog': log}, 'JoiningModel')
  wrapper = type('Wrapper', (), {key: scope[key] for key in ('run', '_reset_small')})()
  small = native()
  calls = []

  def infer(*args):
    calls.append('infer')
    raise TimeoutError('synthetic timeout')

  client = SimpleNamespace(infer=infer, close=lambda: calls.append('close'))
  vars(wrapper).update(sm=SimpleNamespace(update=lambda _: None), _try_join=lambda: None, _write_status=lambda: None,
                       views={k: v.copy() for k, v in small.npy.items()}, prev_desire=np.zeros_like(small.prev_desire),
                       frame=0, warp=lambda *args: None, client=client, small=small,
                       active=active, packed=b'', reset=False, small_runs=0)
  if active:
    small.npy['prev_feat'].fill(1)
    with pytest.raises(RuntimeError, match='safe modeld restart'):
      wrapper.run(*frame(0), False)
    assert fault.is_file() and not small.trace and not small.npy['prev_feat'].any()
  else:
    result = wrapper.run(*frame(0), False)
    assert not fault.exists() and small.trace == ['warp', 'enqueue', 'read']
    np.testing.assert_array_equal(result['hidden_state'], [[1, 2]])
  assert calls == ['infer', 'close']
  assert wrapper.client is None and not wrapper.active
