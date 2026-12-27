from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.jetson import fe_gelu as fe
from openpilot.tools.jetson.prepare_engine import MODEL
from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA
from openpilot.tools.nexo_usb import fe_continuous as bench


def contract():
  return SimpleNamespace(sha256=MODEL_SHA, frame_skip=4, packed_nelem=524, feat_dim=512,
                         output_slices={'hidden_state': slice(1064, 1576)}, warped_shape=(2, 1, 1, 2))


class Queue:
  def __init__(self, spec):
    self.n = 0

  def step(self, image, state):
    self.n += 1
    return dict(img=image[0].astype(np.float16), big_img=image[1].astype(np.float16), n=self.n, state=state.copy())


@pytest.mark.parametrize('fault', ['none', 'signed', 'last', 'hidden', 'nan'])
def test_history_survives_the_old_reset_boundary_and_uses_only_own_predictions(fault):
  inputs = [[], []]
  def backend(which):
    def run(feeds):
      assert feeds['img'].dtype == (np.uint8 if not which else np.float16)
      n = feeds['n']
      inputs[which].append((n, feeds['state'][12], feeds['img'].astype(np.uint8).tobytes()))
      out = np.zeros((1, 2576), np.float16)
      out[0, 1064] = n
      if which and n == 149:
        if fault == 'nan':
          out[0, 0] = np.nan
        if fault == 'signed':
          out[0, 1065] = -0.
        if fault == 'hidden':
          out[0, 1064] = 200
      if which and n == 150 and fault == 'last':
        out[0, -1] = 1.
      return {'outputs': out}
    return run
  if fault == 'nan':
    with pytest.raises(ValueError, match='finite'):
      bench.compare(contract(), Queue, backend(0), backend(1), 150)
    return
  progress = []
  report = bench.compare(contract(), Queue, backend(0), backend(1), 150, lambda *row: progress.append(row))
  assert report['bit_exact'] is (fault == 'none')
  assert report['physical_hud_verified'] is report['gpu_verified'] is report['driving_approved'] is False
  assert (report['reference_outputs_sha256'] == report['candidate_outputs_sha256']) is (fault == 'none')
  assert progress == [(150, int(fault != 'none'))]
  assert inputs[0][-1][:2] == (150, 149)
  assert inputs[1][-1][:2] == (150, 200 if fault == 'hidden' else 149)
  assert [x[2] for x in inputs[0]] == [x[2] for x in inputs[1]]
  row = report['recurrent']
  assert row['frames'] == 150 and row['elements'] == 150 * 2576
  if fault != 'none':
    assert row['first_difference'] == (150 if fault == 'last' else 149)
    assert row['signed_zeros'] == int(fault == 'signed')
    assert row['hidden_differences'] == int(fault != 'last')


@pytest.mark.parametrize('frames', [True, 0, -1, 5.1, 9002])
def test_no_empty_or_unbounded_cpu_runs(frames):
  with pytest.raises(ValueError):
    bench.compare(contract(), Queue, None, None, frames)


@pytest.mark.parametrize('original', [True, False])
def test_reused_buffers_match_allocating_jetlink_history(original):
  queues = pytest.importorskip('jetlink.queues')
  from jetlink.spec import spec_from_onnx
  spec = spec_from_onnx(str(Path(__file__).resolve().parents[4] / MODEL), frame_skip=4)
  assert spec.sha256 == MODEL_SHA
  queue, dest = fe.recurrent_buffers(spec, original=original)
  legacy = queues.PolicyQueues(spec)
  packed = np.zeros(spec.packed_nelem, np.float32)
  rng = np.random.default_rng(2019)
  for image, controls in fe.recurrent_stimuli(spec, 151):
    packed[:12] = controls
    packed[12:] = rng.uniform(-1, 1, size=spec.feat_dim)
    expected = bench.queued_inputs(legacy, image, packed, original=original)
    for a in dest.values():
      a.view(np.uint8).fill(255)
    queue.step_into(image, packed, dest)
    assert dest.keys() == expected.keys()
    for k, v in expected.items():
      assert dest[k].shape == v.shape and dest[k].dtype == v.dtype and dest[k].tobytes() == v.tobytes()
