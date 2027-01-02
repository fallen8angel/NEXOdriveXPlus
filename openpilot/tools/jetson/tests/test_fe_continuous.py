from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.jetson import fe_gelu as fe
from openpilot.tools.jetson.prepare_engine import MODEL
from openpilot.tools.jetson.tests.test_fe_paced_guard import simulate_readback, simulate_reset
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


@pytest.mark.parametrize('mode', ['full', 'partial', 'different_stride', 'different_bytes', 'first_byte', 'second_block', 'other_rng'])
def test_constant_frames_preserve_camera_stream_and_controls(monkeypatch, mode):
  shape = (2, 6, 128, 256) if mode != 'partial' else (2, 1, 1, 2)
  draws = 0
  flip = {'different_bytes': -1, 'first_byte': 0, 'second_block': 16384}.get(mode)

  class Counted(np.random.Generator):
    def integers(self, *args, **kwargs):
      nonlocal draws
      draws += 1
      if mode == 'different_stride':
        self.bit_generator.advance(1)
      result = super().integers(*args, **kwargs)
      if flip is not None:
        result.flat[flip] ^= 1
      return result

  engine = np.random.MT19937 if mode == 'other_rng' else np.random.PCG64
  reference = np.random.Generator(engine(2019))
  monkeypatch.setattr(np.random, 'default_rng', lambda seed: Counted(engine(seed)))
  frames = 17
  for i, (image, controls) in enumerate(fe.recurrent_stimuli(SimpleNamespace(warped_shape=shape), frames)):
    if mode == 'different_stride':
      reference.bit_generator.advance(1)
    expected = reference.integers(0, 256, shape, dtype=np.uint8)
    if flip is not None:
      expected.flat[flip] ^= 1
    if i % 5 == 0:
      expected.fill((i * 17) % 256)
    assert np.array_equal(image, expected)
    packed = np.zeros(12, np.float32)
    packed[i % 8] = 1
    packed[8:] = [1, 0, i / frames, -.125]
    assert packed.tobytes() == controls.tobytes()
  assert draws == (1 if mode == 'full' else frames)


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


def test_fe_queue_limits_temporary_indices_and_preserves_the_native_ring(monkeypatch):
  queues = pytest.importorskip('jetlink.queues')
  from jetlink.spec import spec_from_onnx
  spec = spec_from_onnx(str(Path(__file__).resolve().parents[4] / MODEL), frame_skip=4)
  queue, dest = fe.recurrent_buffers(spec, original=False)
  take, indices = np.take, []

  def bounded(table, src, *args, **kwargs):
    if table is queues._U8_TO_F16_BITS:
      indices.append(src.size)
    return take(table, src, *args, **kwargs)

  monkeypatch.setattr(np, 'take', bounded)
  raw = np.arange(np.prod(spec.warped_shape), dtype=np.uint8).reshape(spec.warped_shape)
  state = np.zeros(spec.packed_nelem, np.float32)
  queue.step_into(raw, state, dest)
  assert sum(indices) == raw.size and max(indices) <= 16384
  for channel, ring in zip(raw, (queue.img_q, queue.big_img_q), strict=True):
    assert isinstance(ring, queues.RingQueue) and ring.head == 1
    assert ring.buf[0].tobytes() == channel.astype(np.float16).tobytes()
    assert not np.shares_memory(ring.buf, raw)
  queue.reset()
  assert all(ring.head == 0 and not ring.buf.view(np.uint16).any() for ring in (queue.img_q, queue.big_img_q))


def test_static_candidate_uses_bounded_lut_for_every_image_byte(monkeypatch):
  queues = pytest.importorskip('jetlink.queues')
  from openpilot.tools.jetson import model_accuracy as accuracy
  take, chunks, cases = np.take, [], []
  inputs = [dict(name=k, shape=(1, 1, 1, 65537), dtype='UINT8') for k in ('img', 'big_img')]
  def convert(table, indices, *args, **kwargs):
    if table is queues._U8_TO_F16_BITS:
      chunks.append(indices.size)
    return take(table, indices, *args, **kwargs)

  class Recurrent(Exception):
    pass

  def reached(*args, **kwargs):
    raise Recurrent

  def check(group, feeds):
    assert group == 'static'
    original = accuracy.feeds_for_case({'inputs': inputs}, len(cases), bounded_memory=True)
    for name, image in feeds.items():
      assert image.dtype == np.float16 and image.tobytes() == original[name].astype(np.float16).tobytes()
    cases.append(group)

  monkeypatch.setattr(np, 'take', convert)
  monkeypatch.setattr(fe, 'recurrent_buffers', reached)
  with pytest.raises(Recurrent):
    fe._sequence({'inputs': inputs}, None, check, original=False)
  assert len(cases) == 8 and sum(chunks) == 8 * 2 * 65537 and max(chunks) <= 16384


@pytest.mark.parametrize('jetlink', [False, True])
def test_recurrent_images_are_released_before_the_next_draw(monkeypatch, jetlink):
  import weakref
  from openpilot.tools.jetson import model_accuracy as accuracy
  rng = np.random.default_rng(2019)
  previous = []
  def draw(*args, **kwargs):
    if previous:
      assert previous[-1]() is None
    value = rng.integers(*args, **kwargs)
    previous.append(weakref.ref(value))
    return value
  monkeypatch.setattr(accuracy, 'CASES', 0)
  monkeypatch.setattr(np.random, 'default_rng', lambda seed: SimpleNamespace(integers=draw))
  monkeypatch.setattr(fe, 'recurrent_buffers', lambda spec, **kw: (SimpleNamespace(step_into=lambda *args: None), {}))
  fe._sequence({}, contract(), lambda *args, **kwargs: np.zeros((1, 2576), np.float16), original=False, jetlink=jetlink)
  assert len(previous) == 140


@pytest.fixture(scope='module')
def small_spec():
  # Exercise the pinned wire format, six queues and full outputs cheaply.
  # Only the synthetic camera planes are smaller than the FE's.
  from dataclasses import replace
  pytest.importorskip('jetlink')
  from jetlink.spec import spec_from_onnx
  spec = spec_from_onnx(str(Path(__file__).resolve().parents[4] / MODEL), frame_skip=4)
  return replace(spec, input_shapes=dict(spec.input_shapes, img=(1, 12, 2, 4), big_img=(1, 12, 2, 4)))


@pytest.mark.parametrize('fault', ['none', 'input', 'reset', 'omit', 'tail', 'reversed'])
def test_continuous_jetlink_checks_each_call_and_charges_final_validation(small_spec, monkeypatch, fault):
  from openpilot.tools.jetson.fe_jetlink import Replay
  frames = 9001 if fault == 'none' else 150
  now, calls = 0, 0
  record = fe.record

  def check(*args):
    nonlocal now
    record(*args)
    if calls == frames:
      now += 49_000_000  # At the exact 50 ms boundary only after checking.

  monkeypatch.setattr(fe, 'record', check)

  def reference(feeds):
    assert feeds['img'].dtype == np.uint8
    out = np.zeros((1, 2576), np.float16)
    out[0, 1064] = 1.
    return dict(outputs=out)

  def candidate(feeds):
    nonlocal calls, now
    assert feeds['img'].dtype == np.float16
    calls += 1
    now += -1 if calls == frames and fault == 'reversed' else 1_000_000
    out = np.zeros((1, 2576), np.float16)
    out[0, 1064] = 1.
    if calls == frames and fault == 'tail':
      out[0, -1] = -0.
    return dict(outputs=out)

  class Session(Replay):
    def exchange(self, image, state, reset, call):
      assert reset is (self.completed == 0)
      assert state[12] == int(not reset)
      if self.completed == 148 and fault == 'reset':
        reset = True
      if self.completed == frames - 1 and fault == 'omit':
        self.completed += 1
        return reference({'img': image})
      return super().exchange(image, state, reset, call)

    def run(self):
      if self.completed == 148 and fault == 'input':
        self.inputs['features_buffer'].view(np.uint16).flat[-1] ^= 1
      return super().run()

  link = Session(small_spec)

  def play():
    return bench.compare(small_spec, None, reference, candidate, frames, link=link, clock=lambda: now)

  if fault in ('input', 'reset', 'omit', 'reversed'):
    with pytest.raises(ValueError, match='clock' if fault == 'reversed' else 'history'):
      play()
    if fault == 'input':
      assert calls == 148
    return
  report = play()
  assert report['bit_exact'] is (fault == 'none')
  assert report['gpu_verified'] is False
  assert report['recurrent']['elements'] == 2576 * frames
  assert report['jetlink_frames'] == report['verified_inputs'] == calls == frames
  assert report['jetlink_resets'] == 1 and len(report['inputs_sha256']) == 64
  assert report['candidate_ms']['maximum'] == 1 and report['output_check_ms']['maximum'] == 49
  assert report['pair_ms']['maximum'] == 50 and report['pairs_at_least_50_ms'] == 1
  if fault == 'tail':
    assert report['recurrent']['signed_zeros'] == 1 and report['recurrent']['first_difference'] == frames
  with pytest.raises(ValueError, match='fresh'):
    play()


@pytest.mark.parametrize('when', ['request', 'response'])
@pytest.mark.parametrize('word', [0, -1])
def test_raw_fp32_state_damage_cannot_hide_in_fp16_rounding(small_spec, when, word):
  from openpilot.tools.jetson.fe_jetlink import Replay
  calls = 0

  class Damaged(Replay):
    def exchange(self, image, state, reset, call):
      last = self.completed == 148
      if last and when == 'request':
        state.view(np.uint32)[word] ^= 1
      result = super().exchange(image, state, reset, call)
      if last and when == 'response':
        state.view(np.uint32)[word] ^= 1
      return result

  def constant(feeds):
    return {'outputs': np.zeros((1, 2576), np.float16)}

  def candidate(feeds):
    nonlocal calls
    calls += 1
    return constant(feeds)

  with pytest.raises(ValueError, match='state.*149'):
    bench.compare(small_spec, None, constant, candidate, 149, link=Damaged(small_spec))
  assert calls == (148 if when == 'request' else 149)


@pytest.mark.parametrize('bad', [False, -1, 0., 1 << 64])
def test_bad_start_cannot_enter_continuous_clock(bad):
  ticks = iter([bad, *range(1, 20)])
  def output(feeds):
    return {'outputs': np.zeros((1, 2576), np.float16)}
  with pytest.raises(ValueError, match='clock'):
    bench.compare(contract(), Queue, output, output, 1, clock=lambda: next(ticks))


def test_slow_frames_keep_correlated_stages_and_summary(small_spec, monkeypatch):
  from openpilot.tools.jetson.fe_jetlink import Replay
  now = 0
  stimuli, input_hash, record = fe.recurrent_stimuli, fe._input_hash, fe.record
  cpu_ticks = iter((0, 100_000, 400_000, 550_000, 800_000, 1_000_000))
  monkeypatch.setattr(bench, 'thread_time_ns', lambda: next(cpu_ticks))

  def draw(spec, frames):
    nonlocal now
    for i, pair in enumerate(stimuli(spec, frames)):
      now += [1, 50, 1][i] * 1_000_000
      yield pair

  def fingerprint(feeds, *, original=False):
    nonlocal now
    now += (2 if original else 3) * 1_000_000
    return input_hash(feeds, original=original)

  class Delayed(Replay):
    def exchange(self, image, state, reset, call):
      nonlocal now
      now += 4_000_000
      response = super().exchange(image, state, reset, call)
      self.client.last_timings = (0, self.completed * 100, 1000)
      now += 5_000_000
      return response

  def check(*args):
    nonlocal now
    record(*args)
    if args[0]['recurrent']['frames'] == 3:
      now += 34_000_000

  def constant(feeds):
    return {'outputs': np.zeros((1, 2576), np.float16)}

  def candidate(feeds):
    nonlocal now
    now += 1_000_000
    return constant(feeds)

  monkeypatch.setattr(fe, 'recurrent_stimuli', draw)
  monkeypatch.setattr(fe, '_input_hash', fingerprint)
  monkeypatch.setattr(fe, 'record', check)
  result = bench.compare(small_spec, None, constant, candidate, 3, link=Delayed(small_spec), clock=lambda: now)
  assert result['pairs_at_least_50_ms'] == 2 and result['jetlink_ms']['maximum'] == 9
  assert result['slow_frame_queue_us'] == {2: 200, 3: 300}
  assert result['slow_frame_candidate_hash_thread_ns'] == {2: 150_000, 3: 200_000}
  assert result['server_queue_ms']['maximum'] == .3
  slow = result['slow_pairs_ns']
  assert [(x['frame'], x['pair']) for x in slow] == [(2, 65_000_000), (3, 50_000_000)]
  assert slow[0]['stimulus'] == 50_000_000 and slow[0]['output_check'] == 0
  assert slow[1]['stimulus'] == 1_000_000 and slow[1]['output_check'] == 34_000_000
  for row in slow:
    assert (row['reference_hash'], row['candidate_hash']) == (2_000_000, 3_000_000)
    assert (row['request'], row['reply']) == (4_000_000, 5_000_000)
    assert row['pair'] == sum(v for k, v in row.items() if k not in ('pair', 'frame'))


def test_wait_and_setup_are_inside_deadline_and_logged_after_playback(monkeypatch):
  now = 0
  emitted = []
  worker = bench.ThreadPoolExecutor

  class Delayed(worker):
    def submit(self, func, feeds):
      nonlocal now
      now += 7_000_000
      future = super().submit(func, feeds)

      def wait():
        nonlocal now
        result = future.result()
        now += 22_000_000
        return result

      return SimpleNamespace(result=wait)

  def cpu(feeds):
    return {'outputs': np.zeros((1, 2576), np.float16)}

  def candidate(feeds):
    nonlocal now
    assert not emitted
    now += 21_000_000
    return cpu(feeds)

  def collect(row):
    nonlocal now
    emitted.append(row)
    now += 100_000_000

  monkeypatch.setattr(bench, 'ThreadPoolExecutor', Delayed)
  report = bench.compare(contract(), Queue, cpu, candidate, 2, clock=lambda: now, on_slow=collect)
  assert [row['frame'] for row in emitted] == [1, 2]
  assert all(row['submit'] == 7_000_000 and row['reference_wait'] == 22_000_000 for row in emitted)
  assert report['pairs_at_least_50_ms'] == 2 and report['elapsed_s'] == .1
  assert 'slow_pairs_ns' not in report and 'jetlink_ms' not in report


@pytest.mark.parametrize('change', [-1, 1, None])
def test_missing_or_extra_stimulus_rejected(change, monkeypatch):
  inputs = fe.recurrent_stimuli

  def cpu(feeds):
    return {'outputs': np.zeros((1, 2576), np.float16)}

  def altered(spec, frames):
    yield from inputs(spec, frames + (change or 0))
    if change is None:
      yield None

  monkeypatch.setattr(fe, 'recurrent_stimuli', altered)
  with pytest.raises(ValueError, match='stimulus'):
    bench.compare(contract(), Queue, cpu, cpu, 3)


def test_continuous_charges_final_stimulus_count(monkeypatch):
  now = 0
  generate = fe.recurrent_stimuli

  def delayed_end(spec, n):
    nonlocal now
    yield from generate(spec, n)
    now += 49_000_000

  def candidate(feeds):
    nonlocal now
    now += 1_000_000
    return _zero(feeds)

  monkeypatch.setattr(fe, 'recurrent_stimuli', delayed_end)
  report = bench.compare(contract(), Queue, _zero, candidate, 2, clock=lambda: now)
  assert not report['within_pair_budget']
  assert report['pairs_at_least_50_ms'] == 1
  assert report['slow_pairs_ns'][0]['stimulus'] == 49_000_000


def _zero(feeds):
  return {'outputs': np.zeros((1, 2576), np.float16)}


@pytest.mark.parametrize('fault', ['none', 'source', 'candidate', 'version', 'provider', 'exit', 'late', 'trial_late',
                                   'source_drift', 'candidate_drift', 'source_swap', 'candidate_swap'])
def test_serial_cpu_handoff_and_cli_deadline(monkeypatch, small_spec, fault, capsys):
  import sys
  import jetlink.spec
  from openpilot.tools.jetson import fe_study, fe_ort
  sessions = []
  closed = []
  now = [0]

  class Backend:
    def __init__(self, path, **options):
      self.source = path.name not in ('test.onnx', 'trial.onnx')
      if not self.source and fault == 'trial_late':
        assert path.name == 'trial.onnx' and options.pop('disable_prepacking') is True
      if not self.source and fault != 'exit':
        assert closed == [True]
      assert options == dict(threads=1, bounded_memory=True)
      sessions.append(self.source)
      options = SimpleNamespace(intra_op_num_threads=1, inter_op_num_threads=1, graph_optimization_level=0,
                                enable_cpu_mem_arena=False, enable_mem_pattern=False)
      self.session = SimpleNamespace(get_providers=lambda: ['CUDA'] if fault == 'provider' else ['CPUExecutionProvider'],
                                     get_session_options=lambda: options)
      self.evidence = dict(version='foreign' if fault == 'version' else fe_ort.VERSION, graph_optimization='disabled')
      self.fp16_images = set() if self.source else {'img', 'big_img'}

    def run(self, feeds):
      role = 'source' if self.source else 'candidate'
      if fault == role + '_drift':
        self.session.get_providers = lambda: ['CUDAExecutionProvider']
      if fault == role + '_swap':
        self.session = SimpleNamespace(get_providers=lambda: ['CPUExecutionProvider'])
      if not self.source:
        now[0] += 50_000_000 if fault in ('late', 'exit', 'trial_late') else 1
      return _zero(feeds)

    def close(self):
      closed.append(self.source)

  def fingerprint(path):
    if path.name == 'test.onnx':
      return 'changed' if fault == 'candidate' else fe.CANDIDATE
    return 'changed' if fault == 'source' and closed else MODEL_SHA

  compare = bench.compare
  monkeypatch.setattr(bench, 'compare', lambda *a, **kw: compare(*a, **kw, clock=lambda: now[0]))
  monkeypatch.setattr(bench, 'CPUReference', Backend)
  monkeypatch.setattr(bench, 'digest', fingerprint)
  monkeypatch.setattr(bench.platform, 'machine', lambda: 'x86_64')
  monkeypatch.setattr(fe_study, 'verify_vendor_files', lambda path: None)
  monkeypatch.setattr(fe, 'export', lambda *_: dict(onnx=Path('test.onnx')))
  monkeypatch.setattr(fe, 'PACED_FRAMES', 3)
  monkeypatch.setattr(jetlink.spec, 'spec_from_onnx', lambda *a, **kw: small_spec)
  args = ['fe_continuous'] if fault == 'exit' else ['fe_continuous', '--separate']
  if fault == 'trial_late':
    from contextlib import nullcontext
    from openpilot.tools.nexo_usb import fe_cpu_weights
    args.append('--cpu-weight-trial')

    def export_trial(candidate):
      assert candidate.name == 'test.onnx' and closed == [True]
      return nullcontext((Path('trial.onnx'), dict(cpu_plan_sha256='a'*64, cpu_weights_sha256='b'*64)))

    monkeypatch.setattr(fe_cpu_weights, 'weight_trial', export_trial)
  monkeypatch.setattr(sys, 'argv', args)
  if fault.endswith(('_swap', '_drift')):
    with pytest.raises(ValueError, match='backend'):
      bench.main()
    assert closed == sessions == ([True] if fault.startswith('source') else [True, False])
    return
  if fault in ('version', 'provider', 'source', 'candidate'):
    with pytest.raises(ValueError, match='backend|model changed'):
      bench.main()
    assert closed == sessions and False not in sessions
    return
  assert bench.main() == int(fault in ('late', 'exit', 'trial_late'))
  import json
  report = json.loads(capsys.readouterr().out.splitlines()[-1])
  assert report['bit_exact'] and report['gpu_verified'] is False
  assert report['within_pair_budget'] is (fault == 'none')
  if fault == 'trial_late':
    assert report['cpu_weight_trial'] and report['cpu_prepacking'] is False
    assert report['base_candidate_sha256'] == fe.CANDIDATE and 'candidate_sha256' not in report
    assert report['cpu_plan_sha256'] == 'a'*64 and report['cpu_weights_sha256'] == 'b'*64
  else:
    assert report['candidate_sha256'] == fe.CANDIDATE and 'cpu_plan_sha256' not in report
  if fault != 'exit':
    assert report['reference_payload_bytes'] == 3 * (2 * 32 + 2576 * 2)
    assert closed == sessions == [True, False]


@pytest.mark.parametrize('fault', ['output', 'missing', 'order', 'shape', 'process', 'machine', 'bind', 'control', 'nonfinite'])
def test_separate_reference_rejects_mixed_evidence(small_spec, monkeypatch, fault):
  from dataclasses import replace
  from openpilot.tools.jetson.fe_jetlink import Replay
  if fault == 'nonfinite':
    with pytest.raises(ValueError, match='finite'):
      bench._capture(small_spec, 3, lambda _: dict(outputs=np.full((1, 2576), np.nan, np.float16)))
    return
  ref = bench._capture(small_spec, 3, _zero)
  assert all(type(row) is bytes for row in ref.rows)
  if fault == 'output':
    ref = ref._replace(rows=(*ref.rows[:-1], ref.rows[-1][:-1] + b'\x80'))
  if fault == 'missing':
    ref = ref._replace(rows=ref.rows[:-1])
  if fault == 'order':
    ref = ref._replace(rows=ref.rows[::-1])
  if fault == 'shape':
    small_spec = replace(small_spec, checkpoint='other')
  if fault == 'process':
    monkeypatch.setattr(bench.os, 'getpid', lambda: -1)
  if fault == 'machine':
    monkeypatch.setattr(bench.platform, 'machine', lambda: 'another processor')
  if fault == 'bind':
    monkeypatch.setattr(fe, 'CANDIDATE', 'f'*64)
  if fault == 'control':
    stimuli = fe.recurrent_stimuli
    def change(spec, frames):
      for image, packed in stimuli(spec, frames):
        packed.view(np.uint32)[0] ^= 1
        yield image, packed
    monkeypatch.setattr(fe, 'recurrent_stimuli', change)
  with pytest.raises(ValueError, match='reference|stimulus'):
    bench.compare(small_spec, None, ref, lambda _: pytest.fail('unexpected launch'), 3, link=Replay(small_spec))


def test_serial_history_crosses_148_detects_last_signed_zero_and_timeout(small_spec, monkeypatch):
  from openpilot.tools.jetson.fe_jetlink import Replay
  n = 9001
  now = calls = seen = 0

  def original(feeds):
    nonlocal seen
    seen += 1
    values = _zero(feeds)
    values['outputs'][0, 1064] = seen % 251
    return values

  def candidate(feeds):
    nonlocal now, calls
    calls += 1
    now += 1_000_000
    values = _zero(feeds)
    values['outputs'][0, 1064] = calls % 251
    if calls == n:
      values['outputs'][0, 1575] = -0.
    return values

  record = fe.record
  def check(*args):
    nonlocal now
    record(*args)
    if calls == n:
      now += 49_000_000

  saved = bench._capture(small_spec, n, original)
  monkeypatch.setattr(fe, 'record', check)
  monkeypatch.setattr(bench, 'ThreadPoolExecutor', lambda **kw: pytest.fail('concurrent reference'))
  report = bench.compare(small_spec, None, saved, candidate, n, link=Replay(small_spec), clock=lambda: now)
  row = report['recurrent']
  assert calls == seen == report['verified_inputs'] == report['jetlink_frames'] == n and report['jetlink_resets'] == 1
  assert row['elements'] == 2576 * n and row['first_difference'] == n and row['hidden_differences'] == row['different_values'] == 1
  assert row['max_abs_error'] == 0. and row['signed_zeros'] == 1
  assert report['pairs_at_least_50_ms'] == 1 and report['slow_pairs_ns'][0]['frame'] == n
  assert report['bit_exact'] is report['within_pair_budget'] is report['gpu_verified'] is False


def test_reference_hash_never_remaps_pixel_255_with_a_short_table(monkeypatch):
  pixels = np.array([0, 254, 255], dtype=np.uint8)
  arange = np.arange
  monkeypatch.setattr(np, 'arange', lambda *args, **kwargs: arange(*args, **kwargs)[:-1])
  with pytest.raises(ValueError, match='reference camera table'):
    fe._input_hash({'img': pixels}, original=True)


def test_reference_hash_uses_all_uint8_values_and_unaligned_tail(monkeypatch):
  # This check must be independent of the candidate's conversion table.
  raw = np.arange(3 * 6144 + 7, dtype=np.uint8)
  feeds = {'img': raw, 'big_img': raw[::-1].copy(), 'controls': np.array([-0., 0.], np.float16)}
  expected = fe._input_hash({k: v.astype(np.float16) for k, v in feeds.items()})
  arange, sizes, buffers = np.arange, [], []
  full = []

  class Table(np.ndarray):
    def take(self, indices, *, out, mode):
      sizes.append(indices.size)
      assert indices.dtype == np.intp
      buffers.append(indices.base)
      if indices.size == 6144:
        full.append((indices, out))
      assert out.nbytes + indices.size * np.dtype(np.intp).itemsize <= 61440
      return super().take(indices, out=out, mode=mode)

  monkeypatch.setattr(np, 'arange', lambda *args, **kwargs: arange(*args, **kwargs).view(Table))
  monkeypatch.setattr(np, 'take', lambda *args, **kwargs: pytest.fail('per-block dispatch'))
  assert fe._input_hash(feeds, original=True) == expected
  assert sum(sizes) == raw.size * 2
  assert buffers[0] is not None and all(buf is buffers[0] for buf in buffers)
  assert len(full) == 6 and all(i is full[0][0] and o is full[0][1] for i, o in full)
  raw[-1] ^= 1
  assert fe._input_hash(feeds, original=True) != expected


@pytest.mark.parametrize('fault', ['none', 'hidden', 'readback', 'history', 'restart', 'damaged', 'last', 'early', 'watchdog',
                                   'mutate', 'swap_counter', 'request_time', 'exhausted', 'just_in_time', 'masked_hidden', 'masked_tail',
                                   'queue_image', 'queue_control', 'queue_feedback', 'native', 'native_bit', 'native_setup',
                                   'sleep_control', 'sleep_feature', 'sleep_tail',
                                   'seq_repeat', 'seq_skip', 'seq_queued', 'seq_cancel', 'seq_tail', 'seq_dead', 'seq_close'])
def test_uninterrupted_paced_protocol(small_spec, monkeypatch, fault):
  from openpilot.tools.jetson import engine_experiments, fe_jetlink
  # One full-length run. Shorten fault injection only, without changing the per-frame period.
  frames = 9001 if fault == 'none' else 150
  masked = {'masked_hidden': (149, 1575), 'masked_tail': (frames, -1)}.get(fault)
  monkeypatch.setattr(fe, 'PACED_FRAMES', frames)
  now = calls = seen = 0
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))

  def predict(index):
    values = _zero(None)
    values['outputs'][0, 1064] = index % 251
    return values

  def cpu(feeds):
    nonlocal seen
    seen += 1
    return predict(seen)

  sleeping = {'sleep_control': (14, 8), 'sleep_feature': (64, -1), 'sleep_tail': (frames, -1)}.get(fault)

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9)
    if sleeping and calls + 1 == sleeping[0]:
      # A stale writable view during the slot wait can change a raw FP32
      # word that rounds back to its original value in the FP16 queues.
      pending.view(np.uint32)[sleeping[1]] ^= 1

  def run(feeds, *, expected, before_launch):
    nonlocal now, calls
    if fault == 'mutate' and calls == 148:
      feeds['features_buffer'].view(np.uint16).flat[-1] ^= 1
    if fault == 'swap_counter' and calls == 148:
      run.io_readbacks = lambda: -1
    if fault == 'early' and calls == 148:
      now += fe.PERIOD_NS
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    calls += 1
    now += 2_000_000
    output = predict(calls)
    assert output['outputs'].tobytes() == expected
    if fault == 'hidden' and calls == 149:
      output['outputs'].view(np.uint16)[0, 1575] ^= 1
    if masked and calls == masked[0]:
      output['outputs'].view(np.uint16)[0, masked[1]] ^= 0x8000
    return output

  if masked:
    # Simulate a shared engine buffer overwritten before Jetlink serializes it.
    # The wire alone now matches the CPU reference despite an incorrect FP16 sign.
    original_run = fe_jetlink.Replay.run

    def overwrite(self):
      values = original_run(self)
      if calls == masked[0]:
        values['outputs'].view(np.uint16)[0, masked[1]] ^= 0x8000
      return values

    monkeypatch.setattr(fe_jetlink.Replay, 'run', overwrite)

  run.targeted_reset = True
  run.io_readbacks = lambda: 444 + calls - int(fault == 'readback' and calls == 149)
  saved = bench._capture(small_spec, frames, cpu)
  if sleeping:
    pending = None
    stimulus_hash = bench._stimulus_hash

    def capture(image, state):
      nonlocal pending
      pending = state
      return stimulus_hash(image, state)

    monkeypatch.setattr(bench, '_stimulus_hash', capture)
  if fault == 'damaged':
    saved = saved._replace(rows=saved.rows[::-1])
  if fault in ('exhausted', 'just_in_time'):
    generate = fe.recurrent_stimuli

    def delayed_end(spec, n):
      nonlocal now
      yield from generate(spec, n)
      now += 48_000_000 - int(fault == 'just_in_time')

    monkeypatch.setattr(fe, 'recurrent_stimuli', delayed_end)
  native = fault.startswith('native')
  if native:
    import sys
    from openpilot.tools.nexo_usb import fe_input_cast
    if sys.platform != 'linux' or not Path('/usr/bin/cc').is_file():
      pytest.skip('Linux compiler needed for optional camera experiment')
    build = fe_input_cast.native_u8_to_f16

    def load():
      nonlocal now
      convert = build()
      if fault == 'native_setup':
        now += 1  # The original watch budget exactly covered all slots.
      def cast(source, dest):
        convert(source, dest)
        if fault == 'native_bit' and calls == 148:
          dest.view(np.uint16).flat[-1] ^= 1
      return cast

    monkeypatch.setattr(fe_input_cast, 'native_u8_to_f16', load)

  record, exchange = fe.record, fe_jetlink.Replay.exchange

  def check(*args):
    nonlocal now
    record(*args)
    if fault == 'last' and calls == frames:
      now += 48_000_000

  def request(self, image, state, reset, call):
    nonlocal now
    if fault == 'request_time' and calls == 148:
      now += fe.PERIOD_NS
    assert reset == (calls == 0)
    assert state[12] == calls % 251
    if fault == 'history' and calls == 148:
      state.view(np.uint32)[12] ^= 1
    if fault.startswith('seq_') and calls == 148:
      # A broken client counter changes both the wire request and the
      # expected reply. Keep the frame ID, all inputs and outputs valid.
      if fault == 'seq_repeat':
        monkeypatch.setattr(self.client, '_next_seq', lambda: self.client.seq)
      elif fault == 'seq_skip':
        self.client.seq += 1
      elif fault in ('seq_queued', 'seq_cancel'):
        queues = self.session.host.loaded.queues
        step = queues.step_into
        def alter(*args):
          step(*args)
          if fault == 'seq_cancel':
            self.client.dead = True
          else:
            self.client.seq -= 1

        monkeypatch.setattr(queues, 'step_into', alter)
      else:
        receive = self.client.infer_end
        def finish(seq):
          output = receive(seq)
          if calls == frames:
            if fault == 'seq_close':
              self.client.t.close()
            elif fault == 'seq_dead':
              self.client.dead = True
            else:
              self.client.seq = 0
          return output

        monkeypatch.setattr(self.client, 'infer_end', finish)
    output = exchange(self, image, state, reset, call)
    if fault == 'restart' and calls == 149:
      self.resets += 1
    return output

  monkeypatch.setattr(fe, 'record', check)
  monkeypatch.setattr(fe_jetlink.Replay, 'exchange', request)
  def play():
    return bench.paced_continuous(small_spec, saved, run, plan_sha256='c' * 64, sleep=wait,
                                  deadline_ns=frames * fe.PERIOD_NS - int(fault == 'watchdog'), native_cast=native)

  if sleeping:
    with pytest.raises(ValueError, match='read-only'):
      play()
    assert calls == sleeping[0] - 1
    return
  if fault.startswith('seq_'):
    with pytest.raises(fe_jetlink.LinkError, match='sequence'):
      play()
    assert calls == (frames if fault in ('seq_tail', 'seq_dead', 'seq_close') else 148)
    return
  if fault.startswith('queue_'):
    from jetlink.queues import PolicyQueues
    step = PolicyQueues.step_into
    broken = 150 if fault == 'queue_feedback' else 149

    def overwrite_input(self, warped, packed, destination):
      if calls == broken - 1:
        # A one-bit FP32 change can disappear when the original queue
        # converts to FP16. Even an ignored history row must be immutable.
        if fault == 'queue_image':
          warped.flat[-1] ^= 1
        else:
          packed.view(np.uint32)[0 if fault == 'queue_control' else -1] ^= 1
      return step(self, warped, packed, destination)

    monkeypatch.setattr(PolicyQueues, 'step_into', overwrite_input)
    with pytest.raises(ValueError, match='read-only'):
      play()
    assert calls == broken - 1
    return
  if masked:
    with pytest.raises(fe_jetlink.LinkError, match='response changed'):
      play()
    assert calls == masked[0]
    return
  errors = {'native_bit': ('input history', 148), 'native_setup': ('watchdog', 0),
            'mutate': ('read-only', 148), 'swap_counter': ('readback', 149),
            'damaged': ('reference', 0), 'history': ('read-only', 148), 'readback': ('readback', 149),
            'restart': ('history', 149), 'watchdog': ('watchdog', 0)}
  if fault in errors:
    reason, stop = errors[fault]
    with pytest.raises((TimeoutError, ValueError), match=reason):
      play()
    assert calls == stop
    return
  result = play()
  assert seen == frames
  assert result['native_cast'] is native
  assert result['continuous_checks_passed'] is (fault in ('none', 'just_in_time', 'native'))
  assert result['gpu_verified'] is result['driving_approved'] is result['physical_hud_verified'] is False
  assert not fe.paced_passed(result, require_jetlink=True)
  assert result['jetlink_resets'] == 1 and calls == result['io_readbacks'] == result['jetlink_frames']
  if native:
    assert calls == frames and result['outputs']['different_values'] == 0
  elif fault == 'none':
    assert calls == 9001 and result['outputs']['elements'] == 23186576 and len(result['continuous_sha256']) == 64
    assert now == 450_002_000_000 and result['max_work_ns'] == 2_000_000
  elif fault == 'hidden':
    assert calls == result['outputs']['first_difference'] == 149 and result['outputs']['hidden_differences'] == 1
  elif fault == 'request_time':
    assert calls == 148 and result['timing_failure_frame'] == 149
    assert result['dispatch_offset_ns'] == 0 and result['client_start_offset_ns'] == fe.PERIOD_NS
    assert 'send_copy_offset_ns' not in result and 'send_offset_ns' not in result
    assert 'queue_start_offset_ns' not in result and 'hash_start_offset_ns' not in result
    assert 'hash_offset_ns' not in result
  elif fault == 'early':
    assert calls == 148 and result['timing_failure_frame'] == 149
  elif fault == 'just_in_time':
    assert calls == frames and result['max_work_ns'] == 49_999_999
  elif fault in ('last', 'exhausted'):
    assert calls == result['timing_failure_frame'] == frames and result['max_work_ns'] == 50_000_000


@pytest.mark.parametrize('word', [8, -1])
def test_cpu_reference_preserves_fingerprinted_words(small_spec, monkeypatch, word):
  from jetlink.queues import PolicyQueues
  push = PolicyQueues.step_into
  calls = 0

  def damage(queue, image, packed, feeds):
    if calls == 148:
      packed.view(np.uint32)[word] ^= 1
    push(queue, image, packed, feeds)

  def run(feeds):
    nonlocal calls
    calls += 1
    return _zero(feeds)

  monkeypatch.setattr(PolicyQueues, 'step_into', damage)
  with pytest.raises(ValueError, match='read-only'):
    bench._capture(small_spec, 149, run)
  assert calls == 148


@pytest.mark.parametrize('staged', [False, True])
@pytest.mark.parametrize('side', ['source', 'candidate'])
def test_fingerprinted_cpu_history_cannot_be_changed_during_call(small_spec, staged, side):
  from openpilot.tools.jetson.fe_jetlink import Replay
  counts = {'source': 0, 'candidate': 0}

  def build(role):
    def run(feeds):
      counts[role] += 1
      if role == side and counts[role] == 149:
        feeds['features_buffer'].view(np.uint16).flat[-1] ^= 1
      return _zero(feeds)
    return run

  source = build('source')
  with pytest.raises(ValueError, match='read-only'):
    if staged:
      source = bench._capture(small_spec, 150, source)
    bench.compare(small_spec, None, source, build('candidate'), 150, link=Replay(small_spec))
  assert counts[side] == 149


@pytest.mark.parametrize('pos', [0, 15, 16, 31, 32, 35])
def test_plane_byte_boundaries(pos):
  from openpilot.tools.jetson import fe_jetlink as link
  image, state = np.arange(32, dtype=np.uint8), np.array([-0.], dtype=np.float32)
  header = link.P.HEADER_SIZE
  body = header + link.P.INFER_REQ_SIZE
  buf = bytearray(body) + image.tobytes() + state.tobytes()
  buf[body + pos] ^= 1
  marks = []
  with pytest.raises(link.LinkError, match='input bytes changed'):
    link._check_input_bytes(buf, memoryview(buf)[header:], image, state, marks.append)
  assert marks == ['input_first_plane_offset_ns', 'input_image_checked_offset_ns'][:pos // 16]


@pytest.mark.parametrize('fault', ['none', 'send', 'parse', 'reverse', 'queue', 'skip_send', 'duplicate_send', 'duplicate_queue', 'queue45',
                                   'skip_copy_start', 'skip_copy_image', 'skip_copy_second', 'skip_copy_state', 'skip_copy_end', 'extra_copy', 'replace_copy',
                                   'plane_deadline', 'plane_reverse', 'skip_plane', 'duplicate_plane',
                                   'header46', 'bytes46', 'image_deadline', 'image_reverse', 'rewind', 'skip_header', 'skip_image', 'duplicate_bytes'])
def test_request_deadline_protects_history(small_spec, monkeypatch, fault):
  from jetlink.queues import PolicyQueues
  from openpilot.tools.jetson import engine_experiments, fe_jetlink
  # Frame 46 reached send completion at 31.596333 ms and the queue at
  # 57.514282 ms. Inject that gap on either side of byte verification.
  split = fault in ('header46', 'bytes46')
  completed = 45 if split else 44 if fault == 'queue45' else 209
  frames = completed + 2
  monkeypatch.setattr(fe, 'PACED_FRAMES', frames)
  now = calls = queued = 0
  saved = bench._capture(small_spec, frames, _zero)
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9)
    if calls == completed:
      now += 31_312_991 if split else 17_887_163 if fault == 'queue45' else 3_676_996

  def run(feeds, *, expected, before_launch):
    nonlocal now, calls
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    calls += 1
    now += 2_000_000
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  begin, receive, advance = fe_jetlink.JetlinkClient.infer_begin, fe_jetlink._Loop.recv, PolicyQueues.step_into

  def send(*args, **kwargs):
    nonlocal now
    seq = begin(*args, **kwargs)
    if calls == completed:
      now += 283_342 if split else {'send': 81_516_017, 'queue45': 9_990_548}.get(fault, 0)
    return seq

  def recv(*args, **kwargs):
    nonlocal now
    message = receive(*args, **kwargs)
    if calls == completed and message.msg_type == fe_jetlink.P.Msg.INFER_REQ:
      now += {'parse': 46_323_004, 'reverse': -1, 'queue45': 124_068, 'header46': 25_917_949, 'rewind': -1}.get(fault, 0)
    return message

  checked = 0
  compare = fe_jetlink._check_input_bytes

  def check(buf, payload, image, state, *args):
    nonlocal checked, now
    checked += 1
    if calls == completed and fault in ('plane_deadline', 'plane_reverse', 'image_deadline', 'image_reverse'):
      class DelayedImage(bytearray):
        def startswith(self, source, *bounds):
          nonlocal now
          assert source is not state, 'state checked after the camera deadline'
          assert source.obj is image and source.nbytes == image.nbytes // 2
          first = bounds[0] == header + fe_jetlink.P.INFER_REQ_SIZE
          assert first or not fault.startswith('plane_'), 'second camera read after expiry'
          result = super().startswith(source, *bounds)
          if first == fault.startswith('plane_'):
            now += 46_323_004 if fault.endswith('deadline') else -1
          return result
      buf = DelayedImage(buf)
      header = fe_jetlink.P.HEADER_SIZE
      payload = memoryview(buf)[header:header + payload.nbytes]
    compare(buf, payload, image, state, *args)
    if calls == completed:
      now += {'bytes46': 25_917_949, 'rewind': 1}.get(fault, 0)

  monkeypatch.setattr(fe_jetlink, '_check_input_bytes', check)

  def step(*args):
    nonlocal now, queued
    queued += 1
    advance(*args)
    if queued == completed + 1:
      # Reproduce the observed queue interval 28.001779 to 59.955167 ms.
      now += {'queue': 81_516_017, 'queue45': 31_953_388}.get(fault, 0)

  monkeypatch.setattr(fe_jetlink.JetlinkClient, 'infer_begin', send)
  monkeypatch.setattr(fe_jetlink._Loop, 'recv', recv)
  monkeypatch.setattr(PolicyQueues, 'step_into', step)
  def play():
    return bench.paced_continuous(small_spec, saved, run, plan_sha256='c' * 64, sleep=wait, deadline_ns=960 * 10**9)

  if fault in ('skip_send', 'duplicate_send', 'duplicate_queue', 'skip_copy_start', 'skip_copy_image', 'skip_copy_second', 'skip_copy_state', 'skip_copy_end',
               'extra_copy', 'replace_copy', 'skip_header', 'skip_plane', 'duplicate_plane', 'skip_image', 'duplicate_bytes'):
    original = fe_jetlink.Replay.exchange
    def altered(link, *args):
      checkpoint = link.request_checkpoint
      copies = 0
      def injected(key, *progress):
        nonlocal copies
        if key == 'send_copy_offset_ns':
          copies += 1
          if fault == 'replace_copy' and copies == 1:
            return
          if (fault == 'extra_copy' and copies == 1) or (fault == 'replace_copy' and copies == 2):
            checkpoint(key, *progress)
          if copies == {'skip_copy_start': 1, 'skip_copy_image': 2, 'skip_copy_second': 3, 'skip_copy_state': 4, 'skip_copy_end': 5}.get(fault):
            return
        if (fault, key) in (('skip_send', 'send_offset_ns'), ('skip_header', 'request_header_offset_ns'),
                            ('skip_plane', 'input_first_plane_offset_ns'), ('skip_image', 'input_image_checked_offset_ns')):
          return
        checkpoint(key, *progress)
        if (fault, key) in (('duplicate_queue', 'queue_start_offset_ns'), ('duplicate_send', 'send_offset_ns'),
                           ('duplicate_plane', 'input_first_plane_offset_ns'), ('duplicate_bytes', 'input_checked_offset_ns')):
          checkpoint(key, *progress)
      if calls == completed:
        link.request_checkpoint = injected
      return original(link, *args)
    monkeypatch.setattr(fe_jetlink.Replay, 'exchange', altered)
    with pytest.raises(ValueError, match='request timing'):
      play()
    assert calls == queued == completed
    return
  result = play()
  assert result['continuous_checks_passed'] is (fault == 'none')
  if fault == 'none':
    assert queued == calls == frames and result['outputs']['different_values'] == 0
    return
  assert calls == result['io_readbacks'] == result['jetlink_frames'] == completed
  assert queued == completed + (fault in ('queue', 'queue45'))
  assert result['timing_failure_frame'] == completed + 1 and result['late'] == 1
  if fault in ('plane_deadline', 'plane_reverse'):
    assert checked == completed + 1
    assert result['input_first_plane_offset_ns'] == (50_000_000 if fault == 'plane_deadline' else 3_676_995)
    assert 'input_image_checked_offset_ns' not in result and 'input_checked_offset_ns' not in result and 'queue_start_offset_ns' not in result
    return
  if fault in ('image_deadline', 'image_reverse'):
    assert result['input_first_plane_offset_ns'] == 3_676_996
    assert checked == completed + 1
    assert result['input_image_checked_offset_ns'] == (50_000_000 if fault == 'image_deadline' else 3_676_995)
    assert 'input_checked_offset_ns' not in result and 'queue_start_offset_ns' not in result
    return
  assert checked == completed + (fault in ('bytes46', 'queue', 'queue45'))
  if split:
    assert result['send_offset_ns'] == 31_596_333
    assert result['request_header_offset_ns'] == (57_514_282 if fault == 'header46' else 31_596_333)
    assert result.get('input_checked_offset_ns') == (57_514_282 if fault == 'bytes46' else None)
    assert result['max_work_ns'] == 57_514_282
  else:
    assert result['send_offset_ns'] == {'send': 85_193_013, 'queue45': 27_877_711}.get(fault, 3_676_996)
    assert result.get('request_header_offset_ns') == {'parse': 50_000_000, 'reverse': 3_676_995, 'rewind': 3_676_995,
                                                      'queue': 3_676_996, 'queue45': 28_001_779}.get(fault)
  assert result.get('queue_start_offset_ns') == {'queue': 3_676_996, 'queue45': 28_001_779}.get(fault)
  assert result.get('queue_end_offset_ns') == {'queue': 85_193_013, 'queue45': 59_955_167}.get(fault)
  assert 'hash_start_offset_ns' not in result
  assert 'hash_offset_ns' not in result


@pytest.mark.parametrize('phase', ['copy', 'reset', 'partial', 'reverse'])
def test_frame_138_copy_and_reset_share_one_deadline(small_spec, monkeypatch, phase):
  """Replay trial 2 offsets. The split between copy and upload was not recorded."""
  import sys
  from jetlink.queues import PolicyQueues
  from openpilot.tools.jetson import engine_candidates, engine_experiments, fe_jetlink

  monkeypatch.setattr(fe, 'PACED_FRAMES', 139)
  saved = bench._capture(small_spec, 139, _zero)
  now = calls = uploads = 0
  drained = []
  host = _zero(None)['outputs']
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt', SimpleNamespace(cudart=SimpleNamespace(stream_sync=drained.append)))

  def delay(module, name, ns):
    original = getattr(module, name)
    def timed(*args, **kwargs):
      nonlocal now
      value = original(*args, **kwargs)
      if calls == 137 and (name != "recv" or value.msg_type == fe_jetlink.P.Msg.INFER_REQ):
        now += ns
      return value
    monkeypatch.setattr(module, name, timed)

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9) + (1_666_905 if calls == 137 else 0)

  def run():
    nonlocal now, calls
    calls += 1
    now += 14_589_142
    return {'outputs': host}

  def reset(*args):
    nonlocal now, uploads
    uploads += 1
    for key in (*small_spec.input_shapes, 'outputs'):
      args[2](key)
    if calls == 137:
      if phase == 'partial':
        raise RuntimeError('partial asynchronous reset')
      now += 7_253_882 - copy_ns
    return host

  copy_ns = {'copy': 7_253_882, 'reverse': -1}.get(phase, 1_000_000)
  monkeypatch.setattr(engine_candidates, 'load_verified_inputs', lambda *_: None)
  def audit(engine, feeds, verify, *, snapshot, checkpoint):
    simulate_readback(lambda *args: None if args[0] == 'engine_done_offset_ns' else checkpoint(*args), feeds)

  monkeypatch.setattr(fe, 'verify_device_inputs', audit)
  monkeypatch.setattr(fe, 'reset_gpu_buffers', reset)
  delay(bench, '_stimulus_hash', 3_393_629)
  delay(fe_jetlink.JetlinkClient, 'infer_begin', 20_259_949)
  delay(fe_jetlink._Loop, 'recv', 1_223_746)
  delay(PolicyQueues, 'step_into', 18_631_812)
  delay(fe, '_input_hash', 1_684_957)
  delay(engine_candidates, 'load_verified_inputs', copy_ns)
  engine = SimpleNamespace(graph_exec=object(), run=run, stream=7)
  runner, _ = fe.pinned_replay(engine, verify_buffers=lambda: None)
  def play():
    return bench.paced_continuous(small_spec, saved, runner, plan_sha256='c' * 64, sleep=wait, deadline_ns=960 * 10**9)

  if phase == 'partial':
    with pytest.raises(RuntimeError, match='partial asynchronous reset'):
      play()
    assert drained == [7] and uploads == 138 and calls == 137
    return
  result = play()
  assert not result['continuous_checks_passed'] and result['timing_failure_frame'] == 138
  assert calls == result['io_readbacks'] == result['jetlink_frames'] == 137
  assert result['early_setup_ns'] == 3_393_629 and result['ready_offset_ns'] == -32_017_229
  # The injected infer_begin delay is after the loop's receive-buffer copy.
  assert result['copy_begin_offset_ns'] == result['copy_end_offset_ns'] == 1_666_905
  assert result['send_offset_ns'] - result['copy_end_offset_ns'] == 20_259_949
  assert result['hash_start_offset_ns'] == 41_782_412 and result['hash_offset_ns'] == 43_467_369
  assert uploads == (138 if phase == 'reset' else 137)
  assert drained == ([7] if phase == 'reset' else [])
  assert result['reset_offset_ns'] == 43_467_369 + copy_ns
  assert result.get('launch_offset_ns') == (50_721_251 if phase == 'reset' else None)


@pytest.mark.parametrize('fault', ['first', 'boundary', 'reverse', 'second', 'clean'])
def test_frame_173_camera_hash_deadline(small_spec, monkeypatch, fault):
  """The previous run only timed the whole hash. Inject its delay on either camera."""
  from openpilot.tools.jetson import engine_experiments
  frames = 174
  monkeypatch.setattr(fe, 'PACED_FRAMES', frames)
  saved = bench._capture(small_spec, frames, _zero)
  now = calls = planes = 0
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  original, stimulus = fe.hashlib.sha256, bench._stimulus_hash

  def fingerprint(*args):
    nonlocal now
    if calls == 172:
      now += 1_239_146
    return stimulus(*args)

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9) + (1_743_477 if calls == 172 else 0)

  def sha256(*args):
    digest = original(*args)
    def update(value):
      nonlocal now, planes
      digest.update(value)
      if calls == 172 and isinstance(value, np.ndarray) and value.shape == small_spec.input_shapes['img']:
        planes += 1
        if planes == 1:
          now += {'first': 54_022_818, 'boundary': 50_000_000 - 1_239_146 - 1_743_477, 'reverse': 1}.get(fault, 0)
        else:
          now += {'second': 54_022_818, 'reverse': -1}.get(fault, 0)
    return SimpleNamespace(update=update, hexdigest=digest.hexdigest)

  def run(feeds, *, expected, before_launch):
    nonlocal now, calls
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    calls += 1
    now += 2_000_000
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  monkeypatch.setattr(bench, '_stimulus_hash', fingerprint)
  monkeypatch.setattr(fe, 'hashlib', SimpleNamespace(sha256=sha256))
  report = bench.paced_continuous(small_spec, saved, run, plan_sha256='c' * 64, sleep=wait, deadline_ns=960 * 10**9)
  assert planes == (1 if fault in ('first', 'boundary') else 2)
  assert report['continuous_checks_passed'] is (fault == 'clean')
  if fault != 'clean':
    assert calls == report['jetlink_frames'] == report['io_readbacks'] == 172
    assert report['timing_failure_frame'] == 173 and report['hash_start_offset_ns'] == 1_743_477
    assert report['hash_offset_ns'] == {'boundary': 48_760_854, 'reverse': 1_743_477}.get(fault, 55_766_295)
    assert 'reset_offset_ns' not in report and 'launch_offset_ns' not in report


def test_input_hash_reuses_only_the_header():
  import hashlib
  import json

  image = np.arange(24, dtype=np.float16)
  feeds = {'img': image, 'big_img': image[::-1].copy()}
  fingerprints = set()
  for index in range(4):
    if index == 1:
      image.view(np.uint16)[-1] ^= 1
    elif index == 2:
      feeds['img'] = image.reshape(2, 12)
    elif index == 3:
      feeds['renamed'] = feeds.pop('img')
    digest = hashlib.sha256()
    for name, value in sorted(feeds.items()):
      digest.update(json.dumps([name, value.shape]).encode())
      digest.update(value)
    current = fe._input_hash(feeds)
    assert current == digest.hexdigest()
    fingerprints.add(current)
  assert len(fingerprints) == 4


@pytest.mark.parametrize('boundary,delay', [(89, 50_000_000), (90, 50_000_000), (89, -1), (90, -1)])
def test_stop_at_camera_queue_boundary(small_spec, monkeypatch, boundary, delay):
  from openpilot.tools.jetson import engine_experiments
  frames = 47
  monkeypatch.setattr(fe, 'PACED_FRAMES', frames)
  now = calls = planes = 0
  saved = bench._capture(small_spec, frames, _zero)
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  convert = fe._convert_image

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9)

  def cast(value, dest):
    nonlocal planes, now
    planes += 1
    if planes == boundary:
      now += delay
    return convert(value, dest)

  def run(feeds, *, expected, before_launch):
    nonlocal calls, now
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    calls += 1
    now += 2_000_000
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  monkeypatch.setattr(fe, '_convert_image', cast)
  result = bench.paced_continuous(small_spec, saved, run, plan_sha256='c' * 64, sleep=wait, deadline_ns=960 * 10**9)
  assert result['continuous_checks_passed'] is False
  assert result['timing_failure_frame'] == 45 and result['late'] == 1
  assert calls == result['io_readbacks'] == result['jetlink_frames'] == 44
  assert planes == boundary and 'hash_start_offset_ns' not in result
  assert result['img_queue_offset_ns' if boundary == 89 else 'big_img_queue_offset_ns'] == delay


@pytest.mark.parametrize('fault', ['first', 'second', 'reverse', 'omit', 'duplicate', 'ok'])
def test_gather_deadline_frame_498(small_spec, monkeypatch, fault):
  """Keep 497 independent feedback steps, then inject the measured camera gather costs."""
  from openpilot.tools.jetson import engine_experiments, fe_jetlink
  monkeypatch.setattr(fe, 'PACED_FRAMES', 499)
  saved = bench._capture(small_spec, 499, _zero)
  now = calls = 0
  boundaries = []
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9)

  def run(feeds, *, expected, before_launch):
    nonlocal calls, now
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    calls += 1
    now += 2_000_000
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  exchange = fe_jetlink.Replay.exchange

  def slower(link, *args):
    if calls == 497:
      checkpoint = link.request_checkpoint
      def sample(key, *progress):
        nonlocal now
        boundaries.append(key)
        if key == 'big_img_queue_offset_ns':
          now += 35_907_000 if fault == 'first' else 31_945_000
        elif key == 'img_gather_offset_ns':
          if fault == 'omit':
            return
          if fault == 'duplicate':
            checkpoint(key, *progress)
          now += -1 if fault == 'reverse' else 14_093_000
        elif key == 'big_img_gather_offset_ns' and fault == 'second':
          now += 19_222_000
        checkpoint(key, *progress)
      link.request_checkpoint = sample
    return exchange(link, *args)

  monkeypatch.setattr(fe_jetlink.Replay, 'exchange', slower)

  def play():
    return bench.paced_continuous(small_spec, saved, run, plan_sha256='c' * 64, sleep=wait, deadline_ns=960 * 10**9)

  if fault in ('omit', 'duplicate'):
    with pytest.raises(ValueError, match='request timing'):
      play()
    assert calls == 497
    return
  result = play()
  assert result['continuous_checks_passed'] is (fault == 'ok')
  if fault == 'ok':
    assert calls == 499
    assert boundaries[-8:] == ['img_gather_offset_ns', 'big_img_gather_offset_ns', 'queue_end_offset_ns',
                               'reply_copy_offset_ns', 'reply_copied_offset_ns', 'reply_ready_offset_ns',
                               'reply_received_offset_ns', 'reply_decode_offset_ns']
    return
  assert result['timing_failure_frame'] == 498 and result['late'] == 1
  assert calls == result['io_readbacks'] == result['jetlink_frames'] == 497
  assert result['img_gather_offset_ns'] == {'first': 50_000_000, 'second': 46_038_000, 'reverse': 31_944_999}[fault]
  assert result.get('big_img_gather_offset_ns') == (65_260_000 if fault == 'second' else None)
  assert ('big_img_gather_offset_ns' in boundaries) is (fault == 'second')
  assert 'hash_start_offset_ns' not in result and 'launch_offset_ns' not in result


@pytest.mark.parametrize('camera', ['img', 'big_img'])
def test_wrap_mirror_corruption_rejected_before_model(small_spec, monkeypatch, camera):
  from openpilot.tools.jetson.fe_jetlink import Replay
  link = Replay(small_spec)
  ring = next(q for q in link._cameras if q.name == camera)
  gather = ring.gather
  calls = 0

  def damage(step, out):
    view = gather(step, out)
    if link.completed == 149:
      assert ring.head == 0
      ring.storage[5].view(np.uint16).flat[-1] ^= 1
    return view

  def candidate(feeds):
    nonlocal calls
    calls += 1
    return _zero(feeds)

  monkeypatch.setattr(ring, 'gather', damage)
  source = bench._capture(small_spec, 150, _zero)
  with pytest.raises(ValueError, match='Jetlink input history changed'):
    bench.compare(small_spec, None, source, candidate, 150, link=link)
  assert link.client.dead and calls == link.completed == 149


@pytest.mark.parametrize('native', [False, True])
@pytest.mark.parametrize('camera', ['img', 'big_img'])
@pytest.mark.parametrize('fault', ['skip_first', 'skip_last', 'duplicate', 'replace_cast'])
def test_paced_camera_cast_requires_all_checks(small_spec, monkeypatch, native, camera, fault):
  from dataclasses import replace
  from openpilot.tools.jetson import engine_experiments, fe_jetlink
  shape = (1, 12, 128, 256)
  spec = replace(small_spec, input_shapes=dict(small_spec.input_shapes, img=shape, big_img=shape))
  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  saved = bench._capture(spec, 1, _zero)
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: 0))
  if native:
    monkeypatch.setattr(bench, '_trial_cast', lambda enabled: lambda src, dest: np.copyto(dest, src))
  exchange = fe_jetlink.Replay.exchange
  seen = 0

  def altered(link, *args):
    checkpoint = link.request_checkpoint

    def sample(key, *progress):
      nonlocal seen
      if key == camera + '_cast_offset_ns':
        seen += 1
        if (fault == 'skip_first' and seen == 1) or (fault == 'skip_last' and seen == (2 if native else 7)):
          return
        if fault == 'replace_cast' and seen == (1 if native else 3):
          return  # Lose one check and report the next one twice, keeping the count.
        if (fault == 'duplicate' and seen == 2) or (fault == 'replace_cast' and seen == (2 if native else 4)):
          checkpoint(key, *progress)
      checkpoint(key, *progress)

    link.request_checkpoint = sample
    return exchange(link, *args)

  def run(*args, **kwargs):
    pytest.fail('incomplete camera conversion timings reached the engine')

  run.targeted_reset = True
  run.io_readbacks = lambda: 0
  monkeypatch.setattr(fe_jetlink.Replay, 'exchange', altered)
  with pytest.raises(ValueError, match='request timing'):
    bench.paced_continuous(spec, saved, run, native_cast=native, plan_sha256='1' * 64, deadline_ns=960 * 10**9)
  assert seen >= 2


@pytest.mark.parametrize('fault', ['split', 'ignore_narrow', 'skip_then_repeat', 'repeat_then_skip'])
@pytest.mark.parametrize('target', ['big_img', 'img'])
def test_hash_timing_requires_selected_block_size(small_spec, monkeypatch, fault, target):
  from dataclasses import replace
  from openpilot.tools.jetson import engine_experiments
  shape = (1, 12, 128, 256)
  spec = replace(small_spec, input_shapes=dict(small_spec.input_shapes, img=shape, big_img=shape))
  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  saved = bench._capture(spec, 1, _zero)
  now = 0
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  original = fe._input_hash

  def altered(feeds, *, hash_progress):
    seen = 0
    plane = None
    def progress(camera=None, size=0):
      nonlocal now, seen, plane
      if camera is None:
        plane = 'big_img' if plane is None else 'img'
      if camera is None and fault == 'ignore_narrow' and not now and plane == target:
        now = 30_000_000
        assert hash_progress()  # The header consumed more than the remaining budget.
        return False
      if camera == target and fault in ('skip_then_repeat', 'repeat_then_skip'):
        # Equal-size blocks: the hash and total number of checks stay valid.
        seen += 1
        if seen == (1 if fault == 'skip_then_repeat' else 2):
          return False
        if seen == (2 if fault == 'skip_then_repeat' else 1):
          hash_progress(camera, size)
      if camera == target and fault == 'split':
        hash_progress(camera, size // 2)
        size //= 2
      return hash_progress(camera, size)
    return original(feeds, hash_progress=progress)

  def run(*args, **kwargs):
    pytest.fail('inconsistent block boundaries reached the engine')

  run.targeted_reset = True
  run.io_readbacks = lambda: 0
  monkeypatch.setattr(fe, '_input_hash', altered)
  with pytest.raises(ValueError, match='camera hash timing'):
    bench.paced_continuous(spec, saved, run, plan_sha256='1' * 64, deadline_ns=960 * 10**9)


@pytest.mark.parametrize('fault', ['skip_header', 'skip_block', 'extra_block', 'other_camera', 'short', 'missing_tail'])
def test_camera_timing_checks_cannot_disappear_behind_matching_digest(small_spec, monkeypatch, fault):
  from openpilot.tools.jetson import engine_experiments
  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  saved = bench._capture(small_spec, 1, _zero)
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: 0))
  original = fe._input_hash

  def altered(feeds, *, hash_progress):
    def progress(camera=None, size=0):
      if camera is None:
        return False if fault == 'skip_header' else hash_progress()
      if camera == 'big_img':
        if fault == 'skip_block':
          return False
        if fault == 'extra_block':
          hash_progress(camera, size)
        if fault == 'other_camera':
          camera = 'img'
        if fault == 'short':
          size -= 1
      elif fault == 'missing_tail':
        return False
      return hash_progress(camera, size)
    return original(feeds, hash_progress=progress)

  def run(*args, **kwargs):
    pytest.fail('incomplete camera timings reached the engine')

  run.targeted_reset = True
  run.io_readbacks = lambda: 0
  monkeypatch.setattr(fe, '_input_hash', altered)
  with pytest.raises(ValueError, match='camera hash timing'):
    bench.paced_continuous(small_spec, saved, run, plan_sha256='1' * 64, deadline_ns=960 * 10**9)


@pytest.mark.parametrize('slow_block', [3, 12])
def test_slow_second_camera_is_visible_after_later_hash_expiry(small_spec, monkeypatch, slow_block):
  """Model frame 62's queue offsets. The slow block location itself is injected."""
  from dataclasses import replace
  from openpilot.tools.jetson import engine_experiments
  shape = (1, 12, 128, 256)
  spec = replace(small_spec, input_shapes=dict(small_spec.input_shapes, img=shape, big_img=shape))
  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  saved = bench._capture(spec, 1, _zero)
  now = 0
  convert, fingerprint = fe._convert_image, fe._input_hash

  def cast(src, dest, *, camera, checkpoint):
    def timed(key, end):
      nonlocal now
      if end == 64 * 1024:
        now += 2_399_835 if camera == 'img' else 44_660_425
      checkpoint(key, end)
    return convert(src, dest, camera=camera, checkpoint=timed)

  def hashed(feeds, *, hash_progress):
    blocks = 0
    def timed(camera=None, end=0):
      nonlocal now, blocks
      if camera == 'big_img':
        blocks += 1
        if blocks == slow_block:
          now += 3_181_654
      return hash_progress(camera, end)
    return fingerprint(feeds, hash_progress=timed)

  def run(*args, **kwargs):
    pytest.fail('late frame reached the engine')

  run.targeted_reset = True
  run.io_readbacks = lambda: 0
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(fe, '_convert_image', cast)
  monkeypatch.setattr(fe, '_input_hash', hashed)
  report = bench.paced_continuous(spec, saved, run, plan_sha256='1' * 64, deadline_ns=960 * 10**9)
  assert report['late'] == 1 and report['hash_offset_ns'] == 50_241_914
  assert report['big_img_queue_offset_ns'] == 47_060_260
  assert report['cast_peak_ns'] == 44_660_425 and report['cast_peak_camera'] == 2 and report['cast_peak_bytes'] == 65536
  # Only 2.94 ms remained before hashing. Cover the third short block
  # and the previous end-of-plane boundary, with the same injected delay.
  assert report['hash_peak_ns'] == 3_181_654 and report['hash_peak_camera'] == 2
  assert report['hash_peak_bytes'] == report['camera_hashed_bytes'] == slow_block * 64 * 1024


@pytest.mark.parametrize('expire', [1, 3, 4, 6, None])
def test_full_camera_hash_aborts_within_a_plane(small_spec, monkeypatch, expire):
  from dataclasses import replace
  from openpilot.tools.jetson import engine_experiments
  spec = replace(small_spec, input_shapes=dict(small_spec.input_shapes, img=(1, 12, 128, 256), big_img=(1, 12, 128, 256)))
  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  reference = bench._capture(spec, 1, _zero)
  now = blocks = calls = 0
  monkeypatch.setattr(fe, 'thread_time_ns', lambda: blocks * 120_000)
  sha256 = fe.hashlib.sha256

  def hash_object(*args):
    digest = sha256(*args)

    def update(part):
      nonlocal blocks, now
      digest.update(part)
      if isinstance(part, memoryview) and part.nbytes == 256 * 1024:
        blocks += 1
        if blocks == expire:
          now += fe.PERIOD_NS

    return SimpleNamespace(update=update, digest=digest.digest, hexdigest=digest.hexdigest)

  def run(feeds, *, expected, before_launch):
    nonlocal calls, now
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    now += 1_000_000
    calls += 1
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(fe, 'hashlib', SimpleNamespace(sha256=hash_object))
  report = bench.paced_continuous(spec, reference, run, plan_sha256='1' * 64, deadline_ns=960 * 10**9)
  if expire is None:
    assert calls == 1 and blocks == 6 and report['continuous_checks_passed']
    assert not any(key in report for key in fe.TIMING_FAILURE_KEYS)
  else:
    assert blocks == expire and not calls and not report['continuous_checks_passed']
    assert report['hash_peak_thread_ns'] == 120_000
    assert report['hash_thread_ns'] == expire * 120_000 and 'request_thread_ns' not in report
    assert report['timing_failure_frame'] == 1 and report['camera_hashed_bytes'] == expire * 256 * 1024
    assert report['hash_peak_ns'] == fe.PERIOD_NS and report['hash_peak_camera'] == (2 if expire <= 3 else 1)
    assert report['hash_peak_bytes'] == ((expire - 1) % 3 + 1) * 256 * 1024
    assert report['big_img_hash_offset_ns'] == (fe.PERIOD_NS if expire <= 3 else 0)
    assert report.get('img_hash_offset_ns') == (None if expire <= 3 else fe.PERIOD_NS)


@pytest.mark.parametrize('camera', ['big_img', 'img'])
@pytest.mark.parametrize('delay,consumed', [(50_000_000, 0), (49_999_999, 64), (30_000_000, 768), (0, 768), (-1, 0)])
def test_header_delay_does_not_hide_late_input_or_read_next_plane(small_spec, monkeypatch, camera, delay, consumed):
  from dataclasses import replace
  from openpilot.tools.jetson import engine_experiments
  shape = (1, 12, 128, 256)
  spec = replace(small_spec, input_shapes=dict(small_spec.input_shapes, img=shape, big_img=shape))
  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  saved = bench._capture(spec, 1, _zero)
  now, calls = 1, 0  # A one-tick rollback is still a valid clock reading.
  header, sha256 = fe._tensor_header, fe.hashlib.sha256
  parts = []

  def pause(name, shape):
    nonlocal now
    if name == camera:
      now += delay
    return header(name, shape)

  def digest(*args):
    original = sha256(*args)
    def update(part):
      nonlocal now
      if isinstance(part, memoryview):
        parts.append(part.nbytes)
        if now >= 50_000_000:
          now += part.nbytes
      original.update(part)
    return SimpleNamespace(update=update, digest=original.digest, hexdigest=original.hexdigest)

  def run(feeds, *, expected, before_launch):
    nonlocal now, calls
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    calls += 1
    now += 1_000_000
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(fe, '_tensor_header', pause)
  monkeypatch.setattr(fe, 'hashlib', SimpleNamespace(sha256=digest))
  report = bench.paced_continuous(spec, saved, run, plan_sha256='1' * 64, deadline_ns=960 * 10**9)
  assert report['continuous_checks_passed'] is (consumed == 768)
  if consumed == 768:
    assert calls == 1 and sum(parts) == 2 * 768 * 1024
    assert parts[0 if camera == 'big_img' else 3] == (64 if delay else 256) * 1024
    assert report['max_work_ns'] == delay + 1_000_000
  else:
    assert calls == 0 and report['timing_failure_frame'] == 1
    size = ((768 if camera == 'img' else 0) + consumed) * 1024
    assert sum(parts) == report.get('camera_hashed_bytes', 0) == size
    assert report['hash_offset_ns'] == delay + consumed * 1024


@pytest.mark.parametrize('fault', ['counter_only', 'no_reset', 'no_sync', 'skipped', 'duplicate', 'miscount'])
def test_counter_cannot_replace_paced_gpu_evidence(small_spec, monkeypatch, fault):
  from openpilot.tools.jetson import engine_experiments

  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  now = calls = 0
  reference = bench._capture(small_spec, 1, _zero)

  def run(feeds, *, expected, before_launch):
    nonlocal now, calls
    if fault not in ('counter_only', 'no_reset'):
      simulate_reset(before_launch, feeds)
    before_launch()
    now += 1_000_000
    calls += 1
    if fault != 'counter_only':
      mark = before_launch.readback_checkpoint
      mark('engine_done_offset_ns')
      mark('readback_start_offset_ns')
      for i in range(1, len(feeds) + 2):
        if i == 3 and fault == 'skipped':
          continue
        mark('readback_ready_offset_ns')
        if i == 3 and fault == 'duplicate':
          mark('readback_ready_offset_ns')
        mark('readback_submit_offset_ns', 4 if i == 3 and fault == 'miscount' else i)
      if fault != 'no_sync':
        mark('readback_sync_offset_ns')
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  with pytest.raises(ValueError, match='reset|readback'):
    bench.paced_continuous(small_spec, reference, run, plan_sha256='1' * 64, deadline_ns=960 * 10**9)


def _observe_camera_lookup(monkeypatch, observe):
  class Table(np.ndarray):
    def take(self, indices, **kw):
      return observe(self.view(np.ndarray), indices, **kw)

  table = fe._paired_image_lut().view(Table)
  monkeypatch.setattr(fe, '_paired_image_lut', lambda: table)

  def fallback(table, indices, **kw):
    assert not isinstance(table, Table), 'paired LUT used per-block dispatch'
    return observe(table, indices, **kw)

  monkeypatch.setattr(np, 'take', fallback)


def test_paired_camera_conversion_exhaustive_and_unaligned(monkeypatch):
  pytest.importorskip('jetlink')
  src = np.arange(65536, dtype=np.uint16).view(np.uint8)
  take, sizes = np.take, []

  def record(table, indices, **kw):
    sizes.append((table.size, indices.size))
    return take(table, indices, **kw)

  _observe_camera_lookup(monkeypatch, record)
  for sample, offset in ((src, 0), (src[1:-1], 0), (src[:-1], 0), (src, 1)):
    sizes.clear()
    result = np.empty(sample.size + offset, np.float16)[offset:]
    fe._convert_image(sample, result, camera='img')
    assert {n for n, _ in sizes} == ({65536} if sample is src and not offset else {256})
    assert max(count for _, count in sizes) <= 16384
    assert result.tobytes() == sample.astype(np.float16).tobytes()
  assert not fe._paired_image_lut().flags.writeable
  with pytest.raises(ValueError):
    fe._paired_image_lut().setflags(write=True)


@pytest.mark.parametrize('camera', ['img', 'big_img'])
@pytest.mark.parametrize('delay', [50_000_000, -1])
@pytest.mark.parametrize('last', [False, True])
def test_camera_conversion_deadline_frame_498(small_spec, monkeypatch, camera, delay, last):
  from dataclasses import replace
  from openpilot.tools.jetson import engine_experiments
  shape = (1, 12, 64, 128)
  spec = replace(small_spec, input_shapes=dict(small_spec.input_shapes, img=shape, big_img=shape))
  monkeypatch.setattr(fe, 'PACED_FRAMES', 499)
  saved = bench._capture(spec, 499, _zero)
  now = calls = converted = 0
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(fe, 'thread_time_ns', lambda: converted * 5)
  take = np.take
  prior = 0 if camera == 'img' else 6 * 64 * 128

  def timed_take(table, indices, **kw):
    nonlocal now, converted
    out = take(table, indices, **kw)
    if calls == 497 and indices.nbytes >= 16384:
      if converted == prior:
        now += 2_000_000 if last else delay
      elif converted > prior and last:
        now += delay
      converted += indices.nbytes
    return out

  _observe_camera_lookup(monkeypatch, timed_take)

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9)

  def run(feeds, *, expected, before_launch):
    nonlocal calls, now
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    calls += 1
    now += 2_000_000
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  result = bench.paced_continuous(spec, saved, run, plan_sha256='c' * 64, sleep=wait, deadline_ns=960 * 10**9)
  assert result['continuous_checks_passed'] is False
  assert calls == 497 and result['timing_failure_frame'] == 498
  assert converted - prior == (49152 if last else 32768)
  if delay > 0:
    assert result['cast_peak_ns'] == delay and result['cast_peak_camera'] == (1 if camera == 'img' else 2)
    assert result['cast_peak_bytes'] == converted - prior
    assert result['cast_peak_thread_ns'] == (16384 if last else 32768) * 5
  assert result['request_thread_ns'] == converted * 5 and 'hash_thread_ns' not in result
  assert result[camera + '_cast_offset_ns'] == delay + (2_000_000 if last else 0)
  assert camera + '_queue_offset_ns' not in result and 'hash_start_offset_ns' not in result


@pytest.mark.parametrize('phase,delay', [
  ('before', 50_000_000), ('img', 50_000_000), ('big_img', 50_000_000),
  ('img', -1), ('big_img', -1), ('big_img', 49_999_998),
])
def test_native_cast_deadline_frame_498(small_spec, monkeypatch, phase, delay):
  """A native call may return after expiry. Never commit a late row in either camera."""
  from jetlink.queues import PolicyQueues
  from openpilot.tools.jetson import engine_experiments

  monkeypatch.setattr(fe, 'PACED_FRAMES', 498)
  saved = bench._capture(small_spec, 498, _zero)
  now = calls = 0
  cameras = []
  planes = []
  advance = PolicyQueues.step_into

  def step(queues, *args):
    nonlocal now
    if calls == 497:
      cameras.extend((queues.img_q, queues.big_img_q))
      if phase == 'before':
        now += delay
    advance(queues, *args)

  def cast(src, dest):
    nonlocal now
    dest[:] = src
    if calls == 497:
      planes.append(cameras[len(planes)].name)
      if planes[-1] == phase:
        now += delay

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9)

  def run(feeds, *, expected, before_launch):
    nonlocal now, calls
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    calls += 1
    now += 1
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(PolicyQueues, 'step_into', step)
  monkeypatch.setattr(bench, '_trial_cast', lambda enabled: cast)
  result = bench.paced_continuous(small_spec, saved, run, plan_sha256='c' * 64, sleep=wait,
                                  native_cast=True, deadline_ns=960 * 10**9)
  if delay == 49_999_998:
    assert result['continuous_checks_passed'] and calls == 498 and result['max_work_ns'] == 49_999_999
    return
  assert calls == result['jetlink_frames'] == result['io_readbacks'] == 497
  assert result['timing_failure_frame'] == 498 and result['late'] == 1
  assert planes == {'before': [], 'img': ['img'], 'big_img': ['img', 'big_img']}[phase]
  assert [q.head for q in cameras] == [(497 + (phase == 'big_img')) % 5, 497 % 5]
  camera = 'img' if phase == 'before' else phase
  assert result[camera + '_cast_offset_ns'] == delay
  if phase == 'before':
    assert 'cast_peak_ns' not in result and 'hash_peak_ns' not in result
  elif delay > 0:
    assert result['cast_peak_ns'] == delay and result['cast_peak_camera'] == (1 if phase == 'img' else 2)
    assert result['cast_peak_bytes'] == np.prod(small_spec.warped_shape[1:])
  assert camera + '_queue_offset_ns' not in result and 'hash_start_offset_ns' not in result


@pytest.mark.parametrize('delay', [50_000_000, 50_000_001, -1, 49_999_998])
def test_frame_498_must_not_publish_a_late_request(small_spec, monkeypatch, delay):
  from openpilot.tools.jetson import engine_experiments, fe_jetlink

  monkeypatch.setattr(fe, 'PACED_FRAMES', 498)
  saved = bench._capture(small_spec, 498, _zero)
  now = calls = 0
  monkeypatch.setattr(fe, 'thread_time_ns', lambda: now // 1000)
  write = fe_jetlink._Loop._write
  streams = []

  def pause(stream, parts):
    if calls != 497 or streams or sum(part.nbytes for part in parts) != small_spec.infer_req_nbytes + fe_jetlink.P.HEADER_SIZE:
      return write(stream, parts)
    streams.append(stream)

    def delayed_copy():
      nonlocal now
      yield from parts
      now += delay  # Descheduled after the last byte, before the receive cursor advances.

    return write(stream, delayed_copy())

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9)

  def run(feeds, *, expected, before_launch):
    nonlocal now, calls
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    calls += 1
    now += 1
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(fe_jetlink._Loop, '_write', pause)
  result = bench.paced_continuous(small_spec, saved, run, plan_sha256='c' * 64, sleep=wait, deadline_ns=960 * 10**9)
  stream, = streams
  assert stream.rx.available == 0
  if delay == 49_999_998:
    assert calls == 498 and result['continuous_checks_passed'] and result['max_work_ns'] == 49_999_999
    assert 'copy_begin_offset_ns' not in result and 'copy_end_offset_ns' not in result
    return
  assert calls == result['jetlink_frames'] == result['io_readbacks'] == 497
  assert result['timing_failure_frame'] == 498 and result['late'] == 1
  assert result['send_copy_offset_ns'] == delay
  if delay < 0:
    # Preserve the bad clock sample, never describe it as a valid copy.
    assert 'copy_begin_offset_ns' not in result and 'copy_end_offset_ns' not in result
  else:
    assert result['copy_thread_ns'] == delay // 1000
    assert result['copy_begin_offset_ns'] == 0 and result['copy_end_offset_ns'] == delay
  assert 'send_offset_ns' not in result and 'queue_start_offset_ns' not in result


@pytest.mark.parametrize('fault', ['input', 'output', 'duplicate', 'correction', 'after_output', 'none'])
def test_jetlink_checks_each_reset_before_launch(small_spec, monkeypatch, fault):
  """Check the first frame after the fixed history and the observed late frame."""
  from openpilot.tools.jetson import engine_experiments

  frames = 498 if fault in ('none', 'correction') else 149
  monkeypatch.setattr(fe, 'PACED_FRAMES', frames)
  saved = bench._capture(small_spec, frames, _zero)
  calls = now = 0

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9)

  def run(feeds, *, expected, before_launch):
    nonlocal calls, now
    case = fault if calls + 1 == frames else 'none'
    before_launch.before_reset()
    mark = before_launch.reset_checkpoint
    for name in reversed(feeds):
      if name == 'img' and case in ('input', 'correction'):
        continue
      mark(name)
      if name == 'desire_pulse':
        if case == 'duplicate':
          mark(name)
        if case in ('none', 'correction'):
          mark(name, 0)  # The total can still be seven when img is missing.
    if case != 'output':
      mark('outputs')
    if case == 'after_output':
      mark('outputs')
    before_launch()
    calls += 1
    now += 1
    simulate_readback(before_launch.readback_checkpoint, feeds)
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  def play():
    return bench.paced_continuous(small_spec, saved, run, plan_sha256='c' * 64, sleep=wait, deadline_ns=960 * 10**9)

  if fault == 'none':
    assert play()['continuous_checks_passed'] and calls == frames
  else:
    with pytest.raises(ValueError, match='reset'):
      play()
    assert calls == frames - 1


@pytest.mark.parametrize('fault', ['missing', 'double', 'hidden149', 'after_reply', 'changed_head', 'changed_ring',
                                   'empty149', 'empty_reply', 'capacity_reply'])
@pytest.mark.parametrize('name', ['img_q', 'big_img_q', 'feat_q', 'desire_q'])
def test_continuous_counts_server_ring_resets_not_requested_flags(small_spec, monkeypatch, name, fault):
  from jetlink.queues import PolicyQueues
  from openpilot.tools.jetson import engine_experiments, fe_jetlink

  # Zero histories make a missing first, duplicated or unrequested reset
  # invisible to both the input digest and the complete output comparison.
  frames = 200 if fault == 'capacity_reply' else 150
  now = calls = 0
  monkeypatch.setattr(fe, 'PACED_FRAMES', frames)
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))

  def zeros(spec, count):
    for _ in range(count):
      yield np.zeros(spec.warped_shape, np.uint8), np.zeros(12, np.float32)

  monkeypatch.setattr(fe, 'recurrent_stimuli', zeros)
  saved = bench._capture(small_spec, frames, _zero)
  reset, step, reply = PolicyQueues.reset, PolicyQueues.step_into, fe_jetlink.Session._send

  def altered_reset(queues):
    if fault == 'missing':
      for field in ('img_q', 'big_img_q', 'feat_q', 'desire_q'):
        if field != name:
          getattr(queues, field).reset()
    else:
      reset(queues)
      if fault == 'double':
        getattr(queues, name).reset()

  def altered_step(queues, *args):
    if fault == 'hidden149' and calls == 148:
      getattr(queues, name).reset()
    if fault == 'empty149' and calls == 148:
      ring = getattr(queues, name)
      ring.buf = np.zeros_like(ring.buf)
    step(queues, *args)
    if fault == 'changed_head' and calls == frames - 1:
      ring = getattr(queues, name)
      ring.head = (ring.head + 1) % ring.n

  def altered_reply(session, *args, **kwargs):
    reply(session, *args, **kwargs)
    if fault == 'after_reply' and calls == frames:
      getattr(session.host.loaded.queues, name).reset()
    if fault == 'changed_ring' and calls == frames:
      from copy import copy
      queues = session.host.loaded.queues
      setattr(queues, name, copy(getattr(queues, name)))
    if calls == frames:
      ring = getattr(session.host.loaded.queues, name)
      if fault == 'empty_reply':
        ring.buf = np.zeros_like(ring.buf)
      if fault == 'capacity_reply':
        # At 200 steps the original and doubled lengths give the same
        # head for both cameras (5), desire (100) and features (96).
        ring.n *= 2
        assert frames % ring.n == ring.head

  monkeypatch.setattr(PolicyQueues, 'reset', altered_reset)
  monkeypatch.setattr(PolicyQueues, 'step_into', altered_step)
  monkeypatch.setattr(fe_jetlink.Session, '_send', altered_reply)

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9)

  def run(feeds, *, expected, before_launch):
    nonlocal now, calls
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    calls += 1
    now += 2_000_000
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  with pytest.raises(fe_jetlink.LinkError, match='queue (reset|history)'):
    bench.paced_continuous(small_spec, saved, run, plan_sha256='c' * 64, sleep=wait, deadline_ns=frames * fe.PERIOD_NS)
  assert calls == {'missing': 0, 'double': 0, 'hidden149': 148, 'after_reply': frames,
                   'changed_head': frames - 1, 'changed_ring': frames, 'empty149': 148,
                   'empty_reply': frames, 'capacity_reply': frames}[fault]


@pytest.mark.parametrize('name', ['feat_q', 'desire_q'])
@pytest.mark.parametrize('stage', ['before', 'queued', 'reply'])
@pytest.mark.parametrize('bit', [1, 0x8000])
def test_replay_checks_latest_feedback_even_if_not_sampled(small_spec, monkeypatch, name, stage, bit):
  from openpilot.tools.jetson import fe_jetlink
  link = fe_jetlink.Replay(small_spec)
  image = np.zeros(small_spec.warped_shape, np.uint8)
  state = np.zeros(small_spec.packed_nelem, np.float32)
  # At frame 149, the newest features have not entered the stride-4
  # gather yet. The desire maximum also loses individual row contents.
  for index in range(148):
    link.exchange(image, state, index == 0, _zero)
  queues, calls = link.session.host.loaded.queues, []
  ring = getattr(queues, name)

  def damage():
    ring.buf[ring.head - 1].view(np.uint16).flat[-1] ^= bit

  if stage == 'before':
    damage()
  else:
    owner, method = (queues, 'step_into') if stage == 'queued' else (link.session, '_send')
    original = getattr(owner, method)

    def change(*args, **kwargs):
      result = original(*args, **kwargs)
      damage()
      return result
    monkeypatch.setattr(owner, method, change)

  def run(feeds):
    calls.append(1)
    return _zero(feeds)

  with pytest.raises(fe_jetlink.LinkError, match='queue history'):
    link.exchange(image, state, stage == 'before', run)
  assert link.client.dead and link.completed == 148
  assert len(calls) == int(stage == 'reply')


@pytest.mark.parametrize('name', ['img_q', 'big_img_q', 'feat_q', 'desire_q'])
def test_reset_request_cannot_hide_changed_queue_before_send(small_spec, name):
  from openpilot.tools.jetson import fe_jetlink

  link = fe_jetlink.Replay(small_spec)
  ring = getattr(link.session.host.loaded.queues, name)
  ring.head = 1
  with pytest.raises(fe_jetlink.LinkError, match='queue history'):
    link.exchange(np.zeros(small_spec.warped_shape, np.uint8), np.zeros(small_spec.packed_nelem, np.float32), True, _zero)
  assert link.client.dead and link.client.seq == 0 and link.completed == 0


@pytest.mark.parametrize('stage', ['begin', 'queue', 'reply'])
@pytest.mark.parametrize('fault', ['aligned', 'size', 'loaded_spec', 'client_spec', 'slice',
                                   'queue_spec', 'queue_layout', 'queue_skip', 'queue_owner'])
def test_local_replay_pins_original_model_even_if_both_sides_switch(small_spec, monkeypatch, stage, fault):
  from copy import copy
  from dataclasses import replace
  from openpilot.tools.jetson import fe_jetlink

  link = fe_jetlink.Replay(small_spec)
  image = np.zeros(small_spec.warped_shape, np.uint8)
  state = np.zeros(small_spec.packed_nelem, np.float32)
  calls = []

  def change():
    current = link.session.request
    loaded = link.session.host.loaded
    wrong = replace(small_spec, sha256='a' * 64)
    if fault == 'aligned':
      # The server's normal request vs loaded check still passes.
      loaded.sha256 = wrong.sha256
      link.session.request = replace(current, sha256=wrong.sha256)
    elif fault == 'size':
      link.session.request = replace(current, nbytes=current.nbytes + 1)
    elif fault == 'slice':
      monkeypatch.setitem(loaded.spec.output_slices, 'hidden_state', slice(0, 512))
    elif fault == 'loaded_spec':
      loaded.spec = wrong
    elif fault == 'queue_spec':
      loaded.queues.spec = wrong  # Same dimensions, foreign model.
    elif fault == 'queue_layout':
      # Flattening previous features preserves all bits in this input.
      start, end, _ = loaded.queues._packed_layout[-1]
      loaded.queues._packed_layout[-1] = (start, end, (512,))
    elif fault == 'queue_skip':
      loaded.queues.frame_skip = 2
    elif fault == 'queue_owner':
      loaded.queues = copy(loaded.queues)  # All four rings still match.
    else:
      link.client.spec = wrong

  if stage == 'begin':
    change()
  else:
    obj, name = (link.session.host.loaded.queues, 'step_into') if stage == 'queue' else (link.client, 'infer_end')
    original = getattr(obj, name)

    def switch(*args, **kwargs):
      result = original(*args, **kwargs)
      change()
      return result

    monkeypatch.setattr(obj, name, switch)

  def run(feeds):
    calls.append(1)
    return _zero(feeds)

  with pytest.raises(fe_jetlink.LinkError, match='model contract'):
    link.exchange(image, state, True, run)
  assert link.client.dead and link.completed == 0 and len(calls) == int(stage == 'reply')


@pytest.mark.parametrize('fault', ['hidden', 'tail', 'integer', 'borrowed', 'strided', 'lost_hidden', 'lost_tail', 'short'])
def test_replay_checks_decoded_fp32_before_rounding(small_spec, monkeypatch, fault):
  from openpilot.tools.jetson import engine_experiments, fe_jetlink

  frames = 150
  damaged = 149 if fault in ('hidden', 'lost_hidden') else frames
  monkeypatch.setattr(fe, 'PACED_FRAMES', frames)
  now = calls = 0
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  saved = bench._capture(small_spec, frames, _zero)
  receive = fe_jetlink.JetlinkClient.infer_end

  def decode(client, seq):
    if calls == damaged and fault.startswith('lost_'):
      # Corrupt the received FP32 word before a lossy decode can hide it.
      offset = fe_jetlink.P.HEADER_SIZE + fe_jetlink.P.INFER_RESP_SIZE
      words = np.frombuffer(client.t.rx.buf, np.uint32, 2576, offset)
      words[1575 if fault == 'lost_hidden' else -1] ^= 1
      wire = receive(client, seq)
      assert np.count_nonzero(wire) == 1
      return wire.astype(np.float16).astype(np.float32)
    wire = receive(client, seq)
    if calls != damaged:
      return wire
    if fault == 'short':
      return wire[:-1].copy()
    if fault == 'integer':
      return wire.view(np.uint32)
    if fault == 'borrowed':
      return np.frombuffer(client.t.rx.buf, np.float32, 2576, fe_jetlink.P.HEADER_SIZE + fe_jetlink.P.INFER_RESP_SIZE)
    if fault == 'strided':
      return np.repeat(wire, 2)[::2]
    # Native uint32 comparison sees the original words. Reading them as
    # non-native FP32 turns 2.0 into a subnormal that rounds to FP16 +0.
    swapped = wire.view(wire.dtype.newbyteorder()).copy()
    assert np.count_nonzero(wire) == 1 and not np.count_nonzero(swapped.astype(np.float16))
    return swapped

  monkeypatch.setattr(fe_jetlink.JetlinkClient, 'infer_end', decode)

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9)

  def run(feeds, *, expected, before_launch):
    nonlocal calls, now
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    calls += 1
    now += 2_000_000
    output = _zero(feeds)
    if calls == damaged and fault in ('hidden', 'tail'):
      output['outputs'].view(np.uint16)[0, 1575 if fault == 'hidden' else -1] ^= 0x4000
    return output

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  with pytest.raises(fe_jetlink.LinkError, match='response'):
    bench.paced_continuous(small_spec, saved, run, plan_sha256='c' * 64, sleep=wait, deadline_ns=frames * fe.PERIOD_NS)
  assert calls == damaged


@pytest.mark.parametrize('part', [2, 3], ids=['image', 'state'])
@pytest.mark.parametrize('delay', [50_000_000, 50_000_001, -1, 49_999_998])
def test_frame_46_stops_before_copying_an_expired_body(small_spec, monkeypatch, part, delay):
  """Inject descheduling between the two protocol headers, cameras and FP32 state."""
  from openpilot.tools.jetson import engine_experiments, fe_jetlink

  monkeypatch.setattr(fe, 'PACED_FRAMES', 46)
  saved = bench._capture(small_spec, 46, _zero)
  now = calls = 0
  write = fe_jetlink._Loop._write
  paused = []

  def pause(stream, parts):
    if calls != 45 or paused or stream.request_checkpoint is None:
      return write(stream, parts)

    def delayed_body():
      nonlocal now
      for i, data in enumerate(parts):
        if i == part:
          offset = sum(p.nbytes for p in parts[:i])
          view = stream.rx.view[offset:offset + data.nbytes]
          marker = bytes(b ^ 255 for b in data)
          view[:] = marker
          paused.append((stream, view, marker))
          now += delay
        yield data
        if i == part and delay < 0:
          now -= delay  # A later check alone cannot see this clock reversal.

    return write(stream, delayed_body())

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9)

  def run(feeds, *, expected, before_launch):
    nonlocal now, calls
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    calls += 1
    now += 1
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(fe_jetlink._Loop, '_write', pause)
  result = bench.paced_continuous(small_spec, saved, run, plan_sha256='c' * 64, sleep=wait, deadline_ns=960 * 10**9)
  stream, view, marker = paused[0]
  assert stream.rx.available == 0
  if delay == 49_999_998:
    assert calls == 46 and result['continuous_checks_passed'] and result['max_work_ns'] == 49_999_999
    return
  assert calls == result['jetlink_frames'] == result['io_readbacks'] == 45
  assert view == marker
  assert result['timing_failure_frame'] == 46 and result['late'] == 1
  assert result['copy_image_offset_ns'] == (delay if part == 2 else 0)
  assert result.get('copy_state_offset_ns') == (delay if part == 3 else None)
  assert 'copy_end_offset_ns' not in result and 'send_offset_ns' not in result and 'queue_start_offset_ns' not in result


@pytest.mark.parametrize('stage', ['copy', 'copied', 'ready', 'received', 'decode'])
@pytest.mark.parametrize('delay', [48_000_000, -1, 47_999_999])
def test_reply_clock_cannot_recover_before_return(small_spec, monkeypatch, stage, delay):
  """A temporary deadline crossing or clock reversal must survive output auditing."""
  from openpilot.tools.jetson import engine_experiments, fe_jetlink
  monkeypatch.setattr(fe, 'PACED_FRAMES', 29)
  saved = bench._capture(small_spec, 29, _zero)
  now = calls = 0
  write, receive = fe_jetlink._Loop._write, fe_jetlink.JetlinkClient.infer_end

  def wait(seconds):
    nonlocal now
    now += round(seconds*1e9)

  def run(feeds, *, expected, before_launch):
    nonlocal now, calls
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    calls += 1
    now += 2_000_000
    return _zero(feeds)

  def send(stream, parts):
    nonlocal now
    if calls != 29 or stage not in ('copy', 'copied'):
      return write(stream, parts)

    def timed():
      nonlocal now
      if stage == 'copy':
        now += delay
      yield from parts
      if stage == 'copied':
        now += delay

    sent = write(stream, timed())
    if delay != 47_999_999:
      now -= delay
    return sent

  handle, recv = fe_jetlink.Session.handle, fe_jetlink._Loop.recv

  def respond(session, request):
    nonlocal now
    result = handle(session, request)
    if calls == 29 and stage == 'ready':
      now += delay
    return result

  def read(stream, *args, **kw):
    nonlocal now
    if calls == 29 and stage == 'received':
      now += delay
    msg = recv(stream, *args, **kw)
    if calls == 29 and stage == 'received' and delay != 47_999_999:
      now -= delay
    return msg

  def decode(client, seq):
    nonlocal now
    if calls == 29 and stage == 'ready' and delay != 47_999_999:
      now -= delay
    wire = receive(client, seq)
    if calls == 29 and stage == 'decode':
      now += delay
    return wire

  verify = fe_jetlink.Replay._verify_history
  def check(link, fid):
    nonlocal now
    if calls == 29 and stage == 'decode' and delay != 47_999_999:
      now -= delay
    return verify(link, fid)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(fe_jetlink._Loop, '_write', send)
  monkeypatch.setattr(fe_jetlink.Session, 'handle', respond)
  monkeypatch.setattr(fe_jetlink._Loop, 'recv', read)
  monkeypatch.setattr(fe_jetlink.JetlinkClient, 'infer_end', decode)
  monkeypatch.setattr(fe_jetlink.Replay, '_verify_history', check)
  result = bench.paced_continuous(small_spec, saved, run, plan_sha256='c'*64, sleep=wait, deadline_ns=960 * 10**9)
  assert calls == result['outputs']['frames'] == result['io_readbacks'] == 29
  assert result['outputs']['different_values'] == 0
  assert result['continuous_checks_passed'] is (delay == 47_999_999)
  if delay != 47_999_999:
    assert result['timing_failure_frame'] == 29 and result['late'] == 1
    assert result['reply_' + stage + '_offset_ns'] == 2_000_000 + delay
    assert result['max_work_ns'] == 2_000_000 + max(0, delay)


@pytest.mark.parametrize('stage,late', [
  ('copy', False), ('copy', True), ('copy_recovered', True),
  ('img', False), ('img', True), ('big_img', False), ('big_img', True),
])
def test_full_camera_work_stops_at_the_first_expired_boundary(small_spec, monkeypatch, stage, late):
  """Charge the two camera planes separately, including a late start just before conversion."""
  from dataclasses import replace
  from openpilot.tools.jetson import engine_experiments, fe_jetlink
  shape = (1, 12, 128, 256)
  spec = replace(small_spec, input_shapes=dict(small_spec.input_shapes, img=shape, big_img=shape))
  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  saved = bench._capture(spec, 1, _zero)
  now = calls = copied = converted = 0
  plane = spec.warped_nbytes // 2
  body = fe_jetlink.P.HEADER_SIZE + fe_jetlink.P.INFER_REQ_SIZE
  write, convert = fe_jetlink._Loop._write, fe._convert_image

  def transmit(stream, parts):
    if not stage.startswith('copy') or stream.request_checkpoint is None:
      return write(stream, parts)
    dest = stream.rx.view

    class TimedDestination:
      nbytes = dest.nbytes

      def __setitem__(self, region, data):
        nonlocal now, copied
        dest[region] = data
        if body <= region.start < body + 2 * plane:
          copied += len(data)
          if region.start == body:
            now += 50_000_000 if late else 49_999_998
          if stage == 'copy_recovered' and copied == 2 * plane:
            now = 0  # A later timestamp alone would lose the expiry.

    stream.rx.view = TimedDestination()
    try:
      return write(stream, parts)
    finally:
      stream.rx.view = dest

  def cast(src, dest, *, camera, checkpoint):
    nonlocal now
    if camera != stage:
      return convert(src, dest, camera=camera, checkpoint=checkpoint)
    now += 46_000_000

    def sample(key, end):
      nonlocal now, converted
      now += (end - converted) // 8192 * (1_500_000 if late else 50_000)
      converted = end
      return checkpoint(key, end)

    return convert(src, dest, camera=camera, checkpoint=sample)

  def run(feeds, *, expected, before_launch):
    nonlocal now, calls
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    now += 1
    calls += 1
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(fe_jetlink._Loop, '_write', transmit)
  monkeypatch.setattr(fe, '_convert_image', cast)
  result = bench.paced_continuous(spec, saved, run, plan_sha256='c' * 64, deadline_ns=960 * 10**9)
  assert result['continuous_checks_passed'] is not late
  assert calls == result['jetlink_frames'] == result['io_readbacks'] == int(not late)
  if stage.startswith('copy'):
    assert copied == (plane if late else 2 * plane)
    if late:
      assert result['copy_second_offset_ns'] == 50_000_000
      assert result['send_copy_offset_ns'] == 50_000_000 and 'copy_state_offset_ns' not in result
  else:
    assert converted == (24576 if late else plane)
    if late:
      assert result[stage + '_cast_offset_ns'] == 50_500_000


@pytest.mark.parametrize('tensor', ['action_t', 'desire_pulse', 'features_buffer', 'traffic_convention'])
@pytest.mark.parametrize('fault', ['in_time', 'expired', 'masked', 'header_before_state', 'header_before_state_masked'])
@pytest.mark.parametrize('fixed', [False, True])
def test_paced_hash_charges_each_non_image_input(small_spec, monkeypatch, tensor, fault, fixed):
  """A late control/history hash must stop before the next tensor or digest finalization."""
  from openpilot.tools.jetson import engine_experiments
  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  if fixed:
    inputs = {name: np.zeros(shape, np.float16) for name, shape in small_spec.input_shapes.items()}
    wanted = fe._input_hash(inputs)
  else:
    saved = bench._capture(small_spec, 1, _zero)
  now = calls = 0
  seen = []
  header, sha256 = fe._tensor_header, fe.hashlib.sha256

  def mark(name, shape):
    nonlocal now
    if seen and seen[-1] == tensor and fault == 'masked':
      now = 0
    if name == tensor and fault.startswith('header_before_state'):
      now = fe.PERIOD_NS
    seen.append(name)
    return header(name, shape)

  def digest(*args):
    d = sha256(*args)
    def update(data):
      nonlocal now
      d.update(data)
      if seen and seen[-1] == tensor and isinstance(data, np.ndarray):
        if fault.startswith('header_before_state'):
          seen.append('late read')
          now = 0 if fault.endswith('_masked') else fe.PERIOD_NS
        else:
          now = fe.PERIOD_NS - 2 if fault == 'in_time' else fe.PERIOD_NS
    def finish():
      nonlocal now
      if seen and seen[-1] == tensor and fault == 'masked':
        now = 0
      seen.append('finish')
      return d.hexdigest()
    return SimpleNamespace(update=update, hexdigest=finish, digest=d.digest)

  def run(feeds, *, expected, before_launch):
    nonlocal now, calls
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    calls += 1
    now += 1
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(fe, '_tensor_header', mark)
  monkeypatch.setattr(fe, 'hashlib', SimpleNamespace(sha256=digest))
  if fixed:
    # The eight fixed frames enter execute() directly, without the Jetlink
    # exception handler that copies timestamps from recurrent requests.
    def drive(step):
      step(inputs, wanted, _zero(inputs)['outputs'].tobytes())
    result, checksum = fe._paced_frames(small_spec, run, drive, 1, clock=lambda: now, sleep=None, observe=None, jetlink=True)
    assert (checksum is not None) is (fault == 'in_time')
  else:
    result = bench.paced_continuous(small_spec, saved, run, plan_sha256='e'*64, deadline_ns=960 * 10**9)
    assert result['continuous_checks_passed'] is (fault == 'in_time')
  assert calls == result['io_readbacks'] == int(fault == 'in_time')
  if fault == 'in_time':
    assert result['max_work_ns'] == fe.PERIOD_NS - 1
  else:
    assert seen[-1] == tensor and result['late'] == result['timing_failure_frame'] == 1
    assert result['hash_offset_ns'] == fe.PERIOD_NS
    if fault.startswith('header_before_state'):
      assert tensor + '_hash_offset_ns' not in result
    else:
      assert result[tensor + '_hash_offset_ns'] == fe.PERIOD_NS
    assert 'reset_offset_ns' not in result


@pytest.mark.parametrize('tensor', ['action_t', 'desire_pulse', 'features_buffer', 'traffic_convention'])
@pytest.mark.parametrize('fault', ['skip', 'repeat', 'partial', 'swap', 'state_header_boundary_skip', 'state_header_boundary_repeat', 'skip_data'])
def test_paced_hash_requires_each_state_boundary(monkeypatch, small_spec, tensor, fault):
  from openpilot.tools.jetson import engine_experiments
  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  saved = bench._capture(small_spec, 1, _zero)
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: 0))
  original = fe._input_hash
  def altered(feeds, *, hash_progress):
    def progress(name=None, end=0):
      if name == tensor:
        if fault == 'state_header_boundary_repeat' and end == 0:
          hash_progress(name, end)
        if fault == 'skip' or (fault == 'state_header_boundary_skip' and end == 0) or (fault == 'skip_data' and end > 0):
          return False
        if fault == 'repeat':
          hash_progress(name, end)
        if fault == 'partial':
          end -= 1
        if fault == 'swap':
          name = 'traffic_convention' if name != 'traffic_convention' else 'action_t'
      return hash_progress(name, end)
    return original(feeds, hash_progress=progress)
  def run(*args, **kwargs):
    pytest.fail('incomplete state timing reached inference')
  run.targeted_reset = True
  run.io_readbacks = lambda: 0
  monkeypatch.setattr(fe, '_input_hash', altered)
  with pytest.raises(ValueError, match='hash timing'):
    bench.paced_continuous(small_spec, saved, run, plan_sha256='e'*64, deadline_ns=960 * 10**9)


def test_original_history_uses_separate_readonly_uint8_windows(small_spec):
  queue, feeds = fe.recurrent_buffers(small_spec, original=True, borrow_images=True)
  control, copied = fe.recurrent_buffers(small_spec, original=True)
  candidate, other = fe.recurrent_buffers(small_spec, original=False, borrow_images=True)
  for ring in (queue.img_q, queue.big_img_q):
    assert ring.storage.dtype == np.uint8 and len(ring.storage) == 6
    assert not np.shares_memory(ring.storage, candidate.img_q.storage)
    assert not np.shares_memory(ring.storage, candidate.big_img_q.storage)
  for n in (151, 12):
    queue.reset()
    control.reset()
    packed = np.zeros(small_spec.packed_nelem, np.float32)
    for i, (image, controls) in enumerate(fe.recurrent_stimuli(small_spec, n)):
      packed[:12] = controls
      packed[12:] = i - 74
      control.step_into(image, packed, copied)
      queue.step_into(image, packed, feeds)
      for key, value in feeds.items():
        assert value.dtype == copied[key].dtype and value.shape == copied[key].shape
        assert value.tobytes() == copied[key].tobytes()
      for name in ('img', 'big_img'):
        assert not feeds[name].flags.writeable and not np.shares_memory(feeds[name], other[name])
        with pytest.raises(ValueError):
          feeds[name].flags.writeable = True
  feeds['img'] = feeds['img'].copy()
  with pytest.raises(ValueError, match='destination'):
    queue.step_into(image, packed, feeds)


def test_original_windows_never_apply_candidate_cast(small_spec):
  with pytest.raises(ValueError):
    fe.recurrent_buffers(small_spec, original=True, image_cast=object(), borrow_images=True)


@pytest.mark.parametrize('frame', [1, 149])
@pytest.mark.parametrize('stage', ['stimulus', 'history_read', 'stimulus_hash'])
@pytest.mark.parametrize('fault', ['expired', 'reversed', 'in_time'])
def test_independent_prepare_boundary(tmp_path, small_spec, monkeypatch, stage, fault, frame):
  """A late image or reference must not be concealed by a later clock sample."""
  from openpilot.tools.jetson import engine_experiments
  monkeypatch.setattr(fe, 'PACED_FRAMES', frame)
  saved = bench._capture(small_spec, frame, _zero)
  generate, read, original = bench._stimuli, bench._FileRows.__getitem__, bench._stimulus_hash
  now, cpu, calls, seen = 1, 0, 0, []
  keys = ['stimulus', 'history_read', 'stimulus_hash']

  def mark(key):
    nonlocal now, cpu
    cpu += (17 if key == 'history_read' else 31) if calls == frame - 1 else 1
    if calls == frame - 1:
      seen.append(key)
      if key == stage:
        now += dict(expired=fe.PERIOD_NS, reversed=-1, in_time=fe.PERIOD_NS - 2)[fault]
      elif stage in seen and fault == 'reversed':
        now += 1

  def stimuli(*args):
    for item in generate(*args):
      mark('stimulus')
      yield item

  def row(self, index):
    item = read(self, index)
    mark('history_read')
    return item

  def fingerprint(*args):
    result = original(*args)
    mark('stimulus_hash')
    return result

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9)

  def run(feeds, *, expected, before_launch):
    nonlocal calls, now
    simulate_reset(before_launch, feeds)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feeds)
    calls += 1
    now += 1
    return _zero(feeds)

  run.targeted_reset = True
  run.io_readbacks = lambda: calls
  monkeypatch.setattr(fe, 'thread_time_ns', lambda: cpu)
  monkeypatch.setattr(bench, '_stimuli', stimuli)
  monkeypatch.setattr(bench._FileRows, '__getitem__', row)
  monkeypatch.setattr(bench, '_stimulus_hash', fingerprint)
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  with (tmp_path/'rows').open('w+b') as stream:
    stream.writelines(saved.rows)
    rows = bench._FileRows(SimpleNamespace(stream=stream, check_room=lambda: None, check_budget=lambda: None))
    ref = saved._replace(rows=rows)
    r = bench.paced_continuous(small_spec, ref, run, plan_sha256='e'*64, deadline_ns=960 * 10**9, sleep=wait)
  for key, cost in [('history_read', 17), ('stimulus_hash', 31)]:
    field = key + '_thread_ns'
    if fault != 'in_time' and key in seen:
      assert r[field] == cost
    else:
      assert field not in r
  if fault == 'in_time':
    assert calls == frame and seen == keys and r['continuous_checks_passed']
    assert r['max_work_ns'] == fe.PERIOD_NS - 1
  else:
    assert calls == r['io_readbacks'] == r['jetlink_frames'] == frame - 1
    assert seen == keys[:keys.index(stage)+1]
    assert r['late'] == 1 and r['timing_failure_frame'] == frame and not r['continuous_checks_passed']
    previous_max = 0 if frame == 1 else 1
    assert r['max_work_ns'] == (fe.PERIOD_NS if fault == 'expired' else previous_max)
    assert r['max_slot_ns'] == (fe.PERIOD_NS if frame == 1 and fault == 'expired' else previous_max)
    assert stage + '_offset_ns' in r and 'dispatch_offset_ns' not in r
    assert not any(k in r for k in ('copy_begin_offset_ns', 'cast_peak_ns', 'hash_peak_ns', 'wait_offset_ns'))


@pytest.mark.parametrize('narrow', [False, True])
@pytest.mark.parametrize('flip', [None, 0, 1, 8191, 16385, 32767, 32768, 65537])
def test_repeated_pair_cast_checks_every_word_and_checkpoint(monkeypatch, narrow, flip):
  pytest.importorskip('jetlink')
  src = np.tile(np.array([7, 249], np.uint8), 32769)
  if flip is not None:
    src[flip] ^= 1
  out = np.empty(src.size, np.float16)
  block = fe._SHORT_CAST_INDICES if narrow else fe._CAST_INDICES
  positions, lookups = [], []
  take = np.take

  def record(table, indices, **kwargs):
    lookups.append(len(indices))
    return take(table, indices, **kwargs)

  def check(key, offset):
    assert key == 'img_cast_offset_ns'
    positions.append(offset)
    return narrow

  _observe_camera_lookup(monkeypatch, record)
  fe._convert_image(src, out, camera='img', checkpoint=check)
  assert out.tobytes() == src.astype(np.float16).tobytes()
  assert positions == [*range(0, src.size, 2 * block), src.size]
  assert lookups == ([] if flip is None or flip >= 65536 else [block])
