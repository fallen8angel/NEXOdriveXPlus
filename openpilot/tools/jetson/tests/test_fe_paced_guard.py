"""No GPU or wall time required. Inject work across fixed slots of the 9,001-frame FE replay."""
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import fe_gelu as fe
from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA

np = pytest.importorskip('numpy')
MS = 1_000_000


def simulate_reset(before_launch, inputs):
  before_launch.before_reset()
  for name in inputs:
    before_launch.reset_checkpoint(name)
  before_launch.reset_checkpoint('outputs')


def simulate_readback(mark, inputs):
  mark('engine_done_offset_ns')
  mark('readback_start_offset_ns')
  for i in range(1, len(inputs) + 2):
    mark('readback_ready_offset_ns')
    mark('readback_submit_offset_ns', i)
  mark('readback_sync_offset_ns')


def play(monkeypatch, at, *, prepare=0, hashing=0, upload=0, engine=0, check=0, skipped=0, calls=None, runtime=12 * MS,
         audit=0, after_compare=0, terminal=0, panel_skew=None, preempt=0, waits=None, change=None, oversleep=0):
  now = completed = interruption = 0
  feeds = {'img': np.zeros(1, np.float16)}
  output = np.zeros((1, 2576), np.float16)
  expected = [('static' if i < 8 else 'recurrent', output.tobytes()) for i in range(148)]
  hashes = [fe._input_hash(feeds)] * 148
  evidence = dict(machine=fe.platform.machine(), frame_hashes=hashes, inputs_sha256=fe._history_hash(hashes))
  ref = dict(sha256=MODEL_SHA), SimpleNamespace(sha256=MODEL_SHA), evidence, expected

  def wait(seconds):
    nonlocal now
    if waits is not None:
      waits.append(round(seconds * 1e9))
    now += round(seconds * 1e9) + (oversleep if completed + 1 == at else 0)

  def sequence(contract, spec, step, *, original):
    nonlocal now, interruption
    for label, _ in expected:
      if completed + 1 == at:
        now += prepare
        interruption = preempt
        if change is not None:
          change(feeds, output, evidence, expected, completed % 148)
      step(label, feeds)

  fingerprint, record = fe._input_hash, fe.record

  def timed_hash(inputs):
    nonlocal now
    if completed + 1 == at:
      now += hashing
    return fingerprint(inputs)

  def run(inputs, *, expected, before_launch):
    nonlocal completed, now
    simulate_reset(before_launch, inputs)
    if completed + 1 == at:
      now += upload
    before_launch()
    if completed + 1 == at:
      now += engine
    simulate_readback(before_launch.readback_checkpoint, inputs)
    completed += 1
    if calls is not None:
      calls.append(completed)
    now += runtime if completed == at else 12 * MS
    return dict(outputs=output)

  def verify(*args):
    nonlocal now, interruption
    record(*args)
    if completed == at:
      now += check
      interruption = after_compare

  # A missed readback followed by a double increment (or vice versa) has the correct final total.
  reads = 0
  def counter():
    nonlocal reads, now
    reads += 1
    if reads == at + 1:
      now += audit
    if reads == fe.PACED_FRAMES + 2:
      now += terminal
    return 444 + completed + (skipped if completed == at else 0)

  observed = None
  def observe():
    nonlocal observed
    if completed + 1 == at:
      observed = now + panel_skew
    return None  # A missing HUD status alone must not invalidate the GPU clock.

  def clock():
    nonlocal observed, now, interruption
    if interruption:
      stamp = now
      now += interruption
      interruption = 0
      return stamp
    stamp, observed = observed, None
    return now if stamp is None else stamp

  run.io_readbacks = counter
  run.targeted_reset = True
  monkeypatch.setattr(fe, '_sequence', sequence)
  monkeypatch.setattr(fe, '_input_hash', timed_hash)
  monkeypatch.setattr(fe, 'record', verify)
  return fe.paced_replay(ref, run, plan_sha256='1'*64, clock=clock, sleep=wait, observe=observe if panel_skew is not None else None)


@pytest.mark.parametrize('prepare', [0, 38 * MS - 1])
def test_prepared_during_slack_does_not_count_deliberate_sleep(monkeypatch, prepare):
  report = play(monkeypatch, 149, prepare=prepare)
  assert fe.paced_passed(report) and report['max_slot_ns'] == 12 * MS
  assert report['max_work_ns'] == prepare + 12 * MS
  assert report['max_gap_ns'] == fe.PERIOD_NS and 'early_setup_ns' not in report


@pytest.mark.parametrize(('frame', 'delays', 'last', 'offset', 'finished'), [
  (2, dict(prepare=60 * MS), 'dispatch', 22, False),
  (149, dict(prepare=12 * MS, hashing=38 * MS), 'hash', 38, False),
  (150, dict(prepare=15 * MS, upload=35 * MS), 'launch', 35, False),
  (3, dict(prepare=10 * MS, engine=42 * MS), 'engine_done', 42, False),
  (3, dict(prepare=38 * MS, hashing=12 * MS), 'hash', 12, False),
  (149, dict(prepare=38 * MS), 'end', 12, True),
  (9001, dict(prepare=20 * MS, check=18 * MS), 'end', 30, True),
])
def test_early_preparation_exhausts_same_frame_budget(monkeypatch, frame, delays, last, offset, finished):
  report = play(monkeypatch, frame, **delays)
  assert not fe.paced_passed(report) and report['late'] == 1
  assert report['timing_failure_frame'] == frame and report['io_readbacks'] == frame - 1 + finished
  assert report['early_setup_ns'] == min(38 * MS, delays['prepare'])
  assert report[last + '_offset_ns'] == offset * MS
  # A failed dispatch still consumed the preparation time (38 + 22 ms).
  assert report['max_slot_ns'] == offset * MS
  assert report['max_work_ns'] == report['early_setup_ns'] + offset * MS
  if last == 'dispatch':
    assert 'hash_offset_ns' not in report and 'launch_offset_ns' not in report
  if not finished:
    assert report['outputs']['frames'] == frame - 1
    assert report['max_gap_ns'] == (fe.PERIOD_NS if frame > 2 else 0)
    assert 'end_offset_ns' not in report and 'replay_sha256' not in report


@pytest.mark.parametrize('delta', [-1, 1])
def test_readback_counts_cannot_cancel_across_frames(monkeypatch, delta):
  calls = []
  with pytest.raises(ValueError, match='readback.*149'):
    play(monkeypatch, 149, skipped=delta, calls=calls)
  assert len(calls) == 149


def test_zero_runtime_hidden_by_preparation_and_validation(monkeypatch):
  result = play(monkeypatch, 9001, upload=MS, runtime=0, check=2 * MS)
  assert not fe.paced_passed(result)
  assert result['timing_failure_frame'] == 9001 and result['late'] == 1


def test_terminal_counter_is_still_checked_after_comparison(monkeypatch):
  reads = 0
  original = fe._readback_delta

  def change(readbacks, before, calls):
    nonlocal reads
    reads += 1
    if reads == 4:  # Same call count, after a detected third-frame delay.
      return original(lambda: readbacks() + 1, before, calls)
    return original(readbacks, before, calls)

  monkeypatch.setattr(fe, '_readback_delta', change)
  with pytest.raises(ValueError, match='readback.*3'):
    play(monkeypatch, 3, check=38 * MS)
  assert reads == 4


@pytest.mark.parametrize('delay', [38 * MS - 1, 38 * MS])
def test_last_readback_must_fit_last_slot(monkeypatch, delay):
  # No extra slot for the final counter audit. The other work is 12 ms.
  monkeypatch.setattr(fe, 'PACED_FRAMES', 150)
  report = play(monkeypatch, 150, terminal=delay)
  assert report['max_work_ns'] == 12 * MS + delay
  assert fe.paced_passed(report) == (delay < 38 * MS)
  if report['late']:
    assert report['timing_failure_frame'] == 150
    assert report['finished_offset_ns'] == 12 * MS
    assert report['end_offset_ns'] == 50 * MS


@pytest.mark.parametrize('frames, audit, check, terminal', [
  (9001, 0, 38 * MS, -1),  # Comparison reached the deadline before the final counter rolled back.
  (150, -1, 1, 0),         # A subsequent comparison can hide a reversed per-frame counter sample.
  (150, 1, -1, 0),
  (150, 0, -1, 1),
  (150, 0, 38 * MS - 1, 0),
])
def test_final_checks_cannot_cancel_a_reversed_clock(monkeypatch, frames, audit, check, terminal):
  monkeypatch.setattr(fe, 'PACED_FRAMES', frames)
  result = play(monkeypatch, frames, audit=audit, check=check, terminal=terminal)
  assert result['io_readbacks'] == result['outputs']['frames'] == frames
  if min(audit, check, terminal) >= 0:
    assert fe.paced_passed(result) and result['max_work_ns'] == fe.PERIOD_NS - 1
    assert not any(key in result for key in fe.TIMING_FAILURE_KEYS)
    for key in ('client_start_offset_ns', 'audited_offset_ns', 'compared_offset_ns'):
      assert not fe.paced_passed({**result, key: 0})
    return
  assert not fe.paced_passed(result) and result['late'] == 1
  assert result['timing_failure_frame'] == frames
  assert result['returned_offset_ns'] == 12 * MS
  assert result['audited_offset_ns'] == 12 * MS + audit
  assert result['compared_offset_ns'] == 12 * MS + audit + check
  assert result['end_offset_ns'] == 12 * MS + audit + check + terminal
  assert result['max_work_ns'] == 12 * MS + max(0, audit, audit + check, audit + check + terminal)


def test_last_history_update_and_counter_share_one_deadline(monkeypatch):
  # As in continuous replay, the last frame updates the digest as well.
  monkeypatch.setattr(fe, 'PACED_FRAMES', 148)
  result = play(monkeypatch, 148, after_compare=38 * MS, terminal=-1)
  assert not fe.paced_passed(result) and result['timing_failure_frame'] == 148
  assert result['terminal_offset_ns'] == fe.PERIOD_NS
  assert result['compared_offset_ns'] == 12 * MS and result['end_offset_ns'] == fe.PERIOD_NS - 1
  assert result['max_work_ns'] == fe.PERIOD_NS


def test_slow_comparison_still_checks_bytes_and_stops_at_the_failed_frame(monkeypatch):
  def mismatch(feeds, output, evidence, expected, index):
    output[0, 1575] = -0.

  cpu = iter(range(0, 10**9, 7000))
  monkeypatch.setattr(fe, 'thread_time_ns', lambda: next(cpu))
  result = play(monkeypatch, 756, runtime=38_126_000, check=72_232_000, change=mismatch)
  assert not fe.paced_passed(result) and result['late'] == 1
  assert result['timing_failure_frame'] == result['io_readbacks'] == result['outputs']['first_difference'] == 756
  assert result['outputs']['signed_zeros'] == result['outputs']['hidden_differences'] == 1
  assert result['compare_thread_ns'] == 7000 and 'terminal_offset_ns' not in result
  assert result['returned_offset_ns'] == result['audited_offset_ns'] == 38_126_000
  assert result['compared_offset_ns'] == result['end_offset_ns'] == result['max_work_ns'] == 110_358_000
  assert 'replay_sha256' not in result


@pytest.mark.parametrize('skew', [-1, 2 * fe.PERIOD_NS, 0])
def test_panel_clock_sample_cannot_hide_expired_slot(monkeypatch, skew):
  # The observation on the final slot must fall between the previous
  # completion and the ready timestamp. Neither edge may run backwards.
  monkeypatch.setattr(fe, 'PACED_FRAMES', 21)
  calls = []
  result = play(monkeypatch, 21, panel_skew=skew, calls=calls)
  assert result.get('panel') is None
  assert fe.paced_passed(result) == (skew == 0)
  if skew:
    assert len(calls) == 20 and result['timing_failure_frame'] == 21 and result['late'] == 1


@pytest.mark.parametrize('missing', ['launch', 'readbacks'])
@pytest.mark.parametrize('jetlink', [False, True])
def test_gpu_checks_must_travel_together(monkeypatch, missing, jetlink):
  import sys
  # A CPU probe has neither GPU hook. A partial GPU wrapper must not be
  # mistaken for such a probe or be allowed to skip the pre-launch deadline.
  monkeypatch.setitem(sys.modules, 'openpilot.tools.jetson.fe_jetlink',
                      SimpleNamespace(Replay=lambda spec: SimpleNamespace(completed=0, resets=0)))
  started = []

  def run(*args, **kwargs):
    pytest.fail('incomplete GPU wrapper reached inference')

  if missing == 'launch':
    run.io_readbacks = lambda: 444
  else:
    run.targeted_reset = True
  with pytest.raises(ValueError, match='incomplete GPU'):
    fe._paced_frames(None, run, lambda step: started.append(1), 148, clock=lambda: 0, sleep=None, observe=None, jetlink=jetlink)
  assert not started


@pytest.mark.parametrize('preempt', [36_580_000, 37_209_000, 38 * MS - 1, 38 * MS, 42_969_000, 50 * MS, 76 * MS, -1])
def test_preemption_between_ready_and_wait_never_replays_stale_sleep(monkeypatch, preempt):
  # The first frame completes at 12 ms. The second is due at 50 ms.
  monkeypatch.setattr(fe, 'PACED_FRAMES', 2)
  waits, calls = [], []
  report = play(monkeypatch, 2, preempt=preempt, calls=calls, waits=waits)
  if preempt == -1:
    assert not waits and calls == [1] and report['late'] == 1
    assert report['wait_offset_ns'] == -38_000_001
    return
  assert waits == ([38 * MS - preempt] if preempt < 38 * MS else [])
  if preempt < 38 * MS:
    assert fe.paced_passed(report) and calls == [1, 2]
    assert report['max_slot_ns'] == 12 * MS and report['max_work_ns'] == preempt + 12 * MS
    assert 'wait_offset_ns' not in report
    return
  # No sleep was attempted. The full interval from frame 1 completion
  # must count, but the part after the slot must not be charged twice.
  assert not fe.paced_passed(report) and report['timing_failure_frame'] == 2
  assert report['early_setup_ns'] == 38 * MS
  assert report['wait_offset_ns'] == report['dispatch_offset_ns'] == preempt - 38 * MS
  if preempt >= fe.PERIOD_NS:
    assert report['max_work_ns'] == preempt and report['max_slot_ns'] == preempt - 38 * MS
    assert calls == [1] and 'hash_offset_ns' not in report and 'end_offset_ns' not in report
  else:
    assert calls == [1, 2] and report['max_work_ns'] == preempt + 12 * MS
    assert report['end_offset_ns'] == preempt - 26 * MS


@pytest.mark.parametrize(('frame', 'prepare', 'delay'), [
  (1, 63 * MS, 0),
  (149, 691_730, fe.PERIOD_NS - 691_730),
  (436, 691_730, 64_114_480),
  (9001, 0, 51 * MS),
])
def test_missed_dispatch_charges_elapsed_work_without_completion(monkeypatch, frame, prepare, delay):
  calls = []
  r = play(monkeypatch, frame, prepare=prepare, oversleep=delay, calls=calls)
  assert r['late'] == 1 and r['timing_failure_frame'] == frame and not fe.paced_passed(r)
  assert r['max_work_ns'] == prepare + delay
  assert r['max_slot_ns'] == (prepare if frame == 1 else delay)
  assert r['max_gap_ns'] == (0 if frame == 1 else fe.PERIOD_NS)
  assert len(calls) == frame - 1 and 'end_offset_ns' not in r


@pytest.mark.parametrize(('frame', 'prepare', 'preempt', 'runtime'), [
  (149, 8 * MS, 5 * MS, 37 * MS),
  (9001, 18 * MS, 1, 32 * MS - 1),
])
def test_pre_wait_work_cannot_hide_in_shortened_sleep(monkeypatch, frame, prepare, preempt, runtime):
  waits = []
  report = play(monkeypatch, frame, prepare=prepare, preempt=preempt, runtime=runtime, waits=waits)
  assert not fe.paced_passed(report) and report['timing_failure_frame'] == frame
  assert report['early_setup_ns'] == prepare + preempt
  assert waits[-1] == -report['wait_offset_ns'] == 38 * MS - prepare - preempt
  assert report['dispatch_offset_ns'] == 0 and report['max_work_ns'] == fe.PERIOD_NS


def test_linux_wait_retries_same_absolute_slot_and_propagates_errors(monkeypatch):
  import ctypes
  import errno
  import time

  if not hasattr(time, 'CLOCK_MONOTONIC') or ctypes.sizeof(ctypes.c_long) != 8:
    pytest.skip('Linux LP64 clock ABI')
  requests = []
  statuses = iter((errno.EINTR, 0, errno.EINVAL))

  def pause(clock, mode, stamp, remaining):
    requests.append((clock, mode, tuple(stamp), remaining))
    return next(statuses)

  monkeypatch.setattr(fe.platform, 'system', lambda: 'Linux')
  monkeypatch.setattr(ctypes, 'CDLL', lambda _: SimpleNamespace(clock_nanosleep=pause))
  assert fe._slot_waiter(time.monotonic_ns, lambda _: None) is None
  assert fe._slot_waiter(lambda: 0, time.sleep) is None
  wait = fe._slot_waiter(time.monotonic_ns, time.sleep)
  wait(456_123_456_789)
  assert requests == [(time.CLOCK_MONOTONIC, 1, (456, 123456789), None)] * 2
  with pytest.raises(OSError) as err:
    wait(457_000_000_000)
  assert err.value.errno == errno.EINVAL and requests[-1][2] == (457, 0)


@pytest.mark.parametrize('submitted', range(9))
@pytest.mark.parametrize('rollback', [False, True])
def test_expiry_during_gpu_reset_stops_remaining_transfers(monkeypatch, submitted, rollback):
  """Use real FE binding sizes, one byte correction and the pinned feature mask."""
  import sys
  from openpilot.tools.jetson.tests.test_fe_bindings import fe_engine

  engine, _ = fe_engine()
  engine.graph_exec, engine.stream = object(), 7
  mask = np.empty(engine.inputs['features_buffer'].shape, np.uint16)
  engine.fe_reset_mask, engine._fe_reset_ptr = mask, mask.ctypes.data
  engine.run = lambda: pytest.fail('Expired slot reached inference')
  feeds = {name: b.host.copy() for name, b in engine.inputs.items()}
  feeds['desire_pulse'].view(np.uint16).flat[0] = 0x3bff
  now = 0
  commands, drained = [], []

  def interrupt():
    nonlocal now
    if len(commands) == submitted:
      now = now - 1 if rollback else fe.PERIOD_NS
    else:
      now += 1

  reset = fe.reset_gpu_buffers

  def start(*args):
    interrupt()  # A preemption after before_reset can invalidate the very first command.
    return reset(*args)

  monkeypatch.setattr(fe, 'reset_gpu_buffers', start)

  def submit(ptr, *args):
    commands.append(ptr)
    assert args[-1] == engine.stream
    interrupt()
    return (0,)

  cuda = SimpleNamespace(_rt=SimpleNamespace(cudaMemsetAsync=submit), check=lambda status: None,
                         memcpy_h2d_async=submit, stream_sync=drained.append)
  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt', SimpleNamespace(cudart=cuda))

  def drive(step):
    nonlocal now
    now += 17 * MS
    step(feeds, fe._input_hash(feeds), engine.outputs['outputs'].host.tobytes())

  run, _ = fe.pinned_replay(engine)
  report, digest = fe._paced_frames(None, run, drive, 1, clock=lambda: now, sleep=None, observe=None, jetlink=False)
  addresses = [b.device_ptr for b in engine.inputs.values()]
  addresses.insert(3, addresses[2])  # Correct the low byte of the first desire value.
  addresses.append(engine.outputs['outputs'].device_ptr)
  assert commands == addresses[:submitted]
  assert drained == [engine.stream] and digest is None
  assert report['late'] == report['timing_failure_frame'] == 1 and report['io_readbacks'] == 0
  assert report['reset_offset_ns'] == 17 * MS
  assert report['max_slot_ns'] == report['max_work_ns'] == (0 if rollback else fe.PERIOD_NS)
  assert report['max_gap_ns'] == 0 and 'outputs' not in report
  if submitted < len(addresses):
    assert report['reset_submitted'] == submitted and report['reset_progress_offset_ns'] == now
    assert 'launch_offset_ns' not in report
  else:
    assert report['launch_offset_ns'] == now


@pytest.fixture(scope='module')
def replay_spec():
  from pathlib import Path
  pytest.importorskip('jetlink')
  from jetlink.spec import spec_from_onnx
  from openpilot.tools.jetson.prepare_engine import MODEL
  return spec_from_onnx(str(Path(__file__).resolve().parents[4] / MODEL), frame_skip=4)


@pytest.mark.parametrize('cost', [500_000, 50_000])
@pytest.mark.parametrize('late_dispatch', [False, True])
def test_short_hash_block_cannot_restore_a_long_interval(monkeypatch, replay_spec, cost, late_dispatch):
  # Dispatch or the first 256 KiB left 1.25 ms. One cheap 64 KiB update does not
  # establish that another 256 KiB can fit in the remaining time.
  image = np.arange(replay_spec.warped_nbytes, dtype=np.uint8).reshape(replay_spec.warped_shape)
  state = np.zeros(replay_spec.packed_nelem, np.float32)
  queue, feeds = fe.recurrent_buffers(replay_spec, original=True)
  queue.step_into(image, state, feeds)
  wanted = fe._input_hash(feeds, original=True)
  output = np.zeros((1, 2576), np.float16)
  now = calls = 0
  blocks = []
  sha256 = fe.hashlib.sha256

  def timed_digest(*args):
    digest = sha256(*args)

    def update(part):
      nonlocal now
      digest.update(part)
      if isinstance(part, memoryview):
        blocks.append(part.nbytes // 1024)
        now += 48_750_000 if not late_dispatch and len(blocks) == 1 else cost * blocks[-1] // 64

    return SimpleNamespace(update=update, hexdigest=digest.hexdigest)

  def run(inputs):
    nonlocal now, calls
    calls += 1
    now += 1
    return dict(outputs=output)

  def drive(step):
    nonlocal now
    if late_dispatch:
      now += 48_750_000
    step(None, wanted, output.tobytes(), stimulus=(image, state, True))

  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  monkeypatch.setattr(fe, 'hashlib', SimpleNamespace(sha256=timed_digest))
  report, digest = fe._paced_frames(replay_spec, run, drive, 1, clock=lambda: now, sleep=None, observe=None, jetlink=True)
  if cost == 500_000:
    assert report['late'] == 1 and not calls and digest is None
    assert report['hash_offset_ns'] == 50_250_000
    assert blocks == ([64] * 3 if late_dispatch else [256, 64, 64, 64])
    assert report['camera_hashed_bytes'] == (192 if late_dispatch else 448) * 1024
  else:
    assert not report['late'] and calls == 1 and digest == sha256(output).hexdigest()
    assert blocks == ([64] * 24 if late_dispatch else [256] + [64] * 20)
    assert report['max_work_ns'] == (49_950_001 if late_dispatch else 49_750_001)


@pytest.mark.parametrize('copies', [0, 2])
@pytest.mark.parametrize('mark', ['client_start_offset_ns', 'queue_end_offset_ns'])
def test_client_and_queue_checks_are_required_exactly_once(monkeypatch, replay_spec, copies, mark):
  from openpilot.tools.jetson import fe_jetlink
  exchange = fe_jetlink.Replay.exchange
  stimulus = (np.zeros(replay_spec.warped_shape, np.uint8), np.zeros(replay_spec.packed_nelem, np.float32), True)

  def altered(link, *args):
    original = link.request_checkpoint

    def checkpoint(key, *progress):
      for _ in range(copies if key == mark else 1):
        original(key, *progress)

    link.request_checkpoint = checkpoint
    return exchange(link, *args)

  monkeypatch.setattr(fe_jetlink.Replay, 'exchange', altered)
  with pytest.raises(ValueError, match='request timing'):
    fe._paced_frames(replay_spec, lambda _: pytest.fail('Invalid history reached inference'),
                     lambda step: step(None, None, None, stimulus=stimulus), 1,
                     clock=lambda: 0, sleep=None, observe=None, jetlink=True)


@pytest.mark.parametrize('queued, audit', [(50_000_000, 0), (50_000_000, -2), (31_000_000, -1),
                                            (40_535_365, 9_464_635), (40_535_365, 9_464_633)])
def test_queue_completion_before_audit(monkeypatch, replay_spec, queued, audit):
  # The vendor gathers feature and desire history after both cameras.
  # An expired queue, or a rollback masked by the audit, must never launch.
  from jetlink.queues import PolicyQueues
  from openpilot.tools.jetson import fe_jetlink
  image = np.zeros(replay_spec.warped_shape, np.uint8)
  state = np.zeros(replay_spec.packed_nelem, np.float32)
  wanted = fe._input_hash({name: np.zeros(shape, np.float16) for name, shape in replay_spec.input_shapes.items()})
  output = np.zeros((1, 2576), np.float16)
  step, verify = PolicyQueues.step_into, fe_jetlink.Replay._verify_history
  now = audited = launched = 0

  def finish(*args):
    nonlocal now
    step(*args)
    now += queued

  def history(link, expected):
    nonlocal now, audited
    if expected and not launched:
      audited += 1
      now += audit
    verify(link, expected)

  def run(feeds):
    nonlocal launched, now
    launched += 1
    now += 1
    return dict(outputs=output)

  def drive(submit):
    submit(None, wanted, output.tobytes(), stimulus=(image, state, True))

  monkeypatch.setattr(PolicyQueues, 'step_into', finish)
  monkeypatch.setattr(fe_jetlink.Replay, '_verify_history', history)
  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  report, digest = fe._paced_frames(replay_spec, run, drive, 1, clock=lambda: now, sleep=None, observe=None, jetlink=True)
  assert audited == int(queued < fe.PERIOD_NS)
  if 0 <= audit and queued + audit < fe.PERIOD_NS:
    assert launched == 1 and not report['late'] and digest and report['max_work_ns'] == fe.PERIOD_NS - 1
  else:
    assert report['late'] and not launched and digest is None
    assert report['queue_end_offset_ns'] == queued
    assert report.get('hash_start_offset_ns') == (queued + audit if audited else None)


@pytest.mark.parametrize('prepare, history, transmit, expected', [
  (710_000, 0, 0, 'blocked'), (1_710_000, 0, 0, 'blocked'), (-1, 0, 1, 'blocked'),
  (0, 710_000, 0, 'blocked'), (100_000, 610_001, 0, 'blocked'), (100_000, -1, 0, 'blocked'),
  (709_999, 0, 1, 'sent'), (100_000, 0, -1, 'sent'), (709_998, 0, 0, 'ok'), (0, 709_998, 0, 'ok'),
])
def test_late_dispatch_cannot_send_expired_packed_state(monkeypatch, replay_spec, prepare, history, transmit, expected):
  """A 48.29 ms wake-up with 1 ms of early work leaves 710 us for the entire request."""
  from openpilot.tools.jetson import fe_jetlink
  spec = replay_spec
  image = np.zeros(spec.warped_shape, np.uint8)
  state = np.zeros(spec.packed_nelem, np.float32)
  wanted = fe._input_hash({name: np.zeros(shape, np.float16) for name, shape in spec.input_shapes.items()})
  output = np.zeros((1, 2576), np.float16)
  now = sent = 0
  begin = fe_jetlink.JetlinkClient.infer_begin
  verify = fe_jetlink.Replay._verify_history
  clients = []

  def verify_history(link, frame):
    nonlocal now
    verify(link, frame)
    if link.completed == frame == 1:
      now += history

  class DelayedState(np.ndarray):
    def tobytes(self):
      nonlocal now
      if sent == 1:
        now += prepare
      return super().tobytes()

  def send(*args, **kwargs):
    nonlocal now, sent
    # A blocked copy alone cannot undo a client sequence already issued.
    clients.append(args[0])
    sent += 1
    seq = begin(*args, **kwargs)
    if sent == 2:
      now += transmit
    return seq

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9) + 48_290_000

  def drive(step):
    nonlocal now
    step(None, wanted, output.tobytes(), stimulus=(image, state, True))
    now += MS
    step(None, wanted, output.tobytes(), stimulus=(image, state.view(DelayedState), False))

  def run(feeds):
    nonlocal now
    now += 1
    return {'outputs': output}

  monkeypatch.setattr(fe_jetlink.JetlinkClient, 'infer_begin', send)
  monkeypatch.setattr(fe_jetlink.Replay, '_verify_history', verify_history)
  monkeypatch.setattr(fe, 'PACED_FRAMES', 2)
  report, digest = fe._paced_frames(spec, run, drive, 2, clock=lambda: now, sleep=wait, observe=None, jetlink=True)
  assert sent == clients[0].seq == (1 if expected == 'blocked' else 2)
  assert report['jetlink_frames'] == (2 if expected == 'ok' else 1)
  if expected == 'ok':
    assert digest and not report['late'] and report['max_work_ns'] == fe.PERIOD_NS - 1
  else:
    assert digest is None and report['late'] and report['timing_failure_frame'] == 2
    assert report['dispatch_offset_ns'] == 48_290_000 and report['early_setup_ns'] == MS
    assert report['send_start_offset_ns'] == 48_290_000 + prepare
    if history:
      assert report['client_start_offset_ns'] == 48_290_000 + prepare + history
      assert 'send_copy_offset_ns' not in report and clients[0].dead
    assert ('send_offset_ns' in report) == (expected == 'sent')
    assert 'queue_start_offset_ns' not in report
    if min(prepare, history, transmit) < 0:
      assert report['max_slot_ns'] == report['max_work_ns'] == 1
    else:
      assert report['max_slot_ns'] == 48_290_000 + prepare + history + transmit
      assert report['max_work_ns'] == MS + report['max_slot_ns']


@pytest.mark.parametrize('at', [149, 9001])
@pytest.mark.parametrize('fault', ['image', 'hidden', 'machine'])
def test_repeated_slot_keeps_the_admitted_reference(monkeypatch, at, fault):
  # The output digest covers the first cycle. A later cycle must not use
  # new comparison targets while still reporting the original digest.
  monkeypatch.setattr(fe, 'PACED_FRAMES', at)
  calls = []

  def change(feeds, output, evidence, expected, index):
    if fault == 'image':
      feeds['img'][0] = -0.
      evidence['frame_hashes'][index] = fe._input_hash(feeds)
    elif fault == 'hidden':
      output[0, 1575] = -0.
      expected[index] = (expected[index][0], output.tobytes())
    else:
      evidence['machine'] = 'other-machine'

  if fault == 'hidden':
    result = play(monkeypatch, at, change=change, calls=calls)
    assert not fe.paced_passed(result)
    assert result['outputs']['first_difference'] == at and result['outputs']['hidden_differences'] == 1
  else:
    with pytest.raises(ValueError, match='history|reference'):
      play(monkeypatch, at, change=change, calls=calls)
    if fault == 'image':
      assert len(calls) == at - 1


@pytest.mark.parametrize('setup', [9_999_999, 10_000_000, 12_000_000])
@pytest.mark.parametrize('expiry', [False, True])
def test_camera_hash_uses_cumulative_slot_cost(monkeypatch, replay_spec, setup, expiry):
  # Neither dispatch nor the first block alone takes half a slot.
  image = np.zeros(replay_spec.warped_shape, np.uint8)
  state = np.zeros(replay_spec.packed_nelem, np.float32)
  queue, feeds = fe.recurrent_buffers(replay_spec, original=True)
  queue.step_into(image, state, feeds)
  wanted = fe._input_hash(feeds, original=True)
  output = np.zeros((1, 2576), np.float16)
  now, calls, blocks = 0, [], []
  sha256 = fe.hashlib.sha256

  def timed(*args):
    digest = sha256(*args)
    def update(part):
      nonlocal now
      digest.update(part)
      if isinstance(part, memoryview):
        blocks.append(part.nbytes // 1024)
        if len(blocks) == 1:
          now += 15_000_000
        elif expiry:
          now = fe.PERIOD_NS
    return SimpleNamespace(update=update, hexdigest=digest.hexdigest)

  def run(inputs):
    nonlocal now
    now += 1
    calls.append(True)
    return dict(outputs=output)

  def drive(step):
    nonlocal now
    now += setup
    step(None, wanted, output.tobytes(), stimulus=(image, state, True))

  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  monkeypatch.setattr(fe, 'hashlib', SimpleNamespace(sha256=timed))
  report, digest = fe._paced_frames(replay_spec, run, drive, 1, clock=lambda: now, sleep=None, observe=None, jetlink=True)
  width = 64 if setup >= 10_000_000 else 256
  if expiry:
    assert not calls and digest is None and report['late'] == 1
    assert blocks == [256, width] and report['camera_hashed_bytes'] == sum(blocks) * 1024
  else:
    assert calls == [True] and not report['late'] and digest == sha256(output).hexdigest()
    assert blocks == [256] + [width] * (1280 // width)


@pytest.mark.parametrize('mark', ['begin', 'commit', 'cast_start', 'cast_end'])
@pytest.mark.parametrize('pause', [-1, 50_000_000, 49_999_998])
def test_preemption_during_copy_or_cast_cpu_sample(monkeypatch, replay_spec, mark, pause):
  # The CPU counter can itself block. The wall clock immediately before it
  # cannot authorize publishing a complete message or advancing a camera.
  from openpilot.tools.jetson import fe_jetlink
  image = np.zeros(replay_spec.warped_shape, np.uint8)
  state = np.zeros(replay_spec.packed_nelem, np.float32)
  wanted = fe._input_hash({name: np.zeros(shape, np.float16) for name, shape in replay_spec.input_shapes.items()})
  output = np.zeros((1, 2576), np.float16)
  exchange = fe_jetlink.Replay.exchange
  copies = {'begin': 0, 'commit': fe_jetlink.P.HEADER_SIZE + replay_spec.infer_req_nbytes}
  boundary = ('send_copy_offset_ns', copies[mark]) if mark in copies else (
    'img_cast_offset_ns', 0 if mark == 'cast_start' else image[0].nbytes)
  now = 1
  active = False
  paused, launched = [], []

  def sample():
    nonlocal now
    if active and not paused:  # Failure reporting can read the CPU clock again.
      paused.append(True)
      now += pause
    return 0

  def observe(link, *args):
    checkpoint = link.request_checkpoint

    def check(key, *pos):
      nonlocal active
      active = (key, *pos) == boundary
      try:
        return checkpoint(key, *pos)
      finally:
        active = False

    link.request_checkpoint = check
    try:
      return exchange(link, *args)
    finally:
      if pause != 49_999_998:
        assert link.client.t.rx.available == 0
        assert link._queues.img_q.head == 0

  def run(feeds):
    nonlocal now
    launched.append(True)
    now += 1
    return {'outputs': output}

  def drive(submit):
    submit(None, wanted, output.tobytes(), stimulus=(image, state, True))

  monkeypatch.setattr(fe_jetlink.Replay, 'exchange', observe)
  monkeypatch.setattr(fe, 'thread_time_ns', sample)
  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  result, digest = fe._paced_frames(replay_spec, run, drive, 1, clock=lambda: now, sleep=None, observe=None, jetlink=True)
  assert paused == [True]
  if pause == 49_999_998:
    assert digest and launched and not result['late'] and result['max_work_ns'] == fe.PERIOD_NS - 1
  else:
    assert not launched and digest is None and result['timing_failure_frame'] == 1
    assert result[boundary[0]] == pause and 'img_queue_offset_ns' not in result
