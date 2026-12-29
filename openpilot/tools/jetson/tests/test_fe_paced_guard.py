"""No GPU or wall time required. Inject work across fixed slots of the 9,001-frame FE replay."""
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import fe_gelu as fe
from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA

np = pytest.importorskip('numpy')
MS = 1_000_000


def play(monkeypatch, at, *, prepare=0, hashing=0, upload=0, check=0, skipped=0, calls=None, runtime=12 * MS, terminal=0, panel_skew=None):
  now = completed = 0
  feeds = {'img': np.zeros(1, np.float16)}
  output = np.zeros((1, 2576), np.float16)
  expected = [('static' if i < 8 else 'recurrent', output.tobytes()) for i in range(148)]
  hashes = [fe._input_hash(feeds)] * 148
  evidence = dict(machine=fe.platform.machine(), frame_hashes=hashes, inputs_sha256=fe._history_hash(hashes))
  ref = dict(sha256=MODEL_SHA), SimpleNamespace(sha256=MODEL_SHA), evidence, expected

  def wait(seconds):
    nonlocal now
    now += round(seconds * 1e9)

  def sequence(contract, spec, step, *, original):
    nonlocal now
    for label, _ in expected:
      if completed + 1 == at:
        now += prepare
      step(label, feeds)

  fingerprint, record = fe._input_hash, fe.record

  def timed_hash(inputs):
    nonlocal now
    if completed + 1 == at:
      now += hashing
    return fingerprint(inputs)

  def run(inputs, *, expected, before_launch):
    nonlocal completed, now
    if completed + 1 == at:
      now += upload
    before_launch()
    completed += 1
    if calls is not None:
      calls.append(completed)
    now += runtime if completed == at else 12 * MS
    return dict(outputs=output)

  def verify(*args):
    nonlocal now
    record(*args)
    if completed == at:
      now += check

  # A missed readback followed by a double increment (or vice versa) has the correct final total.
  reads = 0
  def counter():
    nonlocal reads, now
    reads += 1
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
    nonlocal observed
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
  (149, dict(prepare=38 * MS), 'end', 12, True),
  (9001, dict(prepare=20 * MS, check=18 * MS), 'end', 30, True),
])
def test_early_preparation_exhausts_same_frame_budget(monkeypatch, frame, delays, last, offset, finished):
  report = play(monkeypatch, frame, **delays)
  assert not fe.paced_passed(report) and report['late'] == 1
  assert report['timing_failure_frame'] == frame and report['io_readbacks'] == frame - 1 + finished
  assert report['early_setup_ns'] == min(38 * MS, delays['prepare'])
  assert report[last + '_offset_ns'] == offset * MS
  if finished:
    assert report['max_work_ns'] == 50 * MS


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
def test_jetlink_gpu_checks_must_travel_together(monkeypatch, missing):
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
    fe._paced_frames(None, run, lambda step: started.append(1), 148, clock=lambda: 0, sleep=None, observe=None, jetlink=True)
  assert not started
