"""Simulated monotonic timestamps, real local TCP framing, no vehicle or external server."""

import pytest

from openpilot.tools.nexo_usb import fe_loopback as bench


class Clock:
  def __init__(self, offsets):
    self.now = 100_000_000_000
    self.ticks = iter([self.now + offset for offset in offsets])

  def monotonic(self):
    return self.now / 1e9

  def monotonic_ns(self):
    return self.now

  def poll(self, _timeout):
    self.now = next(self.ticks)
    return False


@pytest.mark.parametrize('offsets,missed,over', [
  ([0, 50_000_000, 100_000_000, 150_000_000], 0, 0),
  ([0, 100_000_000], 1, 1), ([0, 99_999_999], 0, 1), ([0, 50_000_001], 0, 1),
])
def test_tcp_deadline_boundary(monkeypatch, offsets, missed, over):
  clock = Clock(offsets)
  writer = bench.HudTx
  monkeypatch.setattr(bench, 'time', clock)
  monkeypatch.setattr(bench, 'HudTx', lambda client: writer(client, clock=clock.monotonic))
  report = bench.loopback(clock, count=len(offsets))
  assert report['missed_slots'] == missed
  assert report['over_50ms'] == over
  assert report['over_100ms'] == 0
  assert report['max_gap_ms'] == max(b - a for a, b in zip(offsets, offsets[1:], strict=False)) / 1e6


def test_cpu_deadline_boundary():
  hud = dict(start=100., end=550., messages=9001, missed_slots=0, dropped=0, max_gap_ms=50.,
             max_completion_ns=1_000_000, late_completions=0)
  stamps = [100_000_000_000 + i*50_000_000 for i in range(9001)]
  result = bench.joint_result(hud, [s/1e9 for s in stamps], 61)
  assert result['cpu_max_gap_ms'] == 50. and result['joint_deadlines_met']
  stamps[4] += 1
  assert not bench.joint_result(hud, [s/1e9 for s in stamps], 61)['joint_deadlines_met']


def test_split_costs_cover_full_completion_interval_and_preserve_deadline_gate():
  start = 100_000_000_000
  hud = dict(start_ns=start, end_ns=start+450_000_000_000, messages=9001, missed_slots=0, dropped=0, max_gap_ms=50.,
             max_completion_ns=1_000_000, late_completions=0)
  stamps = [start + i*50_000_000 for i in range(-1, 9002)]
  starts = [s - 40_000_000 for s in stamps]
  result = bench.joint_result(hud, stamps, 61, call_starts_ns=starts)
  assert result['candidate_run'] == dict(samples=9000, mean_ms=40., p99_ms=40., max_ms=40.)
  assert result['between_calls'] == dict(samples=9000, mean_ms=10., p99_ms=10., max_ms=10.)
  assert result['cpu_completed_in_window'] == 9001 and result['joint_deadlines_met']
  # The inference itself still takes 40 ms. A single extra ns between calls fails.
  starts[100] += 1
  stamps[100] += 1
  result = bench.joint_result(hud, stamps, 61, call_starts_ns=starts)
  assert result['candidate_run']['max_ms'] == 40.
  assert result['between_calls']['max_ms'] == 10.000001
  assert result['cpu_max_gap_ms'] == 50.000001 and not result['joint_deadlines_met']


@pytest.mark.parametrize('starts', [[11, 21], [1, 9], [1], [1, 20]])
def test_invalid_call_timeline_rejected(starts):
  hud = dict(start_ns=1, end_ns=50, messages=9001, missed_slots=0, dropped=0, max_gap_ms=50.,
             max_completion_ns=1_000_000, late_completions=0)
  with pytest.raises(ValueError):
    bench.joint_result(hud, [10, 20], 1, call_starts_ns=starts)


def test_no_rounding_down_an_ambiguous_old_stamp():
  with pytest.raises(ValueError, match='sub-nanosecond'):
    bench.joint_result(dict(start=1., end=10.), [1.1, 1.1500000001], 1)


def test_tcp_checks_count_towards_completed_gap(monkeypatch):
  base = 100_000_000_000
  clock = Clock([0, 50_000_000])
  writer = bench.HudTx
  monkeypatch.setattr(bench, 'time', clock)
  monkeypatch.setattr(bench, 'HudTx', lambda client: writer(client, clock=clock.monotonic))
  # Initial schedule, then poll, send, receive and validated completion for each message.
  offsets = iter([0, 0, 0, 3_000_000, 4_000_000, 4_000_000, 50_000_000, 53_000_000, 54_000_001])
  monkeypatch.setattr(clock, 'monotonic_ns', lambda: base + next(offsets))
  report = bench.loopback(clock, count=2)
  assert report['send_to_receive']['mean_ms'] == 3.
  assert report['decode_and_validate']['max_ms'] == 1.000001
  assert report['missed_slots'] == 0
  assert report['max_gap_ms'] == 50.000001 and report['over_50ms'] == 1


@pytest.mark.parametrize('cost', [49_999_999, 50_000_000])
def test_steady_tcp_gaps_can_mask_a_full_slot_of_latency(monkeypatch, cost):
  base = 100_000_000_000
  clock = Clock([0, 50_000_000])
  writer = bench.HudTx
  monkeypatch.setattr(bench, 'time', clock)
  monkeypatch.setattr(bench, 'HudTx', lambda client: writer(client, clock=clock.monotonic))
  # Equal completion gaps. Only the final decode/check ns differs.
  offsets = iter([0, 0, 0, 49_000_000, cost, cost, 50_000_000, 99_000_000, 50_000_000 + cost])
  monkeypatch.setattr(clock, 'monotonic_ns', lambda: base + next(offsets))
  hud = bench.loopback(clock, count=2)
  assert hud['missed_slots'] == 0 and hud['max_gap_ms'] == 50.
  assert hud['max_completion_ns'] == cost
  assert hud['late_completions'] == (2 if cost == 50_000_000 else 0)


@pytest.mark.parametrize('bad', [dict(max_completion_ns=50_000_000), dict(max_completion_ns=None),
                                 dict(late_completions=1), dict(late_completions=False)])
def test_full_window_rejects_unproven_completion_times(bad):
  hud = dict(start=100., end=550., messages=9001, missed_slots=0, dropped=0, max_gap_ms=50.,
             max_completion_ns=49_999_999, late_completions=0)
  stamps = [100. + i/20 for i in range(9001)]
  assert bench.joint_result(hud, stamps, 61)['joint_deadlines_met']
  assert not bench.joint_result({**hud, **bad}, stamps, 61)['joint_deadlines_met']


def timeline(period=49_900_000):
  start = 100_000_000_000
  hud = dict(start_ns=start, end_ns=start+450_000_000_000, messages=9001, missed_slots=0, dropped=0, max_gap_ms=50.,
             max_completion_ns=1_000_000, late_completions=0)
  returned = [start + i*period for i in range(61 * 148)]
  return hud, [t - 40_000_000 for t in returned], returned, [t + 1_000_000 for t in returned]


def test_only_verified_cpu_frames_can_satisfy_the_tcp_window():
  hud, starts, returned, checked = timeline(50_000_000)
  assert bench.joint_result(hud, returned, 61, call_starts_ns=starts)['joint_deadlines_met']
  # CPU result 9001 is returned on the final boundary, but checked 1 ms later.
  row = bench.verified_result(hud, starts, returned, checked, 61, 0)
  assert row['cpu_completed_in_window'] == 9001
  assert row['checked_outputs']['cpu_completed_in_window'] == 9000
  assert not row['joint_deadlines_met']


@pytest.mark.parametrize('fault', ['none', 'raw', 'check', 'full_call'])
def test_both_cpu_edges_and_full_cost_are_required(fault):
  hud, starts, returned, checked = timeline()
  if fault == 'raw':
    returned[101] += 100_001
  if fault == 'check':
    checked[101] += 100_001
  row = bench.verified_result(hud, starts, returned, checked, 61, int(fault == 'full_call'))
  assert row['joint_deadlines_met'] is (fault == 'none')
  assert row['candidate_run']['mean_ms'] >= 40
  assert row['return_to_check']['max_ms'] == (1.100001 if fault == 'check' else 1.)
  assert (row['checked_outputs']['cpu_max_gap_ms'] > 50) is (fault == 'check')


@pytest.mark.parametrize('fault', ['missing', 'early', 'overlap', 'partial', 'invalid_count'])
def test_missing_or_inconsistent_output_checks_are_rejected(fault):
  hud, starts, returned, checked = timeline()
  if fault == 'missing':
    checked.pop()
  elif fault == 'early':
    checked[22] = returned[22]
  elif fault == 'overlap':
    checked[22] = starts[23] + 1
  elif fault == 'partial':
    for series in (starts, returned, checked):
      series.pop()
  with pytest.raises(ValueError):
    bench.verified_result(hud, starts, returned, checked, 61, False if fault == 'invalid_count' else 0)


def test_window_counts_only_returns_and_checks_of_the_same_frames():
  hud, *series = timeline(49_994_445)
  # First return falls before the window. Last check falls after it.
  starts, returned, checked = [[t - 500_000 for t in edge] for edge in series]
  row = bench.verified_result(hud, starts, returned, checked, 61, 0)
  assert row['cpu_completed_in_window'] == row['checked_outputs']['cpu_completed_in_window'] == 9001
  assert row['return_to_check']['samples'] == 9000
  assert not row['joint_deadlines_met']


@pytest.fixture
def recovery_proof(monkeypatch):
  import hashlib
  from openpilot.tools.nexo_usb import level5
  monkeypatch.setattr(level5, 'HOME_HUD', True)
  monkeypatch.setattr(level5, 'JETLINK_RENDERER', True)
  frames = [bytes([i]) * 5152 for i in range(4)]
  wait = dict(late=50, late237=50, closed=0.125, stale=0.25, short=0.375, nan=0.5, auth=0.625)
  proof = dict(scope='jetson_cpu_socketpair', deadline_ms=50, cooldown_ms=5000, delayed_ms=700,
               vehicle_fallback_verified=False, prepared_cpu=True, rejoin_frame=3, attempt_ms=dict(late=700, late237=237),
               same_frame_sha256=hashlib.sha256(frames[1] * 7).hexdigest(), rejoin_sha256=hashlib.sha256(frames[3]).hexdigest(),
               quarantine_ms=wait, recompute_ms=dict.fromkeys(wait, 80), elapsed_ms={k: v + 80 for k, v in wait.items()})
  return level5.verify_recovery, proof, frames


@pytest.mark.parametrize('ms', [237, 700])
@pytest.mark.parametrize('offset_ns', [-1, 0, 1])
def test_recovery_boundary_is_strict_to_one_ns(recovery_proof, ms, offset_ns):
  verify, row, reference = recovery_proof
  row['elapsed_ms']['late'] = ms + offset_ns / 1e6
  row['recompute_ms']['late'] = row['elapsed_ms']['late'] - row['quarantine_ms']['late']
  assert verify(row, reference) is (ms < 700 or offset_ns < 0)
  assert row['before_237ms'] is (ms == 237 and offset_ns < 0)


@pytest.mark.parametrize('ms', [237, 700])
@pytest.mark.parametrize('case', ['late237', 'closed'])
def test_recovery_stage_sum_cannot_hide_one_ns(recovery_proof, ms, case):
  verify, row, reference = recovery_proof
  row['elapsed_ms'][case] = ms - .000001
  row['recompute_ms'][case] = ms - row['quarantine_ms'][case]
  with pytest.raises(ValueError, match='recovery stages'):
    verify(row, reference)


@pytest.mark.parametrize('case', ['late', 'late237'])
def test_recovery_cpu_cost_cannot_mask_an_early_timeout(recovery_proof, case):
  verify, row, reference = recovery_proof
  row['quarantine_ms'][case] = 49.999999
  row['recompute_ms'][case] = 80.000001
  with pytest.raises(ValueError, match='recovery stages'):
    verify(row, reference)


def test_recovery_missing_cpu_cost_rejected(recovery_proof):
  verify, row, reference = recovery_proof
  row['quarantine_ms']['stale'] = row['elapsed_ms']['stale']
  row['recompute_ms']['stale'] = 0
  with pytest.raises(ValueError, match='recovery stages'):
    verify(row, reference)


@pytest.mark.parametrize('ms', [237, 700])
def test_recovery_subnanosecond_total_cannot_cross_limit(recovery_proof, ms):
  verify, row, reference = recovery_proof
  row['elapsed_ms']['late'] = ms - 1e-12
  row['recompute_ms']['late'] = ms - 50
  with pytest.raises(ValueError, match='recovery stages'):
    verify(row, reference)
