"""CPU-only replay of the Orin driver trace. No service state changes or CUDA calls."""
from pathlib import Path
import pytest

from openpilot.tools.jetson import nexo_n16_build_environment as env
from openpilot.tools.jetson import nexo_n16_memory_admission as admission
from openpilot.tools.jetson import nexo_n16_driver_trace as driver, nexo_n16_tactic_trace as trace
from openpilot.tools.jetson import nexo_n16_trt_trial as trial
from openpilot.tools.jetson.tests.test_nexo_n16_lean_builder import OPT3

MIB = 1024**2


def replay():
  rows = []
  for t, ram, s, gpu, live in [
      (424.2859, 2860.7, 424.2935, 2850.6, 64.0),
      (424.8061, 2815.6, 424.8090, 2803.6, 4.0),
      (425.3269, 2485.7, 425.3209, 2475.7, 64.8),
      (426.3732, 2241.9, 426.1607, 2232.5, 4.5)]:
    counts = dict(cuda_sample_ns=round(s*1e9), cuda_attempt_ns=round(s*1e9), cuda_total_bytes=7990005760,
                  cuda_free_bytes=round(gpu*MIB), live_bytes=round(live*MIB))
    rows.append(dict(phase='tensorrt_engine_build', observed_monotonic=t, MemAvailable_bytes=round(ram*MIB),
                     builder_rss_observed=True, builder_rss_bytes=4000*MIB, nvmap_clients='permission_denied',
                     trt_requests=counts))
  return rows


def test_legacy_nearby_separate_from_strict():
  rows = replay()
  peak = trace.largest_drop(rows)
  assert peak['available_drop_bytes'] / MIB == pytest.approx(618.8)
  assert peak['driver']['cuda_free_delta_bytes'] is None
  assert peak['driver']['legacy_nearby_cuda_delta_bytes'] / MIB == pytest.approx(-618.1)
  assert peak['driver']['alignment'] == 'legacy_estimate'
  assert peak['driver']['cuda_endpoint_age_ns'][0] == -7600000
  assert not peak['allocation_cause_confirmed']
  intervals = driver.interval_evidence(rows, peak)
  assert len(intervals) == 3
  assert intervals[0]['available_delta_bytes'] / MIB == pytest.approx(-329.9)
  assert intervals[0]['legacy_nearby_cuda_delta_bytes'] / MIB == pytest.approx(-327.9)
  assert intervals[1]['alignment'] == 'prior_samples'
  for start in (dict(rows[0], cuda_before_ram=True), dict(rows[0], observed_monotonic=424.28)):
    d = driver.compare(start, rows[-1])
    assert d['alignment'] == 'unavailable' and d['legacy_nearby_cuda_delta_bytes'] is None


def test_read_before_ram_and_do_not_resample(monkeypatch):
  sequence = []
  def get_counts(shared):
    sequence.append('cuda')
    return {'cuda_sample_ns': 1}
  monkeypatch.setattr(trace, 'read_counts', get_counts)
  monkeypatch.setattr(trace.time, 'monotonic_ns', lambda: sequence.append('clock') or 2_000_000_000)
  shared = trace.counters(True)
  row = trace.paired_sample(shared, lambda: sequence.append('ram') or {})
  monkeypatch.setattr(driver, 'observe_nvmap', lambda sample: None)
  trace.observe(row, shared)
  assert sequence == ['cuda', 'clock', 'ram']
  assert row['cuda_before_ram'] and row['observed_monotonic'] == 2.0


def test_idle_dma_scope_and_partial_results(tmp_path):
  assert driver.dma_inventory(tmp_path / 'absent') == {'status': 'unavailable'}
  for index, name in enumerate(('nvmap', 'other')):
    folder = tmp_path / str(index)
    folder.mkdir()
    (folder / 'exporter_name').write_text(name)
    (folder / 'size').write_text('12345')
  assert driver.dma_inventory(tmp_path) == {'status': 'observed', 'nvmap_exports': 1, 'nvmap_export_bytes': 12345}
  (tmp_path / '0/size').write_text('invalid')
  assert driver.dma_inventory(tmp_path) == {'status': 'incomplete'}
  (tmp_path / '0/size').write_text('12345')
  (tmp_path / '3').symlink_to(tmp_path / '0')
  assert 'nvmap_export_bytes' not in driver.dma_inventory(tmp_path)


def test_measure_service_continuity_no_false_recovery(monkeypatch):
  from openpilot.tools.jetson import comma_research_audit as comma
  def services():
    return {k: dict(load_state='loaded', active_state='active', main_pid=111, memory_current_bytes=123)
            for k in env.SERVICES}
  monkeypatch.setattr(env, 'service_snapshot', services)
  monkeypatch.setattr(comma, 'pss_snapshot', lambda pid: {'Pss_bytes': 112})
  before = env.bench_snapshot()
  assert not before['carrot_stopped_pair_observed'] and before['reclaimable_service_bytes'] is None
  assert before['services'][env.SERVICES[0]]['main_pss_bytes'] == 112
  after = env.bench_snapshot()
  after['services'][env.SERVICES[0]] = {'observation': 'unavailable'}
  after['services'][env.SERVICES[1]]['main_pid'] = 112
  result = env.compare_services(before, after)
  assert result[env.SERVICES[0]] == 'not_confirmed_active'
  assert result[env.SERVICES[1]] == 'active_changed_pid'
  assert result[env.SERVICES[2]] == 'active_same_pid'


def test_higher_actual_memory_and_two_live_observations():
  target = admission.headroom_target(6928*MIB, 2109046784)
  assert target == 6992*MIB
  assert admission.headroom_target(6928*MIB, 1948*MIB) == 7028*MIB
  with pytest.raises(ValueError):
    admission.wait_for_reserve(lambda: True, target=1)
  def wait(values, guards):
    ticks = [0]
    states, readings = iter(guards), iter(values)
    return admission.wait_for_reserve(lambda: next(states), 15, target=target,
        read=lambda: {'MemAvailable_bytes': next(readings), 'MemTotal_bytes': 7990005760},
        clock=lambda: ticks[0], sleep=lambda t: ticks.append(ticks.pop()+t))
  ok = wait([target, target-1, target, target], [True]*4)
  assert ok['samples'] == 4 and ok['status'] == 'start_reserve_observed'
  assert wait([target], [True, False])['status'] == 'blocked_offroad_guard'
  assert wait([target-1]*4, [True]*4)['status'] == 'blocked_memory_start_reserve'


def test_mode_is_guarded_offroad(monkeypatch):
  with pytest.raises(ValueError, match='Tactic trace'):
    trial.trial(lambda: True, headroom=True, memory_wait_s=120)
  with pytest.raises(ValueError, match='Headroom'):
    trial.trial(lambda: True, headroom=True)
  original = Path.is_file
  monkeypatch.setattr(Path, 'is_file', lambda p: p == Path('/etc/nv_tegra_release') or original(p))
  flags = OPT3 | dict(late_trim=True, strip_refit=True, tactic_trace=True, driver_trace=True, memory_wait_s=120, headroom=True)
  with pytest.raises(RuntimeError, match='Offroad'):
    trial.trial(lambda: False, **flags)


def test_driver_report_does_not_create_missing_evidence(tmp_path, monkeypatch):
  monkeypatch.setattr(env, 'bench_snapshot', lambda: {})
  result = env.driver_report(tmp_path)
  assert not result['guard_stop_matched'] and not result['automatic_build_allowed']
  assert result['headroom_trial']['receipt_present'] is False
  assert not list(tmp_path.iterdir())


def test_restart_observation_and_admission_block():
  row = env.parse_service('NRestarts=1\nActiveState=active\nMainPID=84')
  before = {'services': {k: row for k in env.SERVICES}}
  after = {'services': {k: dict(row, restarts=2, main_pid=90) for k in env.SERVICES}}
  assert set(env.compare_services(before, after).values()) == {'active_restart_observed'}
  verdict = trial.late_trim_summary(admission.blocked_report({'shortfall_bytes': 456}))
  assert verdict['memory_admission']['shortfall_bytes'] == 456
  assert not verdict['engine_build_attempted'] and not verdict['production_activation_allowed']
