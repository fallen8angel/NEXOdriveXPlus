"""FE watchdog observation from existing local history only. No sensors or SSH."""
from types import SimpleNamespace
import json

import pytest

from openpilot.tools.jetson import fe_study as study, manage


def trial(start=1000, end=1450):
  marks = {name: value * 10**9 for name, value in dict(build=951, load=952, warm=953, benchmark=954, replay=955,
                                                       paced=start, cleanup=end, closed=end+1).items()}
  return dict(fe_deadline_ns=1910*10**9, fe_stage_ns=marks)


def point(index):
  return dict(jetson_mono_s=1000+index*5, gpu_clock_mhz=204 if index==10 else 918,
              gpu_load_pct=97 if index==10 else 19, power_mode='TEST_A' if index<35 else 'TEST_B')


@pytest.mark.parametrize('lost', ['none', 'poll', 'history', 'both'])
def test_overlapping_gpu_windows_do_not_hide_early_clock_or_missing_samples(tmp_path, monkeypatch, lost):
  now = [950.]
  clock = SimpleNamespace(monotonic=lambda: now[0], monotonic_ns=lambda: int(now[0]*1e9))
  monkeypatch.setattr(manage, 'time', clock)
  monkeypatch.setattr(study, 'time', clock)
  path = tmp_path/'history.json'
  read = manage.read_performance_history
  monkeypatch.setattr(manage, 'read_performance_history', lambda: read(path))
  rows = [point(i) for i in range(-4, 93)]
  rows[0]['gpu_clock_mhz'] = rows[-1]['gpu_clock_mhz'] = 1
  if lost in ('poll', 'both'):
    rows[4+35] = dict(jetson_mono_s=1175.)
  observer = study._GpuHistory()
  for i in (18, 36, 54, 72, 92):
    now[0] = 1000+i*5
    path.write_text(json.dumps(dict(schema_version=1, updated=now[0], read_only=True, samples=rows[:i+5])))
    if lost in ('history', 'both') and i in (18, 36):
      now[0] += 21
    observer.collect()
  assert len(read(path)['history']['samples']) == 48
  result = observer.summary(trial(), 1910*10**9)
  clipped, gap = lost in ('history', 'both'), lost in ('poll', 'both')
  assert result == dict(samples=84 if clipped else 91, paired=91-7*clipped-gap, missing=int(gap),
                        mode_samples=91-7*clipped-gap, mode_changes=int(not gap), read_failures=2*clipped,
                        longest_unobserved_s=35 if clipped else 10 if gap else 5,
                        clock_min_mhz=204, clock_max_mhz=918, load_max_pct=97)
  assert 'TEST_' not in json.dumps(result)


@pytest.mark.parametrize('fault', ['unavailable', 'oversized', 'future', 'reversed', 'exception', 'readonly'])
def test_gpu_observation_failure_never_invents_a_cold_or_idle_device(monkeypatch, fault):
  history = dict(available=True, read_only=True, fresh=True, samples=[point(0)])
  if fault == 'exception':
    def read():
      raise OSError
  else:
    history.update(dict(unavailable={'available': False}, oversized={'samples': [point(i) for i in range(49)]},
                        future={'samples': [point(100)]}, reversed={'samples': [point(2), point(1)]},
                        readonly={'read_only': False})[fault])
    def read():
      return dict(history=history)
  monkeypatch.setattr(manage, 'read_performance_history', read)
  monkeypatch.setattr(study, 'time', SimpleNamespace(monotonic=lambda: 1452., monotonic_ns=lambda: 1452*10**9))
  observer = study._GpuHistory()
  observer.collect()
  result = observer.summary(trial(), 1910*10**9)
  assert result['samples'] == 0 and result['read_failures'] == 1 and result['longest_unobserved_s'] == 450
  assert result['clock_min_mhz'] is result['clock_max_mhz'] is result['load_max_pct'] is None


def test_conflicting_and_invalid_gpu_readings_are_unknown(monkeypatch):
  obs = study._GpuHistory()
  monkeypatch.setattr(study, 'time', SimpleNamespace(monotonic=lambda: 1452., monotonic_ns=lambda: 1452*10**9))
  rows = [point(0), dict(point(1), gpu_clock_mhz=True), dict(point(2), gpu_load_pct=float('nan')), dict(point(3), gpu_load_pct=101)]
  monkeypatch.setattr(manage, 'read_performance_history',
                      lambda: dict(history=dict(available=True, fresh=True, read_only=True, samples=rows)))
  obs.collect()
  rows[0]['gpu_clock_mhz'] = 42
  obs.collect()
  obs.collect()
  result = obs.summary(trial(), 1910*10**9)
  assert result['samples'] == result['missing'] == 4
  assert result['paired'] == 0
  assert result['clock_min_mhz'] is None
  assert obs.summary(trial(), 1911*10**9) is None
  assert obs.summary(trial(end=990), 1910*10**9) is None
  assert obs.summary(trial(end=1453), 1910*10**9) is None
  assert obs.summary({}, 1910*10**9) is None


@pytest.mark.parametrize('fault', ['none', 'blocked', 'unavailable', 'denied'])
def test_paced_monitor_never_blocks_on_history_or_replaces_the_verdict(tmp_path, monkeypatch, fault):
  import threading
  from openpilot.tools.jetson.tests.test_fe_study import proof
  from openpilot.tools.jetson import nexo_n16_candidate_supervisor as supervisor
  now = [950.]
  stage, readers, instances = [], [], []
  original = study._GpuHistory
  started, release = threading.Event(), threading.Event()
  if fault != 'blocked':
    release.set()

  def read():
    readers.append(threading.get_ident())
    started.set()
    release.wait(timeout=5)
    return dict(history=dict(available=fault != 'unavailable', read_only=True, fresh=True, samples=[point(2), point(3)]))

  def observer():
    instances.append(original())
    return instances[-1]

  def child(*, target, args):
    stage.append(args[2])
    assert target is study.worker and args[3] and not instances[0].thread.is_alive()
    return SimpleNamespace(pid=None)

  def watch(proc, check, *args, **kwargs):
    assert not readers
    assert check()
    proc.pid = 42
    assert check()
    assert instances[0].thread.is_alive()
    now[0] = 1452.
    data = proof()
    data.update(state='failed')
    row = data['trials'][0]
    row.update(trial(), state='failed', failed_phase='fe_paced', paced={'late': 1})
    row['inference_checkpoints']['paced'] = 3 << 30
    (stage[0]/'result.json').write_text(json.dumps(data))
    return dict(guard_passed=fault != 'denied', minimum_available_bytes=3 << 30)

  def final(*_):
    # Synchronize the fixture, not the watchdog. A blocked reader is left
    # pending until the supervisor returns so it cannot affect the result.
    assert started.wait(2)
    if fault != 'blocked':
      instances[0].thread.join(2)

  monkeypatch.setattr(study, '_GpuHistory', observer)
  monkeypatch.setattr(manage, 'read_performance_history', read)
  monkeypatch.setattr(study, 'os', SimpleNamespace(listdir=lambda _: ['1'], getpid=lambda: 1))
  monkeypatch.setattr(study, 'sys', SimpleNamespace(modules={}))
  def advance(seconds):
    now[0] += seconds
  monkeypatch.setattr(study, 'time', SimpleNamespace(monotonic=lambda: now[0], monotonic_ns=lambda: round(now[0]*1e9), sleep=advance))
  monkeypatch.setattr(study, 'reverse', lambda *args: 22)
  monkeypatch.setattr(study, 'still_current', lambda *_: True)
  monkeypatch.setattr(study, 'check_runtime', final)
  monkeypatch.setattr(study, 'multiprocessing', SimpleNamespace(get_context=lambda _: SimpleNamespace(Process=child)))
  monkeypatch.setattr('openpilot.tools.jetson.engine_experiments._host_memory', lambda: dict(MemTotal_bytes=8 << 30, MemAvailable_bytes=supervisor.START_MIN))
  monkeypatch.setattr(study, 'shutil', SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=supervisor.DISK_MIN)))
  monkeypatch.setattr(supervisor, 'supervise', watch)
  args = (tmp_path, tmp_path, b'{}', tmp_path, None, supervisor)
  try:
    if fault == 'denied':
      with pytest.raises(study.Blocked, match='WATCHDOG_LOST'):
        study.supervise(*args, paced=True)
    else:
      result = study.supervise(*args, paced=True)
      assert not result['synthetic_passed'] and result['reason'] == 'GPU_9001'
      if fault == 'blocked':
        assert 'paced_history' not in result
      else:
        assert result['paced_history']['paired'] == (0 if fault == 'unavailable' else 2)
        assert result['paced_history']['read_failures'] == int(fault == 'unavailable')
  finally:
    release.set()
    instances[0].thread.join(2)
  assert not instances[0].thread.is_alive()
  assert bool(readers) == (fault != 'denied')
  assert threading.get_ident() not in readers
  assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('bad', [dict(samples=92), dict(paired=True), dict(clock_min_mhz=1000),
                                dict(load_max_pct=float('nan')), dict(longest_unobserved_s=451),
                                dict(mode_changes=91), dict(read_failures=12), dict(missing=-1)])
def test_paced_history_output_is_bounded_and_does_not_expose_mode_strings(bad, capsys):
  from openpilot.tools.nexo_usb import fe_bench as bench
  values = dict(samples=91, paired=91, missing=0, mode_samples=91, mode_changes=1, read_failures=0,
                longest_unobserved_s=5, clock_min_mhz=204, clock_max_mhz=918, load_max_pct=97, mode='NEVER_PRINT')
  assert not bench.show_paced_history(values | bad, 450 * 10**9)
  assert not capsys.readouterr().out
  assert bench.show_paced_history(values, 450 * 10**9)
  output = capsys.readouterr().out
  assert '204~918MHz' in output and '97%' in output and 'NEVER_PRINT' not in output
  assert '미확인' in output


def test_missing_gpu_history_is_unknown_not_zero_load(capsys):
  from openpilot.tools.nexo_usb import fe_bench as bench
  values = dict(samples=1, paired=0, missing=1, mode_samples=0, mode_changes=0,
                read_failures=2, longest_unobserved_s=450)
  assert bench.show_paced_history(values, 450 * 10**9)
  output = capsys.readouterr().out
  assert '최대 간격 450초' in output and '실패 2회' in output and 'MHz' not in output and '%' not in output
