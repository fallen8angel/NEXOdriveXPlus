"""FE research regression tests. Never access a vehicle, GPU or external host."""
import json
import sys
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import fe_gelu, fe_study, nexo_n16_candidate_supervisor as supervisor
from openpilot.tools.nexo_usb import fe_bench, fe_check as check, fe_loopback


def response():
  rows = [dict(jetson_mono_s=5*i, hud_trace_age_s=.1, memavailable_kb=6567*1024, panel_gap_count=v,
               encoder_expired_count=0, cpu_busy_pct=8.1, gpu_load_pct=4.) for i, v in enumerate([None, 0, 0])]
  return dict(ok=True, history=dict(fresh=True, available=True, read_only=True, age_s=1.53, samples=rows))


def test_ram_and_uninitialised_hud_counter():
  reply = response()
  stats = check.history_summary(reply, .5)
  assert stats['shortfall_mib'] == 89 and stats['above'] == 0 and stats['gaps'] == (0, 5.)
  rows = reply['history']['samples']
  rows[-1].update(memavailable_kb=6656*1024, panel_gap_count=2)
  stats = check.history_summary(reply, 0)
  assert stats['shortfall_mib'] == 0 and stats['above'] == 1 and stats['gaps'] == (2, 5.)
  rows[-1]['memavailable_kb'] -= 1
  assert check.history_summary(reply, 0)['shortfall_mib'] == 1
  rows[-1].pop('memavailable_kb')
  assert check.history_summary(reply, 0)['available_mib'] is None


@pytest.mark.parametrize('change', [dict(panel_gap_count=None), dict(panel_gap_count=False), dict(panel_gap_count=0),
                                    dict(jetson_mono_s=20), dict(hud_trace_age_s=8.)])
def test_no_zero_when_missing_or_reset(change):
  reply = response()
  rows = reply['history']['samples']
  rows[1]['panel_gap_count'] = 1
  rows[-1].update(panel_gap_count=2)
  rows[-1].update(change)
  assert check.history_summary(reply, 0)['gaps'] is None


@pytest.mark.parametrize('bad', [dict(age_s=19), dict(fresh=False), dict(read_only=1), dict(samples=[]),
                                 dict(samples=[{}]), dict(samples=[dict(jetson_mono_s=1)]*2), dict(age_s=float('nan'))])
def test_no_stale_or_invalid_history(bad):
  reply = response()
  reply['history'].update(bad)
  assert check.history_summary(reply, 1.) is None


@pytest.mark.parametrize('bad', ['--persistent-bulk', '--parked-ai', '--ai-status-only', '--remote'])
def test_incompatible_modes_never_contact_server(monkeypatch, bad):
  monkeypatch.setattr(sys, 'argv', ['check', '--remote-status', bad])
  monkeypatch.setattr(check, 'remote_status', lambda: pytest.fail('unexpected remote action'))
  with pytest.raises(SystemExit):
    check.main()


@pytest.mark.parametrize('mode', ['ok', 'busy', 'changed', 'stale', 'missing'])
def test_remote_only_reads_history(monkeypatch, capsys, mode):
  token = 'c'*64
  links = iter(['link']*3 + ['new' if mode == 'changed' else 'link'])
  calls = []

  class Server:
    def __init__(self, host, port, timeout):
      assert (host, port) == ('127.0.0.1', 7000)
    def request(self, method, path, body=None, headers=None):
      calls.append(path)
      if len(calls) == 1:
        assert method == 'GET' and path == '/api/jetson/status' and body is None
        value = dict(ok=True, csrf=token, management_busy=mode == 'busy')
      else:
        assert method == 'POST' and path == '/api/jetson/action'
        assert headers['X-Jetson-Token'] == token and json.loads(body) == {'action': 'performance_history'}
        value = response()
        if mode == 'stale':
          value['history']['age_s'] = 21
        if mode == 'missing':
          value = dict(ok=False, error=token)
      self.data = json.dumps(value).encode()
    def getresponse(self):
      return SimpleNamespace(length=len(self.data), status=200, read=lambda n: self.data[:n])
    def close(self):
      pass

  monkeypatch.setattr(check.http.client, 'HTTPConnection', Server)
  monkeypatch.setattr(check, 'observe', list)
  monkeypatch.setattr(check, 'link_identity', lambda: next(links))
  monkeypatch.setattr(check, 'parked_ai', lambda: pytest.fail('parked action'))
  monkeypatch.setattr(check, 'persistent_bulk', lambda *_: pytest.fail('bulk access'))
  monkeypatch.setattr(sys, 'argv', ['check', '--remote-status'])
  assert check.main() == (0 if mode == 'ok' else 1)
  assert len(calls) == (1 if mode == 'busy' else 2)
  out = capsys.readouterr().out
  assert token not in out and ('89 MiB' in out) == (mode == 'ok')


def test_boot_paths_are_not_followed(tmp_path, monkeypatch):
  path = tmp_path/'generator'
  monkeypatch.setattr(check, 'GENERATOR', path)
  assert check.boot_file() == '미등록' and fe_study.host_boot(path) == 'missing'
  path.symlink_to(tmp_path/'missing')
  assert '불일치' in check.boot_file() and fe_study.host_boot(path) == 'unverified'


def test_no_automatic_trial_after_memory_wait(monkeypatch):
  with pytest.raises(fe_study.Blocked, match='INSPECTION_ONLY'):
    fe_study.study(None, True, {}, wait_memory=True)
  monkeypatch.setattr(sys, 'argv', ['tool', 'a'*40, '--run-fe-synthetic', '--disconnected-bench', '--wait-memory'])
  with pytest.raises(SystemExit):
    fe_bench.main()


@pytest.mark.parametrize('case', ['stable', 'changed', 'low', 'lease', 'invalid', 'last_low'])
def test_memory_observation_does_not_start_worker(monkeypatch, case):
  closed = []
  lease = SimpleNamespace(start=lambda: None, allowed=lambda: case != 'lease',
                          close=lambda: closed.append(True) or True, failure=False)
  now = [0.]
  def sleep(seconds):
    now[0] += seconds
  reads = 0
  def read():
    nonlocal reads
    reads += 1
    low = case == 'low' or (case == 'last_low' and reads > supervisor.WARM_STABLE_SAMPLES)
    return dict(MemAvailable_bytes=supervisor.START_MIN - int(low), MemTotal_bytes=(32 if case == 'invalid' else 8) << 30)
  def wait(*args, **kwargs):
    return supervisor.wait_for_headroom(*args, **kwargs, clock=lambda: now[0], sleep=sleep)
  monkeypatch.setattr('openpilot.tools.jetson.engine_experiments._host_memory', read)
  mock = SimpleNamespace(GuardLease=lambda _: lease, wait_for_headroom=wait, DISK_MIN=4096 << 20, START_MIN=supervisor.START_MIN)
  monkeypatch.setattr(fe_study, 'reverse', lambda port: port)
  monkeypatch.setattr(fe_study, 'shutil', SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=4096 << 20)))
  report = {}
  args = mock, lambda: case != 'changed', None, 22, report
  if case == 'stable':
    fe_study.inspect_memory(*args)
    assert report['stable_samples'] == supervisor.WARM_STABLE_SAMPLES
  else:
    with pytest.raises(fe_study.Blocked):
      fe_study.inspect_memory(*args)
  assert closed == [True] and now[0] <= 120


def test_no_implicit_reference_reuse():
  from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA
  contract = dict(sha256=MODEL_SHA)
  spec = SimpleNamespace(sha256=MODEL_SHA)
  with pytest.raises(ValueError, match='Incomplete'):
    fe_gelu.compare((contract, spec, {}, ()), lambda _: pytest.fail('no inputs'))


def test_no_joint_credit_for_tcp_alone():
  hud = dict(start=5., end=455., messages=9001, missed_slots=0, dropped=0, max_gap_ms=49.9,
             max_completion_ns=1_000_000, late_completions=0)
  stamps = [i/25 for i in range(12000)]
  good = fe_loopback.joint_result(hud, stamps, 80)
  assert good['cpu_completed_in_window'] == 11251 and good['joint_deadlines_met']
  assert not any(good[k] for k in ('physical_hud_verified', 'gpu_verified', 'usb_verified', 'driving_approved'))
  assert not fe_loopback.joint_result(hud, stamps[::2], 80)['joint_deadlines_met']
  for bad in (dict(missed_slots=1), dict(dropped=1), dict(max_gap_ms=55), dict(messages=9000)):
    assert not fe_loopback.joint_result({**hud, **bad}, stamps, 80)['joint_deadlines_met']


@pytest.mark.parametrize('case', ['ok', 'adjacent', 'missing', 'gap', 'never_met', 'recovered'])
def test_history_brackets_only_current_ram_deficit(case, capsys):
  reply = response()
  a, b, c = reply['history']['samples']
  a['memavailable_kb'] = 6974 * 1024
  c['memavailable_kb'] = 6546 * 1024
  if case == 'missing':
    del b['memavailable_kb']
  elif case == 'gap':
    b['jetson_mono_s'], c['jetson_mono_s'] = 11., 16.
  elif case == 'never_met':
    a['memavailable_kb'] = 6541 * 1024
  elif case == 'recovered':
    c['memavailable_kb'] = 6656 * 1024
  elif case == 'adjacent':
    b['memavailable_kb'] = 6656 * 1024
  info = check.history_summary(reply, .2)
  check.print_history(info)
  text = capsys.readouterr().out
  if case == 'ok':
    assert info['crossing'] == (0, 5, 6974 * 1024, 6567 * 1024)
    assert '감소 407.0 MiB' in text
  elif case == 'adjacent':
    assert info['crossing'] == (5, 10, 6656 * 1024, 6546 * 1024)
    assert '감소 110.0 MiB' in text
  else:
    assert info['crossing'] is None and '미달 진입 전후' not in text


@pytest.mark.parametrize('lost,reason', [
  ('pid', '렌더러 식별 정보 누락'), ('ticks', '렌더러 식별 정보 누락'),
  ('stale', 'HUD 추적 시각 누락 또는 만료'), ('counter', '누적값 누락 또는 형식 오류'),
  ('reset', '누적값 감소'), ('gap', '표본 간격 7.5초 초과'), ('reuse', '렌더러 식별 정보 변경 또는 오류')])
def test_missing_renderer_row_does_not_bridge_hud_counters(lost, reason, capsys):
  reply = response()
  rows = reply['history']['samples']
  for i, row in enumerate(rows):
    row.update(jetson_mono_s=100.5+5*i, panel_gap_count=1+i, encoder_expired_count=1+i,
               renderer_pid=50, hud_renderer_pid=50, hud_renderer_ticks=1300)
  if lost == 'pid':
    for row in rows:
      del row['hud_renderer_pid'], row['hud_renderer_ticks']
    del rows[1]['renderer_pid']
  elif lost == 'ticks':
    del rows[1]['hud_renderer_pid'], rows[1]['hud_renderer_ticks']
  elif lost == 'stale':
    rows[1]['hud_trace_age_s'] = 2.
  elif lost == 'counter':
    rows[1]['panel_gap_count'] = 'private diagnostic'
  elif lost == 'reset':
    rows[1]['panel_gap_count'] = 0
  elif lost == 'gap':
    rows[1]['jetson_mono_s'] += 3.
  else:
    rows[1]['hud_renderer_ticks'] += 1
  info = check.history_summary(reply, .1)
  assert info['gaps'] is None and not any(v[2] == 'panel_gap_count' for v in info['changes'])
  assert info['shortfall_mib'] == 89 and info['valid'] == 3
  assert bool(info['expired']) == (lost in ('counter', 'reset'))
  check.print_history(info)
  out = capsys.readouterr().out
  assert reason in out and ('108.500초' if lost == 'gap' else '105.500초') in out
  assert 'private diagnostic' not in out


@pytest.mark.parametrize('fault', ['none', 'late', 'reverse', 'missing', 'final_low'])
def test_inspection_pairs_low_water_with_hud_without_credit(monkeypatch, capsys, fault):
  from openpilot.tools.jetson import engine_experiments, hud_memory
  minimum = supervisor.START_MIN
  # A 120 MiB + 1 KiB deficit precedes three valid samples. The
  # independent final reading must still reject a 1 KiB shortfall.
  samples = iter([minimum-1024, minimum-(120 << 20)-1024, minimum, minimum, minimum,
                  minimum - (1024 if fault == 'final_low' else 0)])
  now = 0
  def read():
    return dict(MemAvailable_bytes=next(samples), MemTotal_bytes=8 << 30)
  def counters():
    nonlocal now
    now += {'late': 25_000_001, 'reverse': -1}.get(fault, 25_000_000)
    if fault == 'missing':
      raise OSError()
    return dict(hud_anon_kb=241000, boot_anon_kb=39000)
  def sleep(seconds):
    nonlocal now
    now += round(seconds * 1e9)
  def wait(*args, **kwargs):
    return supervisor.wait_for_headroom(*args, **kwargs, clock=lambda: now/1e9, sleep=sleep)
  lease = SimpleNamespace(start=lambda: None, allowed=lambda: True, close=lambda: True, failure=False)
  mock = SimpleNamespace(GuardLease=lambda _: lease, wait_for_headroom=wait, DISK_MIN=4096 << 20, START_MIN=minimum)
  monkeypatch.setattr(engine_experiments, 'fe_host_memory', read)
  monkeypatch.setattr(hud_memory, 'service_counters', counters)
  monkeypatch.setattr(fe_study, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(fe_study, 'reverse', lambda port: port)
  monkeypatch.setattr(fe_study, 'shutil', SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=4096 << 20)))
  report = dict(required_mib=6656)
  args = mock, lambda: True, None, 22, report
  if fault == 'final_low':
    with pytest.raises(fe_study.Blocked, match='RAM_RESERVE'):
      fe_study.inspect_memory(*args)
    assert report['ram_mib'] == 6655
  else:
    fe_study.inspect_memory(*args)
  assert report['stable_samples'] == 3 and report['memory_samples'] == 5
  low = report['wait_ram']['minimum']
  assert low['available_bytes'] == minimum - (120 << 20) - 1024
  assert low['index'] == 2
  assert ('hud_anon_kb' in low) == (fault in ('none', 'final_low'))
  with pytest.raises(fe_bench.Stop):
    fe_bench.summarize(dict(report, reason='RAM_RESERVE'), False, wait_memory=True)
  text = capsys.readouterr().out
  assert '최대 부족량 올림 121 MiB' in text
  assert ('241000' in text and '39000' in text) == (fault in ('none', 'final_low'))


@pytest.mark.parametrize('change', [dict(index=True), dict(index=5), dict(index=1), dict(available_bytes=7 << 30),
                                    dict(available_bytes=True), dict(available_bytes=0), dict(available_bytes=123.0)])
def test_bad_wait_samples_cannot_claim_a_shortfall(capsys, change):
  rows = dict(first=dict(index=1, available_bytes=6656 << 20), last=dict(index=4, available_bytes=6657 << 20),
              minimum=dict(index=2, available_bytes=6536 << 20))
  rows['minimum'].update(change)
  fe_bench._wait_memory_report(dict(memory_samples=4, required_mib=6656, wait_ram=rows))
  assert capsys.readouterr().out == ''
