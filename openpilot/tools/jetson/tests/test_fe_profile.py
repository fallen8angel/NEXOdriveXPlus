"""FE 2019 isolated synthetic timing, NCM display and read-only terminal tests."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import fe_gelu as fe, fe_study, ncm_display
from openpilot.tools.jetson.hud_pipeline_trace import HudPipelineTrace
from openpilot.tools.jetson.hud_tx import HudTx
from openpilot.tools.nexo_usb import fe_bench, fe_check as check, fe_loopback


def trace(at, sent):
  return dict(ok=True, trace_age_s=.4, hud_pipeline_trace=dict(updated=at, encoder_sent_count=sent, encoder_expired_count=1,
              waiting_episodes=2, panel_gap_count=3, panel_gap_threshold_s=.15, clock_generation=1))


@pytest.mark.parametrize('fault', ['none', 'session', 'renderer', 'old', 'count', 'clock', 'time', 'busy'])
def test_profile_no_active_actions(monkeypatch, capsys, fault):
  now = [10.]
  calls = []
  token = 'a'*64
  identity = (('11', '1', '4'), {'77'}, 2, 3)
  def local():
    return dict(pid=2, connection_id=3, updated=now[0], state='connected',
                peer=dict(host_pid=6, jetson_boot_id='boot', hud_pipeline=dict(renderer_pid=7, renderer_running=True)))

  def observe():
    now[0] += 30
    value = local()
    if fault == 'renderer':
      value['peer']['hud_pipeline']['renderer_pid'] += 1
    yield 30, now[0], 50, value

  class Server:
    def __init__(self, host, port, timeout):
      assert (host, port) == ('127.0.0.1', 7000)
    def request(self, method, path, body=None, headers=None):
      if method == 'GET':
        assert path == '/api/jetson/status' and not body
        self.data = dict(ok=True, csrf=token, management_busy=fault == 'busy')
        return
      assert path == '/api/jetson/action' and method == 'POST' and headers['X-Jetson-Token'] == token
      action = json.loads(body)['action']
      calls.append(action)
      if action == 'hud_trace':
        self.data = trace(now[0], int(10*now[0]))
        if len(calls) == 2:
          if fault == 'old':
            self.data['trace_age_s'] = 5
          elif fault == 'count':
            self.data['hud_pipeline_trace']['encoder_sent_count'] = 9
          elif fault == 'clock':
            self.data['hud_pipeline_trace']['clock_generation'] += 1
          elif fault == 'time':
            self.data['hud_pipeline_trace']['updated'] += 100
      elif action == 'performance':
        self.data = dict(ok=True, performance=dict(read_only=True, processes=[
          dict(service='nexo-hud-renderer', rss_kb=376568, secret=token), dict(service=token, rss_kb=3400)]))
      else:
        assert action == 'performance_history'
        self.data = dict(ok=True, history=dict(available=True, fresh=True, read_only=True, age_s=1.,
                         samples=[dict(jetson_mono_s=10, memavailable_kb=6562*1024)]))
    def getresponse(self):
      raw = json.dumps(self.data).encode()
      return SimpleNamespace(status=200, length=len(raw), read=lambda n: raw[:n])
    def close(self):
      pass

  monkeypatch.setattr(check, 'status', local)
  monkeypatch.setattr(check, 'link_identity', lambda: None if fault == 'session' and now[0] > 10 else identity)
  monkeypatch.setattr(check, 'observe', observe)
  monkeypatch.setattr(check, 'time', SimpleNamespace(monotonic=lambda: now[0]))
  monkeypatch.setattr(check.http.client, 'HTTPConnection', Server)
  monkeypatch.setattr(sys, 'argv', ['check', '--remote-profile'])
  assert check.main() == int(fault in ('busy', 'session'))
  output = capsys.readouterr().out
  assert token not in output
  assert ('초당 10.0 회' in output) == (fault == 'none')
  if fault in ('busy', 'session'):
    assert calls == (['hud_trace'] if fault == 'session' else [])
  else:
    assert calls == ['hud_trace', 'hud_trace', 'performance', 'performance_history']
    assert '94 MiB' in output and '367.7' in output and 'GPU 시험은 실행하지 않았습니다' in output


@pytest.mark.parametrize('bad', ['--remote-status', '--ai-status-only', '--parked-ai', '--persistent-bulk', '--paced-9001'])
def test_mode_isolation(monkeypatch, bad):
  monkeypatch.setattr(check, 'remote_profile', lambda: pytest.fail('unexpected action'))
  monkeypatch.setattr(sys, 'argv', ['check', '--remote-profile', bad])
  with pytest.raises(SystemExit):
    check.main()
  with pytest.raises(ValueError):
    check.query_7000(token='a'*64, action='restart')


def test_memory_streak_with_gaps():
  rows = [dict(jetson_mono_s=t, memavailable_kb=m*1024) for t, m in
          ((0, 6660), (5, 6656), (10, 6658), (15, 0), (20, 6656), (35, 6750), (40, 6749))]
  info = check.history_summary(dict(ok=True, history=dict(available=True, fresh=True, read_only=True, age_s=1, samples=rows)), 0)
  assert (info['longest'], info['tail'], info['min_mib'], info['max_mib']) == (3, 2, 6656, 6750)


@pytest.mark.parametrize('fault', ['none', 'stale', 'owner', 'boot', 'interface', 'listener', 'link', 'fs'])
def test_boot_mapping_without_opening_endpoint(monkeypatch, tmp_path, fault):
  path = tmp_path/'mapped.json'
  ep = tmp_path/'ep0'
  ep.touch()
  info = ep.stat()
  record = dict(profile='18.4', mapped=True, scope='fe_parked_transport_v1', boot_id='old' if fault == 'boot' else 'current',
                interface=2 if fault == 'interface' else 3, mapped_since_ns=1, sampled_ns=1 if fault == 'stale' else 10**9+1,
                pid=os.getpid(), mount_id=55, usb0_ifindex=11, listeners=[88 if fault == 'listener' else 77],
                ep0=[info.st_dev, info.st_ino])
  path.write_text(json.dumps(record))
  if fault == 'link':
    path.rename(tmp_path/'other')
    path.symlink_to(tmp_path/'other')
  original = Path.lstat
  def lstat(p):
    result = original(p)
    if p in (tmp_path, path):
      fields = list(result)
      fields[4] = int(fault == 'owner')
      return os.stat_result(fields)
    return result
  monkeypatch.setattr(check, 'MAPPING', path)
  monkeypatch.setattr(check, 'EP0', ep)
  monkeypatch.setattr(check, 'read', lambda p: 'current')
  monkeypatch.setattr(check, 'usb', lambda: ('11', '1', '4'))
  monkeypatch.setattr(check, 'listeners', lambda: {'77'})
  monkeypatch.setattr(check, 'time', SimpleNamespace(monotonic_ns=lambda: 2*10**9))
  monkeypatch.setattr(Path, 'lstat', lstat)
  mount = 'other' if fault == 'fs' else 'nexo-ai'
  monkeypatch.setattr(Path, 'read_text', lambda p: f'55 1 1:1 / {tmp_path} rw - functionfs {mount} rw' if p.name == 'mountinfo' else pytest.fail())
  assert (check.mapped_owner() is not None) == (fault == 'none')


def test_panel_counters_independent_of_legacy_alarm():
  seen = HudPipelineTrace()
  for stamp in (0., .05, .15, .27, .43):
    seen.panel(now=stamp, mode='vehicle')
  data = seen.snapshot(now=.43)
  assert data['panel_interval_over_50ms'] == 3 and data['panel_interval_over_100ms'] == 2
  assert data['panel_gap_count'] == 1 and data['vehicle_writes'] == 5


def test_pump_charges_work_without_catch_up(monkeypatch):
  now, delays = [0.], []
  def clock():
    return now[0]
  def send(_):
    now[0] += (.006, .035, 0.)[len(delays)]
  def sleep(delay):
    delays.append(delay)
    now[0] += delay
  client = SimpleNamespace(hello=lambda timeout: {ncm_display.DISPLAY_CAPABILITY: True, ncm_display.CAPABILITY: True},
                           t=HudTx(SimpleNamespace(), clock), _next_seq=lambda: 1)
  monkeypatch.setattr(ncm_display, 'publish', lambda *a, **kw: None)
  monkeypatch.setattr(ncm_display.StatePoll, 'poll', lambda self, receipt: None)
  ncm_display.send_session(client, SimpleNamespace(send=send, status={}), lambda: len(delays) < 3, clock, sleep)
  assert delays == pytest.approx([.014, .005, .02])


@pytest.mark.parametrize('mode', ['all', 'signed', 'late', 'preparation', 'nan'])
def test_paced_9001_with_fake_clock_and_engine(monkeypatch, mode):
  np = pytest.importorskip('numpy')
  now, calls = [0], [0]
  def sleep(s):
    now[0] += round(s*1e9)
  def sequence(contract, spec, step, *, original):
    assert not original
    for i in range(148):
      if calls[0] == 149 and mode == 'preparation':
        now[0] += 100_000_000
      step('static' if i < 8 else 'recurrent', i)
  monkeypatch.setattr(fe, '_sequence', sequence)
  def engine(i):
    assert i == calls[0] % 148
    calls[0] += 1
    now[0] += 50_000_000 if mode == 'late' and calls[0] == 149 else 12_000_000
    value = np.zeros((1, 2576), np.float16)
    if calls[0] == 150 and mode in ('signed', 'nan'):
      value[0, 1064] = -0. if mode == 'signed' else np.nan
    return dict(outputs=value)
  outputs = tuple(('static' if i < 8 else 'recurrent', bytes(5152)) for i in range(148))
  base = dict(sha256=fe_study.MODEL_SHA), SimpleNamespace(sha256=fe_study.MODEL_SHA), {}, outputs
  if mode == 'nan':
    with pytest.raises(ValueError):
      fe.paced_replay(base, engine, clock=lambda: now[0], sleep=sleep)
    return
  report = fe.paced_replay(base, engine, clock=lambda: now[0], sleep=sleep)
  assert fe.paced_passed(report) == (mode == 'all')
  if mode == 'signed':
    row = report['outputs']
    assert row['first_difference'] == 150 and row['first_index'] == 1064
    assert row['signed_zeros'] == row['different_values'] == row['hidden_differences'] == 1
    assert row['max_abs_error'] == 0
  if mode == 'all':
    assert calls[0] == 9001 and now[0] == 450_012_000_000
    assert not fe.paced_passed({**report, 'late': False})
    assert not fe.paced_passed({**report, 'outputs': {**report['outputs'], 'frames': 9000}})
  if mode in ('late', 'preparation'):
    assert report['late'] == 1 and calls[0] == 149


def test_paced_never_implicit(monkeypatch):
  monkeypatch.setattr(sys, 'argv', ['bench', 'a'*40, '--inspect-fe', '--paced-9001'])
  with pytest.raises(SystemExit):
    fe_bench.main()
  with pytest.raises(fe_study.Blocked, match='BENCH_ONLY'):
    fe_study.study(None, False, {}, paced=True)
  from openpilot.tools.jetson.tests.test_fe_study import proof
  assert not fe_study.verdict(proof(), paced=True)['synthetic_passed']


def test_empty_intervals_are_counted_even_with_bursts():
  hud = dict(start=0., end=450., messages=9001, missed_slots=0, dropped=0, max_gap_ms=49.)
  report = fe_loopback.joint_result(hud, [i/100 for i in range(10000)], 90)
  assert report['empty_cpu_intervals'] == 7000 and report['first_empty_interval'] == 2001
  assert not report['joint_deadlines_met']


@pytest.mark.parametrize('case', ['ok', 'renderer', 'counter', 'missing', 'stale', 'starts_late', 'ends_early'])
def test_same_clock_panel_observation(tmp_path, case):
  path = tmp_path/'status'
  samples = []
  for i in range(1, 452):
    trace = dict(last_write_mono=i, completed_writes=i*10, vehicle_writes=i*9, panel_interval_over_50ms=i*8, panel_interval_over_100ms=i)
    if case == 'counter' and i == 222:
      trace['vehicle_writes'] = 0
    if case == 'missing' and i == 222:
      del trace['last_write_mono']
    path.write_text(json.dumps(dict(updated=i, last_panel_send_mono=i, hud_pipeline_trace=trace,
                                    pid=321 if case == 'renderer' and i == 222 else 322)))
    now = i + 2 if case == 'stale' and i == 222 else i + .4
    samples.append((int(now * 10**9), fe.panel_sample(path)))
  if case == 'starts_late':
    samples = samples[5:]
  if case == 'ends_early':
    samples = samples[:-5]
  result = fe.panel_overlap(samples, 1_400_000_000, 451_420_000_000)
  if case == 'ok':
    assert result == dict(observed_ms=449000, writes=4490, vehicle=4041, over50=3592, over100=449, write_hz=10.)
  else:
    assert result is None
