"""FE 2019 isolated synthetic timing, NCM display and read-only terminal tests."""
import hashlib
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


@pytest.mark.parametrize('fault', ['none', 'session', 'renderer', 'old', 'count', 'clock', 'time', 'busy', 'missing'])
def test_profile_no_active_actions(monkeypatch, capsys, fault):
  now = [10.]
  calls = []
  token = 'a'*64
  identity = (('11', '1', '4'), {'77'}, 2, 3)
  def local():
    return dict(pid=2, connection_id=3, updated=now[0], state='connected',
                peer=dict(host_pid=6, jetson_boot_id='boot', hud_pipeline=dict(renderer_pid=7, renderer_running=True)))

  def observe():
    if fault == 'missing':
      for index in range(1, 121):
        now[0] += .25
        value = local()
        if index == 42:
          value['peer'].update(hud_pipeline={}, hud_diagnostics=dict(recovery=dict(report_status='missing')),
                               telemetry=dict(nexo_hud_recovery=dict(renderer_pid=7, last_error=token)))
        yield index/4, now[0], 50, value
      return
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
  if fault == 'missing':
    assert '+10.5초 렌더러 정보 미확인' in output and '복구 기록 missing' in output
    assert '확인 불가 1개 표본' in output and '시작 PID 비교 일치' in output and '직전·직후' in output
  if fault in ('renderer', 'old', 'count', 'clock', 'time'):
    assert {'renderer': '+30초 Jetson 부팅 또는 프로세스 식별값 변경', 'old': '추적 시각 또는 카운터 미확인',
            'count': '추적 기간 또는 전송 카운터 불일치', 'clock': '시계 세대 변경', 'time': '추적 기간 또는 전송 카운터 불일치'}[fault] in output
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


@pytest.mark.parametrize('mode', ['all', 'signed', 'late', 'preparation', 'nan', 'first_preparation', 'clock_reversal',
                                  'reversed_before_wait', 'overslept', 'hash_late', 'hash_reverse', 'late_then_reverse'])
def test_paced_9001_with_fake_clock_and_engine(monkeypatch, mode):
  from openpilot.tools.jetson.tests.test_fe_paced_guard import simulate_readback, simulate_reset
  np = pytest.importorskip('numpy')
  now, calls = [0], [0]
  inputs = [{'img': np.array([i], np.float16)} for i in range(148)]
  def sleep(s):
    now[0] += round(s*1e9)
    if calls[0] == 1 and mode == 'overslept':
      now[0] += 50_000_000
  def sequence(contract, spec, step, *, original):
    assert not original
    if not calls[0] and mode == 'first_preparation':
      now[0] += 50_000_000
    for i in range(148):
      if calls[0] == 1 and mode == 'reversed_before_wait':
        now[0] -= 1
      if calls[0] == 1 and mode == 'clock_reversal':
        now[0] += 10_000_000  # Leave room to launch, then reverse the clock inside the second call.
      if calls[0] == 149 and mode == 'preparation':
        now[0] += 100_000_000
      step('static' if i < 8 else 'recurrent', inputs[i])
  monkeypatch.setattr(fe, '_sequence', sequence)

  def engine(feed, *, expected, before_launch):
    assert np.shares_memory(feed['img'], inputs[calls[0] % 148]['img']) and not feed['img'].flags.writeable
    simulate_reset(before_launch, feed)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, feed)
    calls[0] += 1
    now[0] += 50_000_000 if mode == 'late' and calls[0] == 149 else 12_000_000
    if mode == 'clock_reversal' and calls[0] == 2:
      now[0] -= 12_000_001
    value = np.zeros((1, 2576), np.float16)
    if calls[0] == 150 and mode in ('signed', 'nan'):
      value[0, 1064] = -0. if mode == 'signed' else np.nan
    return dict(outputs=value)
  engine.targeted_reset = True
  engine.io_readbacks = lambda: calls[0]
  outputs = tuple(('static' if i < 8 else 'recurrent', bytes(5152)) for i in range(148))
  hashes = [fe._input_hash(feed) for feed in inputs]
  history = dict(machine=fe.platform.machine(), frame_hashes=hashes, inputs_sha256=fe._history_hash(hashes))
  base = dict(sha256=fe_study.MODEL_SHA), SimpleNamespace(sha256=fe_study.MODEL_SHA), history, outputs
  original_hash = fe._input_hash

  def timed_hash(feeds):
    if calls[0] == 149:
      now[0] += {'hash_late': 50_000_000, 'hash_reverse': -1, 'late_then_reverse': 42_000_000}.get(mode, 0)
    return original_hash(feeds)

  monkeypatch.setattr(fe, '_input_hash', timed_hash)
  compare = fe.record

  def timed_compare(*args):
    compare(*args)
    if mode == 'late_then_reverse' and calls[0] == 150:
      now[0] -= 5_000_000  # The inference returned at 54 ms but the final sample reads 49 ms.

  monkeypatch.setattr(fe, 'record', timed_compare)
  if mode == 'nan':
    with pytest.raises(ValueError):
      fe.paced_replay(base, engine, clock=lambda: now[0], sleep=sleep, plan_sha256='f'*64)
    return
  report = fe.paced_replay(base, engine, clock=lambda: now[0], sleep=sleep, plan_sha256='f'*64)
  assert fe.paced_passed(report) == (mode == 'all')
  if mode in ('hash_late', 'hash_reverse'):
    assert calls[0] == report['io_readbacks'] == 149 and report['timing_failure_frame'] == 150
    assert report['hash_offset_ns'] == (50_000_000 if mode == 'hash_late' else -1)
    assert 'returned_offset_ns' not in report and 'end_offset_ns' not in report
  if mode == 'late_then_reverse':
    assert calls[0] == 150 and report['timing_failure_frame'] == 150
    assert report['returned_offset_ns'] == 54_000_000 and report['end_offset_ns'] == 49_000_000
  if mode in ('reversed_before_wait', 'overslept'):
    assert calls[0] == 1 and report['timing_failure_frame'] == 2
    assert report['ready_offset_ns'] == (-38_000_001 if mode == 'reversed_before_wait' else -38_000_000)
    assert report.get('dispatch_offset_ns') == (None if mode == 'reversed_before_wait' else 50_000_000)
    assert 'end_offset_ns' not in report
  if mode == 'signed':
    row = report['outputs']
    assert row['first_difference'] == 150 and row['first_index'] == 1064
    assert row['signed_zeros'] == row['different_values'] == row['hidden_differences'] == 1
    assert row['max_abs_error'] == 0
  if mode == 'all':
    assert calls[0] == 9001 and now[0] == 450_012_000_000
    unframed = {k: v for k, v in history.items() if k != 'frame_hashes'}
    assert report['replay_sha256'] == fe.paced_binding(unframed, hashlib.sha256(bytes(5152 * 148)).hexdigest(), 'f'*64)
    assert not fe.paced_passed({**report, 'late': False})
    assert not fe.paced_passed({**report, 'outputs': {**report['outputs'], 'frames': 9000}})
  if mode in ('first_preparation', 'clock_reversal'):
    assert report['late'] == 1 and calls[0] == (0 if mode == 'first_preparation' else 2)
  if mode in ('late', 'preparation'):
    assert report['late'] == 1 and calls[0] == 149
    assert report['timing_failure_frame'] == (149 if mode == 'late' else 150)
    assert report['dispatch_offset_ns'] == (0 if mode == 'late' else 62_000_000)
    assert report.get('end_offset_ns') == (50_000_000 if mode == 'late' else None)
  if mode == 'first_preparation':
    assert report['timing_failure_frame'] == 1 and report['ready_offset_ns'] == 50_000_000
    assert 'end_offset_ns' not in report and 'outputs' not in report


def test_paced_never_implicit(monkeypatch):
  monkeypatch.setattr(sys, 'argv', ['bench', 'a'*40, '--inspect-fe', '--paced-9001'])
  with pytest.raises(SystemExit):
    fe_bench.main()
  with pytest.raises(fe_study.Blocked, match='BENCH_ONLY'):
    fe_study.study(None, False, {}, paced=True)
  from openpilot.tools.jetson.tests.test_fe_study import proof
  assert not fe_study.verdict(proof(), paced=True)['synthetic_passed']


def paced_reply(*, remaining_ns=500_000_000_000, **changes):
  from openpilot.tools.jetson.tests.test_fe_study import proof
  result = proof()
  paced = dict(io_readbacks=9001, jetlink_frames=8513, jetlink_resets=61, physical_hud_verified=False,
               vehicle_fallback_verified=False, late=0, max_slot_ns=12_000_000, max_work_ns=15_000_000,
               max_gap_ns=50_000_000, outputs=dict(frames=9001, elements=9001*2576, different_values=0,
                                                   max_abs_error=0., first_difference=None))
  cpu, row = result['cpu_replay'], result['trials'][0]
  paced['replay_sha256'] = fe.paced_binding(cpu['reference'], cpu['reference_outputs_sha256'], row['plan_sha256'])
  row['paced'] = {**paced, **changes}
  row['paced_remaining_ns'] = remaining_ns
  row['inference_checkpoints']['paced'] = 3 << 30
  return dict(fe_study.verdict(result, paced=True), phase='complete', driving_approved=False,
              production_cache_published=False, model_verified=True, display_only=True, reverse_offroad=True,
              entry_ram_stage='pre_fork', entry_ram_kib=7000 << 10,
              memory_samples=3, stable_samples=3, entry_min_mib=6656, entry_available_bytes=[6656 << 20]*3,
              missing=[], min_ram_mib=3000, ram_mib=7000, required_mib=6656, free_mib=5000, required_free_mib=4096)


@pytest.mark.parametrize('remaining_ns', [None, True, 450_049_999_999, 450_050_000_000., 960_000_000_001])
def test_paced_verdict_rejects_unverified_watchdog_budget(remaining_ns, capsys):
  reply = paced_reply(remaining_ns=remaining_ns)
  assert not reply['synthetic_passed'] and reply['reason'] == 'GPU_9001_BUDGET'
  with pytest.raises(fe_bench.Stop, match='GPU_9001_BUDGET'):
    fe_bench.summarize(reply, True, paced=True)
  assert '감시 잔여 시간' in capsys.readouterr().out


@pytest.mark.parametrize('gap,remaining_ns', [(50_000_000, 450_050_000_000), (50_000_001, 960_000_000_000)])
def test_gpu_slots_and_individual_gaps_separate_from_panel_status(gap, remaining_ns, capsys):
  reply = paced_reply(remaining_ns=remaining_ns, max_gap_ns=gap)
  fe_bench.summarize(json.loads(json.dumps(reply)), True, paced=True)
  text = capsys.readouterr().out
  assert '고정 구간 9,001회 통과' in text and '속도 판정을 보류' in text
  assert ('연속 완료 간격 50ms 이내 충족' in text) == (gap <= 50_000_000)
  assert ('연속 완료 간격 50ms 이내 미충족' in text) == (gap > 50_000_000)


@pytest.mark.parametrize('key,value', [
  ('jetlink_frames', None), ('jetlink_frames', 8512), ('jetlink_frames', 8513.), ('jetlink_frames', 9001),
  ('jetlink_resets', None), ('jetlink_resets', 60), ('jetlink_resets', 61.),
  ('img_cast_offset_ns', 1), ('big_img_cast_offset_ns', 1),
  ('cast_peak_ns', 0), ('cast_peak_thread_ns', 0), ('cast_peak_bytes', 32768), ('cast_peak_camera', 1),
  ('hash_peak_ns', 0), ('hash_peak_thread_ns', 0), ('hash_peak_bytes', 262144), ('hash_peak_camera', 2),
  ('copy_begin_offset_ns', 0), ('copy_image_offset_ns', 0), ('copy_second_offset_ns', 1), ('copy_state_offset_ns', 1), ('copy_end_offset_ns', 1),
  ('send_start_offset_ns', 1), ('client_start_offset_ns', 1), ('send_copy_offset_ns', 1), ('send_offset_ns', 1),
  ('request_header_offset_ns', 1), ('input_first_plane_offset_ns', 1), ('input_image_checked_offset_ns', 1), ('input_checked_offset_ns', 1),
  ('queue_start_offset_ns', 1),
  ('img_queue_offset_ns', 1), ('big_img_queue_offset_ns', 1),
  ('img_gather_offset_ns', 1), ('big_img_gather_offset_ns', 1), ('queue_end_offset_ns', 1),
  ('action_t_hash_offset_ns', 1), ('desire_pulse_hash_offset_ns', 1), ('features_buffer_hash_offset_ns', 1), ('traffic_convention_hash_offset_ns', 1),
  ('big_img_hash_offset_ns', 1), ('img_hash_offset_ns', 1), ('camera_hashed_bytes', 1),
  ('request_thread_ns', 0), ('hash_thread_ns', 0), ('reset_submitted', 0), ('reset_progress_offset_ns', 1),
  ('engine_done_offset_ns', 1), ('readback_start_offset_ns', 1), ('readback_ready_offset_ns', 1),
  ('readback_submit_offset_ns', 1), ('readback_sync_offset_ns', 1), ('readback_submitted', 1),
  ('reply_copy_offset_ns', 1), ('reply_copied_offset_ns', 1), ('reply_ready_offset_ns', 1),
  ('reply_received_offset_ns', 1), ('reply_decode_offset_ns', 1),
  ('hash_start_offset_ns', 1), ('finished_offset_ns', 1), ('hash_offset_ns', 0), ('reset_offset_ns', 0), ('launch_offset_ns', 1), ('returned_offset_ns', 1),
  ('copy_thread_ns', 0), ('compare_thread_ns', 0), ('terminal_offset_ns', 1), ('audited_offset_ns', 1), ('compared_offset_ns', 1),
  ('history_read_thread_ns', 0), ('stimulus_hash_thread_ns', 0),
  ('stimulus_offset_ns', -1), ('history_read_offset_ns', 0), ('stimulus_hash_offset_ns', 1),
  ('timing_failure_frame', 1), ('ready_offset_ns', -123), ('wait_offset_ns', -1), ('dispatch_offset_ns', 0), ('end_offset_ns', 1),
  ('max_gap_ns', None), ('max_gap_ns', True), ('max_gap_ns', 0), ('max_gap_ns', 100_000_000),
  ('max_gap_ns', 49_998_666), ('max_gap_ns', 62_000_000),
  ('max_work_ns', None), ('max_work_ns', True), ('max_work_ns', 11_999_999), ('max_work_ns', 50_000_000),
  ('max_slot_ns', 50_000_000), ('max_abs_error', float('nan')), ('max_abs_error', 1.),
  ('first_difference', 1), ('first_index', 0), ('hidden_differences', 1), ('signed_zeros', False),
  ('signed_zeros', 1), ('physical_hud_verified', True), ('vehicle_fallback_verified', True),
  ('paced_remaining_ns', None), ('paced_remaining_ns', True), ('paced_remaining_ns', 450_049_999_999),
  ('paced_remaining_ns', 450_050_000_000.), ('paced_remaining_ns', 960_000_000_001),
])
def test_cli_rechecks_paced_evidence_after_transport(key, value, capsys):
  reply = paced_reply()
  target = reply if key.endswith('_verified') or key == 'paced_remaining_ns' else reply['paced']
  if value is None:
    target.pop(key)
  else:
    target[key] = value
  with pytest.raises(fe_bench.Stop, match='장시간'):
    fe_bench.summarize(reply, True, paced=True)
  assert '9,001회 통과' not in capsys.readouterr().out


@pytest.mark.parametrize('boundary', ['reply_ready_offset_ns', 'reply_received_offset_ns',
                                      'history_read_thread_ns', 'stimulus_hash_thread_ns',
                                      'stimulus_offset_ns', 'history_read_offset_ns', 'stimulus_hash_offset_ns',
                                      'wait_offset_ns', 'dispatch_offset_ns', 'send_start_offset_ns', 'client_start_offset_ns',
                                      'send_copy_offset_ns', 'send_offset_ns',
                                      'copy_begin_offset_ns', 'copy_image_offset_ns', 'copy_second_offset_ns', 'copy_state_offset_ns', 'copy_end_offset_ns',
                                      'request_header_offset_ns', 'input_first_plane_offset_ns', 'input_image_checked_offset_ns', 'input_checked_offset_ns',
                                      'queue_start_offset_ns',
                                      'img_cast_offset_ns', 'big_img_cast_offset_ns', 'reset_progress_offset_ns', 'reset_submitted',
                                      'img_queue_offset_ns', 'big_img_queue_offset_ns',
                                      'img_gather_offset_ns', 'big_img_gather_offset_ns', 'queue_end_offset_ns',
                                      'action_t_hash_offset_ns', 'desire_pulse_hash_offset_ns',
                                      'features_buffer_hash_offset_ns', 'traffic_convention_hash_offset_ns',
                                      'big_img_hash_offset_ns', 'img_hash_offset_ns', 'camera_hashed_bytes', 'request_thread_ns', 'hash_thread_ns',
                                      'engine_done_offset_ns', 'readback_start_offset_ns', 'readback_ready_offset_ns',
                                      'readback_submit_offset_ns', 'readback_sync_offset_ns', 'readback_submitted',
                                      'hash_start_offset_ns', 'reset_offset_ns', 'launch_offset_ns', 'finished_offset_ns',
                                      'audited_offset_ns', 'compared_offset_ns', 'terminal_offset_ns', 'end_offset_ns',
                                      'copy_thread_ns', 'compare_thread_ns'])
def test_failure_offsets_survive_worker_summary_and_block_a_stale_pass(capsys, boundary):
  value = {'camera_hashed_bytes': 262144, 'readback_submitted': 2, 'reset_submitted': 0}.get(boundary, 50_000_000)
  fields = {'timing_failure_frame': 114, 'ready_offset_ns': -900, boundary: value}
  for late in (0, 1):
    reply = paced_reply(late=late, **fields)
    assert not reply['synthetic_passed'] and reply['reason'] == 'GPU_9001'
    assert fields.items() <= reply['paced'].items()
    with pytest.raises(fe_bench.Stop, match='GPU_9001'):
      fe_bench.summarize(json.loads(json.dumps(reply)), True, paced=True)
    text = capsys.readouterr().out
    assert ('로컬 수신 버퍼 복사 직전' in text) == (boundary == 'copy_begin_offset_ns')
    assert ('카메라 바이트 복사 직전' in text) == (boundary == 'copy_image_offset_ns')
    assert ('응답 송신 처리 완료' in text) == (boundary == 'reply_ready_offset_ns')
    assert ('응답 프레임 수신 확인 후' in text) == (boundary == 'reply_received_offset_ns')
    assert ('독립 입력 생성 후' in text) == (boundary == 'stimulus_offset_ns')
    assert ('CPU 원본 이력 읽기 후' in text) == (boundary == 'history_read_offset_ns')
    assert ('원본 이력 읽기 구간 현재 스레드 CPU' in text) == (boundary == 'history_read_thread_ns')
    assert ('독립 입력 지문 구간 현재 스레드 CPU' in text) == (boundary == 'stimulus_hash_thread_ns')
    assert ('독립 입력 지문 계산 후' in text) == (boundary == 'stimulus_hash_offset_ns')
    assert ('두 번째 카메라 복사 직전' in text) == (boundary == 'copy_second_offset_ns')
    assert ('FP32 상태 복사 직전' in text) == (boundary == 'copy_state_offset_ns')
    assert ('로컬 수신 버퍼 복사 직후' in text) == (boundary == 'copy_end_offset_ns')
    assert ('로컬 요청 헤더 확인 후' in text) == (boundary == 'request_header_offset_ns')
    assert ('첫 번째 카메라 대조 후' in text) == (boundary == 'input_first_plane_offset_ns')
    assert ('카메라 바이트 대조 후' in text) == (boundary == 'input_image_checked_offset_ns')
    assert ('입력 바이트 대조 후' in text) == (boundary == 'input_checked_offset_ns')
    assert ('로컬 요청 복사 중' in text) == (boundary == 'send_copy_offset_ns')
    assert ('상태 복사 후 송신 직전' in text) == (boundary == 'send_start_offset_ns')
    assert ('순환 큐 준비 완료 후' in text) == (boundary == 'queue_end_offset_ns')
    assert ('입력 이력 확인 후 Jetlink 호출 직전' in text) == (boundary == 'client_start_offset_ns')
    assert ('엔진 호출 직전' in text) == (boundary == 'launch_offset_ns')
    assert ('GPU 버퍼 초기화 직전' in text) == (boundary == 'reset_offset_ns')
    assert ('역전송 횟수 확인 후' in text) == (boundary == 'audited_offset_ns')
    assert ('출력 비교 후' in text) == (boundary == 'compared_offset_ns')
    assert ('로컬 요청 복사 구간 현재 스레드 CPU' in text) == (boundary == 'copy_thread_ns')
    assert ('출력 비교 구간 현재 스레드 CPU' in text) == (boundary == 'compare_thread_ns')
    assert ('최종 횟수 재검사 직전' in text) == (boundary == 'terminal_offset_ns')
    assert ('프레임 검사 종료' in text) == (boundary == 'end_offset_ns')
    if boundary == 'camera_hashed_bytes':
      assert '반영한 바이트 262144' in text
    elif boundary == 'reset_submitted':
      assert 'GPU 초기화 명령 제출 0 건' in text
    elif boundary == 'readback_submitted':
      assert '역전송 요청 2 / 7건' in text
    else:
      assert '50.000000ms' in text
    assert '114번째' in text and '9,001회 통과' not in text


@pytest.mark.parametrize('bad', [None, True, 0, -1, 3, 4.0])
def test_terminal_separates_cast_delay_from_camera_hash(capsys, bad):
  reply = paced_reply(late=1, timing_failure_frame=62, cast_peak_ns=44_660_425, cast_peak_thread_ns=25_000, cast_peak_camera=2, cast_peak_bytes=196608,
                      hash_peak_ns=2_958_835, hash_peak_thread_ns=123_456, hash_peak_camera=1, hash_peak_bytes=786432)
  if bad is not None:
    reply['paced']['cast_peak_camera'] = bad
    reply['paced']['hash_peak_bytes'] = 786433
  with pytest.raises(fe_bench.Stop, match='GPU_9001'):
    fe_bench.summarize(json.loads(json.dumps(reply)), True, paced=True)
  text = capsys.readouterr().out
  assert ('최장 변환 구간 · big_img · 196608바이트 지점 · 44.660425ms' in text) == (bad is None)
  assert ('최장 변환 구간 현재 스레드 CPU 사용 시간 0.025000ms' in text) == (bad is None)
  assert ('최장 지문 구간 현재 스레드 CPU 사용 시간 0.123456ms' in text) == (bad is None)
  assert ('최장 지문 구간 · img · 786432바이트 지점 · 2.958835ms' in text) == (bad is None)
  assert '9,001회 통과' not in text


def test_waiting_writes_do_not_count_as_vehicle_frames(capsys):
  trace = HudPipelineTrace()
  samples = []
  for i in range(9001):
    stamp = 1 + i / 20
    trace.panel(now=stamp, mode='waiting_data')
    if i % 20 == 0:
      row = trace.snapshot(now=stamp)
      at = round(row['last_write_mono'] * 1e9)
      samples.append((at, (at, 11, row['completed_writes'], row['vehicle_writes'],
                            row['panel_interval_over_50ms'], row['panel_interval_over_100ms'])))
  reply = paced_reply(panel=fe.panel_overlap(samples, 10**9, 451_012_000_000))
  fe_bench.summarize(reply, True, paced=True)
  text = capsys.readouterr().out
  assert '대기 포함 9000회(20.000Hz)' in text and '차량 화면 0회(0.000Hz)' in text
  assert '150ms 초과 미확인' in text
  assert '실제 HUD 20fps와 GPU 동시 완주 및 실차 장애 복귀는 미검증' in text


@pytest.mark.parametrize('fault', ['none', 'generation', 'threshold', 'reset', 'missing', 'excess', 'bool', 'impossible'])
def test_panel_gap_counter_requires_one_clock_and_consistent_buckets(tmp_path, capsys, fault):
  path = tmp_path/'status'
  samples = []
  first, last = (1, 451) if fault == 'none' else (221, 223)
  for i in range(first, last + 1):
    # Ten writes per second include one 200ms gap, seven 100ms and two 50ms.
    trace = dict(last_write_mono=i, completed_writes=i*10, vehicle_writes=i*9, panel_interval_over_50ms=i*8,
                 panel_interval_over_100ms=i, panel_gap_count=i, panel_gap_threshold_s=.15, clock_generation=1)
    if i == 222:
      if fault == 'missing':
        del trace['panel_gap_count']
      elif fault == 'impossible':
        trace['panel_gap_count'] -= 1
      else:
        trace.update({'none': {}, 'generation': dict(clock_generation=2), 'threshold': dict(panel_gap_threshold_s=.16),
                      'reset': dict(panel_gap_count=0), 'excess': dict(panel_gap_count=i+1), 'bool': dict(panel_gap_count=True)}[fault])
    path.write_text(json.dumps(dict(updated=i, last_panel_send_mono=i, hud_pipeline_trace=trace, pid=322)))
    samples.append((i*10**9, fe.panel_sample(path)))
  panel = fe.panel_overlap(samples, first*10**9, last*10**9)
  if fault != 'none':
    assert panel is None
    return
  assert panel['over150'] == 450
  report = paced_reply(panel=panel)
  fe_bench.summarize(report, True, paced=True)
  assert '150ms 초과 450회' in capsys.readouterr().out
  for invalid in (True, -1, 451, None):
    assert 'panel' not in paced_reply(panel=dict(panel, over150=invalid))
    assert not fe_bench.show_panel(dict(panel, over150=invalid))
  assert not fe_bench.show_panel(dict(panel, over150=0))


@pytest.mark.parametrize('bad', [dict(vehicle=-1), dict(vehicle=9001), dict(writes=True), dict(over50=9001),
                                 dict(over100=1), dict(write_hz=10.), dict(write_hz=float('nan')),
                                 dict(observed_ms=1), dict(observed_ms=float('inf')), dict(observed_ms=None)])
def test_bad_panel_evidence_cannot_be_displayed_at_either_boundary(bad, capsys):
  panel = dict(observed_ms=450000., writes=9000, vehicle=9000, over50=0, over100=0, write_hz=20.)
  panel.update(bad)
  reply = paced_reply(panel=panel)
  assert reply['synthetic_passed'] and 'panel' not in reply
  fe_bench.summarize(dict(reply, panel=panel), True, paced=True)
  text = capsys.readouterr().out
  assert '속도 판정을 보류' in text and '패널 쓰기 관측' not in text


def test_counter_durations_must_fit_elapsed_observation():
  panel = dict(observed_ms=450000., writes=4500, vehicle=4500, over50=4500, over100=0, write_hz=10.)
  assert fe_bench.show_panel(panel)
  assert not fe_bench.show_panel(dict(panel, over50=0))
  assert not fe_bench.show_panel(dict(panel, writes=9000, over50=9000, over100=9000, write_hz=20.))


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



@pytest.mark.parametrize('gap', [49_998_666, 62_000_000])
def test_impossible_paced_gap_cannot_certify_the_window(gap):
  assert paced_reply(max_gap_ns=gap)['reason'] == 'GPU_9001'


@pytest.mark.parametrize('name', ['cpu_static', 'cpu_recurrent', 'gpu_static', 'gpu_recurrent',
                                  'gpu_raw_vs_replay', 'gpu_repeat_vs_replay'])
@pytest.mark.parametrize('key,value', [
  (None, None), ('frames', 7), ('elements', 2576), ('different_values', 1), ('max_abs_error', 1.),
  ('first_difference', 0), ('first_index', 0), ('hidden_differences', 1), ('signed_zeros', 1),
  ('different_values', False), ('max_abs_error', float('nan')),
])
def test_recheck_all_compact_replay_rows(name, key, value, capsys):
  reply = paced_reply()
  if key is None:
    del reply[name]
  else:
    reply[name][key] = value
  with pytest.raises(fe_bench.Stop, match=name):
    fe_bench.summarize(reply, True)
  assert '시험 통과' not in capsys.readouterr().out


@pytest.mark.parametrize('key,value', [
  (None, None), ('maximum', 50.), ('maximum', float('nan')), ('p95', 0), ('p95', 49.99),
  ('at_least_50_ms', 1), ('at_least_50_ms', False), ('samples', 147),
])
def test_recheck_gpu_replay_deadlines_before_paced_summary(key, value, capsys):
  reply = paced_reply()
  if key is None:
    del reply['gpu_candidate_call_ms']
  else:
    reply['gpu_candidate_call_ms'][key] = value
  with pytest.raises(fe_bench.Stop, match='148개 시간'):
    fe_bench.summarize(reply, True, paced=True)
  assert '9,001회 통과' not in capsys.readouterr().out


@pytest.mark.parametrize('middle', [
  (115, 1150, 900), (115, 1150, 1151), (115, 1150.5, 650), (115, 1150, True),
  (100, 1150, 650), (115, 1000, 500), (115, 1150, 499), (115, None, None), (115, 1150, 650),
])
def test_vehicle_panel_rate_requires_consistent_intermediate_counts(middle, capsys):
  def sample(at, counts):
    trace = dict(zip(('last_write_mono', 'completed_writes', 'vehicle_writes'), counts, strict=True))
    pipeline = dict(renderer_pid=8, renderer_running=True, trace=trace)
    return at, at, 40., dict(pid=5, updated=at, state='connected', peer=dict(jetson_boot_id='boot', host_pid=6, hud_pipeline=pipeline))

  start = sample(100, (100, 1000, 500))
  check.analyze([start, start, sample(115, middle), sample(130, (130, 1300, 800))])
  text = capsys.readouterr().out
  if middle == (115, 1150, 650):
    assert '10.0 회/초 · 차량 화면 10.0' in text
  else:
    assert '패널 쓰기 속도 미확인' in text and '패널 쓰기 완료' not in text


@pytest.mark.parametrize('stage', ['input_hash_ms', 'backend_call_ms', 'output_check_ms', 'input_setup_ms', 'engine_sync_ms', 'readback_check_ms'])
@pytest.mark.parametrize('bad', [None, {'samples': 147, 'p95': 18., 'maximum': 19.},
                                  {'samples': 148, 'p95': 20.1, 'maximum': 21.},
                                  {'samples': 148, 'p95': 18., 'maximum': 50.}])
def test_nested_gpu_timing_rechecked_at_worker_and_terminal(stage, bad, capsys):
  from openpilot.tools.jetson.tests.test_fe_study import proof
  data = proof()
  gpu = data['trials'][0]['gpu_replay']
  gpu[stage] = bad
  assert fe.accepted(gpu, require_gpu=True)
  assert not fe.accepted(gpu, require_timing=True)
  verdict = fe_study.verdict(data)
  assert verdict['reason'] == 'GPU_TIMING' and not verdict['synthetic_passed'] and verdict['gpu_bit_exact']
  reply = paced_reply()
  reply['gpu_' + stage] = bad
  with pytest.raises(fe_bench.Stop, match='148개 시간'):
    fe_bench.summarize(reply, True, paced=True)
  assert '9,001회 통과' not in capsys.readouterr().out


@pytest.mark.parametrize('foreign', [None, 'f'*64, True])
def test_9001_rejects_missing_or_foreign_binding(foreign, capsys):
  reply = paced_reply()
  reply['paced']['replay_sha256'] = foreign
  with pytest.raises(fe_bench.Stop, match='장시간'):
    fe_bench.summarize(reply, True, paced=True)
  assert '9,001회 통과' not in capsys.readouterr().out
  assert paced_reply(replay_sha256=foreign).get('reason') == 'GPU_9001'


@pytest.mark.parametrize('key', ['run_id', 'inputs_sha256', 'machine', 'interface_sha256', 'plan_sha256', 'outputs_sha256'])
def test_9001_cannot_be_reused_across_references(key):
  from openpilot.tools.jetson.tests.test_fe_study import proof
  result = proof()
  cpu = result['cpu_replay']
  ref = cpu['reference'].copy()
  plan, outputs = result['trials'][0]['plan_sha256'], cpu['reference_outputs_sha256']
  if key == 'plan_sha256':
    plan = '1'*64
  elif key == 'outputs_sha256':
    outputs = '1'*64
  else:
    ref[key] = 'x86_64' if key == 'machine' else '1'*len(ref[key])
  foreign = fe.paced_binding(ref, outputs, plan)
  assert paced_reply(replay_sha256=foreign).get('reason') == 'GPU_9001'


@pytest.mark.parametrize('kind', ['short', 'missing', 'over', 'boolean', 'float'])
@pytest.mark.parametrize('paced', [False, True])
def test_incomplete_device_readbacks_never_pass(kind, paced, capsys):
  from openpilot.tools.jetson.tests.test_fe_study import proof
  reply = paced_reply()
  expected = 9001 if paced else 444
  value = dict(short=expected-1, missing=None, over=expected+1, boolean=True, float=float(expected))[kind]
  if paced:
    assert paced_reply(io_readbacks=value).get('reason') == 'GPU_9001'
    reply['paced']['io_readbacks'] = value
  else:
    result = proof()
    result['trials'][0]['gpu_replay']['io_readbacks'] = value
    assert not fe_study.verdict(result)['gpu_bit_exact']
    reply['gpu_io_readbacks'] = value
  with pytest.raises(fe_bench.Stop, match='장시간' if paced else '역전송'):
    fe_bench.summarize(reply, True, paced=paced)
  assert '통과' not in capsys.readouterr().out


@pytest.mark.parametrize('fault', ('ok', 'missing', 'reboot', 'server', 'disagreement', 'stale', 'stopped', 'pid_type', 'empty', 'old', 'session'))
def test_panel_rates_and_gap_deltas_cannot_span_unverified_renderer(fault, capsys):
  def sample(t):
    trace = dict(last_write_mono=t, completed_writes=10*t, vehicle_writes=9*t, panel_gap_count=0 if t == 10 else 5)
    diag = dict(renderer_pid=8, renderer_running=True, recovery=dict(available=True, report_status='fresh'))
    peer = dict(host_pid=9, jetson_boot_id='old', hud_diagnostics=diag,
                hud_pipeline=dict(renderer_pid=8, renderer_running=True, trace=trace))
    if t == 11:
      if fault == 'missing':
        del peer['jetson_boot_id']
      elif fault == 'reboot':
        peer['jetson_boot_id'] = 'new'
      elif fault == 'server':
        peer['host_pid'] += 1
      elif fault == 'disagreement':
        diag['renderer_pid'] += 1
      elif fault == 'stale':
        diag['recovery'].update(available=False, report_status='stale')
      elif fault == 'stopped':
        diag['renderer_running'] = False
      elif fault == 'pid_type':
        diag['renderer_pid'] = 8.
      elif fault == 'empty':
        peer['hud_diagnostics'] = {}
    updated = 0 if t == 11 and fault == 'old' else t
    session = 3 if t == 11 and fault == 'session' else 2
    return t, t, 40., dict(pid=5, connection_id=session, updated=updated, state='connected', peer=peer)

  check.analyze([sample(10), sample(11), sample(12)])
  out = capsys.readouterr().out
  assert ('10.0 회/초 · 차량 화면 9.0' in out) == (fault == 'ok')
  assert ("'패널 지연': 5" in out) == (fault == 'ok')
  assert ('누락 구간은 미확인' in out) == (fault != 'ok')
  assert bool(check.renderer(sample(11)[3])) == (fault in ('ok', 'reboot', 'server', 'session', 'old'))


@pytest.mark.parametrize('available', [None, 2047, True])
def test_paced_summary_requires_post_replay_reserve(available):
  reply = paced_reply()
  active = reply['inference_checkpoints_mib']
  if available is None:
    del active['paced']
  else:
    active['paced'] = available
  with pytest.raises(fe_bench.Stop, match='2 GiB'):
    fe_bench.summarize(reply, True, paced=True)


@pytest.mark.parametrize('fault', ['none', 'hash', 'setup', 'sync', 'readback', 'before', 'after', 'check_late', 'check_back',
                                   'first_missing', 'raw_extra', 'repeat_missing', 'bad_initial'])
def test_gpu_checks_each_nested_clock_before_reducing_to_percentiles(monkeypatch, fault):
  from openpilot.tools.jetson.tests.test_fe_parity import evidence
  np = pytest.importorskip('numpy')
  groups = ['static'] * 8 + ['recurrent'] * 140
  feeds = {'img': np.zeros(1, np.float16)}
  ref = evidence()['reference']
  ref['frame_hashes'] = [fe._input_hash(feeds)] * 148
  ref['inputs_sha256'] = fe._history_hash(ref['frame_hashes'])
  baseline = ({'sha256': fe_study.MODEL_SHA}, SimpleNamespace(sha256=fe_study.MODEL_SHA), ref,
              [(group, bytes(5152)) for group in groups])
  now, calls = [0], [0]

  def sequence(contract, spec, step, *, original):
    for i, group in enumerate(groups):
      now[0] = i * 50_000_000
      step(group, feeds)

  def hash_feed(values):
    now[0] += -1 if fault == 'hash' and calls[0] == 441 else 1_000_000
    return ref['frame_hashes'][0]

  def run(values, *, stages=None, **kwargs):
    if stages is not None:
      ticks = [2, 5, 14, 17]
      if calls[0] == 441:
        ticks = {'setup': [5, 4, 14, 17], 'sync': [2, 5, 4, 17], 'readback': [2, 5, 14, 13],
                 'before': [0, 5, 14, 17], 'after': [2, 5, 14, 21]}.get(fault, ticks)
      start = calls[0] // 3 * 50_000_000
      stages.extend(start + n*1_000_000 for n in ticks)
      now[0] = start + 20_000_000
    calls[0] += 1
    return {'outputs': np.zeros((1, 2576), np.float16)}

  # Missing and extra transfers in adjacent calls leave the total at 444.
  def reads():
    n = calls[0]
    if fault == 'bad_initial' and not n:
      return False
    return n + {'first_missing': -int(n == 1), 'raw_extra': int(n == 26), 'repeat_missing': -int(n == 27)}.get(fault, 0)
  run.io_readbacks = reads
  monkeypatch.setattr(fe, 'platform', SimpleNamespace(machine=lambda: 'aarch64'))
  monkeypatch.setattr(fe, 'time', SimpleNamespace(perf_counter_ns=lambda: now[0]))
  monkeypatch.setattr(fe, '_input_hash', hash_feed)
  monkeypatch.setattr(fe, '_sequence', sequence)
  engine = SimpleNamespace(graph_exec=object())
  original_record = fe.record
  def record(report, group, actual, expected):
    original_record(report, group, actual, expected)
    if calls[0] == 442:  # Last measured call, before the raw and repeated controls.
      if fault == 'check_late':
        now[0] += 31_000_000
      if fault == 'check_back':
        now[0] -= 1
  monkeypatch.setattr(fe, 'record', record)
  stop = {'bad_initial': 0, 'first_missing': 1, 'raw_extra': 26, 'repeat_missing': 27}
  if fault in stop:
    with pytest.raises(ValueError, match='readback'):
      fe.gpu_check({}, engine, baseline=baseline, replay=run)
    assert calls[0] == stop[fault]
  elif fault == 'check_late':
    result = fe.gpu_check({}, engine, baseline=baseline, replay=run)
    assert not fe.accepted(result, require_timing=True) and result['bit_exact']
    assert result['candidate_call_ms']['maximum'] == 51. and result['candidate_call_ms']['at_least_50_ms'] == 1
    assert result['output_check_ms']['maximum'] == 31.
  elif fault == 'none':
    assert fe.accepted(fe.gpu_check({}, engine, baseline=baseline, replay=run), require_timing=True)
  else:
    with pytest.raises(ValueError, match='clock'):
      fe.gpu_check({}, engine, baseline=baseline, replay=run)


@pytest.mark.parametrize('field,wrong', [('jetlink_resets', True), ('jetlink_resets', 60), ('jetlink_frames', 8513.), ('jetlink_frames', 8514)])
def test_worker_rejects_incomplete_jetlink_history(field, wrong):
  assert paced_reply(**{field: wrong})['reason'] == 'GPU_9001'


@pytest.mark.parametrize('samples,p95,maximum', [(148, 1., 2.), (140., 1., 2.), (140, float('nan'), 2.),
                                               (140, 4., 3.), (140, 1., 50.), (140, 21., 25.)])
def test_link_cost_is_a_subset_of_the_148_calls(samples, p95, maximum):
  from openpilot.tools.jetson.tests.test_fe_study import proof
  data = proof()
  sample = dict(samples=samples, p95=p95, maximum=maximum)
  data['trials'][0]['gpu_replay']['jetlink_ms'] = sample
  verdict = fe_study.verdict(data)
  valid = p95 == 21.
  assert verdict['synthetic_passed'] is valid and verdict['gpu_bit_exact']
  reply = paced_reply()
  reply['gpu_jetlink_ms'] = sample
  if valid:
    fe_bench.validate_replay(reply)
  else:
    with pytest.raises(fe_bench.Stop, match='140개 시간'):
      fe_bench.validate_replay(reply)
