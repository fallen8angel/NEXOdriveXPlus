"""Failures are explained by the rejecting sample, even if the next one is healthy."""
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson.tests import test_fe_parked
from openpilot.tools.nexo_usb import fe_bench as cli, fe_check as check


guard = test_fe_parked.guard


@pytest.fixture
def active(guard, monkeypatch):
  monkeypatch.setattr(check, 'ai_flags', guard.check.ai_flags)
  monkeypatch.setattr(check, 'time', SimpleNamespace(monotonic=lambda: 200.))
  monkeypatch.setattr(check, 'usb', guard.check.usb)
  monkeypatch.setattr(check, 'listeners', lambda: {'100'})
  sample = dict(updated=199.971, pid=123, connection_id='session', state='connected', inference_enabled=False,
                hud_rx_confirmed=True, state_health='fresh', state_optional_pause_count=71, state_optional_paused=False,
                peer=dict(display_only=True, hud_rx_age=.049659904))
  monkeypatch.setattr(check, 'status', lambda: sample)
  guard.check = check
  guard(True)
  return guard, sample


def test_ack_evidence_captured_once(active, monkeypatch):
  parked, good = active
  bad = dict(good, hud_rx_confirmed=False, connection_id='secret', last_transport_error='secret')
  readings = iter([bad, good])
  monkeypatch.setattr(check, 'status', lambda: next(readings))
  with pytest.raises(cli.Stop) as caught:
    parked(True)
  assert next(readings) is good
  msg = str(caught.value)
  assert 'HUD 수신 미확인' in msg and '세션 변경' in msg
  assert 'fresh' in msg and '보류 누적 71' in msg and '49.66' in msg and 'secret' not in msg
  assert parked.identity[-1] == 'session'


@pytest.mark.parametrize('key,bad,label', [
  ('updated', None, '시각 미확인'), ('updated', 200.001, '미래'), ('updated', 198.999, '오래됨'),
  ('pid', True, 'PID 미확인'), ('pid', 124, 'PID 변경'), ('connection_id', '', '세션 미확인'),
  ('state', 'retrying', '연결 상태'), ('hud_rx_confirmed', 1, 'HUD 수신 미확인'),
  ('inference_enabled', None, '추론 비활성'), ('peer', {}, '표시 전용'),
])
def test_invalid_local_sample(active, key, bad, label):
  parked, sample = active
  sample['updated'] = 199.
  parked(True)
  sample[key] = bad
  with pytest.raises(cli.Stop, match=label):
    parked(True)


def test_identity_same_listener_count_and_carrier_up(active, monkeypatch):
  parked, _ = active
  monkeypatch.setattr(check, 'listeners', lambda: {'200'})
  monkeypatch.setattr(check, 'usb', lambda: ('12', '1', '6'))
  with pytest.raises(cli.Stop) as caught:
    parked(True)
  assert all(k in str(caught.value) for k in ('ifindex', 'carrier_changes', '리스너 변경'))
  with pytest.raises(cli.Stop, match='carrier_changes'):
    parked()


def test_diagnostics_hide_untrusted_fields(active):
  parked, sample = active
  sample.update(state_health='secret', state_optional_paused='secret', state_optional_pause_count=True, hud_rx_confirmed=False)
  sample['peer']['hud_rx_age'] = 'secret'
  with pytest.raises(cli.Stop) as caught:
    parked(True)
  assert 'secret' not in str(caught.value) and '보류 누적 미확인' in str(caught.value)


@pytest.mark.parametrize('end,expected', [
  ({'state_optional_pause_count': 72}, '1회'), ({'state_optional_pause_count': 1}, '미확인'),
  ({'connection_id': 'different'}, '미확인'), ({'state_optional_pause_count': None}, '미확인'),
  ({'updated': 198.}, '미확인'), ({'pid': None}, '미확인'), ({'state': 'retrying'}, '미확인'),
])
def test_observed_optional_holds_separate_from_ack(active, capsys, end, expected):
  _, sample = active
  check.analyze([(1., 200., 0, dict(sample, hud_rx_confirmed=False)), (1.25, 200.25, 0, dict(sample, updated=200.) | end)])
  out = capsys.readouterr().out
  assert '수신 확인 실패 표본 1개' in out and f'선택 데이터 보류 증가 {expected}' in out
  assert 'fresh' in out and '49.66' in out


def test_retry_at_end_preserves_first_reading_and_local_evidence(active, monkeypatch, capsys):
  _, good = active
  now = [200.]
  good.update(boot_id='local', connection_anomalies=0)
  current = [good]
  calls = []
  monkeypatch.setattr(check.time, 'monotonic', lambda: now[0])
  monkeypatch.setattr(check, 'status', lambda: current[0])
  monkeypatch.setattr(check, 'management_token', lambda: 'secret')
  monkeypatch.setattr(check, 'system_evidence', lambda *_: True)

  def query(*, token, action):
    calls.append(action)
    if action == 'performance':
      memory = dict(memtotal_kb=8 << 20, memavailable_kb=6536*1024-1, cached_kb=512 << 10)
      return dict(ok=True, performance=dict(read_only=True, memory=memory, processes=[]))
    return dict(ok=True)

  def observe():
    for i in range(1, 121):
      now[0] += .25
      if i <= 114:
        current[0] = dict(good, updated=now[0])
      elif i <= 116:
        current[0] = {}
      else:
        error = dict(domain='tcp', error_type='LinkError', detail='secret', wire_send=dict(bytes_written=148, pending_bytes=0,
                     kind=7, failed=False, tx_waiting='secret'),
                     close_evidence=dict(role='comma_sender', monotonic=229.1, exceptions=[
                       dict(type='LinkError', errno=None), dict(type='BrokenPipeError', errno=32), dict(type='secret')]))
        current[0] = dict(good, state='retrying', updated=now[0], peer=None, hud_rx_confirmed=None, connection_anomalies=1,
                          last_transport_error=error)
      yield i/4, now[0], 20., current[0]

  monkeypatch.setattr(check, 'observe', observe)
  monkeypatch.setattr(check, 'query_7000', query)
  assert not check.remote_profile(fe=True)
  assert calls == ['offroad_system_status', 'performance', 'hud_trace']
  out = capsys.readouterr().out
  assert '관측 시작 전 가용 RAM 6535 MiB' in out and '부족 121 MiB' in out
  assert '첫 재시도 표본 +29.25초' in out and '앞선 연결 표본 +28.5초' in out and '사이 누락 2개' in out
  assert 'BrokenPipeError(32)' in out and '148 0' in out and '연결 재확인 표본 없음' in out
  assert '송신 유형 번호 7 송신 실패 False 송신 대기 미확인' in out and '상대 수신' in out
  assert 'TCP 입력 중단 이력 미확인' in out
  assert 'secret' not in out and '전송 완료' not in out and '추가 조회를 중단' in out


@pytest.mark.parametrize('fault', ['old', 'role', 'boot', 'pid', 'future', 'unchanged', 'none'])
def test_first_retry_only_links_same_sender(active, capsys, fault):
  _, good = active
  good.update(boot_id='local', connection_anomalies=0)
  close = dict(role='jetson_receiver' if fault == 'role' else 'comma_sender',
               monotonic={'old': 199., 'future': 200.26}.get(fault, 200.1), exceptions=[dict(type='TimeoutError')])
  bad = dict(good, state='retrying', updated=200.25, connection_anomalies=int(fault != 'unchanged'),
             last_transport_error=dict(close_evidence=close))
  if fault in ('boot', 'pid'):
    bad.update(boot_id='new' if fault == 'boot' else 'local', pid=5 if fault == 'pid' else 123)
  check.analyze([(0., 200., 0, good), (.25, 200.25, 0, bad), (.5, 200.5, 0, dict(good, updated=200.5))])
  out = capsys.readouterr().out
  assert ('송신 측 예외 기록 TimeoutError' in out) == (fault == 'none')
  assert '다음 연결 표본 +0.5초' in out and '실제 중단 시간' in out
