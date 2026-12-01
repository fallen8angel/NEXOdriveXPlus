"""Read-only connection lifecycle labels; never authorize control or installation."""
from __future__ import annotations

import math

ACTIVE = frozenset(('checking', 'downloading', 'checking_jetson_ssh',
                    'transferring', 'preflight', 'installing', 'verifying'))


def age(stamp, now):
  if type(stamp) not in (int, float) or not math.isfinite(stamp):
    return None
  delta = now - stamp
  return round(delta, 1) if 0 <= delta else None


def classify(evidence, job, clock, *, now):
  """Separate live display evidence, update lifecycle and recent SSH clock check.

  A completed installer receipt is not live connectivity proof. An active
  update may explain a temporary loss but must never mask the actual link.
  """
  stage = job.get('stage', 'idle')
  peer = evidence.get('jetson_app_recent') is True
  route = evidence.get('ncm_route_and_carrier_ready') is True
  display = peer and evidence.get('display_only_hello_verified') is True
  native = peer and evidence.get('ncm_hello_verified') is True
  clock_age = age(clock.get('checked_mono'), now)
  ssh_recent = (clock_age is not None and clock_age < 120 and clock.get('ok') is True
                and clock.get('status') in ('in_sync', 'updated'))
  if stage in ACTIVE:
    code, label = 'UPDATE_IN_PROGRESS', '업데이트 진행 중 · 일시적 서비스 중단 가능'
  elif stage == 'unknown':
    code, label = 'UPDATE_STATE_UNKNOWN', '업데이트 결과 확인 필요 · 자동 재설치 금지'
  elif display and not evidence.get('inference_enabled'):
    code, label = 'DISPLAY_LINK_READY', 'HUD 전용 응답 확인 · 실제 화면은 별도 확인'
  elif native:
    code, label = 'NCM_SESSION_READY', 'NCM 추론 세션 응답 확인 · 정확성은 별도 검증'
  elif peer:
    code, label = 'PEER_TELEMETRY_ONLY', '상태 신호 수신 · 세션 확인 필요'
  elif route:
    code, label = 'WAITING_FOR_APP', 'USB 경로 연결 · 앱 응답 대기'
  else:
    code, label = 'LINK_UNVERIFIED', 'USB 및 앱 연결 확인 필요'
  return {'code': code, 'label': label, 'update_stage': stage,
          'peer_recent': peer, 'ncm_path_ready': route,
          'display_session_verified': display, 'native_session_verified': native,
          'clock_check_age_s': clock_age, 'recent_ssh_clock_check': ssh_recent,
          'post_update_link_observed': stage == 'completed' and (display or native),
          'post_update_version_verified_by_this_check': False,
          'physical_hud_verified': False, 'automatic_restart_performed': False}
