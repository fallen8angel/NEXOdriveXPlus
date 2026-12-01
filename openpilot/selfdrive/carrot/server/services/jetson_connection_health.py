"""Read-only connection lifecycle labels; never authorize control or installation."""
from __future__ import annotations

import math
import re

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
          'live_link_observed_while_job_completed': stage == 'completed' and (display or native),
          'post_update_version_verified_by_this_check': False,
          'physical_hud_verified': False, 'automatic_restart_performed': False}


MAX_POST_UPDATE_ATTEMPTS = 3
POST_UPDATE_RETRY_S = 30
OWNERS = ('carrot-jetlink.service', 'carrot-jetlink-hud.service')


def job_identity(job, target):
  commit = job.get('commit')
  if (job.get('stage') != 'completed' or not isinstance(commit, str)
      or re.fullmatch(r'[0-9a-f]{40}', commit) is None or not target
      or type(job.get('updated')) is not int or type(job.get('pid')) is not int):
    return None
  return (target, commit, job['updated'], job['pid'])


def next_attempt(job, target, previous, now):
  key = job_identity(job, target)
  if key is None:
    return None
  if not isinstance(previous, dict) or previous.get('key') != key:
    return 1
  count = previous.get('attempts', MAX_POST_UPDATE_ATTEMPTS)
  elapsed = age(previous.get('checked_mono'), now)
  if (previous.get('status') == 'verified' or type(count) is not int
      or count < 1 or count >= MAX_POST_UPDATE_ATTEMPTS
      or elapsed is None or elapsed < POST_UPDATE_RETRY_S):
    return None
  return count + 1


def verify_remote(job, target, response, *, attempt, now):
  key = job_identity(job, target)
  remote = response.get('status') if response.get('ok') is True else None
  remote = remote if isinstance(remote, dict) else {}
  summary = remote.get('summary') or {}
  units = remote.get('services') or {}
  sha = summary.get('jetson_version') if isinstance(summary, dict) else None
  if not isinstance(sha, str) or re.fullmatch(r'[0-9a-f]{40}', sha) is None:
    sha = None
  service_states = {}
  for name in OWNERS:
    unit = units.get(name) if isinstance(units, dict) else None
    state = unit.get('ActiveState') if isinstance(unit, dict) else None
    service_states[name] = state if state in ('active', 'inactive', 'failed', 'activating', 'deactivating') else None
  if key is None or response.get('ok') is not True:
    status = 'ssh_unverified'
  elif sha != key[1]:
    status = 'version_mismatch_or_unknown'
  elif not all(s == 'active' for s in service_states.values()):
    status = 'service_unverified'
  else:
    status = 'verified'
  return {'key': key, 'status': status, 'checked_mono': now, 'attempts': attempt,
          'installed_commit': sha, 'services': service_states}


def public_verification(job, target, previous, now):
  key = job_identity(job, target)
  if key is None or not isinstance(previous, dict) or previous.get('key') != key:
    return {'status': 'not_checked', 'attempts': 0, 'historical_observation': True}
  return {**{k: v for k, v in previous.items() if k != 'key'},
          'age_s': age(previous.get('checked_mono'), now), 'historical_observation': True,
          'expected_commit': key[1], 'physical_hud_verified': False}
