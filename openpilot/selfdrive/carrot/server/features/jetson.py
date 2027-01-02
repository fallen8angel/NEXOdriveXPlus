"""7000 companion management. Failure remains local to this optional feature."""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import subprocess
import sys
import time
from urllib.parse import urlsplit

from aiohttp import ClientSession, ClientTimeout, web

from openpilot.selfdrive.carrot.server.services.jetson import address, read_record, snapshot, apply_hud_operating_context
from openpilot.selfdrive.carrot.server.services import jetson_hud_updater as hud_updater
from openpilot.selfdrive.carrot.server.services.jetson_clock_sync import sync_once as sync_jetson_clock, audit_result as clock_audit_result
from openpilot.selfdrive.carrot.server.services.jetson_connection_health import (
  classify as connection_health, next_attempt as post_update_attempt,
  verify_remote as verify_post_update_remote, public_verification as post_update_public,
  job_identity as post_update_identity)
from openpilot.selfdrive.carrot.server.services.jetson_clock_sync import retry_interval as clock_retry_interval
from openpilot.selfdrive.carrot.server.services.jetson_link_diagnostics import collect as collect_link_diagnostics
from openpilot.selfdrive.carrot.server.services.jetson_diagnostics import build_report, report_text, connection_evidence
from openpilot.selfdrive.carrot.server.services.jetson_observer import LinkHistory, history_text
from openpilot.selfdrive.carrot.server.services.jetson_bundle import make_bundle
from openpilot.selfdrive.carrot.server.services.jetson_offroad_trial_report import (
  evaluate as evaluate_offroad_trial, format_text as offroad_trial_text)
from openpilot.selfdrive.carrot.server.services.jetson_ai_readiness import (evaluate as evaluate_ai_readiness,
  format_text as format_ai_readiness)
from openpilot.selfdrive.carrot.server.services.jetson_ai_failure_report import (
  evaluate as evaluate_ai_failure, format_text as format_ai_failure)
from openpilot.selfdrive.carrot.server.services.jetson_performance import (collect_comma as collect_ai_performance,
  summarize as summarize_ai_hud, format_text as ai_hud_text, remember_comma_inference, management_overview)
from openpilot.tools.jetson.state import decode_json
from openpilot.tools.jetson.manage import ACTIONS, N16_SHORT_TRIALS
from openpilot.tools.jetson.engine_experiments import TRIALS
from openpilot.tools.jetson.fe_gelu import TRIAL as FE_REPLAY
from openpilot.tools.jetson.trt_diagnostics import classify_failure
from openpilot.tools.jetson import lte_share
from openpilot.tools.jetson.ssh_preflight import classify_failure as classify_ssh_failure, identity_path, inventory as ssh_inventory, fingerprints
from openpilot.selfdrive.modeld.jetlink.network import usb0_state
from .jetson_pages import GUIDE, PAGE

# Keep experimental FE replay explicit. The default builder matrix is unchanged.
SELECTABLE_TRIALS = (*TRIALS, FE_REPLAY)
JETSON_STATUS_PORT = 8766
JETSON_STATUS_MAGIC = 'NEXO_JETSON_STATUS'
JETLINK_STATUS_PORT = 5600
CONFIG = Path('/data/carrot/jetson-management.json')
HELPER = Path(__file__).resolve().parents[4] / 'tools/jetson/manage.py'
JETLINK_ENABLED = Path('/data/nexo_jetlink_enabled')
_TARGET = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.@:-]{0,127}\Z')
SSH_PYTHON_BOOTSTRAP = (
  "import os,sys; p='/opt/carrot-jetlink/venv/bin/python'; "
  "p=p if os.path.isfile(p) and os.access(p,os.X_OK) else sys.executable; "
  "os.execv(p,[p,'-',*sys.argv[1:]])"
)


class _JetsonStatusProtocol(asyncio.DatagramProtocol):
  def __init__(self, state):
    self.state = state

  def datagram_received(self, data, addr):
    try:
      value = decode_json(data, 64 * 1024)
    except (ValueError, UnicodeError, RecursionError):
      return
    if value.get('magic') != JETSON_STATUS_MAGIC:
      return
    channel = value.get('transport', 'wifi')
    if channel not in ('usb', 'wifi'):
      return
    # USB forwarding is local; a LAN sender cannot override its independent lease.
    source = str(addr[0]) if addr else ''
    if channel == 'usb' and source != '127.0.0.1':
      return
    previous = self.state['channels'].get(channel, {})
    self.state['channels'][channel] = {'packet': value, 'source_ip': source, 'received_mono': time.monotonic(),
                                       'packets': previous.get('packets', 0) + 1}

  def error_received(self, error):
    self.state['error'] = str(error)[:240]

  def connection_lost(self, error):
    self.state['transport'] = None
    if error:
      self.state['error'] = str(error)[:240]


async def _bind_receiver(app):
  state = app['jetson_status_state']
  if state.get('transport') is not None:
    return
  try:
    transport, _ = await asyncio.get_running_loop().create_datagram_endpoint(
      lambda: _JetsonStatusProtocol(state), local_addr=('0.0.0.0', JETSON_STATUS_PORT))
    state['transport'] = transport
    state['error'] = ''
  except Exception as error:
    state['error'] = f'상태 수신기 사용 불가: {error}'[:240]


async def _receiver_loop(app):
  while True:
    await asyncio.sleep(2)
    await _bind_receiver(app)


async def _start_receiver(app):
  state = app['jetson_status_state']
  if state.get('receiver_task') is not None:
    return
  state['receiver_task'] = asyncio.create_task(_receiver_loop(app))
  await _bind_receiver(app)


async def _observe_link(app):
  """Six-second passive poll, decoupled from HTTP refresh and modeld."""
  state = app['jetson_status_state']
  while True:
    try:
      report = await _local_diagnostic_report(app, include_git=False)
      state['observer_report'] = report
      state['observer_checked_mono'] = time.monotonic()
      await asyncio.to_thread(state['link_history'].observe, report)
      try:
        remember_comma_inference(state, await asyncio.to_thread(collect_ai_performance))
      except (OSError, ValueError, TypeError):
        pass  # An unavailable modeld sample cannot interrupt USB link diagnostics.
      state['observer_error'] = ''
    except asyncio.CancelledError:
      raise
    except Exception as error:
      state['observer_error'] = f'{type(error).__name__}: passive observation unavailable'[:120]
    await asyncio.sleep(6)


async def _start_observer(app):
  app['jetson_status_state']['observer_task'] = asyncio.create_task(_observe_link(app))


async def _stop_observer(app):
  task = app['jetson_status_state'].pop('observer_task', None)
  if task is not None:
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
      await task


async def _stop_receiver(app):
  state = app['jetson_status_state']
  task = state.pop('receiver_task', None)
  if task is not None:
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
      await task
  if state.get('transport'):
    state['transport'].close()
    state['transport'] = None


def remote_service_observation(state):
  """Fresh, bounded SSH status obtained by an explicit user click in port 7000."""
  cached = state.get('verified_remote_services')
  age = time.monotonic() - cached['received_mono'] if isinstance(cached, dict) else float('inf')
  if age < 0 or age >= 60:
    return {'fresh': False, 'services': {}, 'age_s': None}
  return {'fresh': True, 'services': dict(cached['services']), 'age_s': round(age, 1)}


def beacon_observation(state):
  now = time.monotonic()
  return {channel: {'packets': entry.get('packets', 0), 'age_s': now - entry['received_mono'],
                    'source_ip': entry.get('source_ip', '')}
          for channel, entry in state['channels'].items()
          if channel in ('usb', 'wifi') and 0 <= now - entry['received_mono']}


async def _probe_jetlink(state, ip):
  ip = address(ip)
  previous = state.get('jetlink_probe', {})
  now = time.monotonic()
  if ip and previous.get('ip') == ip and 0 <= now - previous.get('checked_mono', 0) < 3:
    return previous
  result = {'checked': bool(ip), 'reachable': False, 'ip': ip, 'port': JETLINK_STATUS_PORT,
            'url': '', 'error': '', 'checked_mono': now}
  if ip:
    host = f'[{ip}]' if ':' in ip else ip
    url = f'http://{host}:{JETLINK_STATUS_PORT}'
    try:
      # An open TCP port is not proof that Jetlink has a working web page.
      async with ClientSession(timeout=ClientTimeout(total=.6), trust_env=False) as session:
        async with session.get(url, allow_redirects=False) as response:
          result['reachable'] = response.status in (200, 401, 403) and 'text/html' in response.headers.get('Content-Type', '')
      if result['reachable']:
        result['url'] = url
    except Exception as error:
      result['error'] = str(error)[:160]
  state['jetlink_probe'] = result
  return result


async def _probe_display_usb(local):
  """Passive observation: status polling must not occupy the single TCP server."""
  interface_up = local.get('usb_admin_up') is True and local.get('usb_carrier') is True
  observation = {'usb_link': interface_up, 'display_enabled': local.get('display_usb') is True,
                 'server_reachable': False, 'hud_usb_detected': None,
                 'hud_output_verified': False, 'detail': '실제 HUD USB 인식·화면 출력은 Jetson 상태 보고가 필요합니다'}
  if not interface_up:
    observation['detail'] = 'comma USB 링크 미확인'
    return observation
  if local.get('ncm_session_verified') is True:
    observation['server_reachable'] = True
    observation['detail'] = 'NCM 세션 응답 확인 · 실제 화면 출력 미검증'
  else:
    observation['detail'] = 'USB 링크 정상 · TCP 세션 확인 대기 (상태 조회는 서버에 접속하지 않음)'
  return observation


def target():
  value = str(os.environ.get('NEXO_JETSON_SSH_TARGET') or read_record(CONFIG).get('ssh_target') or '')
  return value if _TARGET.fullmatch(value) else ''


def _param_bool(app, name):
  params = app.get('params')
  if params is None:
    return None
  try:
    return bool(params.get_bool(name))
  except Exception:
    return None


def _local_jetlink_state(app, result):
  try:
    enabled = JETLINK_ENABLED.exists()
  except OSError:
    enabled = False
  display_usb = _param_bool(app, 'NexoJetsonUsb')
  onroad = _param_bool(app, 'IsOnroad')
  offroad = _param_bool(app, 'IsOffroad')
  # Report only independently verified flags. IsOnroad=0 alone cannot
  # authorize a fully Offroad-only LTE or AI maintenance operation.
  native = result.get('native_link') if isinstance(result.get('native_link'), dict) else {}
  native_state = str(native.get('state') or 'unavailable')
  daemon_active = native_state not in ('', 'unavailable', 'stopped')
  conflict = enabled and display_usb is True
  waiting_modeld = enabled and not conflict and offroad is True and not daemon_active
  usb = usb0_state()

  if conflict:
    summary = 'Jetlink 충돌 · NexoJetsonUsb 표시 모드를 꺼야 합니다'
    mode = 'conflict'
  elif waiting_modeld:
    summary = 'Jetlink 활성화됨 · 오프로드에서 modeld 시작 대기'
    mode = 'waiting_modeld'
  elif enabled and daemon_active and not result.get('connected'):
    summary = f'Jetlink 실행 중 · {native_state} · Jetson 응답 대기'
    mode = 'connecting'
  elif enabled and result.get('connected'):
    summary = 'Jetlink 활성화됨 · Jetson 상태 수신 중'
    mode = 'active'
  elif enabled:
    summary = 'Jetlink 활성화됨 · 연결 확인 중'
    mode = 'enabled'
  elif display_usb is True:
    summary = '기존 NexoJetsonUsb 표시 모드 사용 중'
    mode = 'display_usb'
  else:
    summary = 'Jetlink 비활성 · 로컬 modeld 사용'
    mode = 'disabled'

  return {'enabled': enabled, 'display_usb': display_usb, 'onroad': onroad, 'offroad': offroad,
          'ncm_session_verified': result.get('connected') is True and (
            result.get('display_hello_verified') is True
            or native_state == 'ready' and native.get('transport') == 'ncm-tcp'),
          **usb, 'native_state': native_state, 'daemon_active': daemon_active,
          'waiting_modeld': waiting_modeld, 'conflict': conflict, 'mode': mode, 'summary': summary}


def _set_stage(result, stage_id, state, detail):
  for stage in result.get('stages', []):
    if stage.get('id') == stage_id:
      stage.update(state=state, detail=detail)
      return


def _apply_local_jetlink_context(result, local):
  status = dict(result.get('status') or {})
  result['status'] = status
  result['local_jetlink'] = local
  apply_hud_operating_context(result, local)
  status.update({key: value for key, value in local.items() if key.startswith('usb_')})

  if local['conflict']:
    result['state'] = '오류'
    result['diagnosis'] = local['summary']
    status['last_error'] = local['summary']
    _set_stage(result, 'jetlink', 'ERROR', local['summary'])
    return

  if not local['enabled']:
    # Network liveness is independent of the inference opt-in. It does not
    # prove a Jetson application, camera frame, engine, or physical HUD output.
    if local['usb_admin_up'] is True and local['usb_carrier'] is True:
      status['usb_connected'] = True
      _set_stage(result, 'usb', 'OK', '물리 연결됨 · 추론 활성화와 별개')
    elif local['usb_admin_up'] is False or local['usb_carrier'] is False:
      status['usb_connected'] = False
      _set_stage(result, 'usb', 'DISCONNECTED', 'USB 링크 미연결')
    if not result.get('connected'):
      result['diagnosis'] = local['summary'] + ' · USB 연결만으로 Jetlink 서버 응답을 확인할 수 없습니다'
    display_hello = result.get('display_hello_verified') is True
    _set_stage(result, 'jetlink', 'OK' if display_hello else 'WAITING',
               'Display Only HELLO 확인 · 추론 협상 OFF' if display_hello else '추론 OFF · HUD HELLO 미확인')
    # Display Only intentionally keeps the driving model on the Comma.
    # Clarify the state rather than implying a broken Jetson AI connection.
    detail = ('비활성 · HUD 전용 모드(Display Only) · 사용자가 활성화하지 않음 · 로컬 모델 유지'
              if display_hello else '비활성 · 사용자가 활성화하지 않음 · 로컬 모델 유지')
    _set_stage(result, 'inference', 'OFF', detail)
    if not result.get('camera_tx_recent') and not result.get('camera_rx_recent'):
      source = {'offroad': '오프로드 · 미리보기 중지', 'panel_not_acknowledged': '패널 응답 대기',
                'worker_unavailable': '영상 작업자 실행 대기', 'waiting_frame': '카메라 프레임 대기',
                'frame_available': '생성된 프레임의 전송 확인 대기'}
      _set_stage(result, 'camera', 'WAITING', '영상 송수신 기록 없음 · ' + source.get(result.get('preview_source'), '생성 상태 미확인'))
    return

  # Keep native faults/progress independent of a still-live YOLO Wi-Fi beacon.
  # In particular, never rewrite a g1 ownership error into WAITING below.
  native = result.get('native_link', {})
  if native.get('severity') in ('error', 'loading'):
    return

  carrier = local['usb_carrier']
  if local['usb_admin_up'] is False:
    status['usb_connected'] = False
    _set_stage(result, 'usb', 'WAITING', 'USB 인터페이스 DOWN')
  elif result.get('connected'):
    return
  elif carrier is True:
    status['usb_connected'] = True
    _set_stage(result, 'usb', 'OK', '물리 연결됨 · Jetson 응답 대기')
  elif carrier is False:
    status['usb_connected'] = False
    _set_stage(result, 'usb', 'WAITING', 'USB 물리 연결 확인 필요')
  else:
    _set_stage(result, 'usb', 'WAITING', 'USB carrier 확인 대기')

  if result.get('connected'):
    return

  if local['waiting_modeld']:
    result['state'] = '대기'
    result['diagnosis'] = local['summary']
    status.update(service_active=False, camera_frame_seen=None, model_active=None, model_ready=None,
                  pipeline='NEXO Jetlink · 추론 USB · modeld 시작 대기', protocol='carrot-v2')
    _set_stage(result, 'jetson', 'WAITING', 'Jetlink 활성화됨 · Jetson 상태 신호 대기')
    _set_stage(result, 'jetlink', 'WAITING', '활성화됨 · modeld 시작 대기')
    _set_stage(result, 'camera', 'WAITING', 'modeld 시작 후 확인')
    _set_stage(result, 'inference', 'WAITING', 'modeld 시작 후 확인')
    _set_stage(result, 'hud', 'WAITING', 'Jetlink 연결 후 확인')
    return

  if result.get('state') == '미연결':
    result['state'] = '연결 중'
  if not status.get('last_error'):
    result['diagnosis'] = local['summary']
  _set_stage(result, 'jetson', 'WAITING', 'Jetson heartbeat 대기')
  _set_stage(result, 'jetlink', 'WAITING', f"활성화됨 · {local['native_state']}")


def parked(app):
  params = app.get('params')
  try:
    if params is None or not params.get_bool('IsOffroad') or params.get_bool('IsOnroad'):
      return False
  except Exception:
    return False
  current = snapshot(app['jetson_status_state'])
  # Do not interrupt active or uncertain inference ownership.
  native = current['native_link']
  if JETLINK_ENABLED.exists() and native.get('model_active') is not False:
    return False
  return native.get('model_active') is not True


def _safe_link_diagnostics(local, result):
  try:
    return collect_link_diagnostics(local, result)
  except Exception as error:
    return {'summary': f'USB 상세 진단 수집 오류: {type(error).__name__}',
            'checks': [], 'notes': ['기존 Jetson 상태 조회는 계속 사용할 수 있습니다.']}


async def _sample_ai_history(state, ssh_target):
  started = time.monotonic()
  try:
    result = await ssh_action(ssh_target, 'performance_history')
  except Exception as error:
    result = {'ok': False, 'error': str(error)[:250]}
  state['ai_history_cache'] = {'target': ssh_target, 'result': result, 'observed_mono': started,
                             'received_mono': time.monotonic()}


async def _stop_ai_performance(app):
  task = app['jetson_status_state'].get('ai_history_task')
  if task is not None:
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
      await task


async def api_jetson_ai_performance(request):
  state = request.app['jetson_status_state']
  ssh_target, now = target(), time.monotonic()
  cached = state.get('ai_history_cache') or {}
  same_target = cached.get('target') == ssh_target
  age = now - cached['received_mono'] if same_target and 'received_mono' in cached else None
  task = state.get('ai_history_task')
  if ((task is None or task.done()) and not state['action_lock'].locked()
      and (age is None or age >= 6)):
    # One bounded read-only SSH poll; HTTP/modeld/HUD never wait on its network.
    state['ai_history_task'] = asyncio.create_task(_sample_ai_history(state, ssh_target))
  comma = await asyncio.to_thread(collect_ai_performance)
  observation_age = time.monotonic() - cached['observed_mono'] if same_target and 'observed_mono' in cached else None
  result = management_overview(comma, cached.get('result') if same_target else None, receipt_age_s=observation_age)
  return web.json_response(result, headers={'Cache-Control': 'no-store'})


async def api_jetson_status(request):
  state = request.app['jetson_status_state']
  result = snapshot(state)
  local = _local_jetlink_state(request.app, result)
  _apply_local_jetlink_context(result, local)
  checked = state.get('observer_checked_mono')
  age = time.monotonic() - checked if type(checked) in (float, int) else None
  # A previous result cannot indefinitely assert a present USB gadget.
  observer_fresh = age is not None and 0 <= age < 18
  observer = state.get('observer_report') or {} if observer_fresh else {}
  result['connection_evidence'] = connection_evidence(result, local, observer.get('usb_gadget') or {})
  result['connection_evidence']['observer_age_s'] = round(age, 1) if observer_fresh else None
  result['connection_evidence']['observer_fresh'] = observer_fresh
  result['display_observation'] = await _probe_display_usb(local)
  result['link_diagnostics'] = _safe_link_diagnostics(local, result)
  result.update(ok=True, receiver_active=state.get('transport') is not None, receiver_error=state.get('error', ''),
                beacons=beacon_observation(state),
                csrf=state['csrf'], ssh_target=target(), can_restart=parked(request.app),
                management_busy=state['action_lock'].locked(),
                jetlink=await _probe_jetlink(state, result['status'].get('ip', '')),
                observer_summary=observer.get('assessment'),
                auto_detection=observer.get('usb_gadget'),
                remote_boot_and_services=observer.get('remote_boot_and_services'),
                network_recovery=observer.get('network_recovery'),
                observer_error=state.get('observer_error', ''),
                remote_service_check=remote_service_observation(state),
                clock_sync=state.get('clock_sync', {'ok': None, 'status': 'not_checked'}))
  job = _hud_update_status()
  result['connection_health'] = connection_health(result['connection_evidence'], job,
                                                   result['clock_sync'], now=time.monotonic())
  result['post_update_verification'] = post_update_public(job, result['ssh_target'],
    state.get('post_update_verification'), time.monotonic())
  return web.json_response(result, headers={'Cache-Control': 'no-store'})


async def _local_diagnostic_report(app, include_git=True):
  state = app['jetson_status_state']
  result = snapshot(state)
  local = _local_jetlink_state(app, result)
  _apply_local_jetlink_context(result, local)
  # sysfs and bounded read-only 'ip'/'git' commands run outside the event loop.
  return await asyncio.to_thread(build_report, result, local, state.get('transport') is not None, include_git)


async def api_jetson_diagnostics(request):
  report = await _local_diagnostic_report(request.app)
  report['remote_service_check'] = remote_service_observation(request.app['jetson_status_state'])
  export = request.query.get('format', '')
  if export not in ('', 'json', 'txt'):
    raise web.HTTPBadRequest(text='unsupported format')
  headers = {'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'}
  if export:
    headers['Content-Disposition'] = 'attachment; filename="nexo-jetson-diagnostic.' + export + '"'
  if export == 'txt':
    return web.Response(text=report_text(report), content_type='text/plain', charset='utf-8', headers=headers)
  return web.json_response(report, headers=headers)


async def api_jetson_history(request):
  state = request.app['jetson_status_state']
  result = state['link_history'].export()
  export = request.query.get('format', '')
  if export not in ('', 'json', 'txt'):
    raise web.HTTPBadRequest(text='unsupported format')
  headers = {'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'}
  if export:
    headers['Content-Disposition'] = 'attachment; filename="nexo-jetson-history.' + export + '"'
  if export == 'txt':
    return web.Response(text=history_text(result), content_type='text/plain', charset='utf-8', headers=headers)
  return web.json_response(result, headers=headers)


def isolated_conv_summary(receipt):
  """Describe stored first-Conv measurements without running inference or changing parity."""
  cpu = receipt.get('isolated_conv_cpu') if isinstance(receipt, dict) else None
  cases = cpu.get('cases') if isinstance(cpu, dict) else None
  lines = []
  original = cpu.get('original_graph_cpu_vs_fp64_oracle') if isinstance(cpu, dict) else None
  if isinstance(original, dict):
    dtype = ((cpu.get('conv_precision_evidence') or {}).get('output') or {}).get('dtype')
    port = f" ({dtype})" if dtype else ''
    lines.append(f"원본 그래프 CPU{port} 입력 0 · 동일 입력 FP64 기준 대비 최대 오차 {original.get('max_abs_error')}"
                 f" · 허용 초과 {original.get('outside_tolerance')}/{original.get('elements')}")
  for row in cases[:2] if isinstance(cases, list) else ():
    if not isinstance(row, dict) or type(row.get('case')) is not int:
      continue
    rounded = row.get('conv16_cpu_vs_rounded_oracle')
    fp32 = row.get('conv32_cpu_vs_oracle')
    if isinstance(rounded, dict) and isinstance(fp32, dict):
      rounding = row.get('fp16_rounding_only_vs_fp64_oracle')
      rounding_text = f" · FP16 반올림만의 오차 {rounding.get('max_abs_error')}" if isinstance(rounding, dict) else ''
      lines.append(f"첫 Conv 입력 {row['case']} 최대 오차 · FP16 CPU 대 FP16 반올림 기준 {rounded.get('max_abs_error')}"
                   f" · FP32 CPU 대 FP64 기준 {fp32.get('max_abs_error')}" + rounding_text)
    mixed_rounding = row.get('mixed_output_rounding_only_vs_fp64')
    if isinstance(mixed_rounding, dict):
      lines.append(f"입력 {row['case']} 혼합 시험 · 동일 FP32 입력의 FP16 출력 반올림만의 오차 {mixed_rounding.get('max_abs_error')}")
    total = row.get('conv16_cpu_vs_oracle')
    if isinstance(total, dict) and isinstance(rounded, dict):
      lines.append(f"입력 {row['case']} 독립 FP16 CPU · FP64 대비 {total.get('max_abs_error')}"
                   f" · FP16 반올림 기준 대비 허용 초과 {rounded.get('outside_tolerance')}/{rounded.get('elements')}")
  gpu = receipt.get('isolated_conv_gpu') if isinstance(receipt, dict) else None
  for side, label in (('conv16', 'FP16'), ('conv32', 'FP32'), ('convmixed', 'FP32 Conv → FP16 출력')):
    measured = gpu.get(side) if isinstance(gpu, dict) else None
    rows = measured.get('cases') if isinstance(measured, dict) else None
    for row in rows[:2] if isinstance(rows, list) else ():
      if not isinstance(row, dict):
        continue
      cpu_error, oracle = row.get('gpu_vs_cpu'), row.get('gpu_vs_fp64_oracle')
      if isinstance(cpu_error, dict) and isinstance(oracle, dict):
        rounded = row.get('gpu_vs_rounded_oracle')
        rounded_text = f" · 출력 자료형 반올림 기준 대비 {rounded.get('max_abs_error')}" if isinstance(rounded, dict) else ''
        lines.append(f"{label} GPU 입력 {row.get('case')} · CPU 대비 최대 오차 {cpu_error.get('max_abs_error')}"
                     f" · 허용 초과 {cpu_error.get('outside_tolerance')}/{cpu_error.get('elements')}"
                     f" · 같은 입력 FP64 기준 대비 최대 오차 {oracle.get('max_abs_error')}" + rounded_text)
      for key, source in (('gpu_vs_rounded_fp32_gpu', '동일 입력 FP32 GPU를 FP16으로 반올림한 값'),
                          ('gpu_vs_rounded_original_graph_cpu', '원본 그래프 CPU를 FP16으로 반올림한 값'),
                          ('gpu_rounded_fp16_vs_isolated_cpu_fp16', '독립 FP16 CPU 값'),
                          ('gpu_rounded_fp16_vs_original_graph_cpu', '원본 그래프 FP16 CPU 값')):
        if key == 'gpu_rounded_fp16_vs_isolated_cpu_fp16' and side == 'conv16':
          continue
        metric = row.get(key)
        if isinstance(metric, dict):
          lines.append(f"{label} GPU FP16 출력 비교 · 입력 {row.get('case')} · {source} 대비 {metric.get('max_abs_error')}"
                       f" · 허용 초과 {metric.get('outside_tolerance')}/{metric.get('elements')}")
  return lines


def layernorm_summary(receipt):
  lines = []
  def metric(label, value):
    if isinstance(value, dict) and value.get('max_abs_error') is not None:
      lines.append(f"{label} · 최대 차이 {value['max_abs_error']} · 허용 초과 {value.get('outside_tolerance')}/{value.get('elements')}")
  cpu = receipt.get('isolated_norm_cpu') or {}
  metric('Conv 출력 교체에 따른 입력 차이', cpu.get('conv_handoff_delta'))
  metric('Conv 출력만 교체한 FP64 LayerNorm 출력 차이', cpu.get('propagated_delta_fp64'))
  metric('원본 그래프와 독립 FP16 CPU 출력 차이', cpu.get('isolated_cpu_vs_original'))
  metric('원본 그래프 CPU와 같은 입력 FP64 LayerNorm 차이', cpu.get('original_cpu_vs_fp64'))
  gpu = receipt.get('isolated_norm_gpu') or {}
  handoff = gpu.get('convmixed') or {}
  metric('혼합 GPU Conv와 CPU Conv 입력 차이', handoff.get('gpu_conv_vs_observed_cpu'))
  metric('혼합 GPU Conv와 반올림한 FP64 Conv 입력 차이', handoff.get('gpu_conv_vs_rounded_conv64'))
  metric('혼합 GPU Conv 오차만 전파한 FP64 LayerNorm 출력 차이', handoff.get('propagated_delta_fp64'))
  for case, label in (('gpu_conv', '실측 혼합 GPU Conv 출력'), ('observed_conv', '원본 CPU Conv 출력'), ('fp64_conv_rounded', 'FP64 Conv를 FP16으로 반올림한 출력')):
    cpu_case = handoff if case == 'gpu_conv' else (cpu.get('cases') or {}).get(case) or {}
    metric(label + ' · 출력 반올림만의 오차', cpu_case.get('output_rounding_only'))
    for side, precision in (('norm16', 'FP16'), ('norm32', 'FP32'), ('normmixed', 'FP32 계산·FP16 입출력')):
      name = label + ' · ' + precision
      metric(name + ' CPU/FP64', cpu_case.get(side))
      row = ((gpu.get(side) or {}).get('cases') or {}).get(case) or {}
      metric(name + ' GPU/CPU', row.get('gpu_vs_cpu'))
      metric(name + ' GPU/FP64', row.get('gpu_vs_fp64'))
      metric(name + ' GPU/출력형 반올림 기준', row.get('gpu_vs_rounded_ref'))
  return lines


def panel_gap_context(trace):
  """Only same-clock observations inside each completed write gap, not a cause or a physical FPS."""
  events = trace.get('events')
  if not isinstance(events, list):
    return []
  rows = [r for r in events[-128:] if isinstance(r, dict) and type(r.get('at_mono')) in (float, int)]
  gaps = []
  for row in rows:
    gap = row.get('duration_s')
    if row.get('kind') != 'panel_write_gap' or type(gap) not in (int, float) or gap <= 0:
      continue
    end = row['at_mono']
    seen = sorted({e['kind'] for e in rows if end-gap <= e['at_mono'] <= end
                   and e.get('clock_generation') == row.get('clock_generation')
                   and e.get('kind') in ('snapshot_read_unavailable', 'gear_hold_start', 'hud_receive_delayed',
                                         'encoder_expired', 'gear_hold_end')})
    gaps.append({'duration_s': gap, 'end_mono': end, 'mode': row.get('mode'), 'coincident_events': seen})
  return gaps[-8:]


async def api_jetson_bundle(request):
  """One authenticated click: local snapshots and read-only SSH results in one ZIP."""
  check_request(request)
  state = request.app['jetson_status_state']
  files, failures = {}, {}
  comma_local_for_readiness = {}

  try:
    current = snapshot(state)
    local = _local_jetlink_state(request.app, current)
    comma_local_for_readiness = local
    _apply_local_jetlink_context(current, local)
    current['link_diagnostics'] = _safe_link_diagnostics(local, current)
    current['receiver_active'] = state.get('transport') is not None
    current['receiver_error'] = state.get('error', '')
    current['beacons'] = beacon_observation(state)
    current['clock_sync'] = state.get('clock_sync', {'status': 'not_checked'})
    current['post_update_verification'] = post_update_public(_hud_update_status(), target(),
      state.get('post_update_verification'), time.monotonic())
    files['01_comma_status.json'] = current
  except Exception as error:
    failures['01_comma_status.json'] = f'{type(error).__name__}: {str(error)[:160]}'

  try:
    report = await _local_diagnostic_report(request.app)
    report['remote_service_check'] = remote_service_observation(state)
    files['02_usb_diagnostics.json'] = report
    files['02_usb_diagnostics.txt'] = report_text(report)
  except Exception as error:
    failures['02_usb_diagnostics'] = f'{type(error).__name__}: {str(error)[:160]}'

  try:
    history = state['link_history'].export()
    files['03_connection_history.json'] = history
    files['03_connection_history.txt'] = history_text(history)
  except Exception as error:
    failures['03_connection_history'] = f'{type(error).__name__}: {str(error)[:160]}'

  # Comma modeld evidence is available without SSH and remains distinct from
  # Jetson engine readiness or display-only USB connectivity.
  comma_ai = {}
  try:
    comma_ai = await asyncio.to_thread(collect_ai_performance)
    files['04_comma_ai_performance.json'] = comma_ai
    files['04_comma_ai_performance.txt'] = ai_hud_text(comma_ai)
    files['04_comma_ai_history.json'] = {'schema_version': 1, 'clock_domain': 'comma_wallclock',
                                          'samples': list(state.get('comma_ai_history') or [])[-48:]}

  except Exception as error:
    failures['04_comma_ai_performance.json'] = f'{type(error).__name__}: {str(error)[:160]}'



  ssh_target = target()
  if not ssh_target:
    failures['remote_ssh'] = '젯슨 SSH 대상이 설정되지 않아 원격 영상·모델·로그 검사를 생략했습니다.'
  elif state['action_lock'].locked():
    failures['remote_ssh'] = '다른 젯슨 작업이 실행 중이어서 원격 검사를 건너뛰었습니다.'
  else:
    # Fixed, read-only actions. Do not send HELLO, restart services, toggle
    # inference, modify USB interfaces, or change driving state.
    remote_actions = {'status': 'remote/04_status.json',
                      'video_test': 'remote/05_video_test.json',
                      'model': 'remote/06_model.json',
                      'logs': 'remote/07_logs.json',
                      'settings': 'remote/08_settings.json',
                      'hud_trace': 'remote/09_hud_trace.json',
                      'performance': 'remote/10_ai_hud_performance.json',
                      'performance_history': 'remote/11_ai_hud_history.json',
                      'inference_readiness': 'remote/12_ai_inference_readiness.json',
                      'engine_experiments': 'remote/13_engine_experiments.json',
                      'ssh_diagnostics': 'remote/14_ssh_diagnostics.json',
                      'engine_candidates': 'remote/15_engine_candidate_validation.json',
                      'n16_trial_status': 'remote/16_n16_trial_status.json',
                      'offroad_system_status': 'remote/20_offroad_system.json',
                      'carrot_catalog_status': 'remote/19_carrot_external_models.json',
                      'n16_partition_parity_status': 'remote/17_n16_cpu_parity_status.json',
                      'n16_boundary_diagnosis_status': 'remote/18_n16_boundary_diagnosis_status.json'}
    semaphore = asyncio.Semaphore(2)

    async def collect_remote(action, filename):
      async with semaphore:
        try:
          value = await ssh_action(ssh_target, action)
          if value.get('ok') is True:
            files[filename] = value
            failures.pop(filename, None)
            if action == 'logs':
              files['remote/07_logs.txt'] = value.get('logs', '')
            elif action == 'engine_candidates':
              files['12_engine_candidate_validation.txt'] = str(value.get('summary_text') or '후보 검증 기록 미확인')[:12000]
          else:
            failures[filename] = str(value.get('error') or 'SSH 조회 응답 없음')[:300]
        except Exception as error:
          failures[filename] = f'{type(error).__name__}: {str(error)[:160]}'

    async with state['action_lock']:
      files['remote/19_protected_storage.json'] = await asyncio.to_thread(hud_updater.remote_storage_status, ssh_target)
      await asyncio.gather(*(collect_remote(action, filename) for action, filename in remote_actions.items()))
      # A single overloaded journalctl SSH call must not make the ZIP lose
      # its log section if other Jetson calls succeed. Retry timeout once.
      log_file = remote_actions['logs']
      if ('remote/04_status.json' in files and log_file in failures
          and any(reason in failures[log_file] for reason in ('TimeoutError', 'SSH 조회 응답 없음'))):
        await collect_remote('logs', log_file)

  # The received HUD snapshot and its monotonic clock both belong to the Jetson.
  remote_status = (files.get('remote/04_status.json') or {}).get('status') or {}
  receiver = remote_status.get('summary') if isinstance(remote_status, dict) else None
  hydrogen = receiver.get('hydrogen_source') if isinstance(receiver, dict) else None
  if not isinstance(hydrogen, dict):
    hydrogen = {'state': 'receiver_status_unavailable'}
  context = (files.get('01_comma_status.json') or {}).get('hud_operating_context') or {}
  probe = hydrogen['probe'] if isinstance(hydrogen.get('probe'), dict) else {}
  files['05_hydrogen_gauge_source.json'] = {**probe, 'collection_state': hydrogen.get('state'),
    'receiver_file': hydrogen.get('receiver_file'), 'snapshot_age_s': hydrogen.get('age_s'),
    'fully_offroad_at_collection': context.get('fully_offroad'), 'source_host': 'jetson'}
  files['05_hydrogen_gauge_source.txt'] = '\n'.join([
    '넥쏘 수소 원천 · 젯슨 수신 스냅샷',
    '수집 상태: ' + str(hydrogen.get('state')),
    '수집 당시 완전 Offroad: ' + str(context.get('fully_offroad')),
    'carState.fuelGauge 환산 후보(%): ' + str(probe.get('car_state_percent')),
    'CLU13 단계 / 버스1 0x4E2 byte4 원시 후보: ' + str(probe.get('clu13_fuel_display_step_unverified'))
      + ' / ' + str(probe.get('can_4e2_bus1_byte4_raw_unverified')),
    '실제 계기판과 일치하는 수소 잔량인지는 별도 검증이 필요합니다.']) + '\n'
  if hydrogen.get('state') != 'observed':
    failures['05_hydrogen_gauge_source.json'] = '수소 원천 미수집: ' + str(hydrogen.get('state'))

  # Read-only N16 research receipts. No trial or GPU work is started by ZIP collection.
  n16 = files.get('remote/16_n16_trial_status.json') or {}
  if isinstance(n16, dict) and n16.get('ok') is True:
    files['12_n16_gpu_memory_and_hud_observer.json'] = n16
    n16_trial = n16.get('trial') if isinstance(n16.get('trial'), dict) else {}
    n16_mem = n16.get('memory') if isinstance(n16.get('memory'), dict) else {}
    n16_hud = n16.get('hud_observer') if isinstance(n16.get('hud_observer'), dict) else {}
    files['12_n16_gpu_memory_and_hud_observer.txt'] = '\n'.join([
      'Carrot N16 / 2019 NEXO - read-only research result',
      '독립 연산 후보 마지막 기록 (전체 모델 검증과 별개) ' + json.dumps(n16.get('operator_suite') or '기록 없음'),
      '단일 엔진 시험 기록 (분할 GPU 및 첫 프레임 추적은 14번 파일): ' + str(n16_trial.get('state') or 'not_run'),
      'Last stage: ' + str(n16_trial.get('phase') or 'unknown'),
      'Failure: ' + str(n16_trial.get('error') or 'none')[:300],
      'GPU synthetic inference verified: ' + str(n16_trial.get('gpu_inference_verified') is True),
      'Split ONNX builder: ' + str(n16_trial.get('split_builder')),
      'Memory samples: ' + str(n16_mem.get('samples_taken')),
      'Minimum available RAM bytes: ' + str(n16_mem.get('minimum_memavailable_bytes')),
      'Physical HUD enabled: ' + str(n16_hud.get('physical_hud_feed_enabled') is True),
      'Driving CAN/control enabled: False',
      'No camera geometry, numerical parity, or traffic-light detection is claimed.',
    ]) + '\n'


  # Record CPU reference-vs-split parity in the ZIP, never infer it from ONNX
  # structural checks or a GPU trial and never start ORT from diagnostics.
  cpu_n16 = files.get('remote/17_n16_cpu_parity_status.json') or {}
  stateful = cpu_n16.get('stateful_cpu_validation') or {}
  split_gpu = cpu_n16.get('offline_split_gpu_validation') or {}
  carrot_gpu = cpu_n16.get('offline_carrot_builder_validation') or {}
  left_trace = cpu_n16.get('offline_left_gpu_trace') or {}
  precision_pair = cpu_n16.get('offline_carrot_precision_pair') or {}
  encoder_trace = cpu_n16.get('offline_carrot_encoder_trace') or {}
  carrot_trace = cpu_n16.get('offline_carrot_left_trace') or {}
  from openpilot.tools.jetson.nexo_ai_hud_six_stage import n16_execution_verified
  if isinstance(cpu_n16, dict) and cpu_n16.get('ok') is True:
    files['14_n16_cpu_parity_summary.json'] = cpu_n16
    files['14_n16_cpu_parity_summary.txt'] = '\n'.join([
      'Carrot N16 연구 모델 · 시험 종류별 마지막 저장 기록',
      '140프레임 연속 CPU: ' + str(stateful.get('state') or '기록 없음'),
      '140프레임 분할 GPU: ' + str(split_gpu.get('state') or '기록 없음'),
      '분할 GPU 합성 실행 확인: ' + str(n16_execution_verified({}, split_gpu)),
      '기준 초과 프레임·출력 비교 건수: ' + str(split_gpu.get('failed_output_count')),
      '첫 프레임 왼쪽 GPU 추적: ' + str(left_trace.get('state') or '기록 없음'),
      '당근 설정 140프레임 GPU 정확도: ' + str(carrot_gpu.get('state') or '기록 없음'),
      '당근 설정 두 엔진 호출 평균(ms): ' + str(carrot_gpu.get('mean_ms')),
      '입출력 및 상태 변환 포함 분할 평균(ms): ' + str((carrot_gpu.get('split_frame_ms') or {}).get('mean')),
      *isolated_conv_summary(cpu_n16.get('offline_isolated_conv') or {}),
      '7000 첫 Conv 독립 시험 단계: ' + str((cpu_n16.get('offline_managed_isolated_conv') or {}).get('phase') or '기록 없음'),
      *isolated_conv_summary(cpu_n16.get('offline_managed_isolated_conv') or {}),
      'FP32 및 혼합 Conv 비교 단계: ' + str((cpu_n16.get('offline_mixed_conv') or {}).get('phase') or '기록 없음'),
      *isolated_conv_summary(cpu_n16.get('offline_mixed_conv') or {}),
      *layernorm_summary(cpu_n16.get('offline_layernorm') or {}),
      '분할 단계별 시간(ms, 140프레임): ' + str(carrot_gpu.get('split_stage_ms') or '기존 기록에 없음'),
      '첫 프레임 왼쪽 엔진 시간(ms, FP16 플래그별): ' + str(precision_pair.get('first_frame_left_ms') or '미측정'),
      'FP16 끔 단독 시험 단계: ' + str((cpu_n16.get('offline_carrot_precision_off') or {}).get('phase') or '기록 없음'),
      '당근 설정 첫 프레임 FP16 플래그 비교: ' + str(precision_pair.get('phase') or '기록 없음'),
      'FP16 켬/끔 각각의 기준 초과 경계: ' + str(precision_pair.get('failing_boundaries') if precision_pair.get('failing_boundaries') is not None else '미측정'),
      '첫 프레임 왼쪽 시간(ms, 원래/관측용 엔진): ' + str(carrot_trace.get('first_frame_left_ms') or '미측정'),
      'Add_26 이전 영상 특징 추적 단계: ' + str(encoder_trace.get('phase') or '기록 없음'),
      '영상 특징 중 첫 관측 오차: ' + str(encoder_trace.get('earliest_sampled_mismatch') or '미확인'),
      '당근 설정 첫 불일치 관측 지점: ' + str(carrot_trace.get('earliest_sampled_mismatch') or '미확인'),
      '아래는 별도 단기 CPU 시험 기록입니다.',
      'CPU state: ' + str(cpu_n16.get('state') or 'not_run'),
      'Synthetic CPU accuracy verified: ' + str(cpu_n16.get('cpu_synthetic_parity_verified') is True),
      'Cases: ' + str(cpu_n16.get('case_count') or 0),
      'Source SHA256: ' + str(cpu_n16.get('model_sha256') or 'unknown'),
      'Failures: ' + str(cpu_n16.get('failed_outputs') or []),
      '140-frame independent recurrent CPU validation: ' + str(
        (cpu_n16.get('stateful_cpu_validation') or {}).get('verified') is True),
      'Error: ' + str(cpu_n16.get('error') or 'none')[:300],
      'Minimum available memory (bytes): ' + str(cpu_n16.get('minimum_memavailable_bytes')),
      '실차 카메라와 외부 HUD 물리 출력은 별도 검증 대상입니다.',
      'Vehicle control: disabled. Synthetic accuracy is not driving approval.',
    ]) + '\n'


  # Only compact read-only N16 numerical localization is collected; the
  # protected CPU probe is NEVER run by the diagnostic download endpoint.
  boundary = files.get('remote/18_n16_boundary_diagnosis_status.json') or {}
  if isinstance(boundary, dict) and boundary.get('ok') is True:
    files['15_n16_boundary_diagnosis_summary.json'] = boundary
    files['15_n16_boundary_diagnosis_summary.txt'] = '\n'.join([
      'Carrot N16 2019 NEXO - guarded synthetic CPU split error localization',
      'Status: ' + str(boundary.get('state') or 'not_run'),
      'CPU diagnostic completed: ' + str(boundary.get('diagnosis_completed') is True),
      'Suspected location: ' + str(boundary.get('candidate_location') or 'unknown'),
      'Original probe unchanged: ' + str(boundary.get('reference_probe_unchanged') is True),
      'Left cut tensors agree: ' + str(boundary.get('left_boundary_agrees') is True),
      'Right with original cut inputs agrees: ' + str(boundary.get('right_using_true_boundary_agrees') is True),
      'Original-vs-full split chain agrees: ' + str(boundary.get('full_split_chain_agrees') is True),
      'Error: ' + str(boundary.get('error') or 'none')[:300],
      'Minimum available memory bytes: ' + str(boundary.get('minimum_memavailable_bytes')),
      'No GPU, physical HUD, real vehicle or driving approval is claimed.',
    ]) + '\n'

  # Compare the existing SSH status sample without a second remote request.
  try:
    remote = files.get('remote/04_status.json') or {}
    status = remote.get('status')
    summary = status.get('summary') if isinstance(status, dict) else None
    installed = summary.get('jetson_version') if isinstance(summary, dict) else None
    update = hud_updater.export_update_diagnostic(_hud_update_status(), installed_commit=installed)
    files['06_jetson_update_diagnostics.json'] = update
    files['06_jetson_update_diagnostics.txt'] = hud_updater.format_update_diagnostic(update)
  except Exception as error:
    failures['06_jetson_update_diagnostics'] = f'{type(error).__name__}: 최근 업데이트 상태 수집 실패'

  # Optional LTE diagnostics are read-only and cannot hold up the whole ZIP.
  try:
    files['08_lte_usb_gateway.json'] = await asyncio.wait_for(asyncio.to_thread(lte_share.status), timeout=8)
  except Exception as error:
    failures['08_lte_usb_gateway.json'] = f'{type(error).__name__}: LTE 공유 상태 수집 실패'

  # Always include Offroad-gated inference preparation, even without SSH.
  if state.get('last_engine_experiment_start'):
    files['07_engine_experiment_start.json'] = state['last_engine_experiment_start']
  approved = []
  for path in (Path.home() / '.ssh/authorized_keys', Path('/data/params/d/GithubSshKeys')):
    try:
      with path.open() as source:
        approved.extend(fingerprints(source.read(65536)))
    except OSError:
      pass
  client_keys = {}
  if ssh_target and '@192.168.100.250' in ssh_target:
    try:
      client_keys = await asyncio.to_thread(ssh_inventory, ssh_target)
    except (RuntimeError, ValueError):
      client_keys = {'inspection': 'unavailable'}
  remote_ssh = files.get('remote/14_ssh_diagnostics.json') or {}
  files['09_ssh_authentication.json'] = {
    'comma_to_jetson': {'authentication_verified': remote_ssh.get('ok') is True,
                        'client': client_keys, 'direction': 'comma_to_jetson'},
    'comma_authorized_public_fingerprints': sorted(set(approved)),
    'jetson_to_comma': remote_ssh.get('jetson_to_comma') or state.get('last_comma_ssh_preflight') or {},
    'reverse_result_fresh': remote_ssh.get('reverse_result_fresh', False),
    'private_key_contents_collected': False,
    'note': '두 방향의 인증은 별개입니다. 공개키 지문과 파일 메타데이터만 포함합니다.'}
  try:
    readiness = evaluate_ai_readiness(comma_local_for_readiness, files.get('remote/12_ai_inference_readiness.json'))
    files['07_ai_inference_readiness.json'] = readiness
    files['07_ai_inference_readiness.txt'] = format_ai_readiness(readiness)
  except Exception as error:
    failures['07_ai_inference_readiness'] = f'{type(error).__name__}: 진단 요약 실패'

  # The comma model SHA is measured locally, never inferred from the peer.
  comma_sha = None
  try:
    comma_sha, _ = await asyncio.wait_for(asyncio.to_thread(comma_model, identity_only=True), timeout=12)
    if not comma_sha:
      raise ValueError('Missing stable model hash')
    files['10_comma_ai_model_identity.json'] = {
      'sha256': comma_sha, 'read_only': True,
      'source': 'comma_installed_driving_supercombo', 'peer_matches': None}
  except Exception as error:
    failures['10_comma_ai_model_identity.json'] = f'{type(error).__name__}: 콤마4 모델 SHA 확인 불가'

  # A single AI report separates old TensorRT errors, model SHA mismatch,
  # independent GPU experiments, link readiness and actual vehicle inference.
  try:
    ai_failure = evaluate_ai_failure(
      comma_local_for_readiness, comma_ai,
      files.get('remote/12_ai_inference_readiness.json'),
      files.get('remote/06_model.json'),
      files.get('remote/13_engine_experiments.json'),
      files.get('remote/14_ssh_diagnostics.json'), comma_sha,
      files.get('08_lte_usb_gateway.json'))
    files['10_ai_root_cause.json'] = ai_failure
    files['10_ai_root_cause.txt'] = format_ai_failure(ai_failure)
    if '10_comma_ai_model_identity.json' in files:
      files['10_comma_ai_model_identity.json']['peer_matches'] = ai_failure['model']['comma_jetson_sha_match']
  except Exception as error:
    failures['10_ai_root_cause.json'] = f'{type(error).__name__}: AI 원인 분석 요약 실패'

  # Capture current full Offroad proof and the last isolated engine experiment.
  # The ZIP remains READ ONLY: starting/building a TensorRT engine requires the
  # separately confirmed Offroad endpoint. Do not equate a previous test with
  # the current vehicle mode or with real driving inference.
  try:
    live_full_offroad = await asyncio.to_thread(lte_share.offroad)
    trial_report = evaluate_offroad_trial(
      comma_local_for_readiness, live_full_offroad,
      state.get('last_engine_experiment_start'),
      files.get('remote/13_engine_experiments.json'), comma_sha)
    files['11_offroad_ai_engine_trial.json'] = trial_report
    files['11_offroad_ai_engine_trial.txt'] = offroad_trial_text(trial_report)
  except Exception as error:
    failures['11_offroad_ai_engine_trial.json'] = f'{type(error).__name__}: 시험 이력 요약 실패'

  # Always include an honest combined summary, including when SSH times out.
  try:
    remote_perf = files.get('remote/10_ai_hud_performance.json')
    remote_model = files.get('remote/06_model.json')
    summary = await asyncio.to_thread(summarize_ai_hud, comma_ai, remote_perf, remote_model,
                                      files.get('remote/04_status.json'),
                                      files.get('remote/11_ai_hud_history.json'),
                                      list(state.get('comma_ai_history') or []), state.get('clock_sync'))
    files['05_ai_hud_performance_summary.json'] = summary
    files['05_ai_hud_performance_summary.txt'] = ai_hud_text(summary)
  except Exception as error:
    failures['05_ai_hud_performance_summary.json'] = f'{type(error).__name__}: {str(error)[:160]}'

  status = files.get('01_comma_status.json') or {}
  pipeline = status.get('hud_pipeline') or {}
  peer = (files.get('07_ai_inference_readiness.json') or {}).get('jetson') or {}
  trace = (files.get('remote/09_hud_trace.json') or {}).get('hud_pipeline_trace') or {}
  lte = files.get('08_lte_usb_gateway.json') or {}
  files['00_function_status.json'] = {
    'can': 'see separate 8-second CAN diagnostic', 'hud_tx_recent': status.get('hud_tx_recent'),
    'panel_write_recent': pipeline.get('panel_write_recent'), 'physical_hud_verified': pipeline.get('physical_hud_verified'),
    'short_wait_recoveries': trace.get('waiting_short_count'), 'longest_short_wait_s': trace.get('waiting_short_max_s'),
    'panel_gap_context': panel_gap_context(trace), 'panel_gap_max_s': trace.get('panel_gap_max_s'),
    'panel_gap_count': trace.get('panel_gap_count'), 'model_sha256': peer.get('installed_sha256'),
    'matching_engine_present': peer.get('engine_file_present'), 'synthetic_inference_verified': peer.get('synthetic_inference_verified'),
    'external_inference_proven': comma_ai.get('external_inference_proven'), 'lte_configured': lte.get('configured'),
    'usb_internet_dns_verified': lte.get('internet_dns_verified'), 'clock_sync': status.get('clock_sync'),
    'ai_diagnosis_stage': (files.get('10_ai_root_cause.json') or {}).get('stage_code'),
    'ai_failure_category': (files.get('10_ai_root_cause.json') or {}).get('root_cause_category'),
    'ai_root_cause_proven': False,
    'current_full_offroad_verified': (files.get('11_offroad_ai_engine_trial.json') or {}).get('safety', {}).get('full_offroad_confirmed_at_collection'),
    'independent_engine_trial_state': (files.get('11_offroad_ai_engine_trial.json') or {}).get('experiment', {}).get('state'),
    'independent_engine_trial_model_matches': (files.get('11_offroad_ai_engine_trial.json') or {}).get('experiment', {}).get('matches_current_comma_model'),
    'independent_engine_trial_synthetic_gpu_verified': (files.get('11_offroad_ai_engine_trial.json') or {}).get('experiment', {}).get('native_gpu_verified_for_matching_model'),
    'n16_research_synthetic_gpu_verified': n16_execution_verified(n16.get('trial'), split_gpu),
    'standard_onnx': {'model_sha256': peer.get('installed_sha256'), 'stage': (files.get('10_ai_root_cause.json') or {}).get('stage_code'),
                      'matching_engine_present': peer.get('engine_file_present')},
    'n16_research': {'model_sha256': stateful.get('model_sha256'), 'stateful_cpu': stateful.get('state'),
                     'operator_suite': n16.get('operator_suite') or None,
                     'carrot_builder_gpu': carrot_gpu.get('state'),
                     'carrot_failed_frame_output_comparisons': carrot_gpu.get('failed_output_count'),
                     'split_gpu': split_gpu.get('state'), 'left_gpu_trace': left_trace.get('state'),
                     'failed_frame_output_comparisons': split_gpu.get('failed_output_count'),
                     'single_engine_trial_record': (n16.get('trial') or {}).get('state'),
                     'short_cpu_trial_record': cpu_n16.get('state')},
    'n16_research_physical_hud_enabled': False,
    'n16_research_vehicle_control_enabled': False}

  # Explicit AI -> physical HUD 6-stage evidence, never an activation gate.
  # No single telemetry flag (including panel writes) proves screen illumination.
  try:
    from openpilot.tools.jetson.nexo_ai_hud_six_stage import evaluate as evaluate_six_stage, format_text as six_stage_text
    six_stage = evaluate_six_stage(
      files.get('06_jetson_update_diagnostics.json'),
      files.get('01_comma_status.json'),
      files.get('07_ai_inference_readiness.json'),
      files.get('remote/16_n16_trial_status.json'),
      files.get('00_function_status.json'), split_gpu=split_gpu)
    files['13_ai_to_physical_hud_six_stage.json'] = six_stage
    files['13_ai_to_physical_hud_six_stage.txt'] = six_stage_text(six_stage)
  except Exception as error:
    failures['13_ai_to_physical_hud_six_stage'] = f'{type(error).__name__}: 6단계 근거 정리 실패'

  try:
    payload = await asyncio.to_thread(make_bundle, files, failures)
  except (OSError, ValueError, TypeError) as error:
    return web.json_response({'ok': False, 'error': '진단 압축 생성 실패: ' + str(error)[:200]},
                             status=500, headers={'Cache-Control': 'no-store'})
  filename = 'nexo-jetson-unified-' + time.strftime('%Y%m%d-%H%M%S', time.gmtime()) + '.zip'
  return web.Response(body=payload, content_type='application/zip', headers={
    'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
    'Content-Disposition': 'attachment; filename="' + filename + '"'})



def check_request(request):
  origin = request.headers.get('Origin')
  if origin and urlsplit(origin).netloc != request.host:
    raise web.HTTPForbidden(text='same-origin required')
  if request.content_type != 'application/json':
    raise web.HTTPUnsupportedMediaType(text='JSON required')
  if not secrets.compare_digest(request.headers.get('X-Jetson-Token', ''), request.app['jetson_status_state']['csrf']):
    raise web.HTTPForbidden(text='Jetson confirmation token required')


async def ssh_action(ssh_target, action, confirmed=False, comma_user=None, trial=None, comma_identity=None, fingerprint=None):
  experiment = (action in ('start_engine_experiment', 'comma_ssh_preflight', 'comma_ssh_host_preview', 'comma_ssh_host_enroll') and confirmed is True
                and re.fullmatch('[a-z_][a-z0-9_-]{0,31}', comma_user or ''))
  if (not _TARGET.fullmatch(ssh_target) or (action not in ACTIONS and not experiment)
      or (trial is not None and (action != 'start_engine_experiment' or trial not in (*SELECTABLE_TRIALS, *N16_SHORT_TRIALS)))
      or (fingerprint is not None and (action != 'comma_ssh_host_enroll' or not re.fullmatch(r'SHA256:[A-Za-z0-9+/]{43}', fingerprint)))):
    return {'ok': False, 'error': 'SSH 대상 또는 명령이 잘못되었습니다.'}
  if comma_identity:
    try:
      identity_path(comma_identity)
    except ValueError:
      return {'ok': False, 'error': '기존 개인키의 절대 경로만 지정하세요.'}
  # A fixed dependency-free classifier travels with the stdlib-only helper.
  # The offroad audit imports installed, versioned research helpers. SSH stdin has no package root.
  script = inspect.getsource(classify_failure).encode('utf-8') + b'\n\n' + HELPER.read_bytes()
  if action == 'offroad_system_status':
    script = b"import sys\nsys.path.insert(0, '/opt/carrot-jetlink/current')\n" + script
  args = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=3',
          '-o', 'ServerAliveInterval=2', '-o', 'ServerAliveCountMax=2', '--', ssh_target,
          'python3', '-c', shlex.quote(SSH_PYTHON_BOOTSTRAP), action]
  if confirmed:
    args.append('--confirmed-readonly' if action in ('comma_ssh_preflight', 'comma_ssh_host_preview') else '--confirmed-offroad')
  if experiment:
    args.append(comma_user)
    if trial is not None:
      args.append(trial)
    if comma_identity:
      args += ['--identity-file', comma_identity]
    if action == 'comma_ssh_host_enroll' and fingerprint:
      args.append(fingerprint)
  proc = None
  try:
    proc = await asyncio.create_subprocess_exec(*args, stdin=asyncio.subprocess.PIPE,
                                               stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, limit=65536)

    async def exchange():
      proc.stdin.write(script)
      await proc.stdin.drain()
      proc.stdin.close()
      async def bounded(stream, limit):
        chunks = []
        size = 0
        while chunk := await stream.read(min(8192, limit + 1 - size)):
          size += len(chunk)
          if size > limit:
            raise ValueError('Jetson response exceeded limit')
          chunks.append(chunk)
        return b''.join(chunks)
      limit = 256 * 1024 if action in ('n16_partition_parity_status', 'carrot_catalog_status', 'offroad_system_status') else 65536
      out, err = await asyncio.gather(bounded(proc.stdout, limit), bounded(proc.stderr, 8192))
      await proc.wait()
      if proc.returncode != 0:
        cause = classify_ssh_failure(err.decode(errors='replace'), proc.returncode, direction='comma_to_jetson')
        return {'ok': False, 'error': cause['recommendation'], 'ssh_preflight': cause}
      value = decode_json(out, limit)
      if experiment:
        value['comma_to_jetson_verified'] = True
      return value

    return await asyncio.wait_for(exchange(), timeout=100 if trial in N16_SHORT_TRIALS else 15)
  except (OSError, ValueError, TimeoutError) as error:
    if isinstance(error, (TimeoutError, OSError)):
      cause = classify_ssh_failure(str(error), direction='comma_to_jetson', timed_out=isinstance(error, TimeoutError))
      return {'ok': False, 'error': cause['recommendation'], 'ssh_preflight': cause}
    return {'ok': False, 'error': f'{type(error).__name__}: {error}'[:1000]}
  finally:
    if proc is not None and proc.returncode is None:
      proc.kill()
      await proc.wait()


def comma_model(*, identity_only=False):
  from openpilot.selfdrive.modeld.jetlink.spec import NATIVE_MODEL, sha256_file
  from openpilot.selfdrive.modeld.jetlink import SPEC_FILE
  try:
    if identity_only:
      before = NATIVE_MODEL.stat()
    sha, size = sha256_file(NATIVE_MODEL)
    if identity_only:
      after = NATIVE_MODEL.stat()
      if size != after.st_size or any(getattr(before, k) != getattr(after, k)
                                      for k in ('st_dev', 'st_ino', 'st_mtime_ns', 'st_ctime_ns')):
        raise ValueError('Model changed during hashing')
      return sha, {}
  except OSError:
    return None, {}
  spec = read_record(SPEC_FILE)
  if spec.get('sha256') == sha:
    return sha, spec
  # OFF normally has no runtime contract. Inspect only the locally installed
  # model used by modeld. No model execution or device/session is required.
  try:
    from openpilot.selfdrive.modeld.constants import ModelConstants
    from openpilot.selfdrive.modeld.get_model_metadata import make_metadata_dict
    metadata = make_metadata_dict(str(NATIVE_MODEL))
    spec = {key: {k: list(v) for k, v in metadata[key].items()} for key in ('input_shapes', 'output_shapes')}
    spec.update(sha256=sha, nbytes=size, frame_skip=ModelConstants.MODEL_RUN_FREQ // ModelConstants.MODEL_CONTEXT_FREQ,
                output_slices={k: [v.start, v.stop] for k, v in metadata['output_slices'].items()})
  except (ImportError, OSError, AttributeError, AssertionError, KeyError, ValueError, TypeError):
    spec = {}
  return sha, spec


async def diagnostic_action(app, name, ssh_target):
  remote = await ssh_action(ssh_target, name) if ssh_target else {}
  state = snapshot(app['jetson_status_state'])
  local = _local_jetlink_state(app, state)
  result = {'ok': True, 'action': name, 'checked_unix': time.time(), 'read_only': True,
            'ssh': '조회 완료' if remote.get('ok') else 'SSH 대상과 공개키·known_hosts를 설정하면 젯슨 내부를 조회할 수 있습니다.',
            'display_hello_verified': state.get('display_hello_verified') is True}
  if name == 'video_test':
    recent = state.get('recent') or {}
    packet_seen = state.get('camera_rx_recent') is True
    decoded = remote.get('video_received')
    seen = decoded if type(decoded) is bool else packet_seen
    jpeg_observed = remote.get('image_envelope_ok') is True
    note = ('최근 영상 수신 및 디코딩 확인' if decoded is True else
            'JPEG 데이터 수신 확인 · 디코딩 미검증' if jpeg_observed else
            '영상 패킷 수신 확인 · 디코딩 미검사' if packet_seen else '수신 영상 확인 불가')
    if ssh_target and remote.get('ok') and decoded is None:
      seen, note = False, '원격 검사 결과 없음 · Jetson 업데이트 확인'
    if remote.get('decode_error') and not seen:
      note = (note + ' · ' + str(remote['decode_error'])[:160]) if jpeg_observed else str(remote['decode_error'])[:160]
    result.update(video_received=seen, camera_tx_recent=state.get('camera_tx_recent') is True,
                  camera_frame_age_s=recent.get('camera_frame_age_s'), camera_tx_age_s=recent.get('camera_tx_age_s'),
                  camera_rx_age_s=recent.get('camera_rx_age_s'), decoded_over_ssh=remote.get('video_received'),
                  onroad=local['onroad'], preview_source=state.get('preview_source'),
                  packet_received=packet_seen, image_envelope_ok=jpeg_observed, note=note,
                  outcome='verified' if decoded is True else 'jpeg_received_unverified' if jpeg_observed else 'unconfirmed')
  else:
    sha, spec = await asyncio.to_thread(comma_model)
    installed = remote.get('installed_model') or {}
    peer_sha = installed.get('onnx_sha256')
    match = sha == peer_sha if sha and peer_sha else None
    remote_spec = installed.get('package_contract') or {}
    keys = ('sha256', 'frame_skip', 'nbytes', 'input_shapes', 'output_shapes', 'output_slices')
    contract = (match and all(spec[k] == remote_spec[k] for k in keys)
                if match is not None and all(k in spec and k in remote_spec for k in keys) else None)
    result.update(inference_enabled=local['enabled'], legacy_usb=local['display_usb'], owner_conflict=local['conflict'],
                  comma_sha256=sha, jetson_sha256=peer_sha, sha_match=match, contract_match=contract,
                  installed_packages=installed.get('installed_packages'), package_runtime=installed.get('package_runtime'),
                  matching_engine_files=installed.get('matching_engine_files'), engine_report=remote.get('engine'),
                  services=remote.get('services'), native_link=state.get('native_link'),
                  outcome='mismatch' if match is False or contract is False else 'off' if not local['enabled'] else 'observed',
                  note='비활성 · 사용자 설정 OFF · 로컬 모델 유지' if not local['enabled'] else '보고된 엔진 및 추론 상태')
    if result['outcome'] == 'mismatch':
      result['note'] = '모델 SHA 또는 계약 불일치'
  if ssh_target and not remote.get('ok'):
    result.update(ok=False, outcome='error', ssh='접속 또는 원격 검사 실패',
                  error=remote.get('error') or 'SSH 검사 결과가 없습니다.')
  return web.json_response(result, status=200 if result['ok'] else 502, headers={'Cache-Control': 'no-store'})


async def api_jetson_action(request):
  check_request(request)
  try:
    raw = await request.content.read(4097)
    body = decode_json(raw, 4096)
  except (ValueError, UnicodeError):
    raise web.HTTPBadRequest(text='invalid request') from None
  action = body.get('action')
  if action not in (*ACTIONS, 'configure', 'diagnose'):
    raise web.HTTPBadRequest(text='unsupported action')
  state = request.app['jetson_status_state']
  if action == 'configure':
    value = body.get('ssh_target', '')
    if not isinstance(value, str) or (value and not _TARGET.fullmatch(value)):
      raise web.HTTPBadRequest(text='SSH alias or user@host required')
    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    temporary = CONFIG.with_suffix('.tmp')
    temporary.write_text(json.dumps({'ssh_target': value}), encoding='utf-8')
    temporary.replace(CONFIG)
    return web.json_response({'ok': True, 'note': 'SSH 대상 저장 완료 · 키와 known_hosts는 기존 SSH 설정을 사용합니다.'})
  if action == 'diagnose':
    result = snapshot(state)
    local = _local_jetlink_state(request.app, result)
    _apply_local_jetlink_context(result, local)
    result['receiver_error'] = state.get('error', '')
    result['link_diagnostics'] = _safe_link_diagnostics(local, result)
    report = await _local_diagnostic_report(request.app)
    return web.json_response({'ok': True, 'diagnostics': result, 'local_usb_diagnostic': report})
  disruptive = action in ('restart', 'reconnect')
  if disruptive and _hud_update_status().get('stage') in hud_updater.BLOCKING_STAGES:
    raise web.HTTPConflict(text='HUD 업데이트 확인/설치 중에는 젯슨 서비스를 재시작할 수 없습니다.')
  if disruptive and (body.get('confirm') is not True or not parked(request.app)):
    raise web.HTTPConflict(text='정차 및 비활성 모델 상태와 명시적 확인이 필요합니다.')
  ssh_target = target()
  if action in ('video_test', 'model'):
    if state['action_lock'].locked():
      raise web.HTTPConflict(text='Jetson 검사 진행 중입니다.')
    async with state['action_lock']:
      return await diagnostic_action(request.app, action, ssh_target)
  if not ssh_target:
    return web.json_response({'ok': False, 'error': 'SSH 대상을 먼저 설정하고 공개키와 호스트 키를 등록해 주세요.'}, status=409)
  if state['action_lock'].locked():
    raise web.HTTPConflict(text='Jetson 명령 실행 중입니다.')
  async with state['action_lock']:
    # Recheck after serialization; an earlier status page is not authorization.
    if disruptive and not parked(request.app):
      raise web.HTTPConflict(text='정차 상태를 다시 확인하지 못했습니다.')
    result = await ssh_action(ssh_target, action, disruptive)
    if action == 'offroad_system_status' and result.get('ok'):
      from openpilot.tools.jetson.ncm_rx_diagnostics import snapshot as ncm_rx_snapshot
      result['comma_ncm_diagnostics'] = await asyncio.to_thread(ncm_rx_snapshot, 'comma')
    if result.get('ok'):
      remote = result.get('status', result.get('after', {}))
      if action == 'status' and isinstance(remote, dict):
        # An explicit authenticated management check: TTL prevents stale
        # service data from being confused with current Jetson liveness.
        units = remote.get('services')
        if isinstance(units, dict):
          allow = ('carrot-jetlink.service', 'carrot-jetlink-hud.service',
                   'nexo-jetlink-server.service', 'nexo-jetson-hud.service',
                   'nexo-jetson-host.service', 'nexo-yolo.service')
          state['verified_remote_services'] = {
            'received_mono': time.monotonic(),
            'services': {unit: str(units[unit].get('ActiveState') or 'unknown')[:24]
                         for unit in allow if isinstance(units.get(unit), dict)}}
        else:
          state.pop('verified_remote_services', None)
      summary = remote.get('summary') if isinstance(remote, dict) else None
      if isinstance(summary, dict):
        state['channels']['ssh'] = {'packet': summary, 'source_ip': '', 'received_mono': time.monotonic()}
    else:
      state['channels'].pop('ssh', None)
      if action == 'status':
        state.pop('verified_remote_services', None)
  return web.json_response(result, headers={'Cache-Control': 'no-store'})


async def hud_install_ready(app):
  """Special HUD-only maintenance gate; ordinary Jetson restart remains Offroad-only."""
  current = snapshot(app['jetson_status_state'])
  native = current.get('native_link') or {}
  if JETLINK_ENABLED.exists() and native.get('model_active') is not False:
    return False, 'Jetlink 추론 활성 상태를 확인할 수 없어 HUD 설치가 차단되었습니다.'
  if native.get('model_active') is True:
    return False, '젯슨 추론이 활성화되어 있어 HUD 설치가 차단되었습니다.'
  return await asyncio.to_thread(hud_updater.installation_ready)


def _hud_update_status():
  value = read_record(hud_updater.STATUS)
  if not isinstance(value, dict):
    return {'stage': 'idle'}
  # A stalled worker is not a live update, and must not be silently retried.
  if value.get('stage') in hud_updater.ACTIVE_STAGES:
    pid = value.get('pid')
    try:
      if type(pid) is not int or pid <= 0:
        raise ProcessLookupError()
      os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
      return {**value, 'stage': 'unknown', 'detail': '작업 프로세스가 보이지 않습니다. 젯슨 설치 상태를 확인해 주세요.'}
  return {k: v for k, v in value.items() if k in ('stage', 'failed_stage', 'received_bytes', 'total_bytes',
                                                   'commit', 'updated', 'detail', 'pid', 'failure_code', 'advice', 'retry_safe',
                                                   'retry_attempt', 'retry_delay_s')}


async def api_hud_update_status(_request):
  return web.json_response({'ok': True, 'job': _hud_update_status()}, headers={'Cache-Control': 'no-store'})


async def _cached_hud_release_check(request, installed):
  """Deduplicate public release discovery across all port-7000 browser tabs.

  Cache only unprivileged display metadata, never SSH/vehicle safety. The
  installation endpoint and the protected installer ALWAYS re-fetch/validate
  the exact live HEAD/tag/checksums before any transfer or service changes.
  """
  state = request.app.get('jetson_status_state')
  if not isinstance(state, dict):
    state = request.app
  lookup_lock = state.setdefault('hud_release_lookup_lock', asyncio.Lock())
  async with lookup_lock:
    cached = state.get('hud_release_lookup_cache')
    if (isinstance(cached, dict) and cached.get('installed') == installed
        and time.monotonic() < cached.get('expires_at', 0)):
      return cached['result']
    info, release_error, release_status, latest_commit, rate_limit_reset = None, '', 'ready', None, None
    ttl = 300
    try:
      info = await asyncio.to_thread(hud_updater.select_release_info, installed)
      latest_commit = info.get('latest_commit', info['commit'])
      if info.get('selection') == 'compatible_fallback':
        release_status = 'compatible_fallback'
      elif info.get('selection') == 'git_fallback':
        release_status = 'git_fallback'
    except hud_updater.GitHubRateLimited as error:
      release_status, release_error, rate_limit_reset = 'rate_limited', str(error)[:350], error.reset_at
      ttl = 300
    except hud_updater.PackageNotPublished as error:
      release_status, latest_commit, release_error = 'not_published', error.commit, str(error)[:350]
      ttl = 180
    except Exception as error:
      release_status, release_error, ttl = 'error', str(error)[:350], 60
    result = (info, release_error, release_status, latest_commit, rate_limit_reset)
    state['hud_release_lookup_cache'] = {
      'installed': installed, 'expires_at': time.monotonic() + ttl, 'result': result,
    }
    return result


async def api_hud_update_check(request):
  check_request(request)
  ssh_target = target()
  # Read the real installed commit first; no fallback selection without SSH proof.
  installed = None
  remote_error = ''
  if ssh_target:
    remote = await ssh_action(ssh_target, 'status')
    if remote.get('ok'):
      installed = (remote.get('status') or {}).get('summary', {}).get('jetson_version')
    else:
      remote_error = str(remote.get('error') or '')[:300]
  layout = await asyncio.to_thread(hud_updater.remote_storage_status, ssh_target) if ssh_target else {}
  try:
    comma_commit = Path('/data/params/d/GitCommit').read_text().strip()
  except OSError:
    comma_commit = ''
  info, release_error, release_status, latest_commit, rate_limit_reset = (
    await _cached_hud_release_check(request, installed))
  safe, safety_reason = await hud_install_ready(request.app)
  return web.json_response({'ok': True, 'available': installed != info['commit'] if info and installed else None,
                            'installed': installed, 'protected_storage': layout, 'comma_commit': comma_commit if hud_updater.SHA.fullmatch(comma_commit) else None, 'release': ({
                              'commit': info['commit'], 'size': info['size'], 'url': info['release_url'],
                              'selection': info.get('selection', 'head')} if info else None),
                            'release_ready': info is not None, 'release_error': release_error,
                            'release_status': release_status, 'latest_commit': latest_commit,
                            'rate_limit_reset': rate_limit_reset,
                            'ssh_configured': bool(ssh_target), 'remote_error': remote_error,
                            'can_install_safely': safe, 'safety_reason': safety_reason,
                            'job': _hud_update_status()}, headers={'Cache-Control': 'no-store'})


async def api_hud_update_start(request):
  check_request(request)
  try:
    data = decode_json(await request.content.read(1025), 1024)
  except (ValueError, UnicodeError):
    raise web.HTTPBadRequest(text='invalid request') from None
  commit = data.get('commit')
  if data.get('confirm') is not True or not isinstance(commit, str) or not hud_updater.SHA.fullmatch(commit):
    raise web.HTTPBadRequest(text='explicit confirmed commit required')
  safe, safety_reason = await hud_install_ready(request.app)
  if not safe:
    return web.json_response({'ok': False, 'error': '업데이트 안전 조건 미충족: ' + safety_reason},
                             status=409, headers={'Cache-Control': 'no-store'})
  ssh_target = target()
  if not ssh_target or not hud_updater.SSH_TARGET.fullmatch(ssh_target):
    raise web.HTTPConflict(text='젯슨 SSH 대상이 유효하게 설정되어 있지 않습니다.')
  state = request.app['jetson_status_state']
  async with state['action_lock']:
    previous = _hud_update_status()
    if previous.get('stage') in hud_updater.BLOCKING_STAGES:
      raise web.HTTPConflict(text='다른 HUD 업데이트가 실행 중입니다.')
    remote = await ssh_action(ssh_target, 'status')
    installed = ((remote.get('status') or {}).get('summary') or {}).get('jetson_version') if remote.get('ok') else None
    if not isinstance(installed, str) or not hud_updater.SHA.fullmatch(installed):
      raise web.HTTPConflict(text='젯슨 실제 설치 버전을 SSH로 검증할 수 없습니다.')
    try:
      info = await asyncio.to_thread(hud_updater.select_release_info, installed)
    except Exception as error:
      return web.json_response({'ok': False, 'error': str(error)[:350]}, status=503)
    safe, safety_reason = await hud_install_ready(request.app)
    if info['commit'] != commit or info['commit'] == installed or not safe:
      return web.json_response({'ok': False, 'error': ('메인 브랜치 버전이 변경되었거나 안전 조건이 해제되었습니다. '
                                                        + safety_reason)},
                               status=409, headers={'Cache-Control': 'no-store'})
    cmd = [sys.executable, '-m', 'openpilot.selfdrive.carrot.server.services.jetson_hud_updater',
           '--target', ssh_target, '--commit', commit]
    env = {**os.environ, 'PYTHONPATH': str(HELPER.parents[3]) +
           os.pathsep + os.environ.get('PYTHONPATH', '')}
    try:
      process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, close_fds=True,
                                 start_new_session=True, env=env)
    except OSError as error:
      return web.json_response({'ok': False, 'error': f'업데이트 작업 시작 실패: {error}'}, status=500)
    hud_updater.atomic_status('checking', commit=commit, pid=process.pid,
                              detail='검증된 HUD 패키지 다운로드 준비')
    return web.json_response({'ok': True, 'job': _hud_update_status(), 'message':
                              '설치 작업이 시작되었습니다. 진행 상태를 확인해 주세요.'})


async def api_engine_experiment(request):
  check_request(request)
  try:
    data = decode_json(await request.content.read(1025), 1024)
  except (ValueError, UnicodeError):
    raise web.HTTPBadRequest(text='invalid request') from None
  action = data.get('action')
  if action not in ('start', 'status', 'ssh', 'ssh_key_preview', 'ssh_key_enroll', 'parked_check'):
    raise web.HTTPBadRequest(text='unsupported experiment action')
  state = request.app['jetson_status_state']
  ssh_target = target()
  if not ssh_target:
    raise web.HTTPConflict(text='젯슨 SSH 대상을 먼저 설정하세요.')
  if action == 'parked_check':
    # P-onroad read-only diagnostics, NOT an engine experiment or production activation.
    # Reuse the existing fresh carState + dual-control parking safety proof.
    if state['action_lock'].locked():
      raise web.HTTPConflict(text='다른 젯슨 관리 작업이 진행 중입니다.')
    async with state['action_lock']:
      safe, evidence = await asyncio.to_thread(hud_updater.installation_ready)
      if not safe:
        return web.json_response({'ok': False, 'code': 'PARK_NOT_VERIFIED', 'error': evidence,
                                  'read_only': True}, status=409, headers={'Cache-Control': 'no-store'})
      if _hud_update_status().get('stage') in hud_updater.BLOCKING_STAGES:
        return web.json_response({'ok': False, 'code': 'HUD_UPDATE_BUSY',
                                  'error': 'HUD 업데이트 중에는 P단 AI 진단을 시작하지 않습니다.',
                                  'read_only': True}, status=409, headers={'Cache-Control': 'no-store'})
      result = await ssh_action(ssh_target, 'inference_readiness')
      if not result.get('ok') or not isinstance(result.get('inference_readiness'), dict):
        return web.json_response({'ok': False, 'code': 'READINESS_UNAVAILABLE',
                                  'error': str(result.get('error') or '젯슨의 AI 준비 진단 응답이 없습니다.')[:300],
                                  'read_only': True}, status=502, headers={'Cache-Control': 'no-store'})
      # Only the digest is returned. Do not load ONNX metadata on a parked
      # car without a Jetlink spec. Reject a model swapped during hashing.
      try:
        comma_sha, _ = await asyncio.to_thread(comma_model, identity_only=True)
      except ValueError:
        return web.json_response({'ok': False, 'code': 'COMMA_MODEL_CHANGED', 'read_only': True,
                                  'error': '조회 중 콤마 모델 파일이 변경되었습니다.'},
                                 status=409, headers={'Cache-Control': 'no-store'})
      safe_after, evidence_after = await asyncio.to_thread(hud_updater.installation_ready)
      if not safe_after:
        return web.json_response({'ok': False, 'code': 'PARK_STATE_CHANGED',
                                  'error': '검사 중 안전 정차 조건이 유지되지 않았습니다. ' + evidence_after,
                                  'read_only': True}, status=409, headers={'Cache-Control': 'no-store'})
      readiness = result['inference_readiness']
      jetson_sha = readiness.get('installed_sha256')
      return web.json_response({
        'ok': True, 'mode': 'parked_read_only', 'read_only': True,
        'parking_evidence': evidence_after, 'engine_build_performed': False,
        'vehicle_inference_verified': False, 'driving_activation_performed': False,
        'comma_sha256': comma_sha, 'jetson_sha256': jetson_sha,
        'model_sha_match': comma_sha == jetson_sha if comma_sha and jetson_sha else None,
        'inference_readiness': readiness,
        'note': 'P단 읽기 전용 진단만 실행했습니다. 엔진 빌드·GPU 합성 추론·HUD/차량 제어 변경 없음.',
      }, headers={'Cache-Control': 'no-store'})
  if action == 'status':
    selected = data.get('trial')
    if selected is not None and selected not in (*SELECTABLE_TRIALS, *N16_SHORT_TRIALS):
      raise web.HTTPBadRequest(text='알 수 없는 시험 이름')
    if selected in N16_SHORT_TRIALS:
      status = await ssh_action(ssh_target, 'n16_partition_parity_status')
      key = {'n16_precision_pair': 'offline_carrot_precision_pair', 'n16_precision_off': 'offline_carrot_precision_off',
             'n16_boundary_trace': 'offline_carrot_left_trace', 'n16_encoder_trace': 'offline_carrot_encoder_trace',
             'n16_conv_isolated': 'offline_managed_isolated_conv', 'n16_conv_mixed': 'offline_mixed_conv',
             'n16_layernorm': 'offline_layernorm'}[selected]
      receipt = status.get(key) or {}
      if selected == 'n16_layernorm':
        receipt = {**receipt, 'comparison': layernorm_summary(receipt)}
      if selected in ('n16_conv_isolated', 'n16_conv_mixed'):
        receipt = {**receipt, 'comparison': isolated_conv_summary(receipt)}
      if selected == 'n16_conv_isolated':
        encoder = status.get('offline_carrot_encoder_trace') or {}
        if (receipt.get('model_sha256') and receipt['model_sha256'] == encoder.get('model_sha256')
            and encoder.get('boundary_anchor_exact') is False):
          receipt['prior_trace_boundary_delta'] = encoder.get('plain_to_instrumented_gpu_boundary_errors')
        if not receipt.get('state'):
          receipt['prior_comparison'] = isolated_conv_summary(status.get('offline_isolated_conv') or {})
      if selected == 'n16_encoder_trace':
        isolated = status.get('offline_isolated_conv') or {}
        if receipt.get('model_sha256') and receipt['model_sha256'] == isolated.get('model_sha256'):
          receipt = {**receipt, 'prior_isolated_conv': isolated_conv_summary(isolated)}
      result = ({'ok': True, 'experiment': {**receipt, 'state': receipt.get('state') or 'not_run'}}
                if status.get('ok') else status)
    else:
      result = await ssh_action(ssh_target, 'engine_experiments')
  else:
    user = data.get('comma_user')
    trial = data.get('trial')
    identity = data.get('identity_file') or None
    if identity is not None:
      try:
        identity_path(identity)
      except ValueError:
        raise web.HTTPBadRequest(text='기존 개인키의 절대 경로만 지정하세요.') from None
    if trial is not None and trial not in (*SELECTABLE_TRIALS, *N16_SHORT_TRIALS):
      raise web.HTTPBadRequest(text='알 수 없는 시험 이름')
    if (action in ('start', 'ssh_key_enroll') and data.get('confirm') is not True) or not isinstance(user, str) or not re.fullmatch('[a-z_][a-z0-9_-]{0,31}', user):
      raise web.HTTPBadRequest(text='시험 확인과 콤마 SSH 계정이 필요합니다.')
    if state['action_lock'].locked():
      raise web.HTTPConflict(text='다른 젯슨 관리 작업이 진행 중입니다.')
    async with state['action_lock']:
      if action == 'ssh':
        result = await ssh_action(ssh_target, 'comma_ssh_preflight', True, user, comma_identity=identity)
        state['last_comma_ssh_preflight'] = result.get('ssh_preflight') or result
      elif action == 'ssh_key_preview':
        result = await ssh_action(ssh_target, 'comma_ssh_host_preview', True, user)
      elif action == 'ssh_key_enroll':
        fp = data.get('expected_fingerprint')
        if not isinstance(fp, str) or not re.fullmatch(r'SHA256:[A-Za-z0-9+/]{43}', fp):
          raise web.HTTPBadRequest(text='콤마4에서 직접 확인한 SHA256 호스트 공개키 지문을 입력하세요.')
        if not lte_share.offroad():
          result = {'ok': False, 'code': 'OFFROAD_REQUIRED', 'error': '완전 Offroad에서만 호스트키를 등록할 수 있습니다.'}
        elif _hud_update_status().get('stage') in hud_updater.BLOCKING_STAGES:
          result = {'ok': False, 'code': 'HUD_UPDATE_BUSY', 'error': 'HUD 업데이트 중에는 SSH 설정을 변경할 수 없습니다.'}
        else:
          result = await ssh_action(ssh_target, 'comma_ssh_host_enroll', True, user, fingerprint=fp)
      elif not lte_share.offroad():
        result = {'ok': False, 'error': 'IsOffroad=1 및 IsOnroad=0 확인이 필요합니다.'}
      elif (snapshot(state).get('native_link') or {}).get('model_active') is True:
        result = {'ok': False, 'error': '외부 모델이 활성 상태입니다.'}
      elif _hud_update_status().get('stage') in hud_updater.BLOCKING_STAGES:
        result = {'ok': False, 'error': '젯슨 업데이트 상태를 먼저 확인하세요.'}
      else:
        try:
          JETLINK_ENABLED.lstat()
          result = {'ok': False, 'error': '외부 AI가 활성화되어 있습니다.'}
        except FileNotFoundError:
          result = await ssh_action(ssh_target, 'start_engine_experiment', True, user, trial,
                                    **({'comma_identity': identity} if identity else {}))
        except OSError:
          result = {'ok': False, 'error': 'AI 비활성을 확인할 수 없습니다.'}
      if action == 'start':
        state['last_engine_experiment_start'] = {'ok': result.get('ok'), 'error': str(result.get('error') or '')[:400],
                                                 'action': action, 'trial': trial or 'all', 'ssh_preflight': result.get('ssh_preflight'),
                                                 'time': time.time()}
  return web.json_response(result, status=200 if result.get('ok') else 409, headers={'Cache-Control': 'no-store'})


async def api_jetson_lte_share(request):
  """Opt-in USB LTE sharing. A confirmed, Offroad-only management operation."""
  check_request(request)
  try:
    data = decode_json(await request.content.read(1025), 1024)
  except (ValueError, UnicodeError):
    raise web.HTTPBadRequest(text='invalid request') from None
  action = data.get('action')
  if action not in ('status', 'enable', 'disable', 'probe'):
    raise web.HTTPBadRequest(text='unsupported LTE sharing action')
  state = request.app['jetson_status_state']
  if state['action_lock'].locked():
    raise web.HTTPConflict(text='다른 젯슨 관리 작업이 진행 중입니다.')
  async with state['action_lock']:
    if action == 'status':
      try:
        info = await asyncio.to_thread(lte_share.status)
        return web.json_response({'ok': True, 'gateway': info}, headers={'Cache-Control': 'no-store'})
      except (lte_share.GatewayError, OSError) as error:
        return web.json_response({'ok': False, 'error': str(error)[:250]}, status=503)
    if data.get('confirm') is not True:
      raise web.HTTPBadRequest(text='explicit confirmation required')
    if _hud_update_status().get('stage') in hud_updater.BLOCKING_STAGES:
      raise web.HTTPConflict(text='HUD 업데이트 진행 중에는 네트워크를 변경할 수 없습니다.')
    # P + engine on is intentionally not accepted for gateway mutations.
    if not lte_share.offroad():
      raise web.HTTPConflict(text='시동을 끈 완전 Offroad 상태에서만 LTE 공유를 변경할 수 있습니다.')
    cmd = [sys.executable, '-m', 'openpilot.tools.jetson.lte_share', action]
    try:
      result = await asyncio.to_thread(
        subprocess.run, cmd, capture_output=True, text=True, timeout=90,
        env={**os.environ, 'PYTHONPATH': str(HELPER.parents[3]) +
             os.pathsep + os.environ.get('PYTHONPATH', '')})
    except (OSError, subprocess.TimeoutExpired) as error:
      return web.json_response({'ok': False, 'error': 'LTE 공유 명령 실패: ' + type(error).__name__},
                               status=503, headers={'Cache-Control': 'no-store'})
    if result.returncode:
      return web.json_response({'ok': False, 'error': (result.stderr or result.stdout)[-400:]},
                               status=409, headers={'Cache-Control': 'no-store'})
    if action == 'probe':
      try:
        measured = json.loads(result.stdout)
      except ValueError:
        return web.json_response({'ok': False, 'error': 'LTE 검증 결과 형식 오류'}, status=503)
      return web.json_response({'ok': True, 'probe': measured}, headers={'Cache-Control': 'no-store'})
    return web.json_response({'ok': True, 'message': result.stdout.strip()[:350]},
                             headers={'Cache-Control': 'no-store'})


async def _recheck_completed_update(state, ssh_target):
  # Only called after the existing safe clock poll succeeds. No service
  # restart, installation or inference activation; reuse the strict SSH helper.
  job = _hud_update_status()
  attempt = post_update_attempt(job, ssh_target, state.get('post_update_verification'), time.monotonic())
  if attempt is None or state['action_lock'].locked():
    return
  async with state['action_lock']:
    key = post_update_identity(job, ssh_target)
    if key != post_update_identity(_hud_update_status(), target()):
      return
    safe, _ = await asyncio.to_thread(hud_updater.installation_ready)
    if not safe or key != post_update_identity(_hud_update_status(), target()):
      return
    try:
      response = await ssh_action(ssh_target, 'status')
    except asyncio.CancelledError:
      raise
    except Exception:
      response = {'ok': False}
    if key == post_update_identity(_hud_update_status(), target()):
      state['post_update_verification'] = verify_post_update_remote(
        job, ssh_target, response, attempt=attempt, now=time.monotonic())


async def _jetson_clock_loop(app):
  """Correct a battery-less Jetson clock only while actual vehicle P/offroad holds.

  Retry after future Jetson power cycles without manual PowerShell. Never touch
  Comma's wall clock, vehicle Params, or a running protected HUD transaction.
  """
  await asyncio.sleep(5)
  state = app['jetson_status_state']
  while True:
    try:
      ssh_target = target()
      result = {'ok': False, 'status': 'ssh_not_configured', 'reason': '젯슨 SSH 대상 미설정'}
      if ssh_target:
        stage = _hud_update_status().get('stage')
        if stage not in hud_updater.BLOCKING_STAGES:
          result = await asyncio.to_thread(sync_jetson_clock, ssh_target,
                                           ready=hud_updater.installation_ready)
        else:
          result = {'ok': False, 'status': 'update_busy', 'reason': 'HUD 업데이트 상태 확인 대기'}
      state['clock_sync'] = clock_audit_result(result, state.get('clock_sync'), checked_mono=time.monotonic())
      if result.get('ok') is True:
        try:
          await _recheck_completed_update(state, ssh_target)
        except asyncio.CancelledError:
          raise
        except Exception:
          # Do not conflate a post-install read failure with clock correction.
          pass
    except asyncio.CancelledError:
      raise
    except Exception as error:
      state['clock_sync'] = clock_audit_result({'ok': False, 'status': 'loop_error', 'reason': type(error).__name__},
                                              state.get('clock_sync'), checked_mono=time.monotonic())
    await asyncio.sleep(clock_retry_interval(state.get('clock_sync')))


async def _start_clock_sync(app):
  app['jetson_status_state']['clock_sync_task'] = asyncio.create_task(_jetson_clock_loop(app))


async def _stop_clock_sync(app):
  task = app['jetson_status_state'].pop('clock_sync_task', None)
  if task is not None:
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
      await task


async def jetson_page(_request):
  options = ''.join(f'<option>{name}</option>' for name in SELECTABLE_TRIALS)
  return web.Response(text=PAGE.replace('<!-- engine-trials -->', options), content_type='text/html', headers={'Cache-Control': 'no-store'})


async def vehicle_lamp_settings(request):
  from openpilot.tools.jetson import lamp_settings
  if request.method == 'POST':
    check_request(request)
    try:
      lamp_settings.save(await request.json())
    except (TypeError, ValueError) as error:
      raise web.HTTPBadRequest(text=str(error)) from error
  return web.json_response(lamp_settings.read(), headers={'Cache-Control': 'no-store'})


async def jetson_guide(_request):
  return web.Response(text=GUIDE, content_type='text/html')


def register(app):
  app['jetson_status_state'] = {'channels': {}, 'transport': None, 'error': '', 'jetlink_probe': {},
                              'csrf': secrets.token_hex(32), 'action_lock': asyncio.Lock(),
                              'link_history': LinkHistory(), 'observer_report': None, 'observer_error': ''}
  app.on_startup.append(_start_receiver)
  app.on_startup.append(_start_observer)
  app.on_startup.append(_start_clock_sync)
  app.on_cleanup.append(_stop_clock_sync)
  app.on_cleanup.append(_stop_observer)
  app.on_cleanup.append(_stop_receiver)
  app.on_cleanup.append(_stop_ai_performance)
  app.router.add_get('/api/jetson/status', api_jetson_status)
  app.router.add_get('/api/jetson/ai-performance', api_jetson_ai_performance)
  app.router.add_get('/api/jetson/diagnostics', api_jetson_diagnostics)
  app.router.add_get('/api/jetson/history', api_jetson_history)
  app.router.add_post('/api/jetson/diagnostics/bundle', api_jetson_bundle)
  app.router.add_post('/api/jetson/action', api_jetson_action)
  app.router.add_get('/api/jetson/hud-update/status', api_hud_update_status)
  app.router.add_post('/api/jetson/hud-update/check', api_hud_update_check)
  app.router.add_post('/api/jetson/hud-update/start', api_hud_update_start)
  app.router.add_post('/api/jetson/lte-share', api_jetson_lte_share)
  app.router.add_post('/api/jetson/engine-experiment', api_engine_experiment)
  app.router.add_get('/jetson', jetson_page)
  app.router.add_get('/api/jetson/vehicle-lamps', vehicle_lamp_settings)
  app.router.add_post('/api/jetson/vehicle-lamps', vehicle_lamp_settings)
  app.router.add_get('/jetson/install', jetson_guide)
