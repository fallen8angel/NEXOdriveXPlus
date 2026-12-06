"""Optional companion telemetry, independent of native cereal/Params/model imports."""
import ipaddress
import math
from pathlib import Path
import time

from openpilot.tools.jetson.jetlink_ai_indicator import inference_active
from openpilot.tools.jetson.state import decode_json, finite, public_telemetry, public_text, public_memory
from openpilot.common.stability import memory_observer, usb_power_observation
from openpilot.common.jetson_status import native_presentation

DISPLAY_STATUS = Path('/dev/shm/nexo-jetson/status.json')
NCM_DISPLAY_STATUS = Path('/dev/shm/nexo-jetson/ncm-display.json')
LINK_STATUS = (Path('/dev/shm/nexo-jetlink.json'), Path('/dev/shm/carrot-jetlink.json'))
MODEL_STATUS = (Path('/dev/shm/nexo-jetlink-model.json'), Path('/dev/shm/carrot-jetlink-model.json'))
UDC_ROOT = Path('/sys/class/udc')


def read_record(path):
  try:
    with Path(path).open('rb') as source:
      return decode_json(source.read(65537), 65536)
  except (OSError, ValueError, TypeError, RecursionError):
    return {}


def age(value, now):
  if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0 <= now - value:
    return now - value
  return None


def fresh(value, now, seconds=3):
  delta = age(value.get('updated'), now)
  return delta is not None and delta < seconds


def address(value):
  if not isinstance(value, str):
    return ''
  try:
    parsed = ipaddress.ip_address(value)
    return str(parsed) if not (parsed.is_loopback or parsed.is_unspecified or parsed.is_multicast or parsed.is_link_local) else ''
  except (ValueError, TypeError):
    return ''


def usb_status(root=None):
  result = {'connected': None, 'usb3': None, 'speed': '확인 불가'}
  for controller in (root or UDC_ROOT).glob('*'):
    try:
      configured = (controller / 'state').read_text().strip() == 'configured'
      if not configured:
        if result['connected'] is None:
          result['connected'] = False
        continue
      speed = (controller / 'current_speed').read_text().strip()
      result.update(connected=True, speed=speed, usb3=speed in ('super-speed', 'super-speed-plus', 'super speed', 'super speed plus'))
      return result
    except OSError:
      pass
  return result


def reported(values):
  if any(v is True for v in values):
    return True
  return False if any(v is False for v in values) else None


def snapshot(state, now=None):
  now = time.monotonic() if now is None else now
  candidates = []
  last_receive = []
  for channel, entry in state.get('channels', {}).items():
    delta = age(entry.get('received_mono'), now)
    if delta is not None:
      last_receive.append(delta)
    if delta is not None and delta < 5:
      packet = entry['packet']
      alive = packet.get('usb_connected') is True if channel == 'usb' else True
      if alive:
        candidates.append((channel, packet, entry.get('source_ip', ''), delta))
  display = read_record(DISPLAY_STATUS)
  if fresh(display, now) and display.get('usb_connected') is True:
    candidates.append(('usb', display, '', age(display['updated'], now)))
  ncm_display = read_record(NCM_DISPLAY_STATUS)
  if fresh(ncm_display, now, 1) and ncm_display.get('state') == 'connected':
    reply_age = age(ncm_display.get('last_peer_rx_mono'), now)
    peer = ncm_display.get('peer') if isinstance(ncm_display.get('peer'), dict) else {}
    if ncm_display.get('state_health') == 'delayed_unconfirmed':
      peer = {}  # Never promote an old panel report while waiting for a late reply.
    rx, capture = peer.get('camera_rx_age_s'), peer.get('camera_capture_age_s')
    camera = {}
    if reply_age is not None and reply_age < 2 and finite(rx) and finite(capture) and min(rx, capture) >= 0:
      rtt = ncm_display.get('state_rtt_ms')
      if finite(rtt) and rtt >= 0:
        camera['camera_rx_age_s'] = max(rx, capture) + rtt / 1000 + max(0., reply_age - age(ncm_display['updated'], now))
    diagnostics = peer.get('hud_diagnostics')
    service = diagnostics.get('service') if isinstance(diagnostics, dict) else None
    hud_service = (service.get('ActiveState') if isinstance(service, dict) and service.get('available')
                   and reply_age is not None and reply_age < 2 else None)
    candidates.append(('usb', {'usb_connected': True, 'comma_connected': True, 'hud_service_state': hud_service, **camera,
                               'protocol': 'nexo-ncm-display-v1', 'host_telemetry': peer,
                               'ip': '192.168.100.250', 'model_ready': False, 'model_active': False,
                               **{k: ncm_display[k] for k in ('last_hud_tx_mono', 'last_navi_tx_mono', 'hud_bytes', 'hud_send_ms',
                                                             'hud_enabled', 'display_error', 'capability_negotiated',
                                                             'camera_frame_mono', 'last_camera_tx_mono', 'preview_source')
                                  if k in ncm_display}}, '', age(ncm_display['updated'], now)))
  display_hello = (fresh(ncm_display, now, 1) and ncm_display.get('state') == 'connected' and
                   ncm_display.get('hello_complete') is True and
                   (reply_age := age(ncm_display.get('last_peer_rx_mono'), now)) is not None and reply_age < 2)
  link = next((v for p in LINK_STATUS if fresh(v := read_record(p), now)), {})
  model = next((v for p in MODEL_STATUS if fresh(v := read_record(p), now)), {})
  presentation = native_presentation(link, model, now)
  evidence = [age(link.get(key), now) for key in ('telemetry_updated', 'last_infer_monotonic')]
  link_live = link.get('state') == 'ready' and any(delta is not None and delta < 3 for delta in evidence)
  if link_live:
    telemetry = link.get('telemetry') or link.get('peer') or {}
    infer_age = age(link.get('last_infer_monotonic'), now)
    candidates.append(('usb', {'usb_connected': True, 'comma_connected': True,
                               'protocol': 'carrot-v2', 'host_telemetry': telemetry,
                               **{k: link[k] for k in ('last_hud_tx_mono', 'last_navi_tx_mono', 'hud_bytes', 'hud_send_ms',
                                                       'last_camera_tx_mono', 'camera_requests_completed',
                                                       'hud_enabled', 'display_error', 'capability_negotiated') if k in link},
                               'model_ready': model.get('ready'),
                               'model_active': model.get('active') is True and infer_age is not None and infer_age < 3,
                               'inference_age_s': infer_age}, '', age(link['updated'], now)))
  connected = bool(candidates)
  combined = {}
  ip = ''
  for _, packet, source, _ in candidates:
    combined.update(packet)
    ip = address(source) or address(packet.get('ip')) or ip
  telemetry = combined.get('host_telemetry')
  if not isinstance(telemetry, dict):
    telemetry = {}
  # Carrot HELLO wraps telemetry; STATE carries it at the top level.
  telemetry = telemetry.get('telemetry', telemetry)
  if not isinstance(telemetry, dict):
    telemetry = {}
  health = telemetry.get('carrot_health')
  if not isinstance(health, dict):
    health = {}
  health_age = age(link.get('telemetry_updated'), now) if link_live else (candidates[-1][3] if candidates else None)
  remote_age = health.get('age_s')
  health_fresh = (isinstance(remote_age, (int, float)) and not isinstance(remote_age, bool) and math.isfinite(remote_age)
                  and health_age is not None and 0 <= remote_age + health_age < 3)
  if health_fresh:
    addresses = health.get('addresses')
    for entry in (addresses[:8] if isinstance(addresses, list) else []):
      if isinstance(entry, dict):
        ip = address(entry.get('address')) or ip
  error = public_text(link.get('error') or model.get('error') or combined.get('last_error')
                      or (display.get('last_error') if fresh(display, now) else ''), 300)
  if health_fresh and health.get('severity') == 'error':
    error = public_text(health.get('reason') or 'Jetson host health error', 300)
  state_name = '오류' if error and (connected or link) else '정상' if connected else '연결 중' if link.get('state') in (
    'connecting', 'loading', 'retrying', 'waiting_model_contract') else '미연결'
  if presentation:
    state_name = '오류' if error or presentation[1] == 'error' else '연결 중' if presentation[1] == 'loading' else state_name
  usb = usb_status()
  remote_usb = next((p for c, p, _, _ in candidates if c == 'ssh'), {})
  if isinstance(remote_usb.get('usb3'), bool) and usb['usb3'] is None:
    usb.update(usb3=remote_usb['usb3'], speed=remote_usb.get('usb_speed', '확인 불가'))
  elif not any(c == 'usb' for c, _, _, _ in candidates):
    usb.update(usb3=None, speed='미연결')
  frames = []
  for _, packet, _, _ in candidates:
    frames.append(packet.get('camera_frame_seen', packet.get('frame_seen')))
  frame_recent = reported(frames)
  active = reported([p.get('model_active', p.get('yolo_recent')) for _, p, _, _ in candidates])
  comma_states = [True if c == 'usb' else p.get('comma_connected', p.get('comma_tcp')) for c, p, _, _ in candidates]
  comma_connected = reported(comma_states)
  combined.update(ip=ip, comma_connected=comma_connected,
                  usb_connected=any(c == 'usb' or p.get('usb_connected') is True for c, p, _, _ in candidates),
                  usb3=usb['usb3'], usb_speed=usb['speed'],
                  camera_frame_seen=frame_recent, model_active=active,
                  model_ready=reported([p.get('model_ready', p.get('ready')) for _, p, _, _ in candidates]),
                  service_active=reported([p.get('service_active') for _, p, _, _ in candidates]),
                  last_error=error, state=state_name)
  details = pipeline_details(candidates, combined, link, health if health_fresh else {}, usb, now,
                             inference_recent=inference_active(model, link, now))
  if presentation and presentation[1] in ('loading', 'error'):
    stages = {stage['id']: stage for stage in details['stages']}
    stages['jetlink'].update(state='ERROR' if error or presentation[1] == 'error' else 'WAITING',
                             detail=error or presentation[0])
    if link.get('usb_checked'):
      stages['usb'].update(state='OK', detail='USB 연결 확인 · Jetlink 통신 준비')
    if presentation[1] == 'error' and link.get('stage') in ('transport', 'model'):
      stages['usb' if link['stage'] == 'transport' else 'inference'].update(state='ERROR', detail=error or presentation[0])
  details['stability'] = {
    'comma_memory': memory_observer.sample(now),
    'jetson_memory': public_memory(telemetry.get('nexo_memory') or combined.get('nexo_memory')),
    'hud_recovery': public_telemetry({'nexo_hud_recovery': telemetry.get('nexo_hud_recovery')}).get('nexo_hud_recovery', {}),
    'video_reconnects': combined.get('video_reconnects') if finite(combined.get('video_reconnects')) else None,
    'video_last_error': public_text(combined.get('video_last_error')),
    'yolo_service': {k: public_text(v, 64) for k, v in combined.get('yolo_service', {}).items()
                    if k in ('NRestarts', 'Result', 'ExecMainStatus')} if isinstance(combined.get('yolo_service'), dict) else {},
    'usb_power': usb_power_observation(),
  }
  combined['host_telemetry'] = public_telemetry(combined.get('host_telemetry'))
  # Never retain old TRUE values/IP when every independent lease expires.
  if not connected:
    combined = {'state': state_name, 'last_error': error, 'usb_speed': usb['speed'], 'usb3': usb['usb3']}
  deltas = [c[3] for c in candidates] or last_receive
  # A live local sender is not proof of a fresh Jetson STATE reply.
  state_health = 'unavailable'
  if fresh(ncm_display, now, 1) and ncm_display.get('state') == 'connected':
    state_health = ncm_display.get('state_health')
    if state_health not in ('fresh', 'reply_unconfirmed', 'delayed_unconfirmed'):
      state_health = 'unconfirmed'
  elif fresh(ncm_display, now, 1) and ncm_display.get('state') == 'retrying':
    state_health = 'reconnecting'
  details['hud_state_health'] = state_health
  details['hud_state_reply_age_s'] = age(ncm_display.get('last_peer_rx_mono'), now) if state_health not in ('unavailable', 'reconnecting') else None
  details['hud_state_receipt_confirmed'] = state_health == 'fresh' and ncm_display.get('hud_rx_confirmed') is True
  return {'connected': connected, 'display_hello_verified': display_hello, 'state': state_name, 'status': combined, **details,
          'age_ms': int(min(deltas) * 1000) if deltas else None,
          'native_link': {'state': link.get('state', 'unavailable'), 'model': link.get('model', ''),
                          'stage': link.get('stage', ''), 'label': presentation[0] if presentation else '',
                          'severity': 'error' if error and presentation else presentation[1] if presentation else '',
                          'wait_reason': public_text(link.get('wait_reason'), 300),
                          'usb_checked': link.get('usb_checked') is True, 'interface': public_text(link.get('interface'), 32),
                          'transport': link.get('transport') if link.get('transport') in ('usb', 'ncm-tcp') else 'unknown',
                          'model_ready': model.get('ready'), 'model_active': model.get('active')},
          'diagnosis': error or (presentation[0] if presentation else '') or combined.get('diagnosis')
                       or ('상태 수신 중' if connected else '최근 상태 신호 없음')}


def pipeline_details(candidates, status, link, health, usb, now, *, inference_recent=False):
  """Observation only: TX, peer health and inference never authorize controls."""
  live = bool(candidates)
  local = [packet for channel, packet, _, _ in candidates if channel == 'usb']

  def local_age(key):
    values = [delta for packet in local if (delta := age(packet.get(key), now)) is not None]
    return min(values) if values else None

  def remote_age(key):
    values = [packet[key] + delta for _, packet, _, delta in candidates
              if finite(packet.get(key)) and packet[key] >= 0]
    return min(values) if values else None

  heartbeat = local_age('last_receive_monotonic')
  if heartbeat is None and live:
    values = [delta for delta in (age(link.get('telemetry_updated'), now), age(link.get('last_infer_monotonic'), now)) if delta is not None]
    heartbeat = min(values) if values else min(candidate[3] for candidate in candidates)
  recent = {'heartbeat_age_s': heartbeat, 'hud_tx_age_s': local_age('last_hud_tx_mono'),
            'camera_tx_age_s': local_age('last_camera_tx_mono'), 'camera_frame_age_s': local_age('camera_frame_mono'),
            'inference_age_s': remote_age('inference_age_s'), 'camera_rx_age_s': remote_age('camera_rx_age_s')}
  if link.get('state') == 'ready' and local:
    recent['inference_age_s'] = age(link.get('last_infer_monotonic'), now)
  if recent['inference_age_s'] is None:
    recent['inference_age_s'] = remote_age('yolo_age_ms')
    if recent['inference_age_s'] is not None:
      # yolo_age_ms is in milliseconds; each channel's receive delta is seconds.
      recent['inference_age_s'] = min(packet['yolo_age_ms'] / 1000 + delta for _, packet, _, delta in candidates
                                     if finite(packet.get('yolo_age_ms')) and packet['yolo_age_ms'] >= 0)
  hud_tx = recent['hud_tx_age_s'] is not None and recent['hud_tx_age_s'] < .5
  camera_tx = (recent['camera_tx_age_s'] is not None and recent['camera_tx_age_s'] < .5
               and recent['camera_frame_age_s'] is not None and recent['camera_frame_age_s'] < .5)
  native_images = (link.get('state') == 'ready' and type(link.get('camera_requests_completed')) is int
                   and link['camera_requests_completed'] > 0 and recent['inference_age_s'] is not None
                   and recent['inference_age_s'] < .5 and recent['camera_tx_age_s'] is not None
                   and recent['camera_tx_age_s'] < .5)
  camera_tx |= native_images
  camera_rx = recent['camera_rx_age_s'] is not None and recent['camera_rx_age_s'] < .5
  session = any(p.get('session_connected') is True or p.get('usb_connected') is True for p in local)
  negotiation = any(p.get('capability_negotiated') is True for p in local) or link.get('state') == 'ready' and session
  # Input transmission / receipt does NOT prove renderer output. Use the
  # freshest reported software panel status; preserve False and unknown.
  hud_output = None
  hud_pipeline = {}
  for _, packet, _, delta in sorted(candidates, key=lambda entry: entry[3]):
    if delta >= 2:
      continue
    host = packet.get('host_telemetry')
    host = host if isinstance(host, dict) else {}
    telemetry = public_telemetry(host)
    telemetry = telemetry.get('telemetry', telemetry)
    panel = telemetry.get('carrot_hud_connected')
    if type(panel) is not bool:
      panel = packet.get('hud_connected')
    if type(panel) is not bool:
      continue
    hud_output = panel
    raw_pipeline = host.get('hud_pipeline')
    if isinstance(raw_pipeline, dict):
      pid = raw_pipeline.get('renderer_pid')
      panel_age = raw_pipeline.get('last_panel_send_age_s')
      hud_pipeline = {
        'renderer_pid': pid if type(pid) is int and pid > 0 else None,
        'renderer_running': raw_pipeline.get('renderer_running') if type(raw_pipeline.get('renderer_running')) is bool else None,
        'renderer_stage': public_text(raw_pipeline.get('renderer_stage'), 64),
        'last_panel_send_age_s': panel_age if finite(panel_age) and 0 <= panel_age < 2 else None,
        'panel_write_recent': raw_pipeline.get('panel_write_recent') is True,
        'physical_hud_verified': False,
      }
      diagnostics = host.get('hud_diagnostics')
      diagnostics = diagnostics if isinstance(diagnostics, dict) else {}
      recovery = diagnostics.get('recovery') if isinstance(diagnostics.get('recovery'), dict) else {}
      service = diagnostics.get('service') if isinstance(diagnostics.get('service'), dict) else {}
      hud_pipeline['renderer_fault'] = (public_text(recovery.get('last_error'), 128) or 'renderer_service_failed') if (
        recovery.get('blocked') is True or service.get('ActiveState') == 'failed'
        or service.get('Result') == 'dependency' or recovery.get('state') in ('failed', 'blocked')) else ''
      for key in ('render_ms', 'panel_send_ms', 'encoder_wait_ms'):
        timing = raw_pipeline.get(key)
        hud_pipeline[key] = timing if (finite(timing) and 0 <= timing < 10000
                                      and hud_pipeline['last_panel_send_age_s'] is not None) else None
    break
  display_error = public_text(status.get('display_error'))
  hud_fault = display_error or ('Jetson HUD 패널 전송 중단 보고 · NCM 데이터 송신은 정상'
                                if hud_tx and hud_output is False and status.get('hud_enabled') is not False else '')

  def stage(key, label, ok, detail='', fault=''):
    state = 'ERROR' if fault else 'OK' if ok else 'WAITING' if live else 'DISCONNECTED'
    return {'id': key, 'label': label, 'state': state, 'detail': fault or detail}

  stages = [stage('jetson', 'Jetson', live),
            stage('usb', 'USB', status.get('usb_connected') is True or live and usb['connected'] is True, usb['speed']),
            stage('jetlink', 'Jetlink', session, 'capability 협상 완료' if negotiation else 'legacy 경로 또는 협상 확인 대기',
                  status.get('last_error') if not session else ''),
            stage('camera', 'Camera', camera_tx or camera_rx or status.get('camera_frame_seen') is True,
                  '모델 입력 TX/응답 확인 · 캡처 시각 별도' if native_images else
                  'TX 완료' if camera_tx else 'RX 관측' if camera_rx else '최근 영상 확인 대기'),
            stage('inference', 'Inference', inference_recent,
                  '최근 추론 응답 확인' if inference_recent
                  else '엔진 준비 · 추론 대기' if status.get('model_ready') is True else '비활성 또는 추론 응답 미확인'),
            stage('hud', 'HUD', hud_tx and hud_output is True,
                  'NCM TX 및 Jetson 패널 전송 보고 · 실제 화면은 별도 확인' if hud_tx and hud_output is True else
                  'NCM TX 정상 · 패널 출력 보고 미확인' if hud_tx else
                  'Jetson 패널 보고만 확인 · NCM TX 확인 필요' if hud_output is True else
                  'HUD 데이터 또는 화면 출력 보고 대기', hud_fault)]
  temperature = health.get('temp_c')
  if temperature is None:
    temperature = next((packet.get('temperature_c') for _, packet, _, delta in sorted(candidates, key=lambda c: c[3])
                        if delta < 3 and finite(packet.get('temperature_c'))), None)
  temperature = temperature if finite(temperature) and -40 <= temperature <= 150 else None
  info = {'temperature_c': temperature, 'thermal': public_text(health.get('severity')) or 'unknown',
          'storage': public_text(health.get('storage_mode')) or 'unknown',
          'version': public_text(status.get('jetson_version'), 128) or 'unknown',
          'interfaces': [{'interface': public_text(item.get('interface'), 32), 'address': address(item.get('address'))}
                         for item in health.get('addresses', [])[:8] if isinstance(item, dict)],
          'transport': 'USB' if any(c == 'usb' for c, _, _, _ in candidates) else 'Wi-Fi' if any(c == 'wifi' for c, _, _, _ in candidates)
          else 'SSH' if live else 'unknown'}
  preview = {k: v for k, v in status.get('preview_metrics', {}).items() if k in (
    'fps', 'cpu_percent', 'preview_latency_ms', 'frames', 'errors', 'target_fps') and finite(v)} if isinstance(status.get('preview_metrics'), dict) else {}
  for key in ('hud_bytes', 'hud_send_ms', 'camera_tx_latency_ms'):
    if finite(status.get(key)):
      preview[key] = status[key]
  return {'stages': stages, 'health': info, 'recent': recent, 'preview': preview,
          'hud_output_reported': hud_output, 'hud_pipeline': hud_pipeline,
          'preview_source': public_text(status.get('preview_source'), 64), 'hud_service_state': public_text(status.get('hud_service_state'), 32),
          'camera_rx_recent': camera_rx, 'capability_negotiated': bool(negotiation), 'camera_tx_recent': camera_tx, 'hud_tx_recent': hud_tx}


def apply_hud_operating_context(result, local):
  """Observation only: a stopped renderer offroad is not proof of a fault or a screen."""
  pipeline = result.get('hud_pipeline') or {}
  fully_offroad = local.get('offroad') is True and local.get('onroad') is False
  stopped = pipeline.get('renderer_running') is False and pipeline.get('renderer_stage') == 'stopped'
  camera_idle = not result.get('camera_tx_recent') and not result.get('camera_rx_recent')
  explicit_fault = (result.get('status') or {}).get('display_error') or pipeline.get('renderer_fault')
  waiting = fully_offroad and result.get('connected') is True and stopped and camera_idle and not explicit_fault
  result['hud_operating_context'] = {
    'fully_offroad': fully_offroad, 'offroad_waiting': waiting,
    'renderer_stopped_reported': stopped, 'stop_intent_verified': False, 'physical_hud_verified': False,
    'transport_live': result.get('hud_tx_recent') is True, 'panel_output_reported': result.get('hud_output_reported'),
  }
  if waiting:
    for stage in result.get('stages', []):
      if stage.get('id') == 'hud' and stage.get('detail') == 'Jetson HUD 패널 전송 중단 보고 · NCM 데이터 송신은 정상':
        stage.update(state='WAITING', detail='Offroad · 영상 없음 · 렌더러 정지 보고 · 정지 사유와 실제 화면은 별도 확인')


def diagnostic_summary(value):
  labels = {'jetson': 'JETSON', 'usb': 'JETSON USB', 'jetlink': 'JETLINK', 'camera': 'CAMERA', 'inference': 'INFERENCE', 'hud': 'HUD DATA'}
  lines = [f"{labels[stage['id']]}: {stage['state']}" + (f" ({public_text(stage['detail'])})" if stage.get('detail') else '')
           for stage in value['stages']]
  lines += [f"CAMERA RX: {'OK' if value.get('camera_rx_recent') else 'UNCONFIRMED'}",
            f"CAMERA TX: {'OK' if value['camera_tx_recent'] else 'WAITING' if value['connected'] else 'DISCONNECTED'}",
            f"HUD TX: {'OK' if value['hud_tx_recent'] else 'WAITING' if value['connected'] else 'DISCONNECTED'}",
            'HUD PANEL REPORT: ' + ('YES (Jetson software only)' if value.get('hud_output_reported') is True
                                   else 'NO (Jetson software)' if value.get('hud_output_reported') is False
                                   else 'UNKNOWN') +
            ' | physical screen unverified']
  mode = value.get('native_link', {}).get('transport', 'unknown')
  lines.append('JETLINK TRANSPORT: ' + {'usb': 'USB bulk', 'ncm-tcp': 'USB-NCM/TCP (existing g1)'}.get(mode, 'unknown'))
  evidence = value.get('connection_evidence') or {}
  if evidence:
    lines.append(f"USB EVIDENCE: {evidence.get('level', 'UNKNOWN')} | "
                 f"g1_carrier={evidence.get('g1_ncm_carrier')} | "
                 f"ncm_route={evidence.get('ncm_route_and_carrier_ready')} | "
                 f"HELLO={evidence.get('ncm_hello_verified')} | "
                 f"observer_fresh={evidence.get('observer_fresh')}")
    lines.append("※ USB carrier/route는 Jetson 앱·TensorRT 추론·실제 HUD 출력을 증명하지 않습니다.")
  for key, label in (('heartbeat_age_s', 'HEARTBEAT AGE'), ('camera_frame_age_s', 'CAMERA FRAME AGE'), ('inference_age_s', 'INFERENCE AGE')):
    delta = value['recent'][key]
    lines.append(f'{label}: {delta:.2f}s' if delta is not None else f'{label}: unknown')
  health = value['health']
  temp = health['temperature_c']
  lines += [f'JETSON TEMP: {temp:.1f}C' if temp is not None else 'JETSON TEMP: unknown',
            f"THERMAL: {health['thermal']} | STORAGE: {health['storage']}",
            f"JETSON IP: {value['status'].get('ip') or 'unknown'} | LINK: {health['transport']}",
            f"JETSON VERSION: {health['version']}", f"LAST ERROR: {public_text(value['status'].get('last_error')) or 'none'}"]
  stability = value.get('stability', {})
  for key, label in (('comma_memory', 'COMMA MEMORY'), ('jetson_memory', 'JETSON MEMORY')):
    memory = stability.get(key, {})
    if memory.get('available') and finite(memory.get('used_bytes')):
      lines.append(f"{label}: used={memory['used_bytes'] / 1048576:.1f} MiB | " +
                   f"growth={memory.get('growth_bytes', 0) / 1048576:+.1f} MiB / {memory.get('window_s', 0):.0f}s")
      for process in memory.get('processes', []):
        lines.append(f"  {process.get('role')} pid={process.get('pid')} RSS={process.get('rss_bytes', 0) / 1048576:.1f} MiB")
    else:
      lines.append(f'{label}: unknown')
  lines.append(f"HUD RECOVERY: {stability.get('hud_recovery', {})}")
  lines.append(f"YOLO SERVICE: {stability.get('yolo_service', {})}")
  lines.append(f"USB POWER: {stability.get('usb_power', {})} | no settings changed")
  return '\n'.join(lines)
