"""iPad terminal sampler. Optional parked status and verified Bulk challenge. No installation."""
import argparse
import collections
import http.client
import json
import math
import os
from pathlib import Path
import re
import time

BOOT_COMMIT = '765111b2c6bf4afdc96316a1d53b4f8c06abe7f8'
BOOT_SCRIPT_SHA = '93bed21683ba50babbd4eca7faceeac4d1256afa4ff910e1b2a4a73fa641fb66'
USB = Path('/sys/class/net/usb0')
G1 = Path('/sys/kernel/config/usb_gadget/g1')
STATUS = Path('/dev/shm/nexo-jetson/ncm-display.json')
GENERATOR = Path('/usr/lib/systemd/system-generators/nexo-fe-boot')


def read(path):
  try:
    return path.read_text().strip()
  except (OSError, UnicodeError):
    return None


def listeners():
  found = set()
  for name in ('tcp', 'tcp6'):
    for line in (read(Path('/proc/net') / name) or '').splitlines()[1:]:
      fields = line.split()
      if len(fields) >= 10 and fields[1].endswith(':1B58') and fields[3] == '0A' and fields[9] != '0':
        found.add(fields[9])
  return found


def usb():
  return tuple(read(USB / name) for name in ('ifindex', 'carrier', 'carrier_changes'))


def bulk():
  name = read(G1 / 'UDC')
  controller = Path('/sys/class/udc') / name if name and '/' not in name and name not in ('.', '..') else None
  state = read(controller / 'state') if controller else None
  speed = read(controller / 'current_speed') if controller else None
  print('UDC 상태와 속도', state, speed)
  try:
    functions = sorted(p.name for p in (G1 / 'functions').iterdir())
    print('g1 기능', ', '.join(functions))
    linked = []
    for config in (G1 / 'configs').iterdir():
      if not config.is_dir():
        continue
      links = {p.resolve(strict=True) for p in config.iterdir() if p.is_symlink()}
      if all((G1 / 'functions' / n).resolve() in links for n in ('ncm.0', 'ffs.adb', 'ffs.nexo-ai')):
        linked.append(config.name)
    if not linked and name:
      print('부팅 전 구성 필요 · 현재 g1에 NCM·ADB·AI 동시 연결이 없습니다.')
    else:
      print('세 기능이 함께 연결된 구성', linked or '미확인')
  except (OSError, RuntimeError):
    print('g1 구성 조회 불가')
  print('콤마 부팅 생성기 파일', GENERATOR.is_file() and not GENERATOR.is_symlink() and os.access(GENERATOR, os.X_OK),
        'AI ep0', Path('/dev/ffs-nexo-ai/ep0').exists(), '매핑 파일', Path('/run/nexo-fe-parked/mapped.json').is_file())
  print('첫 30초 동안은 Jetson 등록·Bulk 왕복·GPU 추론·실제 패널 표시를 판정하지 않습니다.')


def cpu():
  try:
    with open('/proc/stat') as stream:
      ticks = list(map(int, stream.readline().split()[1:9]))
    return sum(ticks), sum(ticks[3:5])
  except (OSError, ValueError):
    return None


def busy(before, after):
  if before and after and before[0] < after[0]:
    total, idle = after[0] - before[0], after[1] - before[1]
    if 0 <= idle <= total:
      return round(100 * (1 - idle / total), 1)
  return None


def number(value):
  return type(value) in (int, float) and math.isfinite(value) and value >= 0


def status():
  try:
    with STATUS.open('rb') as stream:
      value = json.loads(stream.read(512 * 1024))
    if isinstance(value, dict):
      return value
  except (OSError, ValueError, RecursionError):
    pass
  return {}


def as_dict(value):
  return value if isinstance(value, dict) else {}


def analyze(samples):
  states, counters, previous, peaks = collections.Counter(), {}, {}, {}
  missing = resets = 0
  first = last = None
  pid = renderer = connection = None
  for seconds, now, load, value in samples:
    updated = value.get('updated')
    if not number(updated) or not 0 <= now - updated <= 1.:
      missing += 1
      continue
    state = value.get('state')
    states[state if state in ('connected', 'retrying', 'waiting_usb_ncm', 'disabled') else '기타'] += 1
    peer = as_dict(value.get('peer'))
    pipeline = as_dict(peer.get('hud_pipeline'))
    trace = as_dict(pipeline.get('trace'))
    if pid != value.get('pid'):
      resets += int(pid is not None)
      pid = value.get('pid')
      previous.clear()
      renderer = first = last = None
    if state == 'connected' and value.get('connection_id') is not None and value['connection_id'] != connection:
      resets += int(connection is not None)
      connection = value['connection_id']
    if number(pipeline.get('renderer_pid')) and renderer != pipeline['renderer_pid']:
      resets += int(renderer is not None)
      renderer = pipeline['renderer_pid']
      first = last = None
      for key in ('패널 지연', '인코더 만료', '인코더 생략'):
        previous.pop(key, None)
    fields = {'연결 이상': value.get('connection_anomalies'), '복구': value.get('transport_recoveries'),
              '패널 지연': trace.get('panel_gap_count'), '인코더 만료': trace.get('encoder_expired_count'),
              '인코더 생략': pipeline.get('encoder_queue_skips')}
    for key, count in fields.items():
      if type(count) is int and count >= 0:
        if key in previous:
          if count < previous[key]:
            resets += 1
          else:
            counters[key] = counters.get(key, 0) + count - previous[key]
        previous[key] = count
    last_value = value
    if state != 'connected':
      continue
    for key, metric in (('상태 왕복', value.get('state_rtt_ms')), ('전송', value.get('hud_send_ms')),
                        ('인코더 대기', pipeline.get('encoder_wait_ms')), ('렌더링', pipeline.get('render_ms')),
                        ('패널 쓰기', pipeline.get('panel_send_ms')), ('수신 간격', peer.get('hud_rx_gap_s'))):
      if number(metric):
        ms = metric * (1000 if key == '수신 간격' else 1)
        if key not in peaks or peaks[key][0] < ms:
          peaks[key] = (round(ms, 2), seconds, load)
    record = tuple(trace.get(k) for k in ('last_write_mono', 'completed_writes', 'vehicle_writes'))
    if renderer and pipeline.get('renderer_running') is True and all(map(number, record)):
      if last and any(b < a for a, b in zip(last, record, strict=True)):
        resets += 1
      first, last = first or record, record
  print('상태 표본', dict(states), '누락·오래된 표본', missing, '재시작·카운터 초기화', resets)
  if not states:
    return
  print('마지막 유효 표본의 HUD 수신 확인', last_value.get('hud_rx_confirmed'),
        '표시 전용', as_dict(last_value.get('peer')).get('display_only'), '이 연결의 AI 활성화', last_value.get('inference_enabled'))
  print('관측된 누적값 증가분', counters or '미확인')
  error = as_dict(last_value.get('last_transport_error'))
  wire = as_dict(error.get('wire_send'))
  if error:
    print('저장된 마지막 오류 · 이번 표본 이전일 수 있습니다.', str(error.get('error_type'))[:50],
          '전송·미전송 바이트', wire.get('bytes_written'), wire.get('pending_bytes'))
  for key, (ms, seconds, load) in peaks.items():
    usage = f'{load}%' if load is not None else '미확인'
    print(f'{key} 최대 {ms} ms · 관측 +{seconds}초 · 해당 구간 콤마 CPU {usage}')
  if not resets and not missing and set(states) == {'connected'} and first and last[0] > first[0] and last[1] > first[1]:
    elapsed = last[0] - first[0]
    print('패널 쓰기 완료', round((last[1]-first[1])/elapsed, 2), '회/초 · 차량 화면',
          round((last[2]-first[2])/elapsed, 2), '회/초')
  else:
    print('패널 쓰기 속도 미확인 · 연속된 신규 카운터가 필요합니다.')


def ai_flags():
  values = []
  for name in ('IsOffroad', 'IsOnroad'):
    value = read(Path('/data/params/d') / name)
    values.append(value if value in ('0', '1') else '미확인')
  try:
    Path('/data/nexo_jetlink_enabled').lstat()
    flag = '있음'
  except FileNotFoundError:
    flag = '없음'
  except OSError:
    flag = '미확인'
  return (*values, flag)


def observe():
  print('정차 상태에서 30초 동안 읽기 전용으로 관측합니다.', flush=True)
  bulk()
  print('시작 시 IsOffroad·IsOnroad·Jetlink 활성화 파일', *ai_flags(), flush=True)
  first = listeners()
  before = previous = usb()
  changes = 0
  loads = []
  start = time.monotonic()
  ticks = cpu()
  for i in range(1, 121):
    time.sleep(max(.01, start + i * .25 - time.monotonic()))
    current = usb()
    changes += int(previous != current)
    previous = current
    value = status()
    after = cpu()
    now = time.monotonic()
    load = busy(ticks, after)
    seconds = round(now - start, 2)
    if load is not None:
      loads.append((load, seconds))
    yield seconds, now, load, value
    ticks = after
  end = listeners()
  print('종료 시 IsOffroad·IsOnroad·Jetlink 활성화 파일', *ai_flags())
  print('7000번 리스너 시작·종료 동일', first == end if first and end else '미확인')
  print('USB 번호·연결·누적 변화 시작과 종료', before, previous, '표본 변화', changes)
  if loads:
    peak, offset = max(loads)
    print(f'콤마 전체 CPU 구간 최대 {peak}% · 관측 +{offset}초 · 1분 부하 평균 {os.getloadavg()[0]:.2f}')


def parked_ai():
  # Only the existing P-verified read action. No redirects, proxies, keys, cookies or saved replies.
  server = http.client.HTTPConnection('127.0.0.1', 7000, timeout=20)
  def receive():
    response = server.getresponse()
    raw = response.read(1024 * 1024 + 1)
    if response.status != 200 or len(raw) > 1024 * 1024:
      print('AI 준비 조회 중단 · HTTP', response.status)
      return {}
    return as_dict(json.loads(raw))

  try:
    server.request('GET', '/api/jetson/status')
    state = receive()
    token = state.get('csrf')
    if (state.get('ok') is not True or state.get('management_busy') is not False or not isinstance(token, str)
        or not re.fullmatch('[a-f0-9]{64}', token)):
      print('관리 서버 상태 미확인 또는 다른 작업 진행 중 · Jetson 조회를 생략합니다.')
      return False
    server.request('POST', '/api/jetson/engine-experiment', body=b'{"action":"parked_check"}',
                   headers={'Content-Type': 'application/json', 'Origin': 'http://127.0.0.1:7000', 'X-Jetson-Token': token})
    reply = receive()
    info = as_dict(reply.get('inference_readiness'))
    if (reply.get('ok') is not True or reply.get('mode') != 'parked_read_only' or reply.get('read_only') is not True
        or reply.get('driving_activation_performed') is not False or reply.get('engine_build_performed') is not False
        or not info):
      print('AI 준비 조회 미확인 · 정차 조건과 Jetson 관리 연결을 확인하세요.')
      return False
    def flag(data, key):
      return data[key] if type(data.get(key)) is bool else '미확인'
    print('콤마·Jetson 모델 해시 일치', flag(reply, 'model_sha_match'), 'HUD 전용 설치', flag(info, 'display_only_installed'))
    print('운영 엔진 파일 존재', flag(info, 'engine_file_present'), '빌드 검증 기록', flag(info, 'engine_build_verified'),
          'GPU 합성 추론 검증 기록', flag(info, 'synthetic_inference_verified'))
    reasons = info.get('blockers')
    if isinstance(reasons, list):
      print('Jetson 미충족 항목', [k for k in reasons[:12] if isinstance(k, str) and re.fullmatch('[A-Z0-9_]{1,64}', k)])
    return True
  except (OSError, http.client.HTTPException, ValueError, RecursionError):
    print('7000번 서버의 AI 준비 상태를 읽지 못했습니다.')
    return False
  finally:
    server.close()


def link_identity():
  """Check the current display session only. P, brake and ignition are independently checked by both workers."""
  net = usb()
  sockets = listeners()
  snap = status()
  updated = snap.get('updated')
  peer = as_dict(snap.get('peer'))
  if (not sockets or type(snap.get('pid')) is not int or snap['pid'] <= 0 or not snap.get('connection_id')
      or not net[0] or net[1] != '1' or not net[2] or not number(updated)
      or not 0 <= time.monotonic() - updated <= 1 or snap.get('state') != 'connected'
      or peer.get('display_only') is not True or snap.get('inference_enabled') is not False
      or snap.get('hud_rx_confirmed') is not True or ai_flags()[2] != '없음'):
    return None
  return net, sockets, snap.get('pid'), snap.get('connection_id')


def persistent_bulk(before):
  """Use the reviewed registration/boot challenge from the companion branch. Never run its installer."""
  import hashlib
  import subprocess
  import tempfile
  if not before or link_identity() != before:
    print('NCM·7000번 서버·표시 전용 HUD 연결이 불안정해 부팅 검사를 생략했습니다.')
    return 2
  if os.geteuid() == 0 or Path.cwd() != Path('/data/openpilot'):
    print('콤마 일반 계정으로 /data/openpilot에서 실행해 주세요.')
    return 2
  print('부팅 검사기를 확인합니다. 등록 전에는 양쪽 구성만 조회합니다.', flush=True)
  env = {**os.environ, 'GIT_NO_REPLACE_OBJECTS': '1', 'GIT_TERMINAL_PROMPT': '0'}
  try:
    subprocess.run(['git', 'fetch', '--no-tags', '--no-recurse-submodules', 'origin',
                    'refs/heads/research/nexo-fe-parked-shadow'], stdin=subprocess.DEVNULL, env=env, check=True, timeout=60)
    script = subprocess.run(['git', 'show', BOOT_COMMIT+':openpilot/tools/nexo_usb/parked_check.sh'],
                            stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, env=env, timeout=10, check=True).stdout
    if hashlib.sha256(script).hexdigest() != BOOT_SCRIPT_SHA:
      print('부팅 검사기 해시가 달라 중단했습니다.')
      return 2
    if link_identity() != before:
      print('검사기 준비 중 NCM·7000번 서버·HUD 연결이 바뀌어 중단했습니다.')
      return 2
    with tempfile.TemporaryDirectory(prefix='fe-check-', dir='/tmp') as folder:
      path = Path(folder)/'check.sh'
      path.write_bytes(script)
      print('부팅 검사기 해시 일치 · 등록과 USB 재연결은 실행하지 않습니다.', flush=True)
      # Let the existing parked worker own timeouts and cleanup. Do not kill a transfer.
      result = subprocess.run(['bash', str(path), BOOT_COMMIT, '--check-persistent-bulk'], stdin=subprocess.DEVNULL, env=env)
  except (OSError, subprocess.SubprocessError) as exc:
    print('부팅 검사기 준비 또는 실행 실패', type(exc).__name__)
    return 2
  if link_identity() != before:
    print('검사 전후 NCM·7000번 서버·HUD 연결이 동일한지 확인할 수 없습니다.')
    return 2
  print('검사 전후 NCM·7000번 서버·HUD 연결 표본 일치 · 실제 패널과 GPU 성능은 미검증입니다.')
  if result.returncode:
    print('부팅 또는 왕복 조건 미충족 · 위 중단 사유를 확인해 주세요.')
  return result.returncode


def main():
  parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
  parser.add_argument('--parked-ai', action='store_true', help='관측 후 7000번 서버의 기존 정차 전용 AI 준비 조회를 요청합니다.')
  parser.add_argument('--persistent-bulk', action='store_true', help='AI 준비 조회 후 양쪽 등록과 부팅을 확인하고 조건 충족 시에만 왕복합니다.')
  args = parser.parse_args()
  before = link_identity() if args.persistent_bulk else None
  analyze(observe())
  if (args.parked_ai or args.persistent_bulk) and not parked_ai():
    return 1
  return persistent_bulk(before) if args.persistent_bulk else 0


if __name__ == '__main__':
  raise SystemExit(main())
