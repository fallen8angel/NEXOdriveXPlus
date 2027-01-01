"""iPad terminal sampler. Optional parked status and verified Bulk challenge. No installation."""
import argparse
import collections
import http.client
import json
import math
import os
from pathlib import Path
import re
import stat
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


def boot_file():
  """Match the offline installer metadata and content. Never authorizes a transfer."""
  import hashlib
  try:
    info = GENERATOR.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_size != 43229:
      return '형식 또는 크기 불일치'
    if info.st_uid or info.st_gid or info.st_nlink != 1 or stat.S_IMODE(info.st_mode) != 0o755:
      return '소유자·권한·링크 수 불일치'
    with open(GENERATOR, 'rb', opener=lambda p, flags: os.open(p, flags | os.O_NONBLOCK | os.O_NOFOLLOW)) as src:
      if not os.path.samestat(info, os.fstat(src.fileno())):
        return '조회 중 변경'
      digest = hashlib.sha256(src.read(43230)).hexdigest()
      if os.fstat(src.fileno()).st_ctime_ns != info.st_ctime_ns or GENERATOR.lstat().st_ctime_ns != info.st_ctime_ns:
        return '조회 중 변경'
    return '내용·소유자·권한 일치' if digest == 'a893886ccfd44da00ad62878dbea965acb375527870fa29fd6922d67dd7fdac2' else '내용 불일치'
  except FileNotFoundError:
    return '미등록'
  except OSError:
    return '미확인'


MAPPING = Path('/run/nexo-fe-parked/mapped.json')
EP0 = Path('/dev/ffs-nexo-ai/ep0')


def mapped_owner():
  """Read-only subset of the parked owner's proof. Never open ep0 or authorize I/O."""
  try:
    parent = MAPPING.parent.lstat()
    old = MAPPING.lstat()
    if (not stat.S_ISDIR(parent.st_mode) or not stat.S_ISREG(old.st_mode) or not 0 < old.st_size <= 512
        or any(x.st_uid or x.st_mode & 0o022 for x in (parent, old))):
      return None
    with open(MAPPING, 'rb', opener=lambda p, flags: os.open(p, flags | os.O_NONBLOCK | os.O_NOFOLLOW)) as src:
      raw = src.read(513)
      if not os.path.samestat(old, os.fstat(src.fileno())) or len(raw) != old.st_size:
        return None
    record = as_dict(json.loads(raw))
    keys = ('interface', 'pid', 'mount_id', 'usb0_ifindex', 'mapped_since_ns', 'sampled_ns')
    if not all(type(record.get(k)) is int and record[k] > 0 for k in keys):
      return None
    info = EP0.lstat()
    ids = [int(row.split()[0]) for row in Path('/proc/self/mountinfo').read_text().splitlines()
           if row.split()[4] == str(EP0.parent) and row.split(' - ', 1)[1].split()[:2] == ['functionfs', 'nexo-ai']]
    boot = read(Path('/proc/sys/kernel/random/boot_id'))
    sockets = record.get('listeners')
    net = usb()
    if (record.get('profile') == '18.4' and record.get('scope') == 'fe_parked_transport_v1'
        and boot and record.get('boot_id') == boot and record.get('mapped') is True and record['interface'] == 3
        and record['pid'] > 1 and Path('/proc', str(record['pid'])).is_dir()
        and ids == [record['mount_id']] and stat.S_ISREG(info.st_mode)
        and record.get('ep0') == [info.st_dev, info.st_ino] and net[0] == str(record['usb0_ifindex']) and net[1] == '1'
        and isinstance(sockets, list) and sockets and all(type(i) is int and i > 0 for i in sockets)
        and set(map(str, sockets)) == listeners() and record['mapped_since_ns'] <= record['sampled_ns']
        and 0 <= time.monotonic_ns() - record['sampled_ns'] < 1_000_000_000):
      return tuple(record[k] for k in keys[:-1]), boot, info.st_dev, info.st_ino
  except (OSError, ValueError, IndexError, RecursionError):
    pass
  return None


def bulk():
  name = read(G1 / 'UDC')
  controller = Path('/sys/class/udc') / name if name and '/' not in name and name not in ('.', '..') else None
  state = read(controller / 'state') if controller else None
  speed = read(controller / 'current_speed') if controller else None
  print('UDC 상태와 속도', state, speed)
  linked = []
  try:
    functions = sorted(p.name for p in (G1 / 'functions').iterdir())
    print('g1 기능', ', '.join(functions))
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
    linked.clear()
    print('g1 구성 조회 불가')
  print('콤마 부팅 생성기 파일', boot_file(),
        'AI ep0', EP0.exists(), '매핑 파일', MAPPING.is_file())
  print('콤마 구성만으로 Jetson 등록·Bulk 왕복·GPU 추론·실제 패널 표시를 판정하지 않습니다.')
  return mapped_owner() if linked and state == 'configured' and speed == 'super-speed' else None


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
  return type(value) in (int, float) and 0 <= value <= 1e300 and math.isfinite(value)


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


def panel_gap_summary(value):
  """One local STATE response, including the deployed NEXO's bounded command history."""
  identity = renderer(value)
  peer = as_dict(value.get('peer'))
  pipeline = as_dict(peer.get('hud_pipeline'))
  trace = as_dict(pipeline.get('trace'))
  gap = as_dict(trace.get('last_gap'))
  total = trace.get('panel_gap_count')
  start, stop, duration = (gap.get(k) for k in ('start_mono', 'end_mono', 'duration_s'))
  sent, now = pipeline.get('jetson_last_panel_send_mono'), peer.get('jetson_state_mono')
  if (not identity or type(total) is not int or not 0 < total < 1 << 63
      or gap.get('evidence') != 'completed_frame_gap' or gap.get('physical_hud_verified') is not False
      or not all(number(t) for t in (start, stop, duration, sent, now))
      or not (start < stop <= sent <= now and now-sent < 2 and stop-start > .15)
      or abs(stop-start-duration) > .0001):
    return
  print(f'마지막 패널 쓰기 간격 #{total} · Jetson {start:.4f}~{stop:.4f}초 · {duration*1000:.1f}ms · 응답보다 {now-stop:.1f}초 전')
  events = pipeline.get('panel_events')
  attempts = []
  if isinstance(events, list) and len(events) <= 12:
    for event in events:
      row = as_dict(event)
      at = row.get('at_mono')
      if (type(row.get('pid')) is int and row['pid'] == identity[2] and row.get('role') == 'vehicle'
          and row.get('kind') == 'usb_command_requested' and row.get('command') == 'brightness'
          and number(at) and start < at < stop):
        attempts.append(at)
  for at in sorted(attempts)[-3:]:
    print(f'같은 렌더러의 간격 내 밝기 명령 요청 {at:.4f}초 · 완료 시각과 인과관계는 미확인입니다.')
  if not attempts:
    print('보존된 최대 12건에서 해당 간격의 밝기 명령 요청을 확인하지 못했습니다.')
  print('저장된 쓰기 간격으로 물리 화면 정지나 현재 TCP 중단을 판정하지 않습니다.')


def hud_gap_summary(value):
  """Report retained evidence, never compare device clocks or print error paths."""
  panel_gap_summary(value)
  peer = as_dict(value.get('peer'))
  recovered = peer.get('hud_store_recoveries')
  if type(recovered) is int and recovered >= 0:
    print('현재 HUD 세션의 임시 파일 재저장 성공', recovered, '회')
  gap = as_dict(as_dict(peer.get('hud_pipeline')).get('input_gap'))
  entry, now = gap.get('jetson_mono'), peer.get('jetson_state_mono')
  boot = peer.get('jetson_boot_id')
  if (not isinstance(boot, str) or not boot or gap.get('jetson_boot_id') != boot or not number(entry)
      or not number(now) or entry > now or gap.get('reason') != 'tcp_interrupted'):
    print('현재 Jetson 부팅에서 시점을 확인할 수 있는 마지막 TCP 입력 중단 기록이 없습니다.')
    return
  error = as_dict(gap.get('last_transport_error'))
  host = as_dict(error.get('close_evidence'))
  close = host.get('monotonic')
  print('Jetson 입력 대기 시작', round(entry, 4), '초 · Jetson 응답 시점 기준', round(now - entry, 3), '초 전')
  if not number(close) or close > entry or host.get('role') != 'jetson_receiver':
    print('대기 전 수신 오류 시각 미확인')
    return
  print('Jetson에 저장된 마지막 수신 오류부터 대기까지', round((entry - close) * 1000, 2), 'ms')
  if error.get('error_type') == 'FileNotFoundError' and error.get('errno') == 2:
    detail = error.get('detail')
    if isinstance(detail, str) and re.search(r"'/dev/shm/nexo-jetson/hud\.json\.[0-9]+\.tmp' -> '/dev/shm/nexo-jetson/hud\.json'$", detail):
      print('Jetson FileNotFoundError(2) · HUD 임시 파일을 hud.json으로 바꾸는 단계에서 실패')
    else:
      print('Jetson FileNotFoundError(2) · HUD 임시 파일 교체 오류인지 미확인')
  sender = as_dict(as_dict(value.get('last_transport_error')).get('close_evidence'))
  ports = (host.get('local_port'), host.get('peer_port'))
  if sender.get('role') == 'comma_sender' and all(type(p) is int and 0 < p <= 65535 for p in ports):
    reverse = (sender.get('peer_port'), sender.get('local_port'))
    if all(type(p) is int and 0 < p <= 65535 for p in reverse):
      print('양쪽 마지막 오류의 송수신 포트 쌍 일치', ports == reverse, '· 같은 사건 여부는 미확인')


def panel_progress(record, previous):
  """Each completed frame advances time. Only a subset carries vehicle pixels."""
  at, writes, vehicle = record
  if (not number(at) or at <= 0 or type(writes) is not int or type(vehicle) is not int
      or not 0 <= vehicle <= writes < 1 << 63 or writes == 0):
    return False
  if previous is None or previous == record:
    return True  # the status file can be read repeatedly before the next write
  return at > previous[0] and writes > previous[1] and 0 <= vehicle - previous[2] <= writes - previous[1]


def pause_count(value):
  count = value.get('state_optional_pause_count')
  return count if type(count) is int and 0 <= count < 1 << 63 else None


def receipt_detail(value):
  """Bounded fields from this exact status record. Never include session IDs or raw errors."""
  health = value.get('state_health')
  if health not in ('fresh', 'reply_unconfirmed', 'delayed_unconfirmed'):
    health = '미확인'
  paused = value.get('state_optional_paused')
  count = pause_count(value)
  age = as_dict(value.get('peer')).get('hud_rx_age')
  rtt = value.get('state_rtt_ms')
  def ms(n, scale=1):
    return f'{n*scale:.2f}ms' if number(n) and n*scale < 1e9 else '미확인'
  return (f'상태 응답 {health} · 왕복 {ms(rtt)} · 응답 당시 HUD 수신 경과 {ms(age, 1000)}'
          + f' · 선택 데이터 보류 중 {paused if type(paused) is bool else "미확인"} · 보류 누적 {count if count is not None else "미확인"}')


_LINK_ERRORS = ('LinkError', 'TimeoutError', 'BrokenPipeError', 'ConnectionRefusedError', 'ConnectionResetError',
                'ConnectionAbortedError', 'OSError', 'BlockingIOError', 'EOFError', 'ValueError', 'FileNotFoundError')


def retry_evidence(previous, value):
  """Use only a new local sender error bracketed by reports from this process."""
  pid, boot = previous.get('pid'), previous.get('boot_id')
  a, b = previous.get('connection_anomalies'), value.get('connection_anomalies')
  error = as_dict(value.get('last_transport_error'))
  close = as_dict(error.get('close_evidence'))
  at = close.get('monotonic')
  if (type(pid) is not int or pid <= 0 or type(value.get('pid')) is not int or pid != value['pid']
      or not isinstance(boot, str) or not boot or boot != value.get('boot_id')
      or type(a) is not int or type(b) is not int or not 0 <= a < b == a+1
      or close.get('role') != 'comma_sender' or not number(at) or not previous['updated'] < at <= value['updated']):
    return None
  chain = close.get('exceptions')
  if not isinstance(chain, list) or not 1 <= len(chain) <= 3:
    return None
  parts = []
  for item in chain:
    kind, code = as_dict(item).get('type'), as_dict(item).get('errno')
    if kind in _LINK_ERRORS:
      parts.append(kind + (f'({code})' if type(code) is int and 0 < code < 4096 else ''))
  return ' → '.join(parts) or None


def analyze(samples):
  states, counters, previous, peaks = collections.Counter(), {}, {}, {}
  missing = resets = 0
  failed = unknown = 0
  first_unconfirmed = pause_start = pause_last = None
  pauses_valid = True
  gap_context = {}
  has_counters = has_trace = False
  panel_valid = True
  partial = False
  panel_fields = ('last_write_mono', 'completed_writes', 'vehicle_writes')
  first = last = None
  pid = owner = connection = None
  prior = retry = resumed = None
  for seconds, now, load, value in samples:
    updated = value.get('updated')
    if not number(updated) or not 0 <= now - updated <= 1.:
      missing += 1
      partial = True
      owner = None
      continue
    state = value.get('state')
    if retry is None:
      if state == 'connected':
        prior = (seconds, missing, value)
      elif state == 'retrying':
        retry = (seconds, missing, retry_evidence(prior[2], value) if prior else None)
      else:
        prior = None
    elif resumed is None and state == 'connected':
      resumed = seconds
    states[state if state in ('connected', 'retrying', 'waiting_usb_ncm', 'disabled') else '기타'] += 1
    peer = as_dict(value.get('peer'))
    pipeline = as_dict(peer.get('hud_pipeline'))
    trace = as_dict(pipeline.get('trace'))
    if pid != value.get('pid'):
      resets += int(pid is not None)
      partial |= pid is not None
      pid = value.get('pid')
      previous.clear()
      owner = first = last = None
    if state == 'connected' and value.get('connection_id') is not None and value['connection_id'] != connection:
      if connection is not None:
        resets += 1
        partial = True
        owner = None
      connection = value['connection_id']
    # A PID can recur on another boot. Never join panel samples through
    # missing recovery evidence, even with monotonically increasing counts.
    current = renderer(value)
    if current is None or owner != current:
      partial |= current is None or owner is not None
      resets += int(owner is not None and current is not None)
      owner = current
      first = last = None
      for key in ('패널 지연', '인코더 만료', '인코더 생략', '패널 50ms 초과', '패널 100ms 초과'):
        previous.pop(key, None)
    fields = {'연결 이상': value.get('connection_anomalies'), '복구': value.get('transport_recoveries'),
              '패널 50ms 초과': trace.get('panel_interval_over_50ms'), '패널 100ms 초과': trace.get('panel_interval_over_100ms'),
              '패널 지연': trace.get('panel_gap_count'), '인코더 만료': trace.get('encoder_expired_count'),
              '인코더 생략': pipeline.get('encoder_queue_skips')}
    for key, count in fields.items():
      valid = type(count) is int and 0 <= count < 1 << 63
      # NCM can withhold the panel trace even with a live supervisor PID.
      # In that case encoder_queue_skips may just be the default zero.
      if key not in ('연결 이상', '복구') and (not owner or not trace or not valid):
        partial |= previous.pop(key, None) is not None or not trace
        continue
      if valid:
        if key in previous:
          if count < previous[key]:
            resets += 1
          else:
            counters[key] = counters.get(key, 0) + count - previous[key]
        previous[key] = count
    last_value = value
    if state != 'connected':
      continue
    if value.get('hud_rx_confirmed') is not True:
      failed += int(value.get('hud_rx_confirmed') is False)
      unknown += int(value.get('hud_rx_confirmed') is not False)
      if first_unconfirmed is None:
        first_unconfirmed = f'+{seconds}초 · {receipt_detail(value)}'
    count = pause_count(value)
    if type(pid) is not int or pid <= 0 or not value.get('connection_id') or count is None:
      pauses_valid = False
    elif pause_start is None:
      pause_start = count
    else:
      if count < (pause_last if pause_last is not None else pause_start):
        pauses_valid = False
      pause_last = count
    for key, metric in (('상태 왕복', value.get('state_rtt_ms')), ('전송', value.get('hud_send_ms')),
                        ('인코더 대기', pipeline.get('encoder_wait_ms')), ('렌더링', pipeline.get('render_ms')),
                        ('패널 쓰기', pipeline.get('panel_send_ms')), ('수신 간격', peer.get('hud_rx_gap_s'))):
      if number(metric):
        ms = metric * (1000 if key == '수신 간격' else 1)
        if key not in peaks or peaks[key][0] < ms:
          peaks[key] = (ms, seconds, load)
          if key == '수신 간격':
            # Same status sample, not necessarily the same frame. Never sum
            # maxima from unrelated frames or treat the status rate as FPS.
            fields_ms = (('생성~송신', value.get('hud_source_age_s'), 1000), ('송신', value.get('hud_send_ms'), 1),
                         ('상태 왕복', value.get('state_rtt_ms'), 1), ('Jetson 저장', peer.get('hud_store_ms'), 1),
                         ('인코더 대기', pipeline.get('encoder_wait_ms'), 1), ('패널 쓰기', pipeline.get('panel_send_ms'), 1),
                         ('패널 상태 기록 경과', pipeline.get('last_panel_send_age_s'), 1000))
            gap_context = {label: round(num*scale, 2) for label, num, scale in fields_ms if number(num)}
    has_trace |= bool(trace)
    has_counters |= all(k in trace for k in panel_fields)
    record = tuple(trace.get(k) for k in panel_fields)
    if not owner or not panel_progress(record, last):
      panel_valid = False
      if last and all(map(number, record)) and any(b < a for a, b in zip(last, record, strict=True)):
        resets += 1
    else:
      first, last = first or record, record
  print('상태 표본', dict(states), '누락·오래된 표본', missing, '재시작·카운터 초기화', resets)
  if not states:
    return
  if retry:
    print(f'첫 재시도 표본 +{retry[0]}초 ·', f'다음 연결 표본 +{resumed}초' if resumed is not None else '연결 재확인 표본 없음',
          '· 실제 중단 시간 미확인')
    if prior:
      print(f'앞선 연결 표본 +{prior[0]}초 · 사이 누락 {retry[1]-prior[1]}개 · {receipt_detail(prior[2])}')
    if retry[2]:
      print('송신 측 예외 기록', retry[2], '· 종료 원인 미확인')
  print('마지막 유효 표본의 HUD 수신 확인', last_value.get('hud_rx_confirmed'),
        '표시 전용', as_dict(last_value.get('peer')).get('display_only'), '이 연결의 AI 활성화', last_value.get('inference_enabled'))
  print('관측된 누적값 증가분', counters or '미확인')
  if partial:
    print('패널·인코더 증가분은 같은 렌더러가 확인된 인접 표본만 합산했습니다. 누락 구간은 미확인입니다.')
  if states['connected']:
    delta = '미확인'
    if pauses_valid and pause_last is not None and not missing and not resets and set(states) == {'connected'}:
      delta = f'{pause_last - pause_start}회'
    print(f'연결 중 수신 확인 실패 표본 {failed}개 · 확인값 누락·형식 오류 {unknown}개 · 선택 데이터 보류 증가 {delta}')
    print('선택 데이터 보류 횟수로 연결 끊김이나 화면 정지를 판단할 수 없습니다.')
    if first_unconfirmed:
      print('최초 HUD 수신 미확인 표본', first_unconfirmed)
  if last_value.get('state') == 'retrying' and not as_dict(last_value.get('peer')):
    print('재시도 표본에 Jetson 응답이 없어 TCP 입력 중단 이력 미확인')
  else:
    hud_gap_summary(last_value)
  error = as_dict(last_value.get('last_transport_error'))
  wire = as_dict(error.get('wire_send'))
  if error:
    def unsigned(key):
      n = wire.get(key)
      return n if type(n) is int and 0 <= n < 1 << 32 else '미확인'
    def flag(key):
      return wire[key] if type(wire.get(key)) is bool else '미확인'
    kind = error.get('error_type')
    print('저장된 마지막 오류 · 이번 표본 이전일 수 있습니다.', kind if kind in _LINK_ERRORS else '기타',
          '전송·미전송 바이트', unsigned('bytes_written'), unsigned('pending_bytes'))
    if wire:
      print('저장된 송신 유형 번호', unsigned('kind'), '송신 실패', flag('failed'), '송신 대기', flag('tx_waiting'),
            '· 상대 수신 및 오류와의 인과관계 미확인')
  for key, (ms, seconds, load) in peaks.items():
    usage = f'{load}%' if load is not None else '미확인'
    print(f'{key} 최대 {round(ms, 2)} ms · 관측 +{seconds}초 · 해당 구간 콤마 CPU {usage}')
  if gap_context:
    print('최대 수신 간격과 같은 상태 표본의 시간(ms) · 개별 프레임은 다를 수 있습니다.', gap_context)
    if '패널 상태 기록 경과' in gap_context:
      print('패널 상태 파일은 약 0.5초마다 갱신되므로 기록 경과 시간으로 화면 정지 시간을 판단할 수 없습니다.')
  if panel_valid and not resets and not missing and set(states) == {'connected'} and first and last[0] > first[0] and last[1] > first[1]:
    elapsed = last[0] - first[0]
    print('패널 쓰기 완료', round((last[1]-first[1])/elapsed, 2), '회/초 · 차량 화면',
          round((last[2]-first[2])/elapsed, 2), '회/초 · 실제 패널 FPS 미검증')
  elif has_trace and not has_counters:
    print('패널 쓰기 속도 미확인 · 현재 Jetson 응답에 화면 쓰기 완료 카운터가 없습니다.')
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
  owner = bulk()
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
  if owner:
    print('현재 부팅의 AI 매핑 시작·종료 일치', not changes and end == first and mapped_owner() == owner)
  else:
    print('현재 부팅의 전용 AI 매핑 미확인')
  print('종료 시 IsOffroad·IsOnroad·Jetlink 활성화 파일', *ai_flags())
  print('7000번 리스너 시작·종료 동일', first == end if first and end else '미확인')
  print('USB 번호·연결·누적 변화 시작과 종료', before, previous, '표본 변화', changes)
  if loads:
    peak, offset = max(loads)
    print(f'콤마 전체 CPU 구간 최대 {peak}% · 관측 +{offset}초 · 1분 부하 평균 {os.getloadavg()[0]:.2f}')


# A parked POST may include two 3 s parking probes, a 15 s SSH check and a
# local model hash. These are client I/O timeouts, not changes to the gates.
PARKED_ERRORS = {
  'PARK_NOT_VERIFIED': 'P단·정지·제어 비활성 조건을 확인할 수 없습니다.',
  'PARK_STATE_CHANGED': '검사 중 정차 상태가 바뀌었습니다.',
  'HUD_UPDATE_BUSY': 'HUD 업데이트가 진행 중입니다.',
  'READINESS_UNAVAILABLE': 'Jetson 준비 상태 응답을 확인할 수 없습니다.',
  'COMMA_MODEL_CHANGED': '검사 중 콤마 모델 파일이 바뀌었습니다.',
}


READ_ACTIONS = {'performance_history': 'Jetson 성능 기록 조회', 'hud_trace': 'HUD 전송 기록 조회',
                'performance': 'Jetson 메모리 조회', 'offroad_system_status': 'Jetson 시스템 기록 조회'}


def query_7000(*, token=None, history=False, action=None):
  # One local connection per request. No redirects, proxies, raw response
  # text or automatic retries of a possibly still running parked action.
  stage, timeout = ('관리 서버 상태 GET', 10) if token is None else ('정차·AI 준비 POST', 40)
  if history:
    action = 'performance_history'
  if action is not None:
    if not token or action not in READ_ACTIONS:
      raise ValueError('조회 전용 동작만 허용합니다.')
    stage = READ_ACTIONS[action]
  started = time.monotonic()
  print(f'{stage} 시작 · 응답 대기 한도 {timeout}초', flush=True)
  server = http.client.HTTPConnection('127.0.0.1', 7000, timeout=timeout)
  limit = 1 << 20
  phase = '연결·요청'
  try:
    headers = {'Connection': 'close', 'Accept': 'application/json'}
    if token is None:
      server.request('GET', '/api/jetson/status', headers=headers)
    else:
      headers.update({'Content-Type': 'application/json', 'Origin': 'http://127.0.0.1:7000', 'X-Jetson-Token': token})
      if action is not None:
        body = json.dumps({'action': action}, separators=(',', ':')).encode()
        server.request('POST', '/api/jetson/action', body=body, headers=headers)
      else:
        server.request('POST', '/api/jetson/engine-experiment', body=b'{"action":"parked_check"}', headers=headers)
    phase = '응답 헤더'
    response = server.getresponse()
    phase = '응답 본문'
    size = response.length
    raw = response.read(limit + 1)
    elapsed = time.monotonic() - started
    print(f'{stage} · HTTP {response.status} · {elapsed:.2f}초 · {len(raw)}바이트', flush=True)
    if len(raw) > limit:
      print('응답이 1MiB를 초과했습니다.')
      return None
    if size is not None and len(raw) != size:
      print('응답 길이가 일치하지 않습니다.')
      return None
    phase = 'JSON 해석'
    if response.status != 200:
      reason = {403: '인증 정보 또는 요청 출처가 일치하지 않습니다.', 404: '서버에서 진단 경로를 찾지 못했습니다.',
                409: '정차 조건·Jetson SSH 설정·다른 관리 작업을 확인해 주세요.', 502: 'Jetson 준비 조회에 실패했습니다.'}
      try:
        code = as_dict(json.loads(raw)).get('code')
      except (ValueError, RecursionError):
        code = None
      if isinstance(code, str) and code in PARKED_ERRORS:
        print(code, PARKED_ERRORS[code])
      else:
        print(reason.get(response.status, '관리 서버에서 조회를 거절했거나 처리하지 못했습니다.'))
      return None
    return as_dict(json.loads(raw))
  except (OSError, http.client.HTTPException, ValueError, RecursionError) as exc:
    cause = '응답 시간 초과' if isinstance(exc, TimeoutError) else type(exc).__name__
    print(f'{stage} · {phase} 실패 · {cause} · {time.monotonic()-started:.2f}초')
    return None
  finally:
    server.close()


def management_token():
  state = query_7000()
  if state is None:
    return False
  if state.get('management_busy') is True:
    print('다른 관리 작업이 진행 중입니다. Jetson 조회를 생략합니다.')
    return False
  token = state.get('csrf')
  if (state.get('ok') is not True or state.get('management_busy') is not False or not isinstance(token, str)
      or not re.fullmatch('[a-f0-9]{64}', token)):
    print('관리 서버 응답 또는 요청 토큰을 확인할 수 없습니다.')
    return False
  return token


def _boot_identity(row, prefix):
  pid, ticks = row.get(prefix+'pid'), row.get(prefix+'ticks')
  if type(pid) is int and type(ticks) is int and 1 < pid <= 4194304 and 0 < ticks <= 16 << 20:
    return pid, ticks
  return None


def service_pairs(pair, *, show_final=False):
  # Compare the same service and accounting convention across two snapshots.
  # cgroup v1 total_rss and v2 anon are not interchangeable.
  result = {}
  for role, label in (('hud', 'HUD 전체'), ('boot', '부팅 화면'), ('xorg', 'Xorg'), ('link', 'Jetlink')):
    for field in ('anon', 'total_rss'):
      values = tuple(row.get(f'{role}_{field}_kb') for row in pair)
      if all(type(v) is int and 0 <= v <= 16 << 20 for v in values):
        result[f'{label} {field}'] = values
        break
      # A cgroup can first appear during the drop. Show its final charge
      # without inventing an initial zero or combining cgroup v1 and v2.
      if (show_final and type(values[1]) is int and 0 <= values[1] <= 16 << 20
          and all(f'{role}_{key}_kb' not in pair[0] for key in ('anon', 'total_rss'))):
        result[f'{label} {field}'] = None, values[1]
        break
  for name in ('AnonPages', 'Shmem', 'SUnreclaim', 'CmaFree', 'NvMapMemUsed', 'MemFree', 'Active(file)', 'Inactive(file)', 'SReclaimable'):
    values = tuple(r.get(name.lower() + '_kb') for r in pair)
    if all(type(v) is int and 0 <= v <= 16 << 20 for v in values):
      result['시스템 ' + name] = values
  for role, label in (('renderer', '렌더러'), ('encoder', '인코더')):
    prefix = f'hud_{role}_'
    before, after = (_boot_identity(row, prefix) for row in pair)
    if not after:
      continue
    same = before == after
    for key, name in (('anon_kb', 'RssAnon'), ('file_kb', 'RssFile')):
      a, b = (r.get(prefix+key) for r in pair)
      if type(b) is int and 0 <= b <= 16 << 20:
        if same and type(a) is int and 0 <= a <= 16 << 20:
          result[f'{label} {name}'] = a, b
        elif show_final:
          result[f'{label} {name}'] = None, b
  return result


def print_services(pairs):
  if pairs:
    print('Jetson 메모리 변화 · 단위 MiB · 서비스와 프로세스 수치는 겹칠 수 있어 합산하지 않습니다.')
    for label, (a, b) in pairs.items():
      if a is None:
        print(f'{label} 구간 끝 {b/1024:.1f} MiB · 비교할 시작값이 없어 변화량 미확인')
      else:
        print(f'{label} {a/1024:.1f} → {b/1024:.1f} ({(b-a)/1024:+.1f})')


def entry_observations(rows, i):
  """Only adjacent samples spanning the deficit. CPU/GPU are point readings."""
  pair = rows[i-1:i+1]
  fields = {}
  for key, limit in (('cpu_busy_pct', 100), ('gpu_load_pct', 100), ('max_runqueue_wait_ms', 100000)):
    fields[key] = tuple(v if number(v := r.get(key)) and v <= limit else None for r in pair)
  fields['hud_trace_age_s'] = tuple(v if number(v := r.get('hud_trace_age_s')) and v < 2 else None for r in pair)
  if groups := service_pairs(pair, show_final=True):
    fields['services'] = groups
  # A PID change or a missing early observer prevents an attribution.
  # Never subtract process PSS from system MemAvailable.
  pids = [r.get('renderer_pid') for r in pair]
  # Old histories only carry the renderer PID. If the boot sampler
  # also identified a process, do not ignore a restart or a partial match.
  if any('hud_renderer_pid' in r or 'hud_renderer_ticks' in r for r in pair):
    before, after = (_boot_identity(r, 'hud_renderer_') for r in pair)
    if not before or before != after or before[0] != pids[0]:
      return fields
  if all(type(pid) is int and 1 < pid <= 4194304 for pid in pids) and pids[0] == pids[1]:
    for key in ('renderer_pss_kb', 'renderer_private_dirty_kb', 'renderer_anonymous_kb'):
      values = tuple(r.get(key) for r in pair)
      if all(type(v) is int and 0 <= v <= 16 << 20 for v in values):
        fields[key] = values
  return fields


def print_entry(fields, prefix='RAM 미달 전후'):
  for key, name in (('cpu_busy_pct', 'Jetson CPU %'), ('gpu_load_pct', 'GPU %'),
                    ('max_runqueue_wait_ms', '서버 최대 실행 대기 ms'), ('hud_trace_age_s', '최근 HUD 추적 경과 초')):
    a, b = fields[key]
    print(prefix, name, a if a is not None else '미확인', '→', b if b is not None else '미확인')
  print_services(fields.get('services'))
  measured = False
  for key, label in (('renderer_pss_kb', 'PSS'), ('renderer_private_dirty_kb', '전용 변경 페이지'),
                     ('renderer_anonymous_kb', '익명 페이지')):
    if key in fields:
      measured = True
      a, b = fields[key]
      print(f'같은 PID의 렌더러 {label} {a/1024:.1f} → {b/1024:.1f} MiB ({(b-a)/1024:+.1f})')
  if not measured and '렌더러 RssAnon' not in fields.get('services', {}):
    print('같은 PID의 렌더러 메모리 전후 기록이 부족합니다.')
  print('두 시점의 표본만으로 렌더러 시작 시각이나 RAM 감소 원인을 판단할 수 없습니다.')


def boot_detail(pair, end, *, crossing=True):
  if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(row, dict) for row in pair):
    return None
  a, b = (row.get('jetson_mono_s') for row in pair)
  high, low = (row.get('memavailable_kb') for row in pair)
  if (not number(a) or not number(b) or not 0 < b-a <= .75 or b > min(90, end)
      or type(high) is not int or type(low) is not int or not 0 < low < high <= 16 << 20
      or (crossing and not low < 6656*1024 <= high)):
    return None
  return a, b, high, low, service_pairs(pair, show_final=True)


def boot_peak(peak, pair, side, end):
  center = boot_detail(pair, end)
  detail = boot_detail(peak, end, crossing=False)
  if center and detail:
    left, right = center[:2]
    start, stop = detail[:2]
    # A shared endpoint comes from one passive sample. Do not combine
    # conflicting RAM or process charges at the same monotonic instant.
    if side == 'before' and right-5 <= start < stop <= left:
      return detail if stop < left or peak[1] == pair[0] else None
    if side == 'after' and right <= start < stop <= right+5:
      return detail if start > right or peak[0] == pair[1] else None
  return None


def history_summary(reply, elapsed):
  """Jetson times are local. Include HTTP time conservatively in the age bound."""
  history = as_dict(as_dict(reply).get('history'))
  rows = history.get('samples')
  age = history.get('age_s')
  if (as_dict(reply).get('ok') is not True or not all(history.get(k) is True for k in ('available', 'fresh', 'read_only'))
      or not number(age) or not number(elapsed) or age + elapsed >= 20 or not isinstance(rows, list)
      or not 1 <= len(rows) <= 48 or any(not isinstance(r, dict) or not number(r.get('jetson_mono_s')) for r in rows)):
    return None
  stamps = [r['jetson_mono_s'] for r in rows]
  if any(b <= a for a, b in zip(stamps, stamps[1:], strict=False)):
    return None

  def memory(row):
    kb = row.get('memavailable_kb')
    return kb if type(kb) is int and 0 < kb <= 16 * 1024**2 else None

  # Like fe_study._GpuHistory, allow half a 5 s interval of jitter.
  # Older collectors omit the row entirely after a failed sample.
  breaks = {i for i in range(1, len(rows)) if stamps[i] - stamps[i-1] > 7.5}
  changes = []
  counter_stops = {}

  def counter(key):
    # Ignore an uninitialised prefix. Do not bridge a reboot, a stale trace
    # or missing observations to assert an uninterrupted interval.
    def stop(i, reason):
      counter_stops[key] = (stamps[i], reason)

    start = last = None
    pid = ticks = None
    intervals = []
    for i, row in enumerate(rows):
      value = row.get(key)
      trace_age = row.get('hud_trace_age_s')
      stale = not number(trace_age) or trace_age >= 2
      if stale or type(value) is not int or not 0 <= value < 1 << 63:
        if last is not None:
          return stop(i, 'HUD 추적 시각 누락 또는 만료' if stale else '누적값 누락 또는 형식 오류')
        continue
      # Match the Jetson sampler in both directions. A PID or start tick
      # first seen *after* a gap cannot identify the earlier renderer.
      detailed = 'hud_renderer_pid' in row or 'hud_renderer_ticks' in row
      if last is not None and any((field in row) != (field in rows[i-1])
                                  for field in ('renderer_pid', 'hud_renderer_pid', 'hud_renderer_ticks')):
        return stop(i, '렌더러 식별 정보 누락')
      if 'renderer_pid' in row:
        current = row['renderer_pid']
        if type(current) is not int or not 1 < current <= 4194304 or pid not in (None, current):
          return stop(i, '렌더러 식별 정보 변경 또는 오류')
        pid = current
      if detailed:
        identity = _boot_identity(row, 'hud_renderer_')
        if not identity or pid not in (None, identity[0]) or ticks not in (None, identity[1]):
          return stop(i, '렌더러 식별 정보 변경 또는 오류')
        pid, ticks = identity
      now = row['jetson_mono_s']
      if last is not None:
        if value < last[1] or i in breaks:
          return stop(i, '표본 간격 7.5초 초과' if i in breaks else '누적값 감소')
        if value > last[1]:
          intervals.append((last[0], now, key, value - last[1]))
      else:
        start = now, value
      last = now, value
    if start and last[0] > start[0]:
      changes.extend(intervals)
      return last[1] - start[1], round(last[0] - start[0], 1)
    return None

  latest = memory(rows[-1])
  valid = [m for r in rows if (m := memory(r)) is not None]
  target = 6656 * 1024
  longest = tail = below = 0
  first_boot = None
  for i, row in enumerate(rows):
    if i in breaks:
      tail = below = 0
    available = memory(row)
    # Match hud_memory.boot_crossing even after recovery or a later lost
    # sample. The standalone checker cannot import the Jetson module.
    if first_boot is None and tail and available and available < target and stamps[i] <= 90:
      first_boot = i
    tail = tail + 1 if available and available >= target else 0
    below = below + 1 if available and available < target else 0
    longest = max(longest, tail)
  loads = {key: value for key in ('cpu_busy_pct', 'gpu_load_pct') if number(value := rows[-1].get(key)) and value <= 100}
  gaps, expired = counter('panel_gap_count'), counter('encoder_expired_count')
  deficit = crossing = entry = None
  if 0 < below < len(rows):
    # Bracket entry into the current deficit only. Never interpolate a missing
    # sample or treat an earlier boot-time peak as available to the builder.
    i = len(rows) - below
    before, after = memory(rows[i-1]), memory(rows[i])
    if before is not None and before >= target and i not in breaks:
      crossing = (stamps[i-1], stamps[i], before, after)
      entry = entry_observations(rows, i)

  def loss(i):
    return dict(interval=(stamps[i-1], stamps[i]), drop_kb=memory(rows[i-1]) - memory(rows[i]), fields=entry_observations(rows, i))

  # Only retain the earlier episode if the current suffix won't report it.
  earlier = []
  if first_boot is not None and first_boot != len(rows) - below:
    earlier.append(loss(first_boot))
    j = first_boot + 1
    if (j < len(rows) and j not in breaks and stamps[j] <= 90
        and (next_kb := memory(rows[j])) is not None and next_kb < memory(rows[first_boot])):
      earlier.append(loss(j))
  subsequent = combined = None
  if below >= 2:
    deficit = (below, round(stamps[-1] - stamps[-below], 1), round((latest - memory(rows[-below])) / 1024, 1))
    # The trace can still be absent on BOTH sides of the first crossing.
    # Restrict all later observations to the unbroken subthreshold suffix.
    start = len(rows) - below
    if crossing and stamps[start+1] <= 90 and memory(rows[start+1]) < crossing[3]:
      combined = (stamps[start+1], crossing[2] - memory(rows[start+1]))
    worst = min(range(start, len(rows)), key=lambda i: memory(rows[i]))
    seen = next((stamps[i] for i in range(start, len(rows))
                 if number(v := rows[i].get('hud_trace_age_s')) and v < 2), None)
    subsequent = dict(worst_s=stamps[worst], needed_mib=math.ceil((target - memory(rows[worst])) / 1024), trace_s=seen)
    drop, j = max((memory(rows[k-1]) - memory(rows[k]), k) for k in range(start+1, len(rows)))
    # A larger, unrelated loss minutes later must not displace the second
    # half of a reported boot loss. Keep the two adjacent pairs separate.
    if combined and j != start+1:
      subsequent['followup'] = loss(start+1)
    if drop > 0:
      subsequent.update(loss(j))
  return dict(samples=len(rows), window=(stamps[0], stamps[-1]), changes=sorted(changes), deficit=deficit, crossing=crossing,
              counter_stops=counter_stops, earlier_boot=earlier,
              subsequent=subsequent, combined=combined, history_breaks=len(breaks),
              boot_peaks={side: boot_peak(as_dict(history.get('boot_peaks')).get(side), history.get('boot_pair'), side, stamps[-1])
                          for side in ('before', 'after')},
              boot_detail=boot_detail(history.get('boot_pair'), stamps[-1]),
              entry=entry, age_bound_s=round(age + elapsed, 2), loads=loads, valid=len(valid),
              min_mib=min(valid)//1024 if valid else None, max_mib=max(valid)//1024 if valid else None,
              longest=longest, tail=tail, available_mib=latest // 1024 if latest else None,
              shortfall_mib=math.ceil(max(0, target - latest) / 1024) if latest else None,
              above=sum(m >= target for m in valid), gaps=gaps, expired=expired)


def remote_status():
  """One existing management read, even Onroad. Never transition to a parked or bench mode."""
  before = link_identity()
  analyze(observe())
  if not before or link_identity() != before:
    print('기존 NCM·7000번·HUD 세션을 확인할 수 없어 Jetson 조회를 생략했습니다.')
    return False
  token = management_token()
  if not token or link_identity() != before:
    return False
  start = time.monotonic()
  reply = query_7000(token=token, history=True)
  info = history_summary(reply, time.monotonic() - start)
  if link_identity() != before:
    print('조회 도중 NCM·7000번 또는 HUD 세션이 바뀌어 결과를 사용하지 않습니다.')
    return False
  if not info:
    print('Jetson의 최신 읽기 전용 기록이 확인되지 않았습니다.')
    return False
  print_history(info)
  return info['available_mib'] is not None


def print_history(info):
  print('Jetson 기록', info['samples'], '개 · 최근 기록 경과 상한', info['age_bound_s'], '초')
  if info.get('history_breaks'):
    print(f"이력 표본 간격 7.5초 초과 {info['history_breaks']}회 · 해당 구간을 연속 표본으로 계산하지 않습니다.")
  if info.get('boot_detail'):
    a, b, high, low, services = info['boot_detail']
    print(f'부팅 중 별도 관측 {a:.3f}~{b:.3f}초 · 가용 RAM {high/1024:.1f} → {low/1024:.1f}MiB · 감소 원인 미확인')
    print_services(services)
    for side, label in (('before', '이전'), ('after', '이후')):
      if peak := info.get('boot_peaks', {}).get(side):
        a, b, high, low, services = peak
        print(f'첫 미달 {label} 5초 이내 인접 표본 중 최대 감소 {(high-low)/1024:.1f} MiB · Jetson {a:.3f}~{b:.3f}초')
        print_services(services)
  if earlier := info.get('earlier_boot'):
    print('부팅 일반 이력 · 이전 미달 진입 · 현재 연속 표본과 별개이며 별도 관측과 겹칠 수 있습니다.')
    for item in earlier:
      a, b = item['interval']
      print(f"Jetson {a:.3f}~{b:.3f}초 · 가용 RAM 감소 {item['drop_kb']/1024:.1f} MiB")
      print_entry(item['fields'], '부팅 감소 전후')
    if len(earlier) == 2:
      print(f"두 인접 구간의 총감소량 {sum(item['drop_kb'] for item in earlier)/1024:.1f} MiB")
  if info['available_mib'] is None:
    print('현재 여유 RAM 미확인')
  else:
    print('여유 RAM', info['available_mib'], 'MiB · 6656 MiB까지 부족량', info['shortfall_mib'], 'MiB')
  print('RAM 기준 충족 표본', info['above'], '/', info['valid'], '· 유효 표본 기준')
  if info['valid']:
    print('RAM 범위', info['min_mib'], '~', info['max_mib'], 'MiB · 기준 충족 최장 연속', info['longest'], '개 · 최근 연속', info['tail'], '개')
    if info.get('crossing'):
      start, end, before, after = info['crossing']
      print(f'Jetson 단조 시계 {start:.3f}~{end:.3f}초 · 최근 RAM 미달 진입 전후',
            f'{before/1024:.1f} → {after/1024:.1f} MiB · 감소 {(before-after)/1024:.1f} MiB · 원인 미확인')
      if combined := info.get('combined'):
        print(f'미달 진입과 바로 다음 구간을 포함한 총감소량 {combined[1]/1024:.1f} MiB · Jetson {start:.3f}~{combined[0]:.3f}초')
      if info.get('entry'):
        print_entry(info['entry'])
    if info['deficit']:
      count, span, change = info['deficit']
      print(f'최근 {count}개 표본 모두 RAM 기준 미달 · 처음과 끝 {span}초 · 가용량 변화 {change:+.1f} MiB')
      if part := info.get('subsequent'):
        print(f"이 구간 최대 부족량 {part['needed_mib']} MiB · Jetson {part['worst_s']:.3f}초 · 정수 올림")
        if part['trace_s'] is not None:
          print(f"이 구간에서 2초 미만 HUD 추적 기록이 처음 보인 표본 {part['trace_s']:.3f}초 · 시작 시각 미확인")
        if followup := part.get('followup'):
          a, b = followup['interval']
          print(f"미달 진입 직후 감소 {followup['drop_kb']/1024:.1f} MiB · Jetson {a:.3f}~{b:.3f}초 · 앞의 총감소량에 포함됩니다.")
          print_entry(followup['fields'], '직후 감소 전후')
        if 'interval' in part:
          a, b = part['interval']
          print(f"미달 구간 내 연속 표본 간 최대 감소 {part['drop_kb']/1024:.1f} MiB · Jetson {a:.3f}~{b:.3f}초")
          print_entry(part['fields'], '추가 감소 전후')
    print('과거 성능 기록으로 분리 시험대의 시작 조건을 승인하지 않습니다.')
  print('Jetson CPU %', info['loads'].get('cpu_busy_pct', '미확인'), 'GPU %', info['loads'].get('gpu_load_pct', '미확인'))
  for key, name in (('gaps', '패널 지연'), ('expired', '인코더 만료')):
    value = info[key]
    field = 'panel_gap_count' if key == 'gaps' else 'encoder_expired_count'
    if stop := info.get('counter_stops', {}).get(field):
      stamp, reason = stop
      print(f'{name} 합산 생략 · Jetson {stamp:.3f}초 표본 · {reason} · 실제 발생 시각 미확인')
    else:
      print(name, f'{value[1]}초 동안 {value[0]}회 증가' if value else '연속된 유효 표본 부족 또는 초기화')
  if info['changes']:
    print('Jetson 누적값 증가 구간 · 최근 최대 12건 · 표본 사이의 발생 순서는 미확인입니다.')
  for start, end, key, delta in info['changes'][-12:]:
    label = '패널 지연' if key == 'panel_gap_count' else '인코더 만료'
    print(f'Jetson 표본 {start:.3f}~{end:.3f}초 · {label} +{delta}회')
  print('검사 전후 NCM·7000번·HUD 세션 표본 일치 · 부팅 등록, Bulk 전송, GPU 시험은 실행하지 않았습니다.')


def renderer_agrees(peer, pipeline):
  # Old peers only provided hud_pipeline. A diagnostics block, when
  # present, comes from the very same STATE response, unlike telemetry.
  if 'hud_diagnostics' not in peer:
    return True
  diag = as_dict(peer['hud_diagnostics'])
  recovery = as_dict(diag.get('recovery'))
  return (recovery.get('available') is True and recovery.get('report_status') == 'fresh'
          and diag.get('renderer_running') is True and type(diag.get('renderer_pid')) is int
          and diag['renderer_pid'] == pipeline.get('renderer_pid'))


def renderer(value):
  peer = as_dict(value.get('peer'))
  pipeline = as_dict(peer.get('hud_pipeline'))
  boot = peer.get('jetson_boot_id')
  if (value.get('state') == 'connected' and pipeline.get('renderer_running') is True
      and isinstance(boot, str) and boot and type(peer.get('host_pid')) is int and peer['host_pid'] > 0
      and type(pipeline.get('renderer_pid')) is int and pipeline['renderer_pid'] > 0 and renderer_agrees(peer, pipeline)):
    return boot, peer['host_pid'], pipeline['renderer_pid']
  return None


def renderer_issue(value):
  """Describe this sample only. Never substitute a later, healthy renderer."""
  peer = as_dict(value.get('peer'))
  pipeline = as_dict(peer.get('hud_pipeline'))
  recovery = as_dict(as_dict(peer.get('hud_diagnostics')).get('recovery'))
  missing = []
  if value.get('state') != 'connected':
    missing.append('연결 미확인')
  if not isinstance(peer.get('jetson_boot_id'), str) or not peer['jetson_boot_id']:
    missing.append('부팅 ID 미확인')
  for title, pid in (('서버', peer.get('host_pid')), ('렌더러', pipeline.get('renderer_pid'))):
    if type(pid) is not int or pid <= 0:
      missing.append(title + ' PID 미확인')
  if pipeline.get('renderer_running') is not True:
    missing.append('실행 보고 꺼짐' if pipeline.get('renderer_running') is False else '실행 상태 미확인')
  if pipeline.get('renderer_running') is True and not renderer_agrees(peer, pipeline):
    missing.append('같은 응답의 렌더러 진단 누락 또는 불일치')
  status = recovery.get('report_status')
  if status in ('fresh', 'stale', 'missing'):
    missing.append('복구 기록 ' + status)
  return ' · '.join(missing)


def renderer_sample(sample, session, identity):
  """Return a bounded reason and optional cross-check, never raw telemetry."""
  seconds, now, _, value = sample
  updated = value.get('updated')
  if not number(updated) or not 0 <= now - updated <= 1.:
    return f'+{seconds}초 상태 시각 미확인 또는 유효 범위 초과', None
  if (value.get('pid'), value.get('connection_id')) != session:
    return f'+{seconds}초 콤마 HUD 세션 미확인 또는 변경', None
  if current := renderer(value):
    return ('', None) if current == identity else (f'+{seconds}초 Jetson 부팅 또는 프로세스 식별값 변경', None)
  peer = as_dict(value.get('peer'))
  hint = None
  if (identity and value.get('state') == 'connected' and type(peer.get('host_pid')) is int
      and (peer.get('jetson_boot_id'), peer['host_pid']) == identity[:2]):
    # Older displays read this report separately. Its PID can be stale and
    # must never stand in for a missing live renderer or restore a rate.
    recovery = as_dict(as_dict(peer.get('telemetry')).get('nexo_hud_recovery'))
    pid = recovery.get('renderer_pid')
    hint = '미확인' if type(pid) is not int or pid <= 0 else ('일치' if pid == identity[2] else '다름')
  return f'+{seconds}초 렌더러 정보 미확인 · {renderer_issue(value)}', hint


def renderer_stamp(sample, issue, hint):
  """Keep only the Jetson clock, never a copy of the whole STATE response."""
  peer = as_dict(sample[3].get('peer'))
  if issue:
    pipeline = as_dict(peer.get('hud_pipeline'))
    recovery = as_dict(as_dict(peer.get('hud_diagnostics')).get('recovery'))
    if (hint not in ('미확인', '일치') or recovery.get('report_status') != 'missing'
        or pipeline.get('renderer_pid') is not None or pipeline.get('renderer_running') is not None):
      return None
  return peer.get('jetson_state_mono')


def print_renderer_gap(samples):
  for i, (_, hint, _) in enumerate(samples):
    if hint is None:
      continue
    print(f'같은 서버에서 렌더러 확인 불가 {sum(h is not None for _, h, _ in samples)}개 표본 ·',
          f'첫 누락 시 별도 복구 기록 PID와 시작 PID 비교 {hint}')
    if i and i+1 < len(samples) and not samples[i-1][0] and not samples[i+1][0]:
      print('직전·직후 표본의 렌더러 식별값은 시작과 같습니다. 누락 중 실행 여부와 화면 표시는 미확인입니다.')
      a, b, c = (s[2] for s in samples[i-1:i+2])
      if (sum(bool(s[0]) for s in samples) == 1 and all(number(t) for t in (a, b, c))
          and a < b < c and c-a <= 1):
        print(f'Jetson 응답 시각 · 직전 → 누락 → 직후 {a:.4f} → {b:.4f} → {c:.4f}초')
        return a, c
    break
  return None


def trace_point(reply, elapsed):
  trace = as_dict(as_dict(reply).get('hud_pipeline_trace'))
  age = as_dict(reply).get('trace_age_s')
  keys = ('encoder_sent_count', 'encoder_expired_count', 'waiting_episodes', 'panel_gap_count', 'clock_generation')
  if (as_dict(reply).get('ok') is True and number(age) and number(elapsed) and age + elapsed < 5
      and age < 2 and number(trace.get('updated')) and trace.get('panel_gap_threshold_s') == .15
      and all(type(trace.get(k)) is int and 0 <= trace[k] < 1 << 63 for k in keys)):
    return (trace['updated'], *(trace[k] for k in keys))
  return None


def trace_rate(first, last, elapsed):
  if not first or not last or first[-1] != last[-1]:
    return None
  seconds, sent, expired, waiting, gaps = (b-a for a, b in zip(first[:-1], last[:-1], strict=True))
  if (seconds < 25 or not number(elapsed) or abs(seconds - elapsed) > 5 or min(sent, expired, waiting, gaps) < 0
      or sent > seconds * 120):
    return None
  return round(seconds, 2), sent, round(sent/seconds, 2), expired, waiting, gaps


def expiry_age(event):
  """FE only. Capture precedes encoded output by wait_ms in the same FIFO record."""
  wait, left = event.get('wait_ms'), event.get('lease_remaining_s')
  if (event.get('mode') != 'vehicle' or not number(wait) or wait > 500
      or type(left) not in (float, int) or not -.5 <= left <= 0):
    return None
  # The deployed producer rounds remaining seconds to four decimal places.
  inferred = 500 - wait - left*1000
  age, render = event.get('source_age_ms'), event.get('render_ms')
  if not 0 <= inferred <= 500 or ('source_age_ms' in event and
                                (not number(age) or age > 500 or abs(age-inferred) > .05011)):
    return None
  if 'render_ms' in event and (not number(render) or render > 500):
    return None
  return (age if age is not None else inferred), render


def trace_events(trace, first=None, *, ages=None):
  """Each kind has a cumulative counter and a suffix retained in the same locked snapshot."""
  events, end = trace.get('events'), trace['updated']
  if trace.get('version') != 2 or not isinstance(events, list) or len(events) > 48:
    return None
  result = {}
  kinds = {'panel_write_gap': 'panel_gap_count', 'encoder_expired': 'encoder_expired_count'}
  remaining = {k: trace[key] for k, key in kinds.items()}
  for i in range(len(events)-1, -1, -1):
    event = events[i]
    if not isinstance(event, dict) or not isinstance(event.get('kind'), str):
      return None
    kind, stamp = event['kind'], event.get('at_mono')
    if kind == 'wall_clock_step':
      # NEXO appends this marker and its triggering event under one lock.
      # Counts survive wall corrections. Only consume the verified suffix.
      trigger = events[i+1] if i+1 < len(events) else {}
      delta = event.get('delta_s')
      if (not number(stamp) or stamp > end + .0001 or type(delta) not in (int, float)
          or not number(abs(delta)) or abs(delta) < 30 or trace['clock_generation'] <= 0
          or not number(trigger.get('at_mono')) or trigger['at_mono'] != stamp
          or any(type(e.get('clock_generation')) is not int or e['clock_generation'] != trace['clock_generation']
                 for e in (event, trigger))):
        return None
      return result
    if kind not in kinds:
      continue
    if (remaining[kind] <= 0 or not number(stamp) or stamp > end + .0001
        or type(event.get('clock_generation')) is not int or event['clock_generation'] != trace['clock_generation']):
      return None
    if kind == 'panel_write_gap':
      duration = event.get('duration_s')
      if not number(duration) or not .15 <= duration <= stamp + .0001:
        return None
      detail = duration
    else:
      wait = event.get('wait_ms')
      detail = wait if number(wait) and wait <= stamp * 1000 + .1 else None
      if ages is not None and detail is not None:
        ages.setdefault(remaining[kind], set()).add((stamp, detail, expiry_age(event)))
    result[kind, remaining[kind]] = (stamp, detail, False)
    remaining[kind] -= 1

  def same_generation(key, stamp):
    # Summaries have no generation. After wall correction, require both a
    # new count and a timestamp beyond the first read's rounding boundary.
    return (trace['clock_generation'] == 0 or
            (first is not None and first['clock_generation'] == trace['clock_generation']
             and trace[key] > first[key] and stamp > first['updated'] + .0001))

  # Gear events can evict both kinds. Retain only the latest evidence from
  # the separate snapshot fields, never extrapolate earlier occurrences.
  gap = as_dict(trace.get('last_gap'))
  start, stop, duration = (gap.get(k) for k in ('start_mono', 'end_mono', 'duration_s'))
  if (trace['panel_gap_count'] and gap.get('evidence') == 'completed_frame_gap' and gap.get('physical_hud_verified') is False
      and all(number(t) for t in (start, stop, duration)) and stop <= end and stop - start > .15
      and abs(stop - start - duration) <= .0001 and same_generation('panel_gap_count', stop)):
    result.setdefault(('panel_write_gap', trace['panel_gap_count']), (round(stop, 4), duration, True))
  age = trace.get('encoder_last_expiry_age_s')
  if trace['encoder_expired_count'] and number(age) and age <= end and same_generation('encoder_expired_count', end - age):
    result.setdefault(('encoder_expired', trace['encoder_expired_count']), (round(end - age, 4), None, True))
  return result


def _passive_intervals(info, end):
  # A retained passive crossing survives recovery, missing full samples
  # and rotation of the 5 s history. Prefer its shorter intervals when
  # an event also belongs to a wider interval. Do not extend any streak.
  intervals = []
  if pair := info.get('boot_detail'):
    peaks = as_dict(info.get('boot_peaks'))
    for label, detail in (('진입 전 감소', peaks.get('before')), ('미달 진입', pair), ('진입 후 감소', peaks.get('after'))):
      if detail and detail[1] <= min(end, 90):
        intervals.append((f'부팅 별도 관측 · {label} {detail[0]:.3f}~{detail[1]:.3f}초', detail[:2]))
  return intervals


def print_boot_modes(info, trace, elapsed):
  """One fresh Jetson trace can show mode changes even if a rate is unavailable."""
  window = info.get('crossing')
  end = trace['updated']
  intervals = _passive_intervals(info, end)
  for item in info.get('earlier_boot', ()):
    a, b = item['interval']
    if b <= end:
      intervals.append((f'부팅 일반 이력 · {a:.3f}~{b:.3f}초', (a, b)))
  if window and window[1] <= min(end, 90):
    intervals.append(('RAM 미달 진입', window[:2]))
    part = as_dict(info.get('subsequent'))
    for label, item in (('RAM 미달 진입 직후 감소', as_dict(part.get('followup'))), ('RAM 추가 감소', part)):
      interval = item.get('interval')
      if interval and window[1] <= interval[0] < interval[1] <= min(end, 90):
        intervals.append((label, interval))
  if (not intervals or not number(elapsed) or not -20 <= info['window'][1] - end <= elapsed + 2
      or trace_events(trace) is None):
    return
  modes = []
  for event in reversed(trace['events']):
    kind = event['kind']
    if kind == 'wall_clock_step':
      break
    if kind not in ('input_mode', 'panel_content_changed'):
      continue
    at, generation = event.get('at_mono'), event.get('clock_generation')
    if (type(generation) is not int or generation != trace['clock_generation']
        or not number(at) or at > end + .0001):
      return
    mode = event.get('mode')
    if mode in ('vehicle', 'waiting_data'):
      name = '차량' if mode == 'vehicle' else '대기'
      if mode == 'waiting_data' and event.get('reason') in ('encoded_vehicle_expired', 'tcp_interrupted'):
        name += ' · ' + event['reason']
      modes.append((at, '입력' if kind == 'input_mode' else '패널 전송', name))
  for label, (a, b) in intervals:
    events = [row for row in modes if a + .001 < row[0] < b - .001]
    if events:
      modes = [row for row in modes if row not in events]
      print(label, '구간에 남아 있는 HUD 상태 변경 · 종료 시점 기록만 사용 · 메모리 감소 원인 미확인')
      for at, stage, name in sorted(events)[:8]:
        print(f'Jetson {at:.4f}초 · {stage} · {name}')


def print_timeline(info, first, last, elapsed):
  """Compare Jetson monotonic times only. History samples lag the trace read."""
  low, high = info['window']
  if (info['gaps'] is None or info['expired'] is None or not number(elapsed)
      or (first is not None and first['clock_generation'] != last['clock_generation'])
      or not -20 <= high - last['updated'] <= elapsed + 2):
    print('Jetson의 연속 이력 또는 추적 시각을 확인할 수 없어 대조를 생략합니다.')
    return
  records = {}
  intervals = {}
  ages = {}
  for trace in ((first, last) if first is not None else (last,)):
    batch = trace_events(trace, first, ages=ages)
    if batch is None:
      print('HUD 이벤트 형식 또는 시계 세대가 달라 순서를 확인하지 못했습니다.')
      return
    for row in trace['events']:
      if (isinstance(row, dict) and row.get('kind') == 'panel_write_gap'
          and row.get('clock_generation') == trace['clock_generation'] and number(row.get('at_mono'))
          and number(row.get('duration_s'))):
        capture, ready = row.get('capture_gap_ms'), row.get('encoded_gap_ms')
        if all(number(t) and 0 < t <= row['at_mono'] * 1000 + .1 for t in (capture, ready)):
          submit = (row.get('previous_submit_ms'), row.get('submit_ms'), row.get('submit_gap_ms'))
          if not all(number(t) and 0 <= t <= row['at_mono'] * 1000 + .1 for t in submit) or not (submit[2] > 0 and submit[2] >= submit[1]):
            submit = None
          prep = (row.get('previous_yuv_ms'), row.get('yuv_ms'))
          if submit is None or not all(number(t) and 0 <= t <= submit[i] for i, t in enumerate(prep)):
            prep = None
          render = tuple(row.get(k) for k in ('render_start_gap_ms', 'previous_render_ms', 'render_ms', 'previous_check_ms', 'check_ms'))
          # Rounded event times must still reconstruct the capture interval of this pair.
          if not (row.get('mode') == 'vehicle' and all(number(t) and 0 <= t <= row['at_mono'] * 1000 + .1 for t in render)
                  and render[1] + render[3] <= render[0] + .001 and max(render[1] + render[3], render[2] + render[4]) < 500
                  and abs(render[0] + render[2] + render[4] - render[1] - render[3] - capture) < .001):
            render = None
          intervals.setdefault((row['at_mono'], row['duration_s']), set()).add((capture, ready, submit, prep, render))
    for key, event in batch.items():
      prior = records.get(key)
      if prior and abs(prior[0] - event[0]) > .0002:
        print('같은 HUD 누적 번호의 시각이 달라 순서를 확인하지 못했습니다.')
        return
      if not prior or not event[2]:
        records[key] = event

  if first is None:
    print('렌더러 정보 한 표본 누락 · 종료 시점 추적만 표시합니다. 두 조회 사이의 연속성은 미확인입니다.')
  print(f'Jetson 단조 시계 · 성능 이력 {low:.3f}~{high:.3f}초 · HUD 추적 종료 {last["updated"]:.4f}초')
  if last['clock_generation']:
    print('벽시계 보정 후 같은 세대로 확인된 기록만 표시합니다. 보정 전후를 구분할 수 없는 요약값은 제외합니다.')
  drops = _passive_intervals(info, last['updated'])
  if info.get('crossing'):
    drops.append(('RAM 미달 진입', info['crossing'][:2]))
  for (kind, count), (stamp, value, summary) in sorted(records.items(), key=lambda item: item[1][0])[-12:]:
    source = '요약값' if summary else '이벤트'
    if stamp < low or stamp > high:
      source += ' · 이력 표본 시각 범위 밖'
    elif not summary:
      # Panel events mark the end of an interval. Ignore partial overlaps
      # and ambiguous rounding near the history sample boundaries.
      onset = stamp - value if kind == 'panel_write_gap' else stamp
      for label, (a, b) in drops:
        if a + .001 < onset and stamp < b - .001:
          source += f' · {label} 표본 사이'
          break
    if kind == 'panel_write_gap':
      print(f'약 {max(0, stamp-value):.4f}~{stamp:.4f}초 · 패널 쓰기 간격 #{count} {value*1000:.1f}ms · {source}')
      stages = intervals.get((stamp, value))
      if not summary and stages and len(stages) == 1:
        capture, ready, submit, prep, render = next(iter(stages))
        print(f'같은 두 프레임의 간격 · 캡처 {capture:.2f}ms · 인코더 출력 {ready:.2f}ms · 패널 쓰기 완료 {value*1000:.2f}ms')
        if render is not None:
          start, before, after, checked, rechecked = render
          print(f'렌더 시작 간격 {start:.2f}ms · 입력 조회 포함 렌더 {before:.2f} → {after:.2f}ms · 재확인 {checked:.2f} → {rechecked:.2f}ms')
        if submit is not None:
          print(f'FFmpeg 입력 호출 소요 {submit[0]:.2f} → {submit[1]:.2f}ms · 두 호출의 반환 간격 {submit[2]:.2f}ms')
          if prep is not None:
            print(f'입력 호출부터 YUV 준비까지 {prep[0]:.2f} → {prep[1]:.2f}ms · ' +
                  f'준비부터 반환까지 {submit[0]-prep[0]:.2f} → {submit[1]-prep[1]:.2f}ms · 스케줄 대기 포함')
    else:
      wait = '' if value is None else f' · 대기 {value:.2f}ms'
      print(f'약 {stamp:.4f}초 · 인코더 만료 #{count}{wait} · {source}')
      if not summary and len(ages.get(count, ())) == 1:
        at, delay, evidence = next(iter(ages[count]))
        if evidence and (at, delay) == (stamp, value):
          age, render = evidence
          stage = '' if render is None else f' · 렌더링 {render:.2f}ms'
          print(f'같은 프레임의 캡처 시점 보정 입력 경과 약 {age:.1f}ms{stage} · 실제 화면 지연 미확인')
  if not records:
    print('시간을 확인할 수 있는 지연·만료 기록이 없습니다.')
  print('최근 최대 12건을 종료 시각순으로 표시합니다. 누락되거나 반올림 경계에 있는 사건의 순서는 미확인입니다.')
  print('이력 증가 구간은 표본 기준입니다. 동일 사건·CPU 원인·실제 화면 정지는 확인할 수 없습니다.')


def startup_detail(pair, stamp, label):
  if not number(stamp) or not isinstance(pair, list) or len(pair) != 2:
    return
  for item in pair:
    if (not isinstance(item, list) or len(item) != 4 or not number(item[0]) or item[0] > stamp
        or not all(type(kb) is int and 0 < kb <= 16 << 20 for kb in item[1:]) or item[2] < item[1]):
      return
  (a, rss, peak, ram), (b, rss2, peak2, ram2) = pair
  if a <= b and peak <= peak2:
    print(f'Jetson {a:.3f}~{b:.3f}초 · {label} 전후(MiB) · RSS {rss/1024:.1f} → {rss2/1024:.1f} ·',
          f'누적 최대 RSS {peak/1024:.1f} → {peak2/1024:.1f} · 시스템 가용 RAM {ram/1024:.1f} → {ram2/1024:.1f}')
    return True


def print_renderer_start(trace, identity, observed=None):
  info = as_dict(trace.get('startup_memory'))
  if not identity or type(info.get('pid')) is not int or info['pid'] != identity[2]:
    return
  pair = [as_dict(info.get(key)) for key in ('imports', 'ready')]
  if not startup_detail([p.get('memory') for p in pair], trace.get('updated'), '렌더러 모듈 로드부터 힙 정리까지'):
    return
  print_services(service_pairs(pair))
  if not observed or 'start_assets' not in observed:
    print_assets(info, trace.get('updated'))
  captures = info.get('captures')
  if isinstance(captures, list) and len(captures) <= 2:
    previous, last = pair[1]['memory'][0], 0
    for row in captures:
      row = as_dict(row)
      n, at, ms = row.get('index'), row.get('at'), row.get('elapsed_ms')
      stages = as_dict(row.get('stages'))
      if (type(n) is not int or not last < n <= 2 or not number(at) or not previous <= at <= trace['updated']
          or not number(ms) or ms > 60000 or not number(stages.get('draw'))):
        break
      names = (('target', '화면 버퍼'), ('draw', '그리기'), ('text', '글자 캐시'),
               ('portrait', '회전 버퍼'), ('rotate', '회전'), ('readback', '픽셀 읽기'))
      parts = [f'{label} {stages[k]:.2f}' for k, label in names if number(stages.get(k)) and stages[k] <= ms]
      if stages['draw'] <= ms:
        print(f'Jetson {at:.4f}초 · 초기 캡처 #{n} {ms:.2f}ms · 인코딩 전 단계(ms) ·', ' / '.join(parts))
      previous, last = at, n
  print('렌더러 시작 구간 표본입니다. 시스템 가용량 변화의 원인이나 빌드 가능 여부를 확정하지 않습니다.')


def print_assets(pipeline, stamp):
  for key, label in (('start_assets', '렌더러 초기화'), ('start_font', '한글 글꼴 로드')):
    startup_detail(pipeline.get(key), stamp, label)
  converted, ms = pipeline.get('start_font_r8'), pipeline.get('start_font_copy_ms')
  if type(converted) is int and converted in (0, 1) and number(ms) and ms < 60000:
    rows = pipeline.get('start_font_rows')
    mode = 'R8 전환' if converted else '기존 형식 유지'
    if converted and type(rows) is int and rows in (2048, 4096):
      mode += f' · 텍스처 64 → {rows//128}MiB'
    print(f'한글 글꼴 {mode} · 초기 처리 {ms:.2f}ms · 실제 여유 RAM은 별도 측정합니다.')


def memory_detail(reply, *, initial=False):
  perf = as_dict(as_dict(reply).get('performance'))
  rows = perf.get('processes')
  if as_dict(reply).get('ok') is not True or perf.get('read_only') is not True or not isinstance(rows, list):
    print('Jetson 서비스 메모리 미확인')
    return
  memory = as_dict(perf.get('memory'))
  total, free = memory.get('memtotal_kb'), memory.get('memavailable_kb')
  if type(total) is int and type(free) is int and 0 < free <= total <= 16 * 1024**2:
    delta = free - 6656 * 1024
    print('관측 시작 전 가용 RAM' if initial else '성능 조회 시 가용 RAM', free // 1024, 'MiB · 6656 MiB 기준',
          '부족' if delta < 0 else '여유', math.ceil(-delta / 1024) if delta < 0 else delta // 1024, 'MiB')
    swap, unused = memory.get('swaptotal_kb'), memory.get('swapfree_kb')
    if type(swap) is int and type(unused) is int and 0 <= unused <= swap <= 64 * 1024**2:
      print('스왑 사용량', round((swap-unused)/1024, 1), 'MiB · 가용 RAM에 더하지 않습니다.')
    print('단일 표본으로 빌드를 시작하지 않습니다. 이전 기록과 측정 시점이 다릅니다.')
  else:
    print('관측 시작 전 가용 RAM 미확인' if initial else '성능 조회 시 가용 RAM 미확인')
  pipeline = as_dict(perf.get('hud_pipeline'))
  print_assets(pipeline, perf.get('sample_monotonic'))
  before, after, ms = (pipeline.get(k) for k in ('start_trim_before_kb', 'start_trim_after_kb', 'start_trim_ms'))
  if all(type(v) is int and 0 < v <= 16 << 20 for v in (before, after)) and number(ms) and ms < 60000:
    print(f'렌더러 시작 시 힙 정리 전후 RSS {before/1024:.1f} → {after/1024:.1f} MiB · {ms:.2f}ms')
  names = {'carrot-jetlink.service': 'Jetlink', 'carrot-jetlink-hud.service': 'HUD', 'nexo-hud-renderer': 'HUD 렌더러'}
  for row in rows[:16]:
    name = as_dict(row).get('service')
    if not isinstance(name, str) or name not in names:
      continue
    values = {k: round(row[k]/1024, 1) for k in ('rss_kb', 'pss_kb', 'private_dirty_kb', 'swap_kb')
              if type(row.get(k)) is int and 0 <= row[k] <= 16 * 1024**2}
    if values:
      print(names[name], '메모리(MiB)', {k[:-3]: v for k, v in values.items()})


def memory_point(reply, identity):
  """Use the Jetson clock and a single renderer lifetime. No history/cache arithmetic."""
  perf = as_dict(as_dict(reply).get('performance'))
  mem = as_dict(perf.get('memory'))
  stamp, rows = perf.get('sample_monotonic'), perf.get('processes')
  total, available = mem.get('memtotal_kb'), mem.get('memavailable_kb')
  if (not identity or as_dict(reply).get('ok') is not True or perf.get('read_only') is not True
      or not number(stamp) or not isinstance(rows, list) or len(rows) > 16
      or type(total) is not int or type(available) is not int or not 0 < available <= total <= 16 << 20):
    return None
  renderers = [r for r in rows if as_dict(r).get('service') == 'nexo-hud-renderer']
  if len(renderers) != 1 or type(renderers[0].get('pid')) is not int or renderers[0]['pid'] != identity[2]:
    return None
  values = {'가용 RAM': available}
  for source, fields in ((mem, (('캐시', 'cached'), ('회수 가능 슬래브', 'sreclaimable'))),
                         (renderers[0], (('렌더러 PSS', 'pss'), ('렌더러 익명', 'anonymous'),
                                         ('렌더러 파일 매핑', 'file'), ('렌더러 공유 메모리', 'shared'),
                                         ('렌더러 전용 변경 페이지', 'private_dirty'), ('렌더러 최대 RSS', 'peak_rss')))):
    for label, key in fields:
      value = source.get(key + '_kb')
      if type(value) is int and 0 <= value <= total:
        values[label] = value
  return identity, stamp, total, values


def memory_change(first, last, elapsed):
  if not first or not last or first[0] != last[0] or first[2] != last[2] or not number(elapsed):
    return False
  delta = last[1] - first[1]
  if not 25 <= delta <= 65 or abs(delta - elapsed) > 5:
    return False
  print(f'동일 HUD 렌더러 {delta:.1f}초간 메모리 변화(MiB) · 캐시와 스왑을 가용량에 합산하지 않습니다.')
  for label, value in first[3].items():
    if label in last[3]:
      end = last[3][label]
      print(f'{label} {value/1024:.1f} → {end/1024:.1f} ({(end-value)/1024:+.1f})')
  return True


def system_evidence(reply, elapsed):
  if as_dict(reply).get('ok') is not True or reply.get('read_only') is not True:
    return False
  hud, net, apt = (as_dict(reply.get(k)) for k in ('hud', 'ncm', 'apt_pressure'))
  for label, value in (('Jetson NCM 서비스 버전 일치', net.get('worker_revision_matches_installed')),
                       ('표시 전용 설정', hud.get('display_only_configured')),
                       ('HUD 경로 추론 비활성 관측', hud.get('display_path_inference_off_observed'))):
    print(label, value if type(value) is bool else '미확인')
  age = apt.get('age_s')
  if not number(age) or not number(elapsed) or age + elapsed >= 65:
    print('최근 APT 정리 기록 미확인')
  else:
    print(f'APT 기록 경과 상한 {age+elapsed:.1f}초 · 기존 기록만 조회했습니다.')
    for label, key in (('정리 후보', 'candidate_bytes'), ('제거', 'removed_bytes'), ('당시 부족량', 'shortfall_bytes')):
      size = apt.get(key)
      print(label, f'{size/1048576:.1f} MiB' if type(size) is int and 0 <= size <= 16 << 30 else '미확인')
    if apt.get('state') == 'no_volatile_apt_cache' and type(apt.get('candidate_bytes')) is int and apt['candidate_bytes'] == 0:
      print('RAM에 남은 APT 정리 후보가 없습니다.')
  return True


def remote_profile(*, fe=False):
  before = link_identity()
  identity = renderer(status())
  if not before:
    print('NCM·7000번·표시 전용 HUD 연결을 확인할 수 없습니다.')
    return False
  token = management_token()
  if not token:
    return False

  def request(action):
    if action in READ_ACTIONS and link_identity() == before:
      reply = query_7000(token=token, action=action)
      if link_identity() == before:
        return reply
    print('NCM·7000번·HUD 세션이 바뀌었거나 상태가 오래되어 추가 조회를 중단합니다.')
    return None

  if fe:
    print('원격 시동 중에도 상태만 조회합니다. 빌드·추론·캐시 정리·USB 재연결은 실행하지 않습니다.')
    started = time.monotonic()
    if not system_evidence(request('offroad_system_status'), time.monotonic() - started):
      print('Jetson 시스템 기록을 확인할 수 없어 중단합니다.')
      return False
    begin = time.monotonic()
    initial = request('performance')
    if not initial:
      return False
    # A later reconnect invalidates the delta, but must not erase this reading.
    memory_detail(initial, initial=True)
    point = memory_point(initial, identity)
  start = time.monotonic()
  reply = request('hud_trace')
  if not reply:
    return False
  first = trace_point(reply, time.monotonic() - start)
  first_trace = as_dict(reply).get('hud_pipeline_trace')
  lost = '' if identity and renderer(status()) == identity else '시작 시 렌더러 정보 미확인 또는 변경'
  same_start = not lost
  renderer_samples = []

  def samples():
    nonlocal lost
    for sample in observe():
      result = renderer_sample(sample, before[2:], identity)
      renderer_samples.append((*result, renderer_stamp(sample, *result)))
      lost = lost or result[0]
      yield sample

  analyze(samples())
  gap = print_renderer_gap(renderer_samples)
  start2 = time.monotonic()
  reply = request('hud_trace')
  if not reply:
    return False
  last = trace_point(reply, time.monotonic() - start2)
  same_end = identity is not None and renderer(status()) == identity
  if not lost and not same_end:
    lost = '종료 시 렌더러 정보 미확인 또는 변경'
  consistent = trace_rate(first, last, start2 - start)
  rate = consistent if not lost else None
  if rate:
    seconds, sent, hz, expired, waiting, gaps = rate
    print('H.264 전송 완료', seconds, '초 동안', sent, '회 · 초당', hz, '회 · 대기 화면 포함 · 실제 패널 FPS 미검증')
    print('해당 구간 인코더 만료', expired, '회 · 대기 진입', waiting, '회 · 패널 쓰기 간격 150ms 초과', gaps, '회')
  else:
    reason = lost or ('추적 시각 또는 카운터 미확인' if not first or not last else
                      '시계 세대 변경' if first[-1] != last[-1] else '추적 기간 또는 전송 카운터 불일치')
    print('전송 속도 판정 생략 ·', reason)
  end = time.monotonic()
  detail = request('performance')
  if not detail:
    return False
  memory_detail(detail)
  if fe and rate and renderer(status()) == identity:
    print_renderer_start(reply['hud_pipeline_trace'], identity, as_dict(as_dict(detail.get('performance')).get('hud_pipeline')))
  if fe:
    final = memory_point(detail, renderer(status()))
    if lost or not memory_change(point, final, end - begin):
      print('동일 시간대의 렌더러 표본이 부족하여 메모리 변화는 미확인입니다.')
    print('원격 관측값으로 Offroad 또는 엔진 빌드를 승인하지 않습니다.')
  started = time.monotonic()
  info = history_summary(request('performance_history'), time.monotonic() - started)
  if not info:
    print('Jetson 최신 기록 또는 기존 연결이 확인되지 않았습니다.')
    return False
  print_history(info)
  if last and same_end and renderer(status()) == identity and link_identity() == before:
    elapsed = time.monotonic() - start2
    if fe:
      print_boot_modes(info, reply['hud_pipeline_trace'], elapsed)
    if rate:
      print_timeline(info, first_trace, reply['hud_pipeline_trace'], elapsed)
    elif fe and same_start and gap and consistent and first[0] < gap[0] < gap[1] < last[0]:
      # No rate, memory delta or merged event sequence across an unknown renderer.
      print_timeline(info, None, reply['hud_pipeline_trace'], elapsed)
  return info['available_mib'] is not None


def parked_ai():
  token = management_token()
  if not token:
    return False
  reply = query_7000(token=token)
  if reply is None:
    return False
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


def usb_issues(net, previous):
  issues = []
  for i, name in enumerate(('ifindex', 'carrier', 'carrier_changes')):
    if not net[i]:
      issues.append(f'USB {name} 미확인')
    elif i == 1 and net[i] != '1':
      issues.append('USB carrier 비활성')
    elif previous and net[i] != previous[i]:
      issues.append(f'USB {name} 변경')
  return issues


def link_sample(previous=None):
  """Do not re-read the status file after rejection. A later healthy record can hide a transient failure."""
  net = usb()
  sockets = listeners()
  snap = status()
  updated = snap.get('updated')
  peer = as_dict(snap.get('peer'))
  pid, session = snap.get('pid'), snap.get('connection_id')
  issues = usb_issues(net, previous[0] if previous else None)
  for i, (label, current, present) in enumerate((
      ('7000번 리스너', sockets, bool(sockets)), ('HUD PID', pid, type(pid) is int and pid > 0),
      ('HUD 세션', session, bool(session))), 1):
    if not present:
      issues.append(f'{label} 미확인')
    elif previous and current != previous[i]:
      issues.append(f'{label} 변경')
  age = time.monotonic() - updated if number(updated) else None
  if age is None:
    issues.append('상태 기록 시각 미확인')
  elif not 0 <= age <= 1:
    issues.append('상태 기록이 미래' if age < 0 else '상태 기록이 오래됨')
  if snap.get('state') != 'connected':
    issues.append('연결 상태 미확인')
  if peer.get('display_only') is not True:
    issues.append('표시 전용 미확인')
  if snap.get('inference_enabled') is not False:
    issues.append('추론 비활성 미확인')
  if snap.get('hud_rx_confirmed') is not True:
    issues.append('HUD 수신 미확인')
  if ai_flags()[2] != '없음':
    issues.append('Jetlink 비활성 미확인')
  if issues:
    if age is not None:
      issues.append(f'기록 경과 {age:.6g}초')
    return None, ' · '.join([*issues, receipt_detail(snap)])
  return (net, sockets, pid, session), ''


def link_identity():
  return link_sample()[0]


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
  parser.add_argument('--hud-gap', action='store_true', help='콤마에 남은 HUD 입력 중단·패널 쓰기 간격·밝기 요청 기록만 조회합니다.')
  parser.add_argument('--remote-fe', action='store_true', help='원격 시동 중 HUD·NCM·RAM 변화와 기존 APT 기록만 읽습니다.')
  parser.add_argument('--remote-profile', action='store_true', help='원격 시동 중 HUD 전송 횟수와 Jetson RAM 기록을 조회합니다.')
  parser.add_argument('--remote-status', action='store_true', help='원격 시동 중 로컬 상태와 Jetson의 기존 성능 기록만 조회합니다.')
  parser.add_argument('--ai-status-only', action='store_true', help='30초 관측과 USB 검사 없이 기존 정차 전용 AI 상태만 조회합니다.')
  parser.add_argument('--parked-ai', action='store_true', help='관측 후 7000번 서버의 기존 정차 전용 AI 준비 조회를 요청합니다.')
  parser.add_argument('--persistent-bulk', action='store_true', help='AI 준비 조회 후 양쪽 등록과 부팅을 확인하고 조건 충족 시에만 왕복합니다.')
  args = parser.parse_args()
  if args.hud_gap:
    if sum(vars(args).values()) != 1:
      parser.error('--hud-gap은 단독으로 사용해 주세요.')
    value = status()
    updated = value.get('updated')
    if not number(updated) or not 0 <= time.monotonic() - updated <= 1:
      print('최근 콤마 HUD 상태가 없어 판정을 생략합니다.')
      return 1
    hud_gap_summary(value)
    return 0
  if args.remote_fe:
    if sum(vars(args).values()) != 1:
      parser.error('--remote-fe는 단독으로 사용해 주세요.')
    return 0 if remote_profile(fe=True) else 1
  if args.remote_profile:
    if args.remote_status or args.ai_status_only or args.persistent_bulk or args.parked_ai:
      parser.error('--remote-profile은 단독으로 사용해 주세요.')
    return 0 if remote_profile() else 1
  if args.remote_status:
    if args.ai_status_only or args.persistent_bulk or args.parked_ai:
      parser.error('--remote-status는 단독으로 사용해 주세요.')
    return 0 if remote_status() else 1
  if args.ai_status_only:
    if args.persistent_bulk or args.parked_ai:
      parser.error('--ai-status-only 옵션은 단독으로 사용해 주세요.')
    return 0 if parked_ai() else 1
  before = link_identity() if args.persistent_bulk else None
  analyze(observe())
  if (args.parked_ai or args.persistent_bulk) and not parked_ai():
    return 1
  return persistent_bulk(before) if args.persistent_bulk else 0


if __name__ == '__main__':
  raise SystemExit(main())
