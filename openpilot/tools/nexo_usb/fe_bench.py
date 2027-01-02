"""Run one pinned FE inspection or an explicit detached-bench trial over the existing NCM link."""
import argparse
import base64
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import select
import shlex
import subprocess
import time
import types
import zipfile

RESEARCH_REF = 'refs/remotes/origin/research/nexo-fe-hud-ai-parity'
MODEL = 'f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'
MODULES = ('fe_study', 'carrot_external_stage', 'hud_memory', 'fe_ort', 'fe_gelu', 'fe_jetlink', 'engine_experiments', 'model_accuracy', 'engine_candidates',
           'prepare_engine', 'onnx_inputs', 'onnx_contract', 'trt_observation', 'trt_diagnostics',
           'trt_conv_gelu_experiment', 'ssh_preflight', 'nexo_n16_trt_memory', 'nexo_n16_parser_memory',
           'nexo_n16_candidate_strong_precision', 'fe_continuous')
# The detached archive loads the continuous driver under the same pinned package as fe_study.
FILES = ('nexo_usb/fe_check.py', 'jetson/LICENSE.jetlink',
         *('nexo_usb/fe_continuous.py' if name == 'fe_continuous' else f'jetson/{name}.py' for name in MODULES))
PAYLOAD_SHA = 'c37774f46ba1818f519cd0c8f05554de10abafca47ddbc133085eca8615c7a94'


class Stop(RuntimeError):
  pass


def fingerprint(files):
  digest = hashlib.sha256()
  for name in FILES:
    data = files[name]
    digest.update(name.encode() + b'\0' + len(data).to_bytes(8, 'big') + data)
  return digest.hexdigest()


def bundle(files):
  if fingerprint(files) != PAYLOAD_SHA:
    raise Stop('검사 파일 지문이 일치하지 않습니다.')
  check = types.ModuleType('fe_check')
  exec(compile(files[FILES[0]], FILES[0], 'exec'), check.__dict__)
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as archive:
    for name in FILES[1:]:
      archive.writestr(Path(name).name, files[name])
  return check, buf.getvalue()


def sources(rev):
  if not re.fullmatch('[a-f0-9]{40}', rev):
    raise Stop('검사 버전을 확인하세요.')
  # FETCH_HEAD is shared with concurrent management fetches. Resolve only the
  # explicit research branch, then pin all ancestry and blob reads to object IDs.
  def git(*args):
    return subprocess.check_output(['git', '--no-replace-objects', *args], timeout=15,
                                   stdin=subprocess.DEVNULL, stderr=subprocess.PIPE)
  stage = '연구 브랜치 확인'
  try:
    tip = git('show-ref', '--verify', '--hash', RESEARCH_REF).strip()
    if not re.fullmatch(b'[a-f0-9]{40}', tip):
      raise Stop('Git 연구 브랜치의 커밋 형식이 올바르지 않습니다.')
    stage = '검사 버전 이력 확인'
    git('merge-base', '--is-ancestor', rev, tip.decode('ascii'))
    stage = '검사 파일 읽기'
    files = {name: git('cat-file', 'blob', f'{rev}:openpilot/tools/{name}') for name in FILES}
  except subprocess.TimeoutExpired as exc:
    raise Stop(f'Git {stage} 시간 초과 · SSH를 시작하지 않았습니다.') from exc
  except (OSError, subprocess.CalledProcessError) as exc:
    raise Stop(f'Git {stage} 실패 · 연구 브랜치를 다시 가져오세요. SSH를 시작하지 않았습니다.') from exc
  return bundle(files)


def bootstrap(expected, run, wait_memory, paced=False, *, parked=False, resources=False):
  """Sent as source. Keep the control pipe open after receiving the archive."""
  import base64
  import hashlib
  import json
  import os
  from pathlib import Path
  import sys
  import tempfile
  from contextlib import ExitStack
  try:
    # This function is sent alone. Reject unknown modes before loading any code.
    if (type(run) is not bool or (type(paced) is not bool and not (type(paced) is str and paced == 'continuous'))
        or (paced and not run) or (run and wait_memory) or (resources and not parked)
        or (parked and (run or wait_memory or paced))):
      raise ValueError
    os.umask(0o077)
    if os.geteuid() == 0 or not sys.flags.isolated or not sys.dont_write_bytecode:
      raise PermissionError
    root = Path('/opt/carrot-jetlink')
    release = (root/'current').resolve(strict=True)
    if release.parent != root/'releases' or Path(sys.prefix).resolve() != (root/'venv').resolve(strict=True):
      raise ValueError
    data = base64.b64decode(sys.stdin.buffer.readline(262144).removesuffix(b'\n'), validate=True)
    if hashlib.sha256(data).hexdigest() != expected:
      raise ValueError
    with ExitStack() as stack:
      if parked:
        # An anonymous in-memory file disappears even if the session is killed.
        stream = stack.enter_context(os.fdopen(os.memfd_create('fe-inspection'), 'wb'))
        stream.write(data)
        stream.flush()
        archive = Path('/proc/self/fd')/str(stream.fileno())
      else:
        tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix='nexo-fe-', dir='/dev/shm'))
        archive = Path(tmp)/'study.zip'
        archive.write_bytes(data)
      del data  # Only the verified archive is needed during admission and fork.
      os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
      sys.path.insert(0, str(release))
      import openpilot.tools.jetson as package
      if Path(package.__file__).resolve().parent != release/'openpilot/tools/jetson':
        raise ImportError
      package.__path__.insert(0, str(archive))
      from openpilot.tools.jetson import fe_study
      if Path(fe_study.__file__).parent != archive or (root/'current').resolve(strict=True) != release:
        raise ImportError
      if parked:
        return fe_study.parked_main(resources=resources)
      fe_study.main(run, wait_memory, paced)
  except Exception as exc:
    print(json.dumps(dict(phase='bootstrap', reason=type(exc).__name__, synthetic_passed=False)), flush=True)


def exchange(peer, data, guard, timeout, *, parked=False):
  # Nonblocking writes ensure that a stalled SSH handshake cannot stall the
  # local safety monitor. EOF on this pipe revokes the remote worker lease.
  outgoing = memoryview(base64.b64encode(data) + b'\n')
  if len(outgoing) >= 262144:
    raise Stop('시험 코드 크기가 한도를 초과했습니다.')
  os.set_blocking(peer.stdin.fileno(), False)
  start = time.monotonic()
  progress = start + 30
  response = bytearray()
  while True:
    guard()
    now = time.monotonic()
    if now - start >= timeout:
      raise Stop('Jetson 응답 대기 시간을 초과했습니다.')
    if now >= progress:
      mode = 'P단·주차 브레이크' if parked else 'Offroad'
      print(f'Jetson 응답 대기 {int(now-start)}초 · {mode} 및 HUD 연결 감시 중', flush=True)
      progress = now + 30
    readable, writable, _ = select.select([peer.stdout], [peer.stdin] if outgoing else [], [], .05 if parked else .2)
    if readable:
      chunk = os.read(peer.stdout.fileno(), 16385)
      if not chunk:
        break
      response.extend(chunk)
      if len(response) > 16384:
        raise Stop('Jetson 응답 크기가 한도를 초과했습니다.')
    if writable:
      outgoing = outgoing[os.write(peer.stdin.fileno(), outgoing[:4096]):]
  if peer.wait(timeout=3) != 0 or outgoing or not response:
    raise Stop('Jetson 관리 SSH 또는 시험 실행 환경을 확인하세요.')
  return json.loads(response)


def local_state(check):
  # Read the existing, short-lived Panda observation only. A persisted ignition
  # cycle can belong to a previous boot. Neither one can grant Offroad.
  from openpilot.tools.jetson.hud_ignition import LIVE
  from openpilot.tools.jetson.state import read_fresh
  off, on, flag = check.ai_flags()
  ignition = (read_fresh(LIVE, 1.5, limit=4096) or {}).get('on')
  signal = '켜짐' if ignition is True else '꺼짐' if ignition is False else '미확인'
  status = f'IsOffroad={off} · IsOnroad={on} · Jetlink 활성화 파일={flag} · 점화 신호={signal}'
  if flag != '없음':
    reason = 'Jetlink 활성화 파일이 있습니다.' if flag == '있음' else 'Jetlink 활성화 파일 유무를 확인할 수 없습니다.'
  elif '미확인' in (off, on):
    reason = 'Offroad 상태 파일이 없거나 값을 확인할 수 없습니다.'
  elif off == on:
    reason = 'Offroad와 Onroad 값이 같습니다. 전환 중일 수 있습니다.'
  elif (off, on) != ('1', '0'):
    reason = '콤마가 아직 Onroad 상태입니다. 시동을 끄고 Offroad 전환을 확인하세요.'
  elif ignition is True:
    reason = 'Offroad 값과 달리 최근 점화 신호가 켜져 있습니다.'
  else:
    reason = None
  return status, reason, flag


def link_observation(check):
  # A second, diagnostic sample. Only link_identity() can admit the session.
  snap = check.status()
  updated = snap.get('updated')
  fresh = check.number(updated) and 0 <= time.monotonic() - updated <= 1
  return (f'7000 리스너={bool(check.listeners())} · USB 연결={check.usb()[1] == "1"} · HUD 상태 최신={fresh} · ' +
          f'표시 전용={check.as_dict(snap.get("peer")).get("display_only") is True} · HUD 수신 확인={snap.get("hud_rx_confirmed") is True}')


def power_subscriber():
  """Use existing local publications. Diagnostics never publish or change Params."""
  try:
    from openpilot.cereal import messaging
    return messaging.SubMaster(['pandaStates', 'deviceState'])
  except Exception:
    return None


def power_sample(sm):
  """Keep unknown distinct from OFF. Match the existing HUD Panda filter."""
  from openpilot.tools.jetson.hud_ignition import panda_ignition
  line = can = started = None
  if sm is not None:
    try:
      sm.update(0)
      now = time.monotonic()
      if panda_ignition(sm, now) is not None:
        known = [p for p in sm['pandaStates'] if str(p.pandaType) != 'unknown']
        line = any(p.ignitionLine for p in known)
        can = any(p.ignitionCan for p in known)
      key = 'deviceState'
      if sm.valid[key] and sm.alive[key] and 0 <= now - sm.logMonoTime[key] / 1e9 < 1.5:
        started = bool(sm[key].started)
    except Exception:
      return None, None, None
  return line, can, started


def signal_detail(values, pending):
  # An observed positive channel must return a fresh OFF. Silence does not
  # clear it, and no signal here replaces the original Offroad/HUD checks.
  labels = ('ignitionLine', 'ignitionCan', 'deviceState.started')
  parts = []
  for name, value in zip(labels, values, strict=True):
    if value is True:
      pending.add(name)
    elif value is False:
      pending.discard(name)
    parts.append(f'{name}={int(value) if value is not None else "미확인"}')
  return ' · '.join(parts)


def wait_offroad(check, *, clock=time.monotonic, sleep=time.sleep):
  """Bounded local observation only. Never schedule a build or retry SSH."""
  start = last = sampled = stable = clock()
  prior = session = None
  pending = set()
  sm = power_subscriber()
  if sm is None:
    print('점화 세부 신호를 구독하지 못했습니다. 기존 Offroad 검사만 수행합니다.', flush=True)
  print('최대 60초간 콤마 상태를 확인합니다. GPU 시험이나 USB 재연결은 실행하지 않습니다.', flush=True)
  while True:
    status, reason, flag = local_state(check)
    status += ' · ' + signal_detail(power_sample(sm), pending)
    if reason is None and pending:
      reason = '꺼짐 또는 정지 신호 확인 대기 · ' + ', '.join(sorted(pending))
    link = check.link_identity() if reason is None else None
    if reason is None and not link:
      reason = 'Offroad 확인 · 연결 대기 · ' + link_observation(check)
    now = clock()
    if (status, reason) != prior or now - last >= 10:
      print(f'+{now-start:.1f}초 · {status} ·', reason or 'Offroad 및 HUD 연결 안정 여부 확인 중', flush=True)
      prior, last = (status, reason), now
    if flag != '없음' or now >= start + 60:
      raise Stop((reason or '안정된 표본이 부족합니다.') + ' SSH를 시작하지 않았습니다.')
    if not link or link != session or now - sampled > 1:
      stable = now
    elif now - stable >= 2:
      return link
    session, sampled = link, now
    sleep(min(.5, start + 60 - now))


PARK_SERVICES = ('carState', 'selfdriveState', 'controlsState', 'carControl', 'pandaStates', 'deviceState')


def parked_sample(sm, now):
  from openpilot.selfdrive.carrot.server.services.hud_update_safety import _evaluate_park
  from openpilot.tools.jetson.hud_ignition import panda_ignition
  for name in PARK_SERVICES:
    limit = {'deviceState': 1., 'pandaStates': .5}.get(name, .2)
    if not (sm.seen[name] and sm.valid[name] and sm.alive[name] and sm.logMonoTime[name] > 0
            and 0 <= now - sm.logMonoTime[name] * 1e-9 <= limit and 0 <= now - sm.recv_time[name] <= limit):
      raise Stop(f'{name} 신호가 없거나 오래되었습니다.')
  cs, sd, controls, cc, pandas, device = (sm[k] for k in PARK_SERVICES)
  reason = _evaluate_park(cs, sd, controls)
  if reason:
    raise Stop(reason)
  if cs.canValid is not True or cs.canTimeout is not False or cs.vEgoRaw != 0:
    raise Stop('CAN 정상 상태와 바퀴 정지를 확인할 수 없습니다.')
  if cs.parkingBrake is not True:
    raise Stop('주차 브레이크 신호가 확인되지 않습니다. 오토홀드만으로는 검사할 수 없습니다.')
  if device.started is not True or panda_ignition(sm, now) is not True:
    raise Stop('시동 ON 신호를 확인할 수 없습니다.')
  if (any(v is not False for v in (sd.active, cc.enabled, cc.latActive, cc.longActive))
      or any(p.controlsAllowed is not False or str(p.pandaType) == 'unknown'
             or (str(p.pandaType) == 'cuatro' and str(p.harnessStatus) not in ('normal', 'flipped')) for p in pandas)):
    raise Stop('주행 제어 해제 또는 판다 연결 상태를 확인할 수 없습니다.')


class ParkedGuard:
  """Only for observation. Never provides Offroad or a worker lease."""
  def __init__(self, probe, check, params, sm):
    self.probe, self.check, self.params, self.sm = probe, check, params, sm
    self.identity = self.last = self.stamp = None
    self.next_link = 0.

  def __call__(self, force=False):
    from openpilot.tools.jetson.snapshot import current_nexo
    if (self.check.ai_flags() != ('0', '1', '없음') or self.params.get_bool('NexoJetsonUsb')
        or self.sm.simulation or any(os.getenv(name, '0') != '0' for name in ('SIMULATION', 'REPLAY'))):
      raise Stop('Onroad 상태와 외장 추론·기존 USB 모드 비활성 조건을 확인하세요.')
    if (self.probe.read(self.probe.UDC/'state') != 'configured'
        or self.probe.read(self.probe.UDC/'current_speed') not in ('super-speed', 'super-speed-plus')):
      raise Stop('USB SuperSpeed 연결을 확인하세요.')
    if force or time.monotonic() >= self.next_link:
      if not current_nexo(self.params.get('CarParams')):
        raise Stop('현재 차량이 넥쏘 FE인지 확인할 수 없습니다.')
      identity, reason = self.check.link_sample(self.identity)
      if not identity or (self.identity is not None and identity != self.identity):
        raise Stop('정차 감시 중 연결 조건 미충족 · ' + (reason or 'HUD 세션 변경'))
      self.identity = identity
      self.next_link = time.monotonic() + 1
    net = self.check.usb()
    if net != self.identity[0]:
      raise Stop(' · '.join(self.check.usb_issues(net, self.identity[0])))
    self.sm.update(50)
    now = time.monotonic()
    if self.last is not None and not 0 <= now - self.last <= .25:
      raise Stop('정차 감시 간격이 너무 길어졌습니다.')
    if not self.sm.updated['carState'] or (self.stamp is not None and self.sm.logMonoTime['carState'] <= self.stamp):
      raise Stop('새 차량 상태가 수신되지 않았습니다.')
    parked_sample(self.sm, now)
    self.last, self.stamp = now, self.sm.logMonoTime['carState']

  def start(self):
    from openpilot.selfdrive.carrot.server.services.hud_update_safety import POLL_DEADLINE_S, STABLE_PARK_S
    deadline = time.monotonic() + POLL_DEADLINE_S
    while not all(self.sm.seen[k] for k in PARK_SERVICES):
      if time.monotonic() >= deadline:
        raise Stop('수신되지 않은 신호 · ' + ', '.join(k for k in PARK_SERVICES if not self.sm.seen[k]))
      self.sm.update(50)
    self(True)
    start = self.last
    while self.last - start < STABLE_PARK_S:
      self()
    self(True)


def inspect_parked(probe, check, data, *, resources=False):
  from openpilot.cereal import messaging
  from openpilot.common.params import Params
  from openpilot.selfdrive.modeld.jetlink.spec import NATIVE_MODEL, sha256_file
  print('시동 ON · P단 · 주차 브레이크 · 완전 정지 · 주행 제어 해제를 유지하세요.', flush=True)
  guard = ParkedGuard(probe, check, Params(), messaging.SubMaster(list(PARK_SERVICES), poll='carState'))
  guard.start()
  if sha256_file(NATIVE_MODEL)[0] != MODEL:
    raise Stop('콤마의 FE 모델이 다릅니다.')
  option = ', resources=True' if resources else ''
  source = inspect.getsource(bootstrap) + f'\nbootstrap("{hashlib.sha256(data).hexdigest()}", False, False, parked=True{option})'
  cmd = [*probe.ssh_command(None), '/opt/carrot-jetlink/venv/bin/python -IB -c ' + shlex.quote(source)]
  probe.require_usb_route('usb0')
  # Start a fresh window after local hashing/config lookup. No SSH has run yet.
  again = ParkedGuard(probe, check, guard.params, guard.sm)
  again.identity = guard.identity
  again.start()
  if resources:
    print('정차 조건과 콤마 모델 확인 · 메모리 5개 표본과 별도 ORT 파일 9개의 지문을 확인합니다.', flush=True)
  else:
    print('정차 조건과 콤마 모델 확인 · Jetson 사전 조회 중입니다. RAM은 최대 120초간 관측합니다.', flush=True)
  with probe.child(cmd) as peer:
    response = exchange(peer, data, again, 50 if resources else 180, parked=True)
  again(True)
  probe.require_usb_route('usb0')
  again(True)
  print('관측 표본에서 정차 조건과 NCM·7000번 리스너·표시 전용 HUD 세션이 유지되었습니다.')
  summarize_parked(response, resources=resources)


def show_ort(reply):
  proof = reply.get('ort_validation')
  if not isinstance(proof, dict):
    raise Stop('ORT 파일 대조 기록이 없습니다.')
  labels = {'match': '일치', 'missing': '파일 없음', 'unreadable': '읽기 불가', 'metadata': '크기 또는 파일 유형 불일치',
            'changed': '조회 중 변경', 'digest': '해시 불일치'}
  state, matched = proof.get('state'), proof.get('matched')
  if (not isinstance(state, str) or state not in labels or type(matched) is not int
      or not 0 <= matched <= 9 or (matched == 9) != (state == 'match')):
    raise Stop('ORT 파일 대조 결과가 불완전합니다.')
  print('nexo-ort-validation-deps · 공식 ORT 1.23.2 ARM64 파일 SHA-256', matched, '/ 9 ·', labels[state])
  return matched == 9


def show_boot_interval(reply):
  intervals = []
  for name, label, limit in (('boot_pair_crossing', '부팅 전용 표본', .75), ('boot_crossing', '일반 이력', 7.5)):
    crossing = reply.get(name)
    if (isinstance(crossing, list) and len(crossing) == 4
        and all(type(t) in (int, float) and 0 <= t <= 90 for t in crossing[:2])
        and 0 < crossing[1] - crossing[0] <= limit and all(type(kb) is int for kb in crossing[2:])
        and 0 < crossing[3] < 6656*1024 <= crossing[2] <= 16 << 20):
      intervals.append((label, crossing))
  if not intervals:
    print('같은 부팅의 첫 90초 이력에서 연속된 RAM 미달 진입 표본을 확인하지 못했습니다.')
    return
  for label, (a, b, before, after) in intervals:
    print(f'{label} · Jetson {a:.3f}~{b:.3f}초 · 가용 RAM {(before-after)/1024:.1f}MiB 감소')
  if len(intervals) > 1:
    print('두 감소량을 합산하지 않습니다. 프로세스 시작 시각은 부팅 전용 표본과 비교합니다.')
  a, b = intervals[0][1][:2]
  starts = reply.get('hud_start_s')
  for role, title in (('supervisor', '관리'), ('renderer', '렌더러'), ('encoder', '인코더')):
    bounds = starts.get(role) if isinstance(starts, dict) else None
    if (not isinstance(bounds, list) or len(bounds) != 2
        or not all(type(t) in (int, float) and 0 <= t < 1e9 for t in bounds)
        or not 0 <= bounds[1] - bounds[0] <= 1.05):
      print('HUD', title, '시작 시각 미확인')
      continue
    low, high = bounds
    when = '구간 이전' if high < a else '구간 이후' if low > b else '구간 안' if a < low and high < b else '경계 미확인'
    print(f'HUD {title} 현재 프로세스 시작 {low:.3f}~{high:.3f}초 · {when}')
  print('프로세스 시작 시각과 메모리 할당 시각은 다를 수 있습니다. 감소 원인은 미확인입니다.')


def show_resources(reply):
  if (reply.get('phase') != 'resource_snapshot' or 'reason' in reply or reply.get('model_verified') is not True
      or reply.get('display_only') is not True or not all(reply.get(k) is False for k in
        ('reverse_offroad', 'build_started', 'driving_approved', 'production_cache_published', 'synthetic_passed'))):
    raise Stop('정차 자원 조회 증거가 불완전합니다.')
  files = reply.get('ort_files')
  samples = reply.get('available_kib')
  required = reply.get('required_mib')
  if (not isinstance(files, dict) or not isinstance(samples, list) or len(samples) != 5
      or not all(type(v) is int and 0 < v <= 16 << 20 for v in samples) or type(required) is not int or required < 6656):
    raise Stop('자원 표본을 확인할 수 없습니다.')
  labels = {'candidate': 'Python 3.10 ARM64 파일 관측', 'invalid_elf': '라이브러리 형식 불일치',
            'no_cp310_arm64': 'Python 3.10 ARM64 파일 없음', 'missing': '구성 파일 없음', 'unverified': '미확인'}
  for name in ('nexo-n16-cpu-ort', 'nexo-ort-validation-deps'):
    item = files.get(name)
    if not isinstance(item, dict) or not isinstance(item.get('state'), str) or item['state'] not in labels:
      raise Stop('별도 ORT 경로 확인이 불완전합니다.')
    version = item.get('version')
    print(name, labels[item['state']], '· 선언 버전',
          version if isinstance(version, str) and re.fullmatch(r'[0-9]{1,3}(\.[0-9]{1,3}){2}', version) else '미확인')
  if reply.get('reverse_code') == 'SSH_VERIFIED':
    show_ort(reply)
  print('별도 경로의 모듈은 불러오지 않았습니다. CPU 실행과 출력 일치는 미검증입니다.')
  print('가용 RAM 5개 표본(MiB)', [round(v/1024, 1) for v in samples], '· 기준', required,
        'MiB · 가장 여유 있을 때 부족량', round(max(0, required - max(samples)/1024), 1), 'MiB')
  # Use KiB throughout. Never round up available RAM or credit recoverable estimates.
  deficit = max(0, required * 1024 - min(samples))
  if deficit:
    print(f'가장 부족한 표본 기준 추가 필요량 {deficit / 1024:.1f}MiB · 정수 단위로 최소 {(deficit+1023)//1024}MiB')
  print('가용 RAM 기준 미달', sum(kb < required * 1024 for kb in samples), '/ 5 · 검사 프로세스 메모리도 가용량에 합산하지 않습니다.')
  def mib(row, keys):
    return {k.removesuffix('_bytes'): round(row[k]/1024, 1) for k in keys
            if isinstance(row, dict) and type(row.get(k)) is int and 0 <= row[k] <= 32 << 20}
  fields = ('MemTotal', 'MemFree', 'AnonPages', 'Shmem', 'Cached', 'SReclaimable', 'SUnreclaim', 'CmaTotal', 'CmaFree', 'nvmap_available_pool')
  last = reply.get('memory_kib')
  print('Jetson 메모리(MiB)', mib(last, (k + '_bytes' for k in fields)) or '미확인')
  series = reply.get('memory_series_kib')
  total = last.get('MemTotal_bytes') if isinstance(last, dict) else None
  valid = (type(total) is int and 0 < total <= 16 << 20 and isinstance(series, list) and len(series) == 5
           and all(isinstance(row, dict) and type(row.get('MemTotal')) is int and row['MemTotal'] == total
                   and type(row.get('MemAvailable')) is int and row['MemAvailable'] == sample <= total
                   for row, sample in zip(series, samples, strict=True)))
  print('Jetson 메모리 5개 표본(KiB) · 최솟값 ~ 최댓값 (마지막 − 처음)')
  for key in ('AnonPages', 'Shmem', 'SUnreclaim', 'Mlocked', 'Unevictable', 'Dirty', 'Writeback', 'CmaFree'):
    points = [row.get(key) for row in series] if valid else []
    if (points and all(type(v) is int and 0 <= v <= total for v in points)
        and type(last.get(key+'_bytes')) is int and points[-1] == last[key+'_bytes']):
      print(f'{key} {min(points)} ~ {max(points)} ({points[-1]-points[0]:+d})')
    else:
      print(key, '미확인')
  print('검사 프로세스 PSS(MiB)', mib(reply, ('probe_pss_kib',)).get('probe_pss_kib', '미확인'))
  services = reply.get('services_kib')
  seen = False
  for unit in ('carrot-jetlink', 'carrot-jetlink-hud', 'carrot-jetlink-boot-display', 'carrot-jetlink-xorg',
               'nexo-jetlink-server', 'nexo-jetson-hud', 'nexo-jetson-host'):
    values = mib(services.get(unit) if isinstance(services, dict) else None, ('anon', 'file', 'shmem', 'total_rss', 'total_cache', 'total_shmem'))
    if values:
      print(unit, '메모리(MiB)', values)
      seen = True
  if not seen:
    print('서비스별 메모리 통계 미확인')
  show_boot_interval(reply)
  hud = reply.get('hud_kib')
  for role, title in (('supervisor', '관리'), ('renderer', '렌더러'), ('encoder', '인코더')):
    values = mib(hud.get(role) if isinstance(hud, dict) else None, ('Pss', 'Pss_Anon', 'Pss_File', 'Pss_Shmem', 'Private_Dirty'))
    print('HUD', title, '메모리(MiB)', values or '미확인')
  if reply.get('reverse_code') != 'SSH_VERIFIED':
    raise Stop('역방향 SSH 미확인 · ORT 파일 해시 대조를 생략했습니다.')
  print('정차 자원 조회 완료 · 메모리 수치는 서로 겹칠 수 있습니다. 사전 조건 및 빌드 승인은 판정하지 않습니다.')


def summarize_parked(reply, *, resources=False):
  if not isinstance(reply, dict):
    raise Stop('정차 검사 응답 형식 오류입니다.')
  def code(key):
    text = reply.get(key)
    return text if isinstance(text, str) and re.fullmatch('[A-Za-z0-9_]{1,64}', text) else '미확인'
  print('엔진 빌드·GPU 추론·USB 재연결을 요청하지 않았습니다. Offroad 판정에는 사용할 수 없습니다.')
  print('Jetson 단계', code('phase'), '· 보호 저장소 및 FE 모델 확인', reply.get('model_verified') is True,
        '· 표시 전용', reply.get('display_only') is True, '· 역방향 SSH', code('reverse_code'))
  print('Jetson 부팅 생성기', code('host_boot'), '· 부팅 순서와 Bulk 왕복은 미검증입니다.')
  missing = reply.get('missing')
  modules = ('numpy', 'onnx', 'onnxruntime', 'tensorrt')
  if isinstance(missing, list) and all(k in modules for k in missing):
    print('기본 Python 경로에서 미확인 모듈', ', '.join(missing) or '없음', '· GPU 실행 여부는 확인하지 않습니다.')
  if resources and 'reason' not in reply:
    return show_resources(reply)
  keys = ('ram_mib', 'required_mib', 'free_mib', 'required_free_mib', 'memory_samples', 'stable_samples')
  valid = all(type(reply.get(k)) is int and reply[k] >= 0 for k in keys)
  if valid:
    print('가용 RAM', reply['ram_mib'], 'MiB · 기준', reply['required_mib'], 'MiB · 부족',
          max(0, reply['required_mib'] - reply['ram_mib']), 'MiB · DATA 여유', reply['free_mib'], 'MiB')
    print('메모리 표본', reply['memory_samples'], '개 · 최장 연속 충족', reply['stable_samples'], '개')
    if all(type(reply.get(k)) is int for k in ('minimum_mib', 'maximum_mib')):
      print('가용 RAM 범위', reply['minimum_mib'], '~', reply['maximum_mib'], 'MiB')
  if 'reason' in reply:
    raise Stop('사전 조회 미충족 · ' + code('reason'))
  if missing == ['onnxruntime'] and show_ort(reply):
    print('별도 ORT 파일만 확인했습니다. CPU 실행과 수치 일치는 미검증입니다.')
    missing = []
  if (not valid or code('phase') != 'parked_observed' or code('reverse_code') != 'SSH_VERIFIED' or missing != []
      or not reply['ram_mib'] >= reply['required_mib'] >= 6656 or not reply['free_mib'] >= reply['required_free_mib'] >= 4096
      or not reply['memory_samples'] >= reply['stable_samples'] >= 3
      or not all(reply.get(k) is True for k in ('model_verified', 'display_only'))
      or not all(reply.get(k) is False for k in ('reverse_offroad', 'synthetic_passed', 'build_started',
                                                'driving_approved', 'production_cache_published'))):
    raise Stop('정차 검사 증거가 불완전합니다.')
  print('시동 ON 정차 사전 조회 완료 · 빌드 및 주행 미승인')


def check_trial_mode(run, paced):
  if (type(run) is not bool or (type(paced) is not bool and not (type(paced) is str and paced == 'continuous'))
      or (paced and not run)):
    raise Stop('합성 시험 모드가 올바르지 않습니다.')


def inspect_peer(probe, check, data, run, *, wait=False, wait_memory=False, paced=False):
  check_trial_mode(run, paced)
  if run and (wait or wait_memory):
    raise Stop('GPU 시험에는 Offroad 대기를 사용할 수 없습니다.')
  expected = wait_offroad(check) if wait else None
  status, reason, _ = local_state(check)
  print(status, flush=True)
  if reason:
    raise Stop(reason + ' Offroad 사전 검사에서 SSH를 시작하지 않았습니다.')
  from openpilot.selfdrive.modeld.jetlink.spec import NATIVE_MODEL, sha256_file
  probe.guard()
  probe.require_usb_route('usb0')
  before = check.link_identity()
  if expected is not None and before != expected:
    raise Stop('대기 직후 기존 USB·HUD 세션 또는 7000번 리스너가 변경되었습니다.')
  if not before:
    raise Stop('기존 연결을 확인하지 못했습니다. ' + link_observation(check))
  if sha256_file(NATIVE_MODEL)[0] != MODEL:
    raise Stop('콤마의 FE 모델이 다릅니다.')
  sample = 0.
  def guard(force=False):
    nonlocal sample
    probe.guard()
    now = time.monotonic()
    if force or now >= sample:
      state, problem, _ = local_state(check)
      if problem:
        raise Stop(state + ' · ' + problem)
      if check.link_identity() != before:
        raise Stop('HUD 세션, 7000번 리스너 또는 USB 연결이 변경되었습니다.')
      sample = now + 1
  source = inspect.getsource(bootstrap) + f'\nbootstrap("{hashlib.sha256(data).hexdigest()}", {run!r}, {wait_memory!r}, {paced!r})'
  cmd = [*probe.ssh_command(None), '/opt/carrot-jetlink/venv/bin/python -IB -c ' + shlex.quote(source)]
  guard(True)
  print('콤마 FE 모델 일치 · NCM으로 Jetson을 확인합니다.', flush=True)
  with probe.child(cmd) as peer:
    response = exchange(peer, data, guard, 1020 if run else 180 if wait_memory else 50)
  probe.require_usb_route('usb0')
  guard(True)
  print('관측 표본에서 7000번 리스너와 표시 전용 HUD 세션이 유지되었습니다.')
  return response


def show_panel(panel):
  """Only describe completed host writes within the observed part of a 9,001-slot run."""
  if not isinstance(panel, dict):
    return False
  elapsed, rate = panel.get('observed_ms'), panel.get('write_hz')
  writes, vehicle, over50, over100 = (panel.get(k) for k in ('writes', 'vehicle', 'over50', 'over100'))
  if (not all(type(n) is int for n in (writes, vehicle, over50, over100))
      or not 0 <= vehicle <= writes < 1 << 63 or not 0 <= over100 <= over50 <= writes
      or type(elapsed) not in (int, float) or not 446_000 <= elapsed < 450_050
      or type(rate) not in (int, float) or rate <= 0 or rate != round(writes * 1e9 / round(elapsed * 1e6), 3)):
    return False
  # Split the last bucket only if the 150 ms counter was observed.
  # Allow one nanosecond per interval for the trace's monotonic time rounding.
  duration = round(elapsed * 1e6)
  upper = (writes - over50) * 50_000_000 + (over50 - over100) * 100_000_000 + over100 * 2_000_000_000
  lower = 50_000_000 * (over50 + over100)
  gaps = '미확인'
  if 'over150' in panel:
    over150 = panel['over150']
    if type(over150) is not int or not 0 <= over150 <= over100:
      return False
    lower += over150 * 50_000_000
    upper -= (over100 - over150) * (2_000_000_000 - 150_000_000)
    gaps = f'{over150}회'
  if not lower <= duration <= upper + writes:
    return False
  print(f'HUD 패널 쓰기 관측 {elapsed / 1000:.3f}초 · 대기 포함 {writes}회({rate:.3f}Hz) ·',
        f'차량 화면 {vehicle}회({vehicle * 1000 / elapsed:.3f}Hz) · 50ms 초과 {over50}회 · 100ms 초과 {over100}회 · 150ms 초과 {gaps}')
  return True

def exact_counts(row, frames):
  return (isinstance(row, dict)
          and all(type(row.get(k)) is int and row[k] == v for k, v in (
            ('frames', frames), ('elements', frames * 2576), ('different_values', 0)))
          and type(row.get('max_abs_error')) in (int, float) and row['max_abs_error'] == 0
          and 'first_index' not in row
          and all(type(row.get(k, 0)) is int and row.get(k, 0) == 0 for k in ('signed_zeros', 'hidden_differences')))


def validate_replay(reply):
  """Recheck the numeric rows exported by fe_study.verdict before reporting success."""
  # The two replay keys can agree even if a different plan or output was
  # copied into the terminal summary. Recompute from the three public digests.
  keys = [reply.get(k) for k in ('reference_sha256', 'plan_sha256', 'output_sha256')]
  if (not all(isinstance(v, str) and re.fullmatch('[a-f0-9]{64}', v) for v in keys)
      or hashlib.sha256(''.join(keys).encode('ascii')).hexdigest() != reply.get('replay_sha256')):
    raise Stop('합성 시험 기준·엔진·출력 지문이 일치하지 않습니다.')
  groups = (('cpu_static', 8), ('cpu_recurrent', 140), ('gpu_static', 8), ('gpu_recurrent', 140),
            ('gpu_raw_vs_replay', 148), ('gpu_repeat_vs_replay', 148))
  for name, frames in groups:
    row = reply.get(name)
    # Only the paced report preserves the null first_difference marker.
    if not exact_counts(row, frames) or 'first_difference' in row:
      raise Stop('합성 출력 비교 증거가 불완전합니다. ' + name)
  for path in ('cpu', 'gpu'):
    frames = reply.get(path + '_jetlink_frames')
    resets = reply.get(path + '_jetlink_resets')
    if type(frames) is not int or frames != 140 or type(resets) is not int or resets != 1:
      raise Stop(path.upper() + ' 합성 Jetlink 순환 입력 검증 기록이 불완전합니다.')
  if type(reply.get('gpu_io_readbacks')) is not int or reply['gpu_io_readbacks'] != 3 * 148:
    raise Stop('GPU 합성 148개 입력과 출력의 역전송 검증 기록이 불완전합니다.')
  clock = reply.get('gpu_candidate_call_ms')
  if (not isinstance(clock, dict) or type(clock.get('at_least_50_ms')) is not int or clock['at_least_50_ms'] != 0
      or any(type(clock.get(k)) not in (int, float) for k in ('p95', 'maximum'))
      or not 0 < clock['p95'] <= clock['maximum'] < 50):
    raise Stop('GPU 합성 148개 시간 증거가 불완전합니다.')
  for name in ('candidate_call_ms', 'input_hash_ms', 'backend_call_ms', 'output_check_ms',
               'input_setup_ms', 'engine_sync_ms', 'readback_check_ms'):
    part = reply.get('gpu_' + name)
    outer = reply['gpu_backend_call_ms'] if name in ('input_setup_ms', 'engine_sync_ms', 'readback_check_ms') else clock
    if (not isinstance(part, dict) or type(part.get('samples')) is not int or part['samples'] != 148
        or any(type(part.get(k)) not in (int, float) or not 0 <= part[k] <= outer[k] for k in ('p95', 'maximum'))
        or (name in ('backend_call_ms', 'engine_sync_ms') and part['p95'] <= 0)
        or part['p95'] > part['maximum']):
      raise Stop('GPU 합성 148개 시간 증거가 불완전합니다. ' + name)
  link = reply.get('gpu_jetlink_ms')
  if (not isinstance(link, dict) or type(link.get('samples')) is not int or link['samples'] != 140
      or any(type(link.get(k)) not in (int, float) for k in ('p95', 'maximum'))
      or not 0 <= link['p95'] <= link['maximum'] <= clock['maximum']):
    raise Stop('GPU 합성 Jetlink 140개 시간 증거가 불완전합니다.')


def validate_continuous(reply, metrics):
  # The long history and 148-input control have different CPU digests but the same plan.
  keys = ('continuous_reference_sha256', 'continuous_output_sha256')
  digests = (reply.get(keys[0]), reply.get('plan_sha256'), reply.get(keys[1]))
  if (not all(type(v) is str and re.fullmatch('[a-f0-9]{64}', v) for v in digests)
      or any(reply[k] != metrics.get(k) for k in keys)
      or hashlib.sha256(b'FE-continuous-v1' + bytes.fromhex(''.join(digests))).hexdigest() != metrics.get('continuous_sha256')):
    raise Stop('연속 시험의 CPU 기준·엔진·GPU 출력 지문이 일치하지 않습니다.')

  # The pacing origin is sampled after opening Jetlink. Slot 9001 starts
  # 450 s later and must complete before cleanup on the same watchdog.
  phases, elapsed = reply.get('phase_elapsed_ns'), reply.get('watchdog_elapsed_ns')
  before = ('prepare', 'build', 'load', 'warm', 'benchmark', 'replay')
  if (type(elapsed) is not int or not 0 < elapsed < 960_000_000_000
      or not isinstance(phases, dict) or set(phases) != {*before, 'paced', 'cleanup'}
      or not all(type(cost) is int and 0 <= cost <= elapsed for cost in phases.values())
      or sum(phases.values()) > elapsed):
    raise Stop('연속 시험의 단계별 시간 또는 감시 시간이 불완전합니다.')
  start = 960_000_000_000 - reply['paced_remaining_ns']
  prior = sum(phases[k] for k in before)
  if not prior <= start < prior + phases['paced'] - 9000 * 50_000_000:
    raise Stop('연속 시험의 감시 잔여 시간과 9,001개 시간 구간이 일치하지 않습니다.')


def interrupted_history(reply):
  return any(key in reply for key in ('cpu_history_rows', 'cpu_history_cost', 'cpu_low_bytes', 'continuous_budget_lost'))


def validate_paced(reply, *, paced=True):
  """Check the standalone terminal's bounded copy of the worker evidence."""
  check_trial_mode(True, paced)
  continuous = paced == 'continuous'
  metrics = reply.get('paced')
  remaining = reply.get('paced_remaining_ns')
  if interrupted_history(reply):
    raise Stop('CPU 준비 중단 기록과 장시간 시험 성공 기록이 함께 있습니다.')
  if (not paced or not exact_counts(metrics, 9001) or reply.get('physical_hud_verified') is not False
      or type(remaining) is not int or not 450_050_000_000 <= remaining <= 960_000_000_000
      or not isinstance(reply.get('replay_sha256'), str) or not re.fullmatch('[a-f0-9]{64}', reply['replay_sha256'])
      or reply['replay_sha256'] != metrics.get('replay_sha256')
      or reply.get('vehicle_fallback_verified') is not False
      or metrics.get('first_difference', -1) is not None
      or type(metrics.get('jetlink_frames')) is not int or metrics['jetlink_frames'] != (9001 if continuous else 8513)
      or type(metrics.get('jetlink_resets')) is not int or metrics['jetlink_resets'] != (1 if continuous else 61)
      or type(metrics.get('io_readbacks')) is not int or metrics['io_readbacks'] != 9001
      or type(metrics.get('late')) is not int or metrics['late'] != 0
      or any(k in metrics for k in ('stimulus_offset_ns', 'history_read_offset_ns', 'stimulus_hash_offset_ns',
                                     'history_read_thread_ns', 'stimulus_hash_thread_ns',
                                     'timing_failure_frame', 'early_setup_ns', 'ready_offset_ns', 'wait_offset_ns', 'dispatch_offset_ns',
                                     'copy_begin_offset_ns', 'copy_image_offset_ns', 'copy_second_offset_ns', 'copy_state_offset_ns', 'copy_end_offset_ns',
                                     'copy_thread_ns', 'compare_thread_ns', 'terminal_offset_ns',
                                     'request_thread_ns', 'hash_thread_ns', 'send_copy_offset_ns', 'img_cast_offset_ns', 'big_img_cast_offset_ns',
                                     'send_start_offset_ns', 'client_start_offset_ns', 'send_offset_ns', 'request_header_offset_ns',
                                     'input_first_plane_offset_ns', 'input_image_checked_offset_ns', 'input_checked_offset_ns',
                                     'queue_start_offset_ns', 'img_queue_offset_ns', 'big_img_queue_offset_ns',
                                     'img_gather_offset_ns', 'big_img_gather_offset_ns', 'queue_end_offset_ns',
                                     'hash_start_offset_ns', 'action_t_hash_offset_ns', 'desire_pulse_hash_offset_ns',
                                     'features_buffer_hash_offset_ns', 'traffic_convention_hash_offset_ns',
                                     'big_img_hash_offset_ns', 'img_hash_offset_ns', 'camera_hashed_bytes',
                                     'cast_peak_ns', 'cast_peak_thread_ns', 'cast_peak_camera', 'cast_peak_bytes',
                                     'hash_peak_ns', 'hash_peak_thread_ns', 'hash_peak_camera', 'hash_peak_bytes',
                                     'hash_offset_ns', 'reset_offset_ns', 'reset_progress_offset_ns', 'reset_submitted', 'launch_offset_ns',
                                     'engine_done_offset_ns', 'readback_start_offset_ns', 'readback_ready_offset_ns',
                                     'readback_submit_offset_ns', 'readback_submitted', 'readback_sync_offset_ns',
                                     'reply_copy_offset_ns', 'reply_copied_offset_ns', 'reply_ready_offset_ns',
                                     'reply_received_offset_ns', 'reply_decode_offset_ns',
                                     'finished_offset_ns', 'returned_offset_ns', 'audited_offset_ns', 'compared_offset_ns', 'end_offset_ns'))
      or type(metrics.get('max_slot_ns')) is not int or not 0 < metrics['max_slot_ns'] < 50_000_000
      or type(metrics.get('max_work_ns')) is not int or not metrics['max_slot_ns'] <= metrics['max_work_ns'] < 50_000_000
      or type(metrics.get('max_gap_ns')) is not int or metrics['max_gap_ns'] >= 50_000_000 + metrics['max_slot_ns']
      or (50_000_000 - metrics['max_gap_ns']) * 9000 >= metrics['max_slot_ns']):
    raise Stop('GPU 장시간 시험 증거가 불완전합니다.')
  if continuous:
    validate_continuous(reply, metrics)
  elif any(k.startswith('continuous_') for record in (reply, metrics) for k in record):
    raise Stop('반복 시험과 연속 시험 기록이 섞였습니다.')


def show_paced_history(history, elapsed_ns):
  # Diagnostic only. Do not echo power mode strings or infer throttling.
  counts = ('samples', 'paired', 'missing', 'mode_samples', 'mode_changes', 'read_failures')
  if (not isinstance(history, dict) or type(elapsed_ns) is not int or not 0 < elapsed_ns < 960_000_000_000
      or not all(type(history.get(k)) is int and 0 <= history[k] <= 11 * 48 for k in counts)):
    return False
  total, paired, missing, modes, changes, failures = (history[k] for k in counts)
  gap = history.get('longest_unobserved_s')
  low, high, load = (history.get(k) for k in ('clock_min_mhz', 'clock_max_mhz', 'load_max_pct'))
  if (paired + missing != total or modes > total or changes > max(0, modes - 1) or failures > 11
      or type(gap) not in (int, float) or not 0 <= gap <= round(elapsed_ns / 1e9, 3)
      or (not paired and (any(v is not None for v in (low, high, load)) or gap != round(elapsed_ns / 1e9, 3)))
      or (paired and (not all(type(v) in (int, float) for v in (low, high, load))
                      or not 0 < low <= high <= 10000 or not 0 <= load <= 100))):
    return False
  print(f'장시간 재생 중 성능 이력 {total}개 · GPU 클럭과 부하 동시 확인 {paired}개 · 값 누락 {missing}개')
  if paired:
    print(f'GPU 클럭 범위 {low}~{high}MHz · 최대 부하 {load}% · 각각 다른 시점일 수 있습니다.')
  print(f'양 끝을 포함한 GPU 관측 최대 간격 {gap}초 · 전력 모드 표본 {modes}개 · 연속 표본 간 변경 {changes}회')
  print(f'전체 감시 중 이력 조회 실패 {failures}회 · GPU 온도·전력 제한과 지연 원인은 미확인입니다.')
  return True


def _wait_memory_report(reply):
  rows = reply.get('wait_ram')
  total, minimum = reply.get('memory_samples'), reply.get('required_mib')
  if not (isinstance(rows, dict) and type(total) is int and total > 0 and type(minimum) is int and 6656 <= minimum <= 16384):
    return
  first, low, last = (rows.get(k) for k in ('first', 'minimum', 'last'))
  if any(not isinstance(row, dict) or type(row.get('index')) is not int or not 1 <= row['index'] <= total
         or type(row.get('available_bytes')) is not int or not (2 << 30) <= row['available_bytes'] <= 16 << 30
         for row in (first, low, last)):
    return
  if (first['index'] != 1 or last['index'] != total or low['available_bytes'] > min(first['available_bytes'], last['available_bytes'])
      or any(row['index'] == low['index'] and row != low for row in (first, last))):
    return
  deficit = max(0, (minimum << 20) - low['available_bytes'])
  print('Offroad 대기 구간의 최대 부족량 올림', (deficit + (1 << 20) - 1) >> 20, 'MiB · 종료 후 독립 표본 제외')
  for name, row in (('처음', first), ('가용량 최저', low), ('마지막', last)):
    groups = {key: value for key in ('hud_anon_kb', 'boot_anon_kb', 'hud_total_rss_kb', 'boot_total_rss_kb')
              if type(value := row.get(key)) is int and 0 <= value <= 16 << 20}
    print(f"{name} {row['index']}번째 · 가용 RAM", round(row['available_bytes']/2**20, 3),
          'MiB · 25ms 이내 HUD·부팅 표시 서비스(KiB)', groups or '미확인')
  print('서비스 수치는 가용량에 합산하지 않습니다. 렌더러 실행 여부와 증감 원인은 미확인입니다.')


def summarize(reply, run, *, paced=False, wait_memory=False):
  check_trial_mode(run, paced)
  if not isinstance(reply, dict):
    raise Stop('Jetson 응답 형식 오류입니다.')
  def label(value):
    return value if isinstance(value, str) and re.fullmatch('[a-zA-Z0-9_]{1,64}', value) else '미확인'
  phase = label(reply.get('phase'))
  print('Jetson 검사 단계', phase, '· 보호 저장소 및 FE 모델 일치', reply.get('model_verified') is True,
        '· 표시 전용', reply.get('display_only') is True, '· 역방향 Offroad 확인', reply.get('reverse_offroad') is True)
  stage = label(reply.get('entry_ram_stage'))
  available = reply.get('entry_ram_kib')
  minimum = reply.get('required_mib')
  entry_ok = (type(available) is int and 0 <= available <= 16 << 20 and type(minimum) is int and 6656 <= minimum <= 16384
              and type(reply.get('ram_mib')) is int and reply['ram_mib'] == available >> 10)
  if run and 'entry_ram_stage' in reply:
    names = {'sample_1': '연속 표본 1', 'sample_2': '연속 표본 2', 'sample_3': '연속 표본 3', 'pre_fork': '자식 실행 직전 독립 표본'}
    if entry_ok and stage in names:
      deficit = max(0, (minimum << 10) - available)
      print(names[stage], '· 가용 RAM', available, 'KiB · 부족', deficit, 'KiB · 추가 필요량 최소', (deficit + 1023) // 1024, 'MiB')
    else:
      print(names.get(stage, '시작 표본'), '· 가용 RAM 미확인')
  for name, key, limit in (('사용 가능 RAM', 'ram_mib', 'required_mib'), ('DATA 여유', 'free_mib', 'required_free_mib')):
    if type(reply.get(key)) is int and type(reply.get(limit)) is int:
      print(name, reply[key], 'MiB · 필요', reply[limit], 'MiB')
  if 'ort_validation' in reply or reply.get('default_ort_missing') is True:
    if not show_ort(reply):
      raise Stop('별도 CPU 검증 패키지의 파일을 확인하세요.')
    if run and 'reason' not in reply and reply.get('ort_sidecar_loaded') is not True:
      raise Stop('CPU 자식 프로세스의 ORT 로딩 증거가 없습니다.')
    print('격리 CPU 프로세스의 별도 ORT 실행 확인', reply.get('ort_sidecar_loaded') is True)
  if not run:
    host = {'missing': '파일 없음', 'file_only': '파일 일치 · 소켓 미확인',
            'file_and_socket_observed': '파일 일치 · 소켓 관측'}.get(label(reply.get('host_boot')), '미확인')
    print('Jetson 부팅 생성기', host, '· 부팅 순서와 USB 왕복은 별도 검사 대상입니다.')
    if all(type(reply.get(k)) is int for k in ('memory_samples', 'stable_samples')):
      print('메모리 표본 수', reply['memory_samples'], '· 최장 연속 충족', reply['stable_samples'])
      if wait_memory:
        _wait_memory_report(reply)
  heap = reply.get('heap') if isinstance(reply.get('heap'), dict) else {}
  stages = (('export', '모델 변환 후'), ('reference', '원본 CPU 종료 후'), ('cpu', '후보 CPU 비교 후'),
            ('handoff', 'CPU 프로세스 종료 후 빌드 준비'), ('parser', 'TensorRT 파싱 후'), ('preload', '임시 엔진 로드 직전'))
  reserved = 0
  for key, name in (('entry', '시작 전'), *stages):
    mark = reply.get('entry_heap') if key == 'entry' else heap.get(key)
    keys = ('rss_before_kib', 'rss_after_kib', 'available_before_kib', 'available_after_kib')
    if isinstance(mark, dict) and all(type(mark.get(k)) is int and 0 < mark[k] <= 16 << 20 for k in keys):
      if key != 'entry' and min(mark['available_before_kib'], mark['available_after_kib']) >= 2 << 20:
        reserved += 1
      rss, after, free, current = (round(mark[k]/1024, 1) for k in keys)
      print(f'{name} · 검사 프로세스 RSS {rss} → {after} MiB · 시스템 여유 {free} → {current} MiB')
  if reply.get('missing'):
    print('확인되지 않은 모듈', ', '.join(label(s) for s in reply['missing']))
  if run:
    if 'reason' not in reply:
      entry = reply.get('entry_available_bytes')
      if not (entry_ok and stage == 'pre_fork' and available >= minimum << 10
              and isinstance(entry, list) and len(entry) == 3
              and all(type(reply.get(k)) is int for k in ('required_mib', 'memory_samples', 'stable_samples', 'entry_min_mib'))
              and 6656 <= reply['required_mib'] <= 16384
              and reply['memory_samples'] == reply['stable_samples'] == len(entry)
              and all(type(v) is int and reply['required_mib'] << 20 <= v <= 16 << 30 for v in entry)
              and reply['entry_min_mib'] == min(entry) >> 20):
        raise Stop('시험 시작 직전 가용 RAM 연속 표본이 불완전하거나 기준 미달입니다.')
      print('시험 시작 직전 연속 3개 표본의 최소 가용 RAM', reply['entry_min_mib'], 'MiB')
    marks = reply.get('load_checkpoints_mib')
    load_min = reply.get('load_min_mib')
    build_marks = reply.get('build_checkpoints_mib')
    inference = reply.get('inference_checkpoints_mib')
    boundaries = {'warm_entry': '예열 전', 'warm': '예열 후', 'benchmark': '성능 시험 후', 'replay': '148회 비교 후'}
    if paced or 'paced' in reply:
      boundaries['paced'] = '장시간 시험 후'
    memory_ok = (reserved == len(stages) and reply.get('memory_profile_verified') is True
                 and all(type(reply.get(k)) is int and 2048 <= reply[k] <= 16384
                         for k in ('min_ram_mib', 'build_min_mib', 'load_min_mib', 'postload_ram_mib', 'final_ram_mib', 'inference_min_mib'))
                 and isinstance(inference, dict) and set(inference) == set(boundaries)
                 and all(type(v) is int and 2048 <= v <= 16384 for v in inference.values())
                 and min(inference.values()) == reply['inference_min_mib'] and 'sampled_inference_min_mib' not in reply
                 and isinstance(build_marks, dict) and set(build_marks) == {'builder', 'parse_entry', 'parser', 'plan'}
                 and all(type(v) is int and reply['build_min_mib'] <= v <= 16384 for v in build_marks.values())
                 and 'sampled_build_min_mib' not in reply
                 and isinstance(marks, dict) and set(marks) == {'plan', 'deserialized', 'context'}
                 and all(type(v) is int and load_min <= v <= 16384 for v in marks.values())
                 and load_min <= reply['postload_ram_mib'] and 'sampled_load_min_mib' not in reply)
    peak = reply.get('cpu_peak_kib')
    if type(peak) is int and 0 < peak <= 16 << 20:
      print(f'변환·CPU 비교 프로세스의 최대 RSS {peak / 1024:.1f} MiB')
    if 'reason' not in reply and memory_ok:
      validate_replay(reply)
      if not paced and ('paced' in reply or any(k.startswith('continuous_') for k in reply)):
        raise Stop('요청하지 않은 장시간 시험 기록이 있습니다.')
    print('빌드 메모리 설정 검증', memory_ok,
          '· 원본·CPU·GPU 전체 출력 지문 일치', reply.get('same_outputs') is True)
    print('TensorRT 10.3.0 실행 버전 확인', reply.get('trt_version_verified') is True)
    for key, title in (('failed_phase', '중단 단계'), ('build_diagnosis', '빌드 오류 분류')):
      if key in reply:
        print(title, label(reply[key]))
    if isinstance(build_marks, dict):
      for key, stage in (('builder', '빌더 생성 전'), ('parse_entry', 'ONNX 파싱 시작 전'),
                         ('parser', '파서 메모리 반환 전'), ('plan', '플랜 저장 전')):
        if type(build_marks.get(key)) is int:
          print(stage, '여유 RAM', build_marks[key], 'MiB')
    total, costs = reply.get('watchdog_elapsed_ns'), reply.get('phase_elapsed_ns')
    if type(total) is int and 0 <= total < 960_000_000_000:
      print(f'임시 저장소 정리까지 감시 경과 {total / 1e9:.3f}초 · 한도 960초')
      stages = (('prepare', '준비'), ('build', '빌드·저장'), ('load', '로드·입력 준비'), ('warm', '예열'),
                ('benchmark', '반복 검사'), ('replay', '148회 비교'), ('paced', '장시간 재생'), ('cleanup', '엔진 정리'))
      if (isinstance(costs, dict) and all(type(n) is int and 0 <= n <= total for n in costs.values())
          and sum(costs.values()) <= total):
        for key, title in stages:
          if key in costs:
            print(f'{title} 구간 {costs[key] / 1e9:.3f}초')
        if paced and 'paced' in costs and not show_paced_history(reply.get('paced_history'), costs['paced']):
          print('장시간 재생 중 GPU 클럭·부하 이력을 확인할 수 없습니다.')
    if type(reply.get('build_min_mib')) is int:
      print('빌드 중 최소 여유 RAM', reply['build_min_mib'], 'MiB')
    elif type(reply.get('sampled_build_min_mib')) is int:
      print('빌드 중 최소 여유 RAM', reply['sampled_build_min_mib'], 'MiB · 일부 표본만 확인')
    if type(reply.get('parser_cache_advised')) is bool:
      print('임시 ONNX 페이지 캐시 반환 요청 수락', reply['parser_cache_advised'], '· 실제 회수량은 미확인입니다.')
    if isinstance(marks, dict):
      for step, label_text in (('plan', '플랜 검증'), ('deserialized', '역직렬화'), ('context', '실행 컨텍스트 생성')):
        if type(marks.get(step)) is int:
          print('임시 엔진', label_text, '직후 여유 RAM', marks[step], 'MiB')
    if type(load_min) is int:
      print('임시 엔진 로드 중 관측한 최소 여유 RAM', load_min, 'MiB')
    elif type(reply.get('sampled_load_min_mib')) is int:
      print('임시 엔진 로드 중 관측한 최소 여유 RAM', reply['sampled_load_min_mib'], 'MiB · 일부 표본만 확인')
    if type(reply.get('postload_ram_mib')) is int:
      print('임시 엔진 로드 직후 여유 RAM', reply['postload_ram_mib'], 'MiB')
    if isinstance(inference, dict):
      for step, title in boundaries.items():
        if type(inference.get(step)) is int:
          print('임시 엔진', title, '여유 RAM', inference[step], 'MiB')
    if type(reply.get('inference_min_mib')) is int:
      print('추론 단계별 최소 여유 RAM', reply['inference_min_mib'], 'MiB')
    elif type(reply.get('sampled_inference_min_mib')) is int:
      print('추론 단계별 최소 여유 RAM', reply['sampled_inference_min_mib'], 'MiB · 일부 표본만 확인')
    if type(reply.get('final_ram_mib')) is int:
      print('엔진 정리 후 여유 RAM', reply['final_ram_mib'], 'MiB')
    if 'reason' not in reply and not memory_ok:
      raise Stop('시험 중 2 GiB 여유 RAM 유지 증거가 불완전합니다.')
    for key, title in (('plan_sha256', '시험 엔진'), ('output_sha256', '전체 출력')):
      if isinstance(reply.get(key), str) and re.fullmatch('[a-f0-9]{64}', reply[key]):
        print(title, 'SHA-256', reply[key])
    runtime_ok = reply.get('fe_runtime_verified') is True
    print('Orin-sm87 · L4T 36.4.7 · TensorRT 10.3.0 확인', runtime_ok)
    print('같은 실행의 CPU·GPU 입력 이력 일치', reply.get('same_inputs') is True)
    print('합성 입력 148개에서 GPU 출력 및 반복 비교 비트 일치', runtime_ok and reply.get('gpu_bit_exact') is True and reply.get('same_inputs') is True,
          '· 50ms 기한 및 실제 카메라 입력 검증은 별개입니다.')
    if type(reply.get('min_ram_mib')) is int:
      print('시험 중 최소 여유 RAM', reply['min_ram_mib'], 'MiB')
    for device in ('cpu', 'gpu'):
      for group in ('static', 'recurrent', 'raw_vs_replay', 'repeat_vs_replay', 'candidate_call_ms',
                    'jetlink_ms', 'backend_call_ms', 'output_check_ms', 'input_hash_ms', 'input_setup_ms', 'engine_sync_ms', 'readback_check_ms'):
        row = reply.get(device+'_'+group)
        if isinstance(row, dict):
          print(device.upper(), group, {label(k): v for k, v in row.items() if type(v) in (int, float)})
    low = reply.get('cpu_low_bytes')
    if reply.get('reason') == 'RAM_FLOOR' and type(low) is int and 0 <= low < 2 << 30:
      print(f'CPU 준비 중 가용 RAM 하한 미달 · {low // 1024:,} KiB')
    if paced:
      rows = reply.get('cpu_history_rows')
      if (paced == 'continuous' and reply.get('reason') in ('RAM_FLOOR', 'GPU_9001_BUDGET')
          and type(rows) is int and 0 <= rows <= 9001):
        print(f'중단 전 CPU 원본 이력 기록 {rows:,} / 9,001개 · GPU 재생 미실행')
        cost = reply.get('cpu_history_cost')
        if (type(cost) is dict and cost.keys() == {'calls', 'total_ns'}
            and type(cost['calls']) is int and max(1, rows) <= cost['calls'] <= min(9001, rows + 1)
            and type(cost['total_ns']) is int and 0 < cost['total_ns'] <= 960_000_000_000):
          count, total = cost['calls'], cost['total_ns']
          print(f'CPU 원본 호출 {count:,}회 · 누적 {total / 1e9:.3f}초 · 평균 {total / count / 1e6:.3f}ms · 기록 전 중단 {count - rows}회')
      remaining = reply.get('paced_remaining_ns')
      if type(remaining) is int and 0 <= remaining <= 960_000_000_000:
        print(f'장시간 시험 직전 감시 잔여 시간 {remaining / 1e9:.9f}초 · 9,001개 시간 구간에 450.05초가 필요합니다.')
      if reply.get('reason') == 'GPU_9001_BUDGET':
        print('감시 잔여 시간이 부족하거나 확인되지 않아 장시간 시험을 승인하지 않습니다.')
      if not show_panel(reply.get('panel')):
        print('HUD 패널 쓰기 기록이 없거나 불완전해 속도 판정을 보류합니다.')
      print('실제 HUD 20fps와 GPU 동시 완주 및 실차 장애 복귀는 미검증입니다.')
      metrics = reply.get('paced')
      if isinstance(metrics, dict):
        history = '독립 이력 연속 재생' if paced == 'continuous' else '원본 148개 입력 반복'
        print('GPU 합성 9,001개 시간 구간 ·', history,
              {label(k): v for k, v in metrics.items() if type(v) is int})
        missed = metrics.get('timing_failure_frame')
        if type(missed) is int and 1 <= missed <= 9001:
          print(f'{missed}번째 시간 판정 실패 · 예정 시각 기준 · 음수는 예정 시각 이전입니다.')
          setup = metrics.get('early_setup_ns')
          if type(setup) is int and 0 <= setup < 1 << 63:
            print('예정 시각 전 입력 준비 소요', f'{setup / 1e6:.6f}ms')
          ready, checked, dispatch = (metrics.get(k) for k in ('ready_offset_ns', 'wait_offset_ns', 'dispatch_offset_ns'))
          recheck_ns = None
          if (type(ready) is int and type(dispatch) is int and 0 <= ready <= dispatch < 1 << 63
              and 'wait_offset_ns' not in metrics):
            # Preparation crossed the slot. The worker never entered the sleep branch.
            recheck_ns = 0
          elif (all(type(t) is int and abs(t) < 1 << 63 for t in (ready, checked, dispatch))
              and ready < 0 <= dispatch and ready <= checked <= dispatch):
            # Only the portion before the slot is part of early_setup_ns.
            print('준비 후 재확인 구간 중 예정 시각 이전', f'{(min(checked, 0) - ready) / 1e6:.6f}ms')
            if checked < 0:
              print('대기 후 예정 시각 대비 지연', f'{dispatch / 1e6:.6f}ms')
            else:
              print('재확인 시 예정 시각에 도달해 예약 대기 생략')
            recheck_ns = min(checked, 0) - ready
          # Work maxima exclude undispatched frames. Charge pre-slot work only once.
          if (recheck_ns is not None and type(setup) is int and recheck_ns <= setup <= 50_000_000
              and 50_000_000 <= setup + dispatch < 1 << 63):
            print('요청 시작 전 시한 소진 · 입력 준비 포함', f'{(setup + dispatch) / 1e6:.6f}ms')
          for key, title in (('stimulus_offset_ns', '독립 입력 생성 후'), ('history_read_offset_ns', 'CPU 원본 이력 읽기 후'),
                             ('stimulus_hash_offset_ns', '독립 입력 지문 계산 후'),
                             ('ready_offset_ns', '입력 준비 후'), ('wait_offset_ns', '대기 직전 재확인'),
                             ('dispatch_offset_ns', '요청 시작'), ('send_start_offset_ns', '상태 복사 후 송신 직전'),
                             ('client_start_offset_ns', '입력 이력 확인 후 Jetlink 호출 직전'),
                             ('copy_begin_offset_ns', '로컬 수신 버퍼 복사 직전'), ('copy_image_offset_ns', '카메라 바이트 복사 직전'),
                             ('copy_second_offset_ns', '두 번째 카메라 복사 직전'),
                             ('copy_state_offset_ns', 'FP32 상태 복사 직전'), ('copy_end_offset_ns', '로컬 수신 버퍼 복사 직후'),
                             ('send_copy_offset_ns', '로컬 요청 복사 중'), ('send_offset_ns', '로컬 요청 송신 후'),
                             ('request_header_offset_ns', '로컬 요청 헤더 확인 후'),
                             ('input_first_plane_offset_ns', '첫 번째 카메라 대조 후'),
                             ('input_image_checked_offset_ns', '카메라 바이트 대조 후'), ('input_checked_offset_ns', '입력 바이트 대조 후'),
                             ('queue_start_offset_ns', '요청 대조 후 큐 처리 전'),
                             ('img_cast_offset_ns', '첫 카메라 변환 중'), ('big_img_cast_offset_ns', '두 번째 카메라 변환 중'),
                             ('img_queue_offset_ns', '첫 카메라 큐 입력 후'), ('big_img_queue_offset_ns', '두 번째 카메라 큐 입력 후'),
                             ('img_gather_offset_ns', '첫 카메라 이력 준비 후'), ('big_img_gather_offset_ns', '두 번째 카메라 이력 준비 후'),
                             ('queue_end_offset_ns', '순환 큐 준비 완료 후'), ('hash_start_offset_ns', '입력 지문 확인 전'),
                             ('action_t_hash_offset_ns', 'action_t 지문 계산 후'), ('big_img_hash_offset_ns', 'big_img 마지막 지문 계산 구간 후'),
                             ('desire_pulse_hash_offset_ns', 'desire_pulse 지문 계산 후'), ('features_buffer_hash_offset_ns', '은닉 이력 지문 계산 후'),
                             ('img_hash_offset_ns', 'img 마지막 지문 계산 구간 후'), ('traffic_convention_hash_offset_ns', 'traffic_convention 지문 계산 후'),
                             ('hash_offset_ns', '입력 지문 검사 시점'), ('reset_offset_ns', 'GPU 버퍼 초기화 직전'),
                             ('reset_progress_offset_ns', 'GPU 버퍼 초기화 중 다음 전송 직전'),
                             ('launch_offset_ns', '엔진 호출 직전'), ('engine_done_offset_ns', '추론 응답 복사 후'),
                             ('readback_start_offset_ns', '역전송 검사 준비 후'), ('readback_ready_offset_ns', '마지막 역전송 요청 직전'),
                             ('readback_submit_offset_ns', '마지막 역전송 요청 후'), ('readback_sync_offset_ns', '역전송 동기화 후'),
                             ('finished_offset_ns', '추론과 역전송 검사 후'), ('reply_copy_offset_ns', 'FP32 응답 본문 복사 직전'),
                             ('reply_copied_offset_ns', '응답 버퍼 복사 후'), ('reply_ready_offset_ns', '응답 송신 처리 완료'),
                             ('reply_received_offset_ns', '응답 프레임 수신 확인 후'), ('reply_decode_offset_ns', '응답 해석 후'),
                             ('returned_offset_ns', '응답 확인 후'),
                             ('audited_offset_ns', '역전송 횟수 확인 후'), ('compared_offset_ns', '출력 비교 후'),
                             ('terminal_offset_ns', '최종 횟수 재검사 직전'), ('end_offset_ns', '프레임 검사 종료')):
            delta = metrics.get(key)
            if type(delta) is int and abs(delta) < 1 << 63:
              print(title, f'{delta / 1e6:.6f}ms')
          for key, stage in (('history_read_thread_ns', '원본 이력 읽기 구간'), ('stimulus_hash_thread_ns', '독립 입력 지문 구간'),
                             ('request_thread_ns', 'Jetlink 요청 시작부터 큐 검사 중단까지'), ('hash_thread_ns', '입력 지문 검사 중단까지'),
                             ('copy_thread_ns', '로컬 요청 복사 구간'), ('compare_thread_ns', '출력 비교 구간')):
            cpu = metrics.get(key)
            if type(cpu) is int and 0 <= cpu < 1 << 63:
              print(stage, '현재 스레드 CPU 사용 시간', f'{cpu / 1e6:.6f}ms')
          # The boundary that stopped replay need not be its longest interval.
          # Byte positions are per camera, in UINT8 source or paired FP16 history.
          for prefix, stage, size in (('cast', '변환', 6 * 128 * 256), ('hash', '지문', 12 * 128 * 256 * 2)):
            duration, camera, end = (metrics.get(f'{prefix}_peak_{key}') for key in ('ns', 'camera', 'bytes'))
            if (type(duration) is int and 0 <= duration < 1 << 63 and type(camera) is int and camera in (1, 2)
                and type(end) is int and 0 < end <= size):
              name = 'img' if camera == 1 else 'big_img'
              print(f'최장 {stage} 구간 · {name} · {end}바이트 지점 · {duration / 1e6:.6f}ms')
              cpu = metrics.get(f'{prefix}_peak_thread_ns')
              if type(cpu) is int and 0 <= cpu < 1 << 63:
                print(f'최장 {stage} 구간 현재 스레드 CPU 사용 시간', f'{cpu / 1e6:.6f}ms')
          hashed = metrics.get('camera_hashed_bytes')
          if type(hashed) is int and 0 < hashed <= 2 * 12 * 128 * 256 * 2:
            print('두 카메라 지문 계산에 반영한 바이트', hashed)
          resets = metrics.get('reset_submitted')
          # At most six input resets and one correction per non-camera byte before the output reset.
          if type(resets) is int and 0 <= resets <= 6 + 2 * (24 * 512 + 25 * 8 + 2 + 2):
            print('GPU 초기화 명령 제출', resets, '건 · 완료 여부는 별도 확인이 필요합니다.')
          submitted = metrics.get('readback_submitted')
          if type(submitted) is int and 1 <= submitted <= 7:
            print('검사 역전송 요청', submitted, '/ 7건 · 완료 여부는 별도 확인이 필요합니다.')
      if 'reason' not in reply:
        validate_paced(reply, paced=paced)
        if paced == 'continuous':
          print('격리된 Jetlink 연속 요청 9,001개 · 최초 초기화 1회 · 중간 초기화 0회 · 실제 USB 왕복은 미검증입니다.')
          print('연속 CPU·GPU 전체 출력 SHA-256', reply['continuous_output_sha256'])
        else:
          print('격리된 Jetlink 순환 요청 8,513개 · 이력 초기화 61회 · 고정 입력 직접 검사 488개 · 실제 USB 왕복은 미검증입니다.')
  if 'reason' in reply:
    raise Stop('Jetson 확인 필요 · ' + label(reply['reason']))
  for current, minimum, floor in (('ram_mib', 'required_mib', 6656), ('free_mib', 'required_free_mib', 4096)):
    if (type(reply.get(current)) is not int or type(reply.get(minimum)) is not int or not reply[current] >= reply[minimum] >= floor):
      raise Stop('메모리 또는 저장 공간 확인이 불완전합니다.')
  if (interrupted_history(reply)
      or reply.get('driving_approved') is not False or reply.get('production_cache_published') is not False
      or not all(reply.get(key) is True for key in ('model_verified', 'display_only', 'reverse_offroad'))
      or reply.get('missing') != [] or reply.get('synthetic_passed') is not run
      or (run and (reply.get('gpu_bit_exact') is not True
                   or not all(isinstance(reply.get(k), str) and re.fullmatch('[a-f0-9]{64}', reply[k])
                              for k in ('plan_sha256', 'output_sha256'))
                   or reply.get('same_outputs') is not True or reply.get('same_inputs') is not True
                   or reply.get('trt_version_verified') is not True or reply.get('fe_runtime_verified') is not True
                   or reply.get('cpu_passed') is not True))
      or phase != ('complete' if run else 'preflight_only')):
    raise Stop('검사 증거가 불완전합니다.')
  if not run and (wait_memory or 'memory_samples' in reply or 'stable_samples' in reply):
    total, stable = reply.get('memory_samples'), reply.get('stable_samples')
    if type(total) is not int or type(stable) is not int or not total >= stable == 3:
      raise Stop('연속 메모리 표본을 확인할 수 없습니다.')
  if run and paced:
    gap = reply['paced']['max_gap_ns']
    print('입력 준비와 출력 대조를 포함한 프레임 처리 시간 최대', f"{reply['paced']['max_work_ns'] / 1e6:.6f}ms")
    print('GPU 합성 20Hz 고정 구간 9,001회 통과 · 연속 완료 간격 50ms 이내',
          '충족' if gap <= 50_000_000 else '미충족', f'· 최대 {gap / 1e6:.6f}ms · 실차 추론 및 주행 미승인')
  elif run:
    print('합성 입력 시험 통과 · 실차 추론 및 주행 미승인')
  else:
    print('연속 3개 표본 확인' if wait_memory else '사전 조회 완료', '· 빌드 직전 RAM은 미검증이며 GPU 시험을 실행하지 않았습니다.')


def main():
  parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
  parser.add_argument('commit')
  modes = parser.add_mutually_exclusive_group(required=True)
  modes.add_argument('--inspect-parked', action='store_true', help='시동 ON 정차 시 사전 조회만 실행합니다.')
  modes.add_argument('--inspect-fe', action='store_true')
  modes.add_argument('--run-fe-synthetic', action='store_true')
  parser.add_argument('--resources', action='store_true', help='정차 상태에서 별도 ORT 경로와 메모리 5개 표본만 조회합니다.')
  replay = parser.add_mutually_exclusive_group()
  replay.add_argument('--paced-9001', dest='paced', action='store_true', help='분리 시험대에서 합성 출력 검사 후 50ms 간격 반복 검사를 추가합니다.')
  replay.add_argument('--continuous-9001', dest='paced', action='store_const', const='continuous',
                      help='분리 시험대에서 CPU 원본과 GPU 후보가 각각 이력을 이어 가는 연속 검사를 추가합니다.')
  parser.add_argument('--wait-offroad', action='store_true', help='사전 조회에만 최대 60초의 로컬 전환 대기를 추가합니다.')
  parser.add_argument('--wait-memory', action='store_true', help='Offroad 사전 조회에서만 최대 120초간 연속 여유 RAM 표본을 확인합니다.')
  parser.add_argument('--disconnected-bench', action='store_true')
  args = parser.parse_args()
  if args.resources and not args.inspect_parked:
    parser.error('--resources는 --inspect-parked 전용입니다.')
  if args.paced and not args.run_fe_synthetic:
    parser.error('9,001회 검사는 분리 시험대의 합성 시험 전용입니다.')
  if args.wait_memory and not args.inspect_fe:
    parser.error('--wait-memory는 --inspect-fe 사전 조회에만 사용할 수 있습니다.')
  if args.wait_offroad and not args.inspect_fe:
    parser.error('--wait-offroad는 --inspect-fe 사전 조회에만 사용할 수 있습니다.')
  if args.run_fe_synthetic != args.disconnected_bench:
    parser.error('합성 시험은 차량에서 분리된 시험대에서만 --run-fe-synthetic --disconnected-bench로 실행하세요.')
  try:
    if os.geteuid() == 0 or Path.cwd() != Path('/data/openpilot'):
      raise Stop('콤마 일반 계정으로 /data/openpilot에서 실행하세요.')
    check, data = sources(args.commit)
    print('검사 버전과 파일 지문 확인', args.commit[:8], flush=True)
    from openpilot.tools.nexo_usb import probe
    if args.inspect_fe or args.inspect_parked:
      check.bulk()
    if args.inspect_parked:
      inspect_parked(probe, check, data, resources=args.resources)
      return 0
    if args.paced == 'continuous':
      print('CPU 원본 이력 준비도 960초 감시에 포함됩니다. 장시간 재생에 필요한 450.05초가 남지 않으면 중단합니다.', flush=True)
    reply = inspect_peer(probe, check, data, args.run_fe_synthetic, wait=args.wait_offroad, wait_memory=args.wait_memory, paced=args.paced)
    summarize(reply, args.run_fe_synthetic, paced=args.paced, wait_memory=args.wait_memory)
  except Stop as exc:
    print('중단 ·', exc)
    return 1
  except Exception as exc:
    condition = '실시간 정차 신호' if args.inspect_parked else 'Offroad'
    print(f'중단 · {condition}, USB SuperSpeed, NCM 경로 및 관리 SSH를 확인하세요.', type(exc).__name__)
    return 1
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
