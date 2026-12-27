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

MODEL = 'f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'
MODULES = ('fe_study', 'fe_gelu', 'engine_experiments', 'model_accuracy', 'engine_candidates',
           'prepare_engine', 'onnx_inputs', 'onnx_contract', 'trt_observation', 'trt_diagnostics',
           'trt_conv_gelu_experiment', 'ssh_preflight')
FILES = ('nexo_usb/fe_check.py', 'jetson/LICENSE.jetlink', *(f'jetson/{name}.py' for name in MODULES))
PAYLOAD_SHA = 'a90f5c874400d73430417509e6a59cc109a75b299608ab16cf5c2034280eb3ca'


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
  def git(*args):
    return subprocess.check_output(['git', '--no-replace-objects', *args], timeout=15)
  git('merge-base', '--is-ancestor', rev, 'FETCH_HEAD')
  return bundle({name: git('show', f'{rev}:openpilot/tools/{name}') for name in FILES})


def bootstrap(expected, run):
  """Sent as source. Keep the control pipe open after receiving the archive."""
  import base64
  import hashlib
  import json
  import os
  from pathlib import Path
  import sys
  import tempfile
  try:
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
    with tempfile.TemporaryDirectory(prefix='nexo-fe-', dir='/dev/shm') as tmp:
      archive = Path(tmp)/'study.zip'
      archive.write_bytes(data)
      os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
      sys.path.insert(0, str(release))
      import openpilot.tools.jetson as package
      if Path(package.__file__).resolve().parent != release/'openpilot/tools/jetson':
        raise ImportError
      package.__path__.insert(0, str(archive))
      from openpilot.tools.jetson import fe_study
      if Path(fe_study.__file__).parent != archive or (root/'current').resolve(strict=True) != release:
        raise ImportError
      fe_study.main(run)
  except Exception as exc:
    print(json.dumps(dict(phase='bootstrap', reason=type(exc).__name__, synthetic_passed=False)), flush=True)


def exchange(peer, data, guard, timeout):
  # Nonblocking writes ensure that a stalled SSH handshake cannot stall the
  # local Offroad monitor. EOF on this pipe revokes the remote worker lease.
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
      print(f'Jetson 응답 대기 {int(now-start)}초 · Offroad 및 HUD 연결 감시 중', flush=True)
      progress = now + 30
    readable, writable, _ = select.select([peer.stdout], [peer.stdin] if outgoing else [], [], 0.2)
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


def inspect_peer(probe, check, data, run):
  from openpilot.selfdrive.modeld.jetlink.spec import NATIVE_MODEL, sha256_file
  if check.ai_flags() != ('1', '0', '없음'):
    raise Stop('시동을 끄고 IsOffroad=1, IsOnroad=0 및 Jetlink 비활성 상태를 확인하세요. SSH를 시작하지 않았습니다.')
  probe.guard()
  probe.require_usb_route('usb0')
  before = check.link_identity()
  if not before:
    raise Stop('7000번 리스너 또는 표시 전용 HUD 수신을 확인하지 못했습니다.')
  if sha256_file(NATIVE_MODEL)[0] != MODEL:
    raise Stop('콤마의 FE 모델이 다릅니다.')
  sample = 0.
  def guard(force=False):
    nonlocal sample
    probe.guard()
    now = time.monotonic()
    if force or now >= sample:
      if check.link_identity() != before:
        raise Stop('HUD 세션, 7000번 리스너 또는 USB 연결이 변경되었습니다.')
      sample = now + 1
  source = inspect.getsource(bootstrap) + f'\nbootstrap("{hashlib.sha256(data).hexdigest()}", {run!r})'
  cmd = [*probe.ssh_command(None), '/opt/carrot-jetlink/venv/bin/python -IB -c ' + shlex.quote(source)]
  guard(True)
  print('콤마 FE 모델 일치 · NCM으로 Jetson을 확인합니다.', flush=True)
  with probe.child(cmd) as peer:
    response = exchange(peer, data, guard, 1020 if run else 50)
  probe.require_usb_route('usb0')
  guard(True)
  print('관측 표본에서 7000번 리스너와 표시 전용 HUD 세션이 유지되었습니다.')
  return response


def summarize(reply, run):
  if not isinstance(reply, dict):
    raise Stop('Jetson 응답 형식 오류입니다.')
  def label(value):
    return value if isinstance(value, str) and re.fullmatch('[a-zA-Z0-9_]{1,64}', value) else '미확인'
  phase = label(reply.get('phase'))
  print('Jetson 검사 단계', phase, '· 보호 저장소 및 FE 모델 일치', reply.get('model_verified') is True,
        '· 표시 전용', reply.get('display_only') is True, '· 역방향 Offroad 확인', reply.get('reverse_offroad') is True)
  for name, key, limit in (('사용 가능 RAM', 'ram_mib', 'required_mib'), ('DATA 여유', 'free_mib', 'required_free_mib')):
    if type(reply.get(key)) is int and type(reply.get(limit)) is int:
      print(name, reply[key], 'MiB · 필요', reply[limit], 'MiB')
  if reply.get('missing'):
    print('확인되지 않은 모듈', ', '.join(label(s) for s in reply['missing']))
  if run:
    print('TensorRT 10.3.0 실행 버전 확인', reply.get('trt_version_verified') is True)
    if type(reply.get('min_ram_mib')) is int:
      print('시험 중 최소 여유 RAM', reply['min_ram_mib'], 'MiB')
    for device in ('cpu', 'gpu'):
      for group in ('static', 'recurrent', 'raw_vs_replay', 'repeat_vs_replay', 'candidate_call_ms'):
        row = reply.get(device+'_'+group)
        if isinstance(row, dict):
          print(device.upper(), group, {label(k): v for k, v in row.items() if type(v) in (int, float)})
  if 'reason' in reply:
    raise Stop('Jetson 확인 필요 · ' + label(reply['reason']))
  for current, minimum, floor in (('ram_mib', 'required_mib', 6656), ('free_mib', 'required_free_mib', 4096)):
    if (type(reply.get(current)) is not int or type(reply.get(minimum)) is not int or not reply[current] >= reply[minimum] >= floor):
      raise Stop('메모리 또는 저장 공간 확인이 불완전합니다.')
  if (reply.get('driving_approved') is not False or reply.get('production_cache_published') is not False
      or not all(reply.get(key) is True for key in ('model_verified', 'display_only', 'reverse_offroad'))
      or reply.get('missing') != [] or reply.get('synthetic_passed') is not run
      or (run and (reply.get('trt_version_verified') is not True or reply.get('cpu_passed') is not True
                   or type(reply.get('min_ram_mib')) is not int or reply['min_ram_mib'] < 2048))
      or phase != ('complete' if run else 'preflight_only')):
    raise Stop('검사 증거가 불완전합니다.')
  print('합성 입력 시험 통과 · 실차 추론 및 주행 미승인' if run else '사전 조건 충족 · GPU 빌드와 추론은 실행하지 않았습니다.')


def main():
  parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
  parser.add_argument('commit')
  modes = parser.add_mutually_exclusive_group(required=True)
  modes.add_argument('--inspect-fe', action='store_true')
  modes.add_argument('--run-fe-synthetic', action='store_true')
  parser.add_argument('--disconnected-bench', action='store_true')
  args = parser.parse_args()
  if args.run_fe_synthetic != args.disconnected_bench:
    parser.error('합성 시험은 차량에서 분리된 시험대에서만 --run-fe-synthetic --disconnected-bench로 실행하세요.')
  try:
    if os.geteuid() == 0 or Path.cwd() != Path('/data/openpilot'):
      raise Stop('콤마 일반 계정으로 /data/openpilot에서 실행하세요.')
    check, data = sources(args.commit)
    from openpilot.tools.nexo_usb import probe
    summarize(inspect_peer(probe, check, data, args.run_fe_synthetic), args.run_fe_synthetic)
  except Stop as exc:
    print('중단 ·', exc)
    return 1
  except Exception as exc:
    print('중단 · Offroad, USB SuperSpeed, NCM 경로 및 관리 SSH를 확인하세요.', type(exc).__name__)
    return 1
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
