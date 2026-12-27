"""Package the pinned FE two-root installer with offline self-test and read-only verification."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile
import zipimport

SOURCE = '765111b2c6bf4afdc96316a1d53b4f8c06abe7f8'
KIT = '55af28ac5a07d6dcb73b60315f90e6c42abbbe2a28200b81c81261d30a857c43'
COMMA = 'a893886ccfd44da00ad62878dbea965acb375527870fa29fd6922d67dd7fdac2'
JETSON = 'c341e40fdc98190865d7652a6e7a1c55e3179bf38536af338017d302fb721ee7'


def package(data):
  """No target files are read during packaging. Preserve the original modules, license and transaction."""
  if hashlib.sha256(data).hexdigest() != KIT:
    raise ValueError('기준 정비 도구 SHA-256 불일치')
  buffer = io.BytesIO()
  with zipfile.ZipFile(io.BytesIO(data)) as original, zipfile.ZipFile(buffer, 'w') as out:
    for name in original.namelist():
      if name != '__main__.py':
        out.writestr(zipfile.ZipInfo(name), original.read(name))
    out.writestr(zipfile.ZipInfo('__main__.py'), Path(__file__).read_bytes())
  return buffer.getvalue()


def build():
  parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
  parser.add_argument('base_kit', type=Path)
  parser.add_argument('output', type=Path)
  args = parser.parse_args()
  if os.geteuid() == 0:
    parser.error('정비 패키지는 일반 계정으로 만드세요.')
  content = package(args.base_kit.read_bytes())
  with args.output.open('xb') as stream:
    stream.write(content)
  print(hashlib.sha256(content).hexdigest(), '', args.output)


def fingerprints(pair, uid):
  """Exercise zipimport, source reconstruction, compilation and both boot identities without mounting anything."""
  if type(uid) is not int or not 1000 <= uid < 65534:
    raise ValueError('승인된 Jetson 연구 계정의 UID가 필요합니다.')
  result = {}
  for board, worker, expected in (('comma', None, COMMA), ('jetson', uid, JETSON)):
    data, = pair.registered_files(worker).values()
    compile(data, board, 'exec')
    result[board] = hashlib.sha256(data).hexdigest()
    if worker is not None:
      for tag in (br'\nhandoff(%s)\n', br'\nSocketUser=%s\n'):
        match = tag % str(worker).encode()
        if data.count(match) != 1:
          raise ValueError('Jetson 서비스 계정이 일치하지 않습니다.')
        data = data.replace(match, tag % b'<uid>')
    if hashlib.sha256(data).hexdigest() != expected:
      raise ValueError('부팅 생성기 SHA-256 불일치')
  return result


def readonly_mounts(roots, mountinfo):
  # Called in addition to parked_roots' full ext4, device and isolation checks.
  rows = [line.split() for line in mountinfo.splitlines()]
  result = []
  for path in roots:
    row, = [r for r in rows if r[4] == str(path)]
    if any('ro' not in flags.split(',') or 'rw' in flags.split(',') for flags in (row[5], row[-1])):
      raise ValueError('등록 후 검증에는 양쪽 시스템 파티션이 모두 읽기 전용이어야 합니다.')
    result.append((row[0], row[2]))
  return result


def maintenance(tool, roots, uid, *, register=False, verify=False):
  if register and verify:
    raise ValueError('등록과 읽기 전용 재검사는 동시에 실행할 수 없습니다.')
  expected = fingerprints(tool.pair, uid)

  def mounts():
    return readonly_mounts(roots, Path('/proc/self/mountinfo').read_text()) if verify else None

  before = mounts()
  # Keep all writes and rollback inside the existing two-root transaction.
  result = tool.maintain(*roots, uid, apply=register)
  if before != mounts():
    raise RuntimeError('검사 중 정비 마운트가 변경되었습니다.')
  entries = result['roots']
  if set(entries) != set(expected) or any(entries[key]['sha256'] != digest for key, digest in expected.items()):
    raise RuntimeError('등록 내용이 기준 생성기와 다릅니다. 양쪽을 다시 검사하세요.')
  both = result['registration_verified'] is True and all(r['present'] is True for r in entries.values())
  if (register or verify) and not both:
    raise RuntimeError('양쪽 등록을 확인하지 못했습니다. 부팅 전 정비 상태를 확인하세요.')
  return dict(source=SOURCE, roots=entries, registration_verified=both, readonly_verified=verify and both,
              boot_verified=False, roundtrip_verified=False, gpu_verified=False, driving_approved=False)


def station():
  parser = argparse.ArgumentParser(description='넥쏘 FE 콤마4·Jetson 오프라인 정비 전용', allow_abbrev=False)
  mode = parser.add_mutually_exclusive_group(required=True)
  mode.add_argument('--self-test', action='store_true', help='장치 접근 없이 두 생성기를 복원하고 지문을 대조합니다.')
  mode.add_argument('--check', action='store_true', help='양쪽 시스템 파티션의 등록 요건과 파일을 검사합니다.')
  mode.add_argument('--register', action='store_true', help='격리된 비활성 시스템 파티션에 누락된 생성기만 추가합니다.')
  mode.add_argument('--verify-readonly', action='store_true', help='읽기 전용으로 다시 연결한 양쪽 파티션을 검사합니다.')
  parser.add_argument('--comma-root', type=Path)
  parser.add_argument('--jetson-root', type=Path)
  parser.add_argument('--jetson-research-uid', type=int)
  args = parser.parse_args()
  if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode):
    parser.error('python3 -ISB 옵션이 필요합니다.')
  from openpilot.tools.nexo_usb import parked_roots as tool
  targets = (args.comma_root, args.jetson_root, args.jetson_research_uid)
  if args.self_test:
    if any(value is not None for value in targets):
      parser.error('자체 검사에는 대상 경로와 계정을 지정할 수 없습니다.')
    for uid in (1001, 65533):  # Fixture UIDs only. No default account for maintenance.
      fingerprints(tool.pair, uid)
    print('생성기 자체 검사 통과 · 장치 등록, 부팅, USB 왕복, 추론은 미검증입니다.')
    return 0
  if any(value is None for value in targets):
    parser.error('양쪽 파티션 경로와 승인된 연구 계정 UID가 필요합니다.')
  result = maintenance(tool, targets[:2], targets[2], register=args.register, verify=args.verify_readonly)
  print(json.dumps(result, indent=2))
  return 0 if result['registration_verified'] else 1


if __name__ == '__main__':
  if isinstance(__loader__, zipimport.zipimporter):
    try:
      raise SystemExit(station())
    except Exception as exc:
      print('정비 중단 ·', type(exc).__name__, str(exc)[:240], file=sys.stderr)
      raise SystemExit(2) from None
  else:
    build()
