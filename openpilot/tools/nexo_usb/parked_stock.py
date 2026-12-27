"""Read-only identities for the AGNOS 18.4 FE startup files. Pure standard library."""
import hashlib
import os
from pathlib import Path
import stat
import sys


# commaai/agnos-builder c58d12b539d863edcec0f2daabda43604d7d9b38.
# Only these complete mode layouts have a group-write exception.
SYSTEM = 'usr/lib/systemd/system/'
LAUNCH = {
  SYSTEM+'comma.service': (0o664, 367, 'eb5b82d979b5e94cdf2f089736a9d72e1b72cd08a465393405fb1c24057248bb'),
  'usr/comma/comma.sh': (0o775, 2898, 'bcba2b336cf0ca852786f8a58bbce407e0e9fe952c26fc5d903f6d9a34b44b4f'),
}
USB = {
  'usr/comma/set_adb.sh': (0o775, 1821, 'b462441a757330bc3c560a6e3b3cdc3eaf80fe0d8f987e7f5f61ead67f63e6a9'),
  'usr/comma/adbd': (0o775, 43152, '2198ecc345d14ea6526aefc5a692bc3d0149b5f1385f52aa13dc6beab915123c'),
  SYSTEM+'adbd.service': (0o664, 79, '5ae7cc3640554e0a6715a35b1f8b22912c918f4aa2d18a4856b91bdb39abece3'),
  SYSTEM+'adb-param-watcher.service': (0o664, 152, '418d17916a3f793e1b96d1ab41cc48fca6e1b0619950cd037a7c5b844e194bcb'),
  SYSTEM+'adb-param-watcher.path': (0o664, 84, '0f23e34376d4c14c38dc9f234757471bf5fe604d6a0cda7f923f861f5df9a6bb'),
}
GENERATOR = 'usr/lib/systemd/system-generators/nexo-fe-boot'
OWNER = (0o755, 43229, 'a893886ccfd44da00ad62878dbea965acb375527870fa29fd6922d67dd7fdac2')


def checked_mode(root, key, identity):
  mode, size, digest = identity
  path = root/key
  device = root.lstat().st_dev
  for part in reversed(Path(key).parents):
    parent = root/part
    info = parent.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid or info.st_mode & 0o022 or info.st_dev != device
        or not os.statvfs(parent).f_flag & os.ST_RDONLY):
      raise ValueError('읽기 전용 시스템 경로 미확인 '+key)
  info = path.lstat()
  actual = stat.S_IMODE(info.st_mode)
  if (not stat.S_ISREG(info.st_mode) or info.st_dev != device or info.st_nlink != 1 or info.st_uid or info.st_gid
      or actual not in (mode, mode & ~0o020) or info.st_size != size):
    raise ValueError('원본 파일 형식·소유자·권한·크기 미확인 '+key)
  with open(path, 'rb', opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW | os.O_NONBLOCK)) as source:
    fd = source.fileno()
    if not os.fstatvfs(fd).f_flag & os.ST_RDONLY or not os.path.samestat(info, os.fstat(fd)):
      raise ValueError('읽기 전용 파일 미확인 '+key)
    data = source.read(size+1)
    if len(data) != size or any(not os.path.samestat(info, item) or item.st_ctime_ns != info.st_ctime_ns
                               for item in (os.fstat(fd), path.lstat())):
      raise ValueError('검사 중 파일 변경 '+key)
  if hashlib.sha256(data).hexdigest() != digest:
    raise ValueError('해시 불일치 '+key)
  return actual


def identities(root):
  group = set()
  for key, identity in (LAUNCH | USB).items():
    if checked_mode(root, key, identity) & 0o020:
      group.add(key)
  if not group:
    return 'standard'
  if group == LAUNCH.keys():
    return 'factory_pair'
  if group == LAUNCH.keys() | USB.keys():
    return 'factory_seven'
  raise ValueError('AGNOS 18.4 원본 권한 조합 미확인')


def verify_local(root, mode):
  layout = identities(root)
  print('agnos_stock_verified', layout, '· AGNOS 18.4 원본 7개 해시·크기·소유자·권한 일치', flush=True)
  try:
    checked_mode(root, GENERATOR, OWNER)
  except FileNotFoundError:
    if mode == '--check-agnos-stock':
      print('comma_registration_missing · 콤마4 부팅 생성기 미등록, 설치와 USB 전송은 실행하지 않았습니다.')
      return
    if mode == '--inspect-registration':
      print('콤마4 미등록 · 정차 조건 확인 후 NCM으로 양쪽 등록 요건만 조회합니다. 촬영과 전송 시험은 생략합니다.', flush=True)
      return
    raise ValueError('comma_registration_missing — 영구 등록 전입니다. SSH·촬영·왕복 없이 중단합니다.') from None
  print('콤마4 부팅 생성기 SHA-256 일치 · 이번 부팅의 활성화 여부는 별도 확인이 필요합니다.', flush=True)


if __name__ == '__main__':
  if (not sys.flags.isolated or not sys.flags.no_site or os.geteuid() == 0 or len(sys.argv) != 2
      or sys.argv[1] not in ('--check-agnos-stock', '--inspect-registration', '--check-ai-suite', '--check-boot-roundtrip')):
    raise SystemExit('고정된 검사 실행기를 사용해 주세요.')
  try:
    verify_local(Path('/'), sys.argv[1])
  except (ValueError, OSError) as exc:
    raise SystemExit(str(exc)) from None
