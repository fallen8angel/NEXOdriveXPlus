#!/usr/bin/env bash
# Invoked from a verified commit, never from the boot service.
set -euo pipefail
umask 077
r=${1:?검사할 커밋이 필요합니다}
[[ $# == 1 || ( $# == 2 && ( $2 == --inspect-boot-environment || $2 == --inspect-boot-routes || $2 == --check-boot-roundtrip || $2 == --check-ai-suite || $2 == --check-persistent-bulk ) ) ]]
[[ $r =~ ^[0-9a-f]{40}$ && $PWD == /data/openpilot && $(id -u) != 0 ]]
[[ $(git rev-parse --verify "$r^{commit}") == "$r" ]]
git merge-base --is-ancestor "$r" FETCH_HEAD

if [[ ${2:-} == --check-ai-suite || ${2:-} == --check-persistent-bulk ]]; then
  if [[ $2 == --check-persistent-bulk ]]; then
    file=/usr/lib/systemd/system-generators/nexo-fe-boot
    if [[ ! -e $file && ! -L $file ]]; then
      set -- "$r" --inspect-registration
    else
      set -- "$r" --check-boot-roundtrip
    fi
  fi
  echo "verified_commit=$r"
  # Read-only identities only. Nothing in the checkout or on the peer is
  # imported before the vendor registration has been checked.
  python3 -I -S -B - "$2" <<'LOCAL'
import sys
import hashlib
import os
from pathlib import Path
import stat


def verify_local(root, missing=False):
  def read(key, modes, size):
    path = root/key
    for parent in path.parents:
      info = parent.lstat()
      if not stat.S_ISDIR(info.st_mode) or info.st_uid or not os.statvfs(parent).f_flag & os.ST_RDONLY:
        raise SystemExit('읽기 전용 시스템 경로 미확인 '+key)
      if parent == root:
        break
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid or info.st_gid or stat.S_IMODE(info.st_mode) not in modes
        or info.st_size != size):
      raise SystemExit('원본 파일 형식·소유자·권한·크기 미확인 '+key)
    with open(path, 'rb', opener=lambda p, f: os.open(p, f | os.O_NOFOLLOW | os.O_NONBLOCK)) as source:
      fd = source.fileno()
      if not os.fstatvfs(fd).f_flag & os.ST_RDONLY or not os.path.samestat(info, os.fstat(fd)):
        raise SystemExit('읽기 전용 파일 미확인 '+key)
      data = source.read(size+1)
      if len(data) != size or any(not os.path.samestat(info, item) or item.st_ctime_ns != info.st_ctime_ns
                                 for item in (os.fstat(fd), path.lstat())):
        raise SystemExit('검사 중 파일 변경 '+key)
    return hashlib.sha256(data).hexdigest()

  for key, modes, size, pin in (
    ('usr/lib/systemd/system/comma.service', (0o644, 0o664), 367, 'eb5b82d979b5e94cdf2f089736a9d72e1b72cd08a465393405fb1c24057248bb'),
    ('usr/comma/comma.sh', (0o755, 0o775), 2898, 'bcba2b336cf0ca852786f8a58bbce407e0e9fe952c26fc5d903f6d9a34b44b4f'),
    ('usr/lib/systemd/system-generators/nexo-fe-boot', (0o755,), 43229, 'a893886ccfd44da00ad62878dbea965acb375527870fa29fd6922d67dd7fdac2'),
  ):
    try:
      digest = read(key, modes, size)
    except FileNotFoundError:
      if key.endswith('/nexo-fe-boot'):
        if missing:
          print('콤마4 미등록 · 정차 조건 확인 후 NCM으로 양쪽 등록 요건만 조회합니다. 촬영과 전송 시험은 생략합니다.', flush=True)
          return
        raise SystemExit('comma_registration_missing — 영구 등록 전입니다. SSH·촬영·왕복 없이 중단합니다.') from None
      raise SystemExit('기본 파일 누락 '+key) from None
    if digest != pin:
      raise SystemExit('해시 불일치 '+key)
    print(key, 'SHA-256 일치', flush=True)


verify_local(Path('/'), missing=sys.argv[1:] == ['--inspect-registration'])
LOCAL
fi

if [[ $# == 2 && $2 == --check-boot-roundtrip ]]; then
  echo "verified_commit=$r"
  # Surface metadata even when neither board has been provisioned. Do not
  # follow links, read rejected files or start a remote session just for this.
  LC_ALL=C /usr/bin/stat -c '%n | type=%F | mode=%a | uid=%u gid=%g | size=%s' -- \
    /usr/lib/systemd/system/comma.service /usr/comma/comma.sh
  entry=/usr/lib/systemd/system-generators/nexo-fe-boot
  if [[ ! -f "$entry" || ! -x "$entry" || -L "$entry" ]]; then
    echo 'comma_registration_missing — 콤마4 영구 등록 파일을 확인하지 못했습니다. 부팅 등록 전이므로 SSH·촬영·왕복 없이 중단합니다.'
    exit 1
  fi
fi

d=$(mktemp -d /tmp/nexo-boot-p24-XXXXXXXX)
trap 'rm -f -- "$d/parked_cpu.py" "$d/parked_shadow.py" "$d/level5.py"; rmdir "$d"' EXIT
for f in parked_cpu.py parked_shadow.py level5.py; do
  git show "$r:openpilot/tools/nexo_usb/$f" > "$d/$f"
done
pin=680a95761254c918ac136881b11c1226e065f99e83150f61cbfd618b77b64822
sum=$(cat "$d"/{parked_cpu,parked_shadow,level5}.py | sha256sum)
[[ ${sum%% *} == "$pin" ]] || { echo '검사 파일 해시 불일치'; exit 1; }
log=$(mktemp "/tmp/nexo-boot-${r:0:8}-XXXXXXXX.log")
echo "검사 로그 $log"
echo "verified_commit=$r" | tee "$log"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=/data/openpilot
if [[ ${2:-} == --check-ai-suite ]]; then
  echo '시동 ON 정차 P단 전용 검사입니다. 부팅 순서와 USB Bulk 왕복을 먼저 검사합니다.'
  python3 -B -u "$d/parked_cpu.py" --parked-fe-no-research --check-boot-roundtrip </dev/null 2>&1 | tee -a "$log"
  echo '왕복 확인 후 24쌍 CPU 비교와 복귀 검사를 시작합니다. GPU와 실제 화면 표시는 별도 검증 대상입니다.'
elif [[ $# == 2 ]]; then
  python3 -B -u "$d/parked_cpu.py" --parked-fe-no-research "$2" </dev/null 2>&1 | tee -a "$log"
  exit
fi
python3 -B -u "$d/parked_cpu.py" \
  --parked-fe-no-research --allow-parked-camera-cpu-to-jetson \
  --check-existing-bulk --use-parked-ai3 --require-boot-pair --lossless-upload \
  --screen-arm-split --bind-arm-policy --bind-arm-late --screen-arm-cubes --screen-arm-tail2 \
  --live-bulk-9001 </dev/null 2>&1 | tee -a "$log"
