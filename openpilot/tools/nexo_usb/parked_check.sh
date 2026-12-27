#!/usr/bin/env bash
# Invoked from a verified commit, never from the boot service.
set -euo pipefail
umask 077
r=${1:?검사할 커밋이 필요합니다}
[[ $# == 1 || ( $# == 2 && ( $2 == --inspect-boot-environment || $2 == --inspect-boot-routes ||
  $2 == --check-boot-roundtrip || $2 == --check-ai-suite || $2 == --check-persistent-bulk || $2 == --check-agnos-stock ) ) ]]
[[ $r =~ ^[0-9a-f]{40}$ && $PWD == /data/openpilot && $(id -u) != 0 ]]
[[ $(git rev-parse --verify "$r^{commit}") == "$r" ]]
if ! git merge-base --is-ancestor "$r" FETCH_HEAD; then
  echo "부팅 검사 커밋을 받은 브랜치에서 확인하지 못했습니다. 전송 전에 중단합니다." >&2
  exit 1
fi

d=$(mktemp -d /tmp/nexo-boot-p24-XXXXXXXX)
trap 'rm -f -- "$d/parked_stock.py" "$d/parked_cpu.py" "$d/parked_shadow.py" "$d/level5.py"; rmdir "$d"' EXIT
git show "$r:openpilot/tools/nexo_usb/parked_stock.py" > "$d/parked_stock.py"
stock_pin=8362385934e45bbad212c6d16cdc2e7e489cbd564de2d88f128349875ded14d9
echo "$stock_pin  $d/parked_stock.py" | sha256sum -c --status - || { echo '원본 검사기 해시 불일치'; exit 1; }

if [[ ${2:-} == --check-ai-suite || ${2:-} == --check-persistent-bulk || ${2:-} == --check-agnos-stock ]]; then
  if [[ $2 == --check-persistent-bulk ]]; then
    file=/usr/lib/systemd/system-generators/nexo-fe-boot
    if [[ ! -e $file && ! -L $file ]]; then
      set -- "$r" --inspect-registration
    else
      set -- "$r" --check-boot-roundtrip
    fi
  fi
  echo "verified_commit=$r"
  python3 -I -S -B "$d/parked_stock.py" "$2"
  if [[ $2 == --check-agnos-stock ]]; then
    exit 0
  fi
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

for f in parked_cpu.py parked_shadow.py level5.py; do
  git show "$r:openpilot/tools/nexo_usb/$f" > "$d/$f"
done
pin=23cae86ad4554eb51ea9516da82e74af36412cddeade9cbac80b446af2af809e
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
