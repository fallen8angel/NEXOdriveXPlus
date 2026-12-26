#!/usr/bin/env bash
# Invoked from a verified commit, never from the boot service.
set -euo pipefail
umask 077
r=${1:?검사할 커밋이 필요합니다}
[[ $# == 1 || ( $# == 2 && ( $2 == --inspect-boot-environment || $2 == --inspect-boot-routes || $2 == --check-boot-roundtrip ) ) ]]
[[ $r =~ ^[0-9a-f]{40}$ && $PWD == /data/openpilot && $(id -u) != 0 ]]
[[ $(git rev-parse --verify "$r^{commit}") == "$r" ]]
git merge-base --is-ancestor "$r" FETCH_HEAD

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
pin=345808cc293c7dd89a3936d8aa038577d8507c5be41fbc77026ff1e06078edbe
sum=$(cat "$d"/{parked_cpu,parked_shadow,level5}.py | sha256sum)
[[ ${sum%% *} == "$pin" ]] || { echo '검사 파일 해시 불일치'; exit 1; }
log=$(mktemp "/tmp/nexo-boot-${r:0:8}-XXXXXXXX.log")
echo "검사 로그 $log"
echo "verified_commit=$r" | tee "$log"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=/data/openpilot
if [[ $# == 2 ]]; then
  python3 -B -u "$d/parked_cpu.py" --parked-fe-no-research "$2" </dev/null 2>&1 | tee -a "$log"
  exit
fi
python3 -B -u "$d/parked_cpu.py" \
  --parked-fe-no-research --allow-parked-camera-cpu-to-jetson \
  --check-existing-bulk --use-parked-ai3 --require-boot-pair --lossless-upload \
  --screen-arm-split --bind-arm-policy --bind-arm-late --screen-arm-cubes --screen-arm-tail2 \
  --live-bulk-9001 </dev/null 2>&1 | tee -a "$log"
