#!/usr/bin/env bash
# 분리된 Offroad 시험대 전용입니다. 이 파일과 level5.py를 같은 커밋에서 읽습니다.
set -euo pipefail
umask 077
if [[ ($# != 2 && $# != 3) || ! $1 =~ ^[0-9a-f]{40}$ ]]; then exit 64; fi
rev=$1
mode=$2
shift 2
if (( $# )) && [[ $mode != --require-home-bulk || $1 != --jetson-ai-fd ]]; then exit 64; fi
case "$mode" in
  --prefer-home-bulk|--require-home-bulk) ;;
  *) exit 64 ;;
esac
cd /data/openpilot
# A background updater can replace FETCH_HEAD during the manual ADB / USB handoff.
ref=refs/remotes/origin/research/nexo-overnight-validation
parked=refs/remotes/origin/research/nexo-fe-parked-shadow
if git show-ref --verify --quiet "$parked" && git merge-base --is-ancestor "$rev" "$parked"; then
  ref=$parked
elif ! git show-ref --verify --quiet "$ref"; then
  if git show-ref --verify --quiet "$parked"; then ref=$parked; else ref=FETCH_HEAD; fi
fi
if ! git merge-base --is-ancestor "$rev" "$ref"; then
  printf '연구 커밋을 확인하지 못했습니다. %s (%s)\n' "$rev" "$ref" >&2
  exit 65
fi
command -v pgrep >/dev/null
if pgrep -af '^python3 -B /tmp/nexo-.*[.]py'; then
  echo '실행 중인 검사가 끝난 뒤에 다시 시도해 주세요.' >&2
  exit 1
else
  rc=$?
  if [[ $rc != 1 ]]; then exit "$rc"; fi
fi
f=$(mktemp /tmp/nexo-jetlink-home-hud-XXXXXXXX.py)
trap 'rm -f "$f"' EXIT
obj=$rev:openpilot/tools/nexo_usb/level5.py
git show "$obj" >"$f"
expected=$(git rev-parse --verify "$obj")
actual=$(git hash-object --no-filters -- "$f")
[[ -s $f && $expected == "$actual" ]] || exit 65
sha=$(sha256sum "$f" | cut -d' ' -f1)
log=$(mktemp "/tmp/nexo-home-$(printf %.8s "$rev")-XXXXXXXX.log")
printf '검사 로그 %s\n' "$log"
printf 'verified_commit=%s\nverified_level5_sha256=%s\ntransport_option=%s\n' \
  "$rev" "$sha" "$mode" | tee "$log"
set +e
PYTHONPATH=/data/openpilot python3 -B "$f" --parked-no-research --disconnected-bench \
  --test-jetlink-home-hud "$mode" "$@" </dev/null 2>&1 | tee -a "$log"
rc=$?
printf '검사 종료 코드 %d, 로그 %s\n' "$rc" "$log"
exit "$rc"
