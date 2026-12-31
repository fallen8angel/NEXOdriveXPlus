#!/usr/bin/env bash
# AGNOS 18.4 one-shot, detached bench only. No ADB param, UDC or persistent changes.
set -euo pipefail
umask 077
if [[ ($# != 2 && $# != 3) || ! $1 =~ ^[0-9a-f]{40}$ ]]; then exit 64; fi
rev=$1
mode=$2
shift 2
if (( $# )) && [[ $mode != --arm-and-test-disconnected || $1 != --jetson-ai-fd ]]; then exit 64; fi
case "$mode" in
  --verify-only|--check|--arm-and-test-disconnected) ;;
  *) exit 64 ;;
esac
cd /data/openpilot
# Use the same pinned FE history for both halves of the detached test.
# A concurrent updater can replace FETCH_HEAD. Never fall back on a failed
# ancestry check, even when the older research ref still contains the commit.
export GIT_NO_REPLACE_OBJECTS=1
ref=refs/remotes/origin/research/nexo-fe-hud-ai-parity
if ! git show-ref --verify --quiet "$ref"; then
  ref=refs/remotes/origin/research/nexo-overnight-validation
fi
if ! tip=$(git show-ref --verify --hash "$ref") || ! git merge-base --is-ancestor "$rev" "$tip"; then
  printf '연구 커밋을 확인하지 못했습니다. %s (%s)\n' "$rev" "$ref" >&2
  exit 65
fi
tmp=$(mktemp -d /tmp/nexo-fe-bench-XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
tool=openpilot/tools/nexo_usb
for name in "$tool"/{level5,agnos_owner,agnos_image,agnos_session,bulk_prebind}.py \
            openpilot/tools/jetson/{LICENSE.jetlink,lte_share.py} openpilot/tools/jetson/transport/{base,ffs,priority,protocol,watchdog}.py \
            "$tool"/home_bench.sh; do
  mkdir -p "$tmp/${name%/*}"
  git show "$rev:$name" > "$tmp/$name"
  [[ $(git rev-parse --verify "$rev:$name") == "$(git hash-object --no-filters -- "$tmp/$name")" ]] || exit 65
done
/usr/bin/python3 -I -S -B - "$tmp" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0,sys.argv[1])
from openpilot.tools.nexo_usb import agnos_image
(Path(sys.argv[1])/'app').write_bytes(agnos_image.archive(session=True))
PY
digest=81bcab66dd9a503e346ffb8a1e5a8abbbfd4df09a5184a9739322d02d693b9cf
printf '%s  %s\n' "$digest" "$tmp/app" | sha256sum -c -
printf 'verified_commit=%s\nverified_owner_sha256=%s\n' "$rev" "$digest"
if [[ $mode == --verify-only ]]; then exit 0; fi

# Leave all current services and parameters alone. An active UDC always vetoes arming.
command -v pgrep >/dev/null
if pgrep -af '^python3 -B /tmp/nexo-.*[.]py'; then exit 1; else
  rc=$?
  if [[ $rc != 1 ]]; then exit "$rc"; fi
fi
PYTHONPATH=/data/openpilot python3 -B - "$tmp" "$mode" <<'PY'
from pathlib import Path
import hashlib, importlib.util, json, sys
spec=importlib.util.spec_from_file_location('session_level',Path(sys.argv[1])/'openpilot/tools/nexo_usb/level5.py')
level=importlib.util.module_from_spec(spec)
spec.loader.exec_module(level)
from openpilot.tools.nexo_usb import probe
base=level.home_ncm_snapshot()
print(json.dumps(dict(agnos=level.agnos_profile(), ncm=base, offroad=probe.lte_share.offroad(),
                      udc=probe.read(probe.UDC/'state'), role=probe.read('/sys/class/usbpd/usbpd0/current_dr'),
                      adb=probe.read('/data/params/d/AdbEnabled'), bound=probe.read('/config/usb_gadget/g1/UDC'))))
if sys.argv[2]=='--check':
  watcher=Path('/usr/lib/systemd/system/adb-param-watcher.path')
  print(json.dumps(dict(watcher_sha256=hashlib.sha256(watcher.read_bytes()).hexdigest() if watcher.is_file() else None,
                        bulk_gadget_present=Path('/config/usb_gadget/g1/configs/c.1/ffs.nexo-ai').is_symlink(),
                        bulk_mapping_present=Path('/run/nexo-fe-bulk/mapped.json').is_file())))
  sys.exit(0)
if not (probe.lte_share.offroad() and base['port7000_listeners'] and not base['carrier']
        and probe.read('/data/params/d/AdbEnabled')=='0' and probe.read('/config/usb_gadget/g1/UDC')==''
        and probe.read(probe.UDC/'state')=='not attached'):
  sys.exit('준비 중단. 분리 시험대, Offroad, USB 분리, 기존 ADB 비활성, 7000번 서버를 확인해 주세요.')
(Path(sys.argv[1])/'before').write_text(json.dumps(base))
PY
if [[ $mode == --check ]]; then exit 0; fi
# Verify the exact bytes a second time after crossing the privilege boundary.
sudo -n /usr/bin/python3 -I -S -B -c '
import hashlib, pathlib, runpy, sys, tempfile
data=sys.stdin.buffer.read(65537)
if len(data)>65536 or hashlib.sha256(data).hexdigest()!=sys.argv[1]:
  sys.exit("Invalid owner archive")
with tempfile.TemporaryDirectory(dir="/run") as root:
  app=pathlib.Path(root)/"session.pyz"
  app.write_bytes(data)
  sys.argv=[str(app),"--arm-disconnected-bench"]
  runpy.run_path(str(app),run_name="__main__")
' "$digest" <"$tmp/app"

PYTHONPATH=/data/openpilot python3 -B - "$tmp" <<'PY'
from pathlib import Path
import importlib.util, json, sys, time
from openpilot.tools.nexo_usb import probe
base=Path(sys.argv[1])
spec=importlib.util.spec_from_file_location('session_level',base/'openpilot/tools/nexo_usb/level5.py')
level=importlib.util.module_from_spec(spec)
spec.loader.exec_module(level)
saved=json.loads((base/'before').read_text())
deadline=time.monotonic()+120
reason='USB not connected'
while time.monotonic()<deadline:
  if not probe.lte_share.offroad() or Path('/data/nexo_jetlink_enabled').exists():
    sys.exit('Offroad state lost or Jetlink enabled')
  current=level.home_ncm_snapshot()
  if not level.home_preservation(saved,current)['same_listener']:
    sys.exit('7000 listener changed')
  try:
    probe.guard()
    if probe.read('/sys/class/usbpd/usbpd0/current_dr')!='ufp' or level.bulk_gadget()!=(0x04d8,0x1234):
      raise ValueError('Missing composite g1')
    proof=level.agnos_owner_proof(3)
    probe.require_usb_route('usb0')
    print(json.dumps(dict(local_mapping=proof,ncm=current,host_challenge_pending=True)))
    break
  except (OSError, RuntimeError, ValueError) as exc:
    reason=str(exc)
    time.sleep(.5)
else:
  sys.exit('USB readiness timeout: '+reason)
PY
echo '콤마4 매핑 확인 완료. Jetson Bulk 왕복 검사를 시작합니다.'
bash "$tmp/$tool/home_bench.sh" "$rev" --require-home-bulk "$@" || {
  rc=$?
  printf '통합 검사 중단 (종료 코드 %s). USB 재설정 없이 검사 로그를 확인해 주세요.\n' "$rc" >&2
  exit "$rc"
}
