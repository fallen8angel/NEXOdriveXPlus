"""Build a committed, checksummed Windows -> comma -> protected Jetson HUD ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
import zipfile

from openpilot.tools.jetson.build_protected_bundle import build

BUNDLE = 'nexo-hud-repair.tar.gz'
HELPERS = ('protected_install.py', 'protected_ncm.py', 'install_hud_update.py', 'Connect-Jetson.ps1')


def instructions(commit, checksum):
  return f'''# NEXO Jetson HUD repair

Source commit: `{commit}`
Bundle SHA256: `{checksum}`

차량을 주차하고 콤마가 offroad인 상태에서 진행하세요. 젯슨 전원을 유지하세요.
기존 보호형 NCM Display Only 설정에서만 설치됩니다. APP/SETUP 및 차량 설정을 변경하지 않습니다.
microSD Format 1, R2 V2 microSD 및 NVMe를 지원합니다. 부팅 복제본은 하나만 연결하세요.
보호형 저장소 확인은 7000의 최신 HUD 버전 확인 또는 체크섬을 확인한 설치기로
`sudo python3 protected_install.py storage-status`를 실행하세요.
실제 젯슨, Xorg, USB 패널 및 냉간 부팅 검증은 장치별로 필요합니다.

## 넥쏘 외장 HUD 시작 애니메이션

젯슨 부팅 후 NCM HELLO가 완료되고 유효한 HUD 데이터가 수신되면 한 번만 재생을 시도합니다.
원본 9프레임 GIF(2.07초)를 비율 유지 표시하고 0.3초 동안 기존 P 화면으로 연결합니다.
HUD 초기화·정상 P 화면 렌더링은 계속되며, 별도 USB 연결이나 리셋을 추가하지 않습니다.
R/D/N, 움직임, 안전 경고, 신호 만료는 애니메이션보다 우선합니다.

시동 OFF 관측은 필요하지 않습니다. 첫 유효 화면이 안전한 정차 P 상태가 아니면 생략합니다.
같은 젯슨 부팅 주기에는 USB·TCP 재연결이나 서비스 재시작 후에도 반복하지 않습니다.

콤마 /data/nexo-hud/ignition.json 및 젯슨 /opt/carrot-jetlink/updates/hud-startup.sqlite3는
시동/재생 이력입니다. 서비스 재시작·업데이트·롤백 때 삭제하지 마세요.
장비에 설치하지 않은 상태에서 배포 패키지를 생성했으며 실차 확인은 별도로 필요합니다.

## 이번 버전의 콤마 / 젯슨 적용 범위

콤마: NEXO의 `{commit}` 이상을 정상 업데이트하고 재시작하세요. HUD 전용 TCP 송신이
최신 데이터만 대기시키고 부분 송신을 다음 루프에서 이어갑니다. DM/차량 제어/추론 통신은 변경하지 않습니다.
젯슨: 아래 ZIP의 보호형 DATA 업데이트를 설치하세요. 데이터 만료 시 기존 인코더와 패널 세션에서
차량 정보 없는 대기 화면을 보냅니다. 실제 USB 분리/인코더 고장은 제한된 횟수로 별도 복구합니다.
기존 피어와도 연결할 수 있지만 송신·수신 시계 경계 및 상세 진단은 양쪽 업데이트가 필요합니다.
Jetson은 libx264 GOP=1 압축 프레임을 완성 즉시 USB로 전송합니다. FFmpeg의 AVI 프레임 길이는
Jetson 내부에서만 읽습니다. TURZX에는 기존 Annex B H.264가 전달됩니다. 실제 인코딩 중 유효시간이
지난 차량 프레임은 같은 출력 세션에서 차량 정보가 없는 대기 화면으로 대체됩니다.
차량 데이터 만료 기준을 늘리지 않았고, 전송 중 오래된 프레임은 정상 데이터로 재승인하지 않습니다.

## 설치 후 정차 상태에서 확인

7000 서버의 8초 진단과 장시간 HUD 로그에서 `runtime_evidence`/`hud_runtime`의
`connection_id`, `hud_link`, `display_mode`, `input_gap`, `wire_send`, `tx_queue`를 확인하세요.
콤마와 젯슨의 monotonic 값은 부팅 시계가 다릅니다. 동일 connection_id/seq로 연결해 분석하세요.
일시 데이터 중단 후 `waiting_data` → `vehicle` 복귀 시 renderer_pid와 인코더 PID가 유지되는지,
실제 패널이 계속 켜져 있고 오래된 속도가 남지 않는지 확인하세요. 소프트웨어의 panel write 성공은
실제 패널 픽셀 검증이 아닙니다. USB 분리와 인코더 고장은 데이터 공백과 별도 오류로 기록됩니다.

깜박임을 목격하면 시각(초 단위)을 기록하고 같은 시간대의 7000 장시간 로그를 보관하세요.
`last_gap.estimated_comma_unix`는 콤마 시계로 추정한 패널 쓰기 공백 시작 시각입니다.
`frame_events`, `panel_events`, `renderer_pid`, `receiver_timing`을 함께 확인하면
데이터 지연과 인코딩 만료, USB 장치 재인식, 밝기 및 스트림 명령을 구분할 수 있습니다.
Jetson에서 `journalctl -k -b -o short-monotonic`으로 같은 부팅의 USB 분리·재인식 기록과 대조하세요.

## Windows PowerShell: 압축 해제한 폴더에서 전송

`$comma`에는 현재 콤마의 실제 Wi-Fi IP를 입력하세요. SSH 키는 기존 설치와 같습니다.
ProxyJump의 콤마 키는 기존 SSH 설정의 id_rsa를 사용합니다. 키가 다르면 SSH 설정을 맞추세요.
호스트 키 검증은 끄지 않습니다.

```powershell
$comma = '여기에_콤마_IP'
$key = Join-Path $env:USERPROFILE '.ssh/carrot_jetson'
$peer = & .\\Connect-Jetson.ps1 -CommaHost $comma -DiscoverOnly
if (-not $peer.Target) {{ throw 'Jetson peer not found' }}
$remote = '/opt/carrot-jetlink/updates/hud-{commit[:12]}'
ssh -i $key -J "comma@$comma" $peer.Target "test -f /run/carrot-storage.json && mountpoint -q /opt/carrot-jetlink && sudo install -d -o jetlink -g jetlink -m 0750 $remote"
if ($LASTEXITCODE -ne 0) {{ throw 'DATA preparation failed' }}
$destination = "jetlink@[$($peer.Address)%usb0]:$remote/"
scp -i $key -J "comma@$comma" .\\{BUNDLE} .\\nexo-hud-repair.json .\\protected_install.py .\\protected_ncm.py .\\install_hud_update.py .\\SHA256SUMS .\\Connect-Jetson.ps1 .\\INSTALL_KO.md $destination
if ($LASTEXITCODE -ne 0) {{ throw 'Upload failed' }}
ssh -t -i $key -J "comma@$comma" $peer.Target
```

## 젯슨 SSH 셸: 무결성 및 실제 실행 환경 사전 검사

```sh
cd /opt/carrot-jetlink/updates/hud-{commit[:12]}
sha256sum -c SHA256SUMS
sudo python3 install_hud_update.py --bundle {BUNDLE} --sha256 {checksum} --check-only
```

모든 체크섬과 `NEXO_PREFLIGHT_OK`를 확인한 뒤에만 아래 명령을 실행하세요.
사전 검사가 실패하면 기존 서비스는 중단하지 않습니다. 오류를 해결하지 않고 검사를 우회하지 마세요.
원격 연결이 끊겨도 설치가 계속되도록 별도 systemd 작업으로 실행합니다.

```sh
sudo systemd-run --unit=nexo-hud-repair --collect --no-block --property=Type=oneshot --property=TimeoutStartSec=1200 --property=KillMode=control-group /usr/bin/python3 /opt/carrot-jetlink/updates/hud-{commit[:12]}/install_hud_update.py --bundle /opt/carrot-jetlink/updates/hud-{commit[:12]}/{BUNDLE} --sha256 {checksum} --confirmed-offroad
```

연결이 끊기면 위 PowerShell의 Connect-Jetson으로 다시 접속합니다. 상태를 확인하기 전에는 재실행하지 마세요.

```sh
systemctl status nexo-hud-repair.service --no-pager
cat /opt/carrot-jetlink/updates/nexo-install-status.json
cat /opt/carrot-jetlink/current/SOURCE_COMMIT
systemctl show carrot-jetlink.service carrot-jetlink-hud.service carrot-jetlink-xorg.service carrot-jetlink-boot-display.service -p ActiveState -p SubState -p Result -p ConditionResult -p MainPID
journalctl -u nexo-hud-repair -u carrot-jetlink-hud -u carrot-jetlink-xorg -b -n 150 --no-pager
```

정상 설치 상태는 `display_only_installed`, SOURCE_COMMIT은 `{commit}`입니다.
offroad에서는 HUD 렌더러가 입력을 기다리고 부팅/연결 대기 화면이 보일 수 있습니다.
TCP 정상, 프로세스 실행, 패널 쓰기 성공은 서로 다른 증거이며 실제 픽셀 표시를 보증하지 않습니다.
새 오류 분류를 콤마 UI에서도 보려면 콤마 역시 NEXO의 이 커밋 이상으로 정상 업데이트하세요.
전송 프로토콜과 모델 바이트는 변경하지 않았습니다.

## 롤백 / 중단된 설치 복구

완료된 설치를 직전 버전으로 되돌릴 때만:

```sh
sudo python3 /opt/carrot-jetlink/updater/nexo_protected.py rollback --confirmed-offroad
```

`rollback_failed` 또는 `restored_pending_services`이면 성공으로 간주하지 마세요.
복구 트랜잭션을 지우지 말고 위 journal을 보존하세요. 전원 재부팅 시 기존 boot updater가
이전 버전을 복원하고 별도 `nexo-rollback-verify` 작업이 서비스 복구를 확인합니다.
반복 실패 시 로그와 시작 조건을 확인해야 합니다. 기존 APP/SETUP 재설치나 USB 리셋은 하지 않습니다.
'''


def write_checksums(directory):
  files = sorted(path for path in directory.iterdir() if path.name != 'SHA256SUMS')
  sums = ''.join(hashlib.sha256(path.read_bytes()).hexdigest() + '  ' + path.name + '\n' for path in files)
  # GNU sha256sum treats a Windows CR as part of the filename.
  (directory / 'SHA256SUMS').write_bytes(sums.encode('ascii'))


def package(root, vendor, output):
  output.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=output.parent, prefix='.hud-package-') as temporary:
    directory = Path(temporary)
    bundle = directory / BUNDLE
    build(root, vendor, bundle, compact=True)
    report = json.loads((directory / 'nexo-hud-repair.json').read_text(encoding='utf-8'))
    with tarfile.open(bundle, 'r:gz') as archive:
      for name in ('nexo_startup.gif', 'startup_animation.py', 'hud.py', 'ncm_display.py', 'native_host.py', 'snapshot.py'):
        path = 'openpilot/tools/jetson/' + name
        data = archive.extractfile(path).read()
        if not data or data != (root / path).read_bytes():
          raise ValueError(f'HUD package mismatch: {name}')
        if name == 'nexo_startup.gif' and hashlib.sha256(data).hexdigest() != '5d6ced6f52d0c642ba035b4e58a17a63d868eb6cd51bc817f0bcf7fc086a2b71':
          raise ValueError('Unexpected NEXO startup GIF')
      for name in HELPERS:
        (directory / name).write_bytes(archive.extractfile('openpilot/tools/jetson/' + name).read())
    (directory / 'INSTALL_KO.md').write_text(instructions(report['source_commit'], report['bundle_sha256']), encoding='utf-8')
    write_checksums(directory)
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as target:
      for path in sorted(directory.iterdir()):
        target.write(path, path.name)
  identity = hashlib.sha256(output.read_bytes()).hexdigest()
  output.with_suffix('.zip.sha256').write_bytes((identity + '  ' + output.name + '\n').encode('ascii'))
  print(json.dumps({'source_commit': report['source_commit'], 'zip': str(output), 'zip_sha256': identity,
                    'bundle_sha256': report['bundle_sha256'], 'physical_hud_verified': False}))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--carrot', type=Path, required=True)
  parser.add_argument('output', type=Path)
  args = parser.parse_args()
  package(Path(__file__).resolve().parents[3], args.carrot.resolve(), args.output.resolve())


if __name__ == '__main__':
  main()
