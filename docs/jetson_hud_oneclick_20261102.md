# 7000 Jetson HUD 보호형 자동 업데이트

2026-11-02. 기존 Windows → 콤마 → Jetson SSH/SCP 수동 배포를 콤마의 7000 관리 메뉴에서 실행하는 선택적 경로입니다. 실제 차량·Jetson 설치 또는 패널 픽셀 검증은 아직 수행하지 않았습니다.

## 사용자 동작

1. 콤마의 NEXO 버전을 최신 메인으로 업데이트하고, 차량을 주차한 뒤 **Offroad**로 전환합니다. Jetson 전원을 유지합니다.
2. `http://<콤마-IP>:7000/jetson`에서 SSH 대상을 등록합니다. 키 기반 SSH, known_hosts 검증과 기존 Jetson 보호형 설치 권한이 필수이며 비밀번호나 호스트키 검증을 우회하지 않습니다.
3. **최신 HUD 버전 확인**을 누릅니다. 확인 대상은 일반 Carrot 릴리스가 아니라 정확한 NEXO 메인 HEAD용 `jetson-hud-<40자리 커밋>` GitHub Release입니다.
4. 현재 Jetson 버전이 다를 때 **젯슨 HUD 업데이트 설치**를 누르고 정차/Offroad 확인창에 동의합니다.
5. 다운로드 → SHA256 검사 → SSH 전송 → Jetson 보호형 사전 검사 → 설치 → 결과 확인 단계가 표시됩니다.

GitHub Actions의 HUD CI가 성공한 메인 커밋만 공개 릴리스로 발행됩니다. CI가 실행 중이거나 발행 실패일 때는 설치할 수 없으며 임의의 이전 ZIP을 선택하지 않습니다. 콤마에 GitHub 인터넷 연결과 내려받을 저장 공간이 필요합니다. Jetson 자체 인터넷 접속은 필요하지 않습니다.

## 경계와 복구

- 신규 API `/api/jetson/hud-update/check` 및 `/start`는 POST + 동일 Origin + 기존 7000 CSRF 토큰을 요구합니다. `/status`는 읽기 전용입니다.
- 서버는 정차/Offroad 및 모드 상태를 확인하고 독립 설치 작업도 실제 Params를 다시 검사합니다. 진단/다운로드만으로 HUD 서비스를 중단하지 않습니다.
- 공식 NEXO SHA에 고정된 릴리스 ZIP과 `.sha256`, ZIP 내부 `SHA256SUMS`, 보호형 번들 소스 커밋·SHA256을 교차 확인한 후에만 고정 경로로 업로드합니다.
- 젯슨은 기존 `install_hud_update.py --check-only`에서 `NEXO_PREFLIGHT_OK`를 반환해야 설치를 시작할 수 있습니다. 기존 보호형 설치 서비스의 rollback/transaction 로직을 그대로 사용합니다.
- 기존 관리 버튼 `Jetson 업데이트 확인`은 여전히 Carrot 서명 매니페스트를 조회하는 읽기 전용 기능입니다. 새 버튼과 혼동하지 마십시오.
- 자동 설치 중 서비스가 끊기면 7000의 진행 기록과 `/opt/carrot-jetlink/updates/nexo-install-status.json`을 확인해야 합니다. **상태 미확인 시 설치 버튼을 반복해서 누르지 않습니다.**
- 별도의 차량 제어, DM, Panda, MED, 레이더, APP/SETUP 수정은 없습니다. 실제 HUD 출력 안정성·USB 복구는 정차 및 현장 시험이 필요합니다.

## 원격 사전 준비

기존 젯슨 SSH 대상이 7000 서버에서 **비밀번호 없이** 접속 가능해야 합니다. 호스트 키는 기존 SSH known_hosts에 있어야 하며 `sudo -n`으로 보호형 DATA 설치 준비와 사전 검사를 실행할 권한이 있어야 합니다. 해당 권한이 없다면 업데이트는 실패하도록 설계되었으며, 임의로 전체 root 권한을 부여하거나 SSH 보안을 끄지 마십시오.

버전 확인의 실패와 설치 실패를 구분합니다. `stage=completed`는 소프트웨어 설치 상태 증거일 뿐 실제 HUD 화면 표시의 증명은 아닙니다.
## R2 microSD 및 NVMe에서 설치와 업데이트

Format 1은 기존 R2 microSD의 APP 1, EFI 10, SETUP 16, DATA 17을 사용합니다. Format 2의
`carrot-r2-sd-nvme` 마커는 SD와 NVMe에서 공용입니다. 설치기는 마운트된 APP의 커널 장치 번호에서
실제 디스크를 찾고 그 디스크의 파티션과 DATA/runtime 바인드를 검사합니다. 용량과 제조사는 선택 조건에
들어가지 않습니다. 업데이트는 기존 파일시스템의 가용 공간을 사용합니다. 저장장치 교체·확장은 별도 작업입니다.

1. 정상 microSD에서 업데이트만 하는 경우 기존 이미지와 DATA를 그대로 사용합니다. NVMe로 이전할 때는
   종료 상태에서 원본을 백업하고 DATA의 releases, current 링크, cache, updater, updates 및 SSH·네트워크
   복구 자료의 소유권과 권한을 보존합니다. **같은 PARTUUID를 가진 원본 SD와 복제한 NVMe를 동시에 연결해
   부팅하지 마세요.** 전원을 분리한 상태에서 사용할 매체 하나만 장착합니다.
2. 새 NVMe에는 당근 R2 이미지와 공식 SD/NVMe V2 패치를 먼저 적용합니다. 보호형 부팅이 완료되어야 합니다.
   Windows 원시 카드 도구는 APP 전체 해시와 알려진 섹터만 허용합니다. 확장·이전한 SSD에 과거 APP 섹터 패치를
   다시 적용하지 마세요. [당근 V2 설치 안내](https://github.com/ajouatom/carrot-jetson/blob/main/docs/jetson_sd_nvme_patch.md)
3. 기존 NEXO Display Only 구성을 이전했다면 콤마를 최신 NEXO로 업데이트하고 위의 7000 설치 절차를 사용합니다.
   **최신 HUD 버전 확인**에서 부팅 매체, Format, APP 보호, DATA 용량·사용량과 두 장치 버전을 확인합니다.
   새 콤마 코드는 젯슨에 예전 SD 전용 설치기가 남아 있어도 자체 가드로 전송 전 검사를 실행합니다.
   **공장 초기 상태**에는 7000 업데이트에 필요한 NEXO NCM 설정이 없습니다. 먼저 완전 Offroad에서 공개 릴리스의
   ZIP SHA256과 내부 SHA256SUMS를 확인하고 보호형 NCM 최초 설치 절차를 사용하세요. 반드시
   `protected_install.py install`에 **`--display-only`**, `--confirmed-offroad`, 검증한 콤마 모델 SHA 및
   확인된 NCM 인터페이스를 함께 지정합니다. 같은 인자로 `--check-only`를 먼저 실행해 `NEXO_PREFLIGHT_OK`를 확인합니다.
   [NCM 최초 설치 절차](jetson_protected_ncm_20261020.md)
4. `PROTECTED_STORAGE`가 나오면 상세 사유를 확인합니다. 중복 PARTUUID면 완전히 전원을 끄고 복제 매체를 분리합니다.
   APP 마운트·블록 보호, DATA 라벨 또는 bind 오류라면 원래 정상 매체로 복귀해 R2 보호형 부팅을 점검합니다.
   APP 쓰기 허용, 임의 장치 심볼릭 링크, 전역 라벨 마운트로 해결하지 마세요.

업데이트 뒤 **콤마 터미널**에서 아래 명령으로 조회할 수 있습니다.

```sh
ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes jetlink@192.168.100.250 '
  sudo -n python3 /opt/carrot-jetlink/updater/nexo_protected.py storage-status &&
  cat /opt/carrot-jetlink/current/SOURCE_COMMIT &&
  systemctl show carrot-protected-storage carrot-jetlink-update-apply nexo-jetson-ncm carrot-jetlink carrot-jetlink-hud carrot-jetlink-xorg carrot-jetlink-boot-display -p Id -p ActiveState -p Result &&
  cat /run/nexo-ncm-status.json &&
  ss -ltn "sport = :5599"
'
```

7000 **진단 → 통합 진단 ZIP**에는 `remote/19_protected_storage.json`이 포함됩니다. 콤마 터미널에서도
같은 읽기 전용 진단을 저장할 수 있습니다.

```sh
python3 - <<'PY'
import json, time, urllib.request
base = 'http://127.0.0.1:7000/api/jetson'
with urllib.request.urlopen(base + '/status', timeout=10) as r:
  token = json.load(r)['csrf']
req = urllib.request.Request(base + '/diagnostics/bundle', data=b'{}',
                             headers={'Content-Type':'application/json','X-Jetson-Token':token})
with urllib.request.urlopen(req, timeout=300) as r, open('/tmp/nexo-jetson-' + str(int(time.time())) + '.zip', 'xb') as f:
  f.write(r.read())
print(f.name)
PY
```

보호형 부팅은 DATA의 저장 설정에서 RAM의 서비스 유닛을 재구성합니다. NCM 인터페이스 이름이 바뀌어도
기존 USB 장치/드라이버 자동 탐색을 사용합니다. 재부팅 뒤 서비스 결과, 5599 연결, HUD 입력 시각을 확인하세요.
Offroad에서는 입력 요청 없이 `waiting_data`로 대기할 수 있습니다. TCP 리스너, 실제 프레임 수신, 물리 화면
출력은 각각 확인합니다. 부팅 표시용 oneshot 서비스는 종료 후 `Result=success`일 수 있습니다.

실패하면 7000의 실패 단계와 `updates/nexo-install-status.json`을 확인합니다. 전원 중단 시 다음 부팅의
보호형 업데이트 서비스가 저장된 트랜잭션으로 이전 버전을 복구합니다. `rolled_back`이면 이전 버전과
서비스를 확인하고, `rollback_failed` 또는 `restored_pending_services`이면 트랜잭션을 보존하고 저널을
확인합니다. 정상 설치 후 수동 복귀가 필요한 경우에만 완전 Offroad에서 젯슨에서
`sudo python3 /opt/carrot-jetlink/updater/nexo_protected.py rollback --confirmed-offroad`를 실행합니다.
