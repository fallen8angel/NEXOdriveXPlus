# 당근 외장 AI 카탈로그와 넥쏘 오프라인 시험

당근 기준은 `ajouatom/openpilot`의 `carrot-wip` 커밋 `66a728aee7393cac5cf8188ecb82279dfb8aa0ae`다. 재현 가능한 목록은 서명된 Jetson 배포 명세와 Git의 ONNX 규격을 대조해 만든다. eGPU tinygrad PKL, Jetson ONNX, 하드웨어별 TRT plan은 각각 별개의 파일이다.

| 상류 실행 소스 | 상류에서 확인한 동작 | NEXO 적용 |
|---|---|---|
| `big_model_catalog.py`, `model_library.py` | 내장 모델 표시는 CD210. 외장 기본 N16 Nav. 부팅 시 선택 고정. N16 Nav·Flip Flop·Light speed·Light speed 2 선택 가능. MD v3는 은퇴했으며 Flip Flop은 eGPU 파일이 별도지만 Jetson에서는 MD v3 명세를 참조 | SHA별 ONNX 규격 중복 제거, 모델별 eGPU 식별자와 은퇴 여부 보존. 선택은 독립 시험에 한정 |
| `modeld/jetlink/contracts.py`, `model.py`, `modeld.py` | Cinque v2는 레거시 계약. Cinque v3는 과거 통합 이력으로 현 선택 목록에 없음. QCOM 카메라 워프, 입력 형태 검증, 모델별 출력 슬라이스, 내장 모델 웜업·폴백 | 내장 ONNX의 Git blob이 양쪽에서 동일. 원래 넥쏘 카메라·HUD·모델 선택 경로 보존. 합성 입력과 전체 공개 출력만 시험 |
| `model_catalog/n16.json`, `light-speed-2.json` | N16은 Nav 지도·47요소 내비 입력을 포함해 입력 11개/출력 6개, 벡터 길이 18580. Light speed 2는 입력 7개/출력 4개, 벡터 길이 18452 | SHA가 일치하는 원본으로 독립 상태를 유지. N16용 분할 지점·지도 입력·출력 인덱스를 Light speed 2에 대입하지 않음 |
| `server/backends/trt/{build,engine,device_state}.py` | TRT 10 약한 타입·FP16, TRT 11은 강한 타입. 빌더 workspace는 가용 RAM 40% 기준, 256 MiB~4 GiB. 버전·GPU별 timing cache, 고정 버퍼 CUDA graph, 선택적 장치 내 순환 상태 | 보호 패키지의 고정된 빌더 및 원자적 plan 기록 사용. Light speed 2 시험은 workspace·tactic DRAM 각각 256 MiB, 최적화 레벨 0, 빌더 스레드 1개. 캡처 전후 동일 입력·전체 출력 확인 후 재생. CPU 대조에 전체 상태가 필요하여 장치 내부 상태 단축 경로는 보류 |
| `server/cache.py`, `jetlink/selection.py`, `tools/jetlink/update_host.py` | 모델·백엔드별 캐시, 실제 로드 SHA 점검, 서명·크기·해시 검증, 단계적 업데이트 | 기존 캐시 모델은 전체 SHA 확인 후 재사용. 신규 가중치는 명시적 요청으로만 DATA 연구 폴더에 저장. 계산 시험은 네트워크 다운로드와 독립적. 신규 엔진은 비공개 임시 폴더에서 삭제 |
| `tools/jetlink/power_setup.py` | 보드와 펌웨어 프로필을 확인한 후 MAXN_SUPER 및 클록을 설정하는 경로 존재 | 전력·부팅 설정 자동 변경 보류. 현재 전력 및 온도는 기존 진단에서 관찰. NVMe는 DATA 여유를 늘리며 GPU는 시스템 RAM을 공유 |

상류 카탈로그 변경 `7c6be06a`, `9faaee0a`에는 Light speed 2 선택과 서명된 호스트 릴리스가 있다. TRT 변경 `9cfe8669`, `c14c2cab`에는 상태 재사용 및 생성·캐시 실패 복구가 있다. NEXO 고정 서버 소스는 `ajouatom/carrot-jetson@d0dc96fa32410403dfb2fefff3e2909c11ec109b`이다. 상류 AGENTS의 Light speed 2 정차 측정(2405프레임, 평균 37.569 ms)은 해당 장치 기록이다. NEXO의 내부 모델 교체나 20 Hz 달성 근거로 사용하지 않는다.

## 워크스테이션 검증과 변경 추적

상류 저장소를 fetch한 후 **검토할 전체 SHA**를 지정한다. 카탈로그 규격, 전체 Jetlink 트리, 선택기, 내부 모델, 배포 및 전력 설정의 Git 객체 ID와 개별 모델의 해시가 출력된다. 릴리스 서명은 고정된 공개키로 검증한다. 변경된 규격·런타임의 실제 diff를 검토한 뒤 새 스냅샷을 커밋한다. 공개 모델이 바뀌면 기존 GPU 시험 핀도 별도 검토해야 한다. 서명 검증은 모델을 실행하거나 소프트웨어를 설치하지 않는다.

```sh
git -C ../openpilot fetch origin carrot-wip
sha=$(git -C ../openpilot rev-parse FETCH_HEAD)
python3 tools/jetson/review_carrot_catalog.py ../openpilot "$sha" > /tmp/carrot-reviewed.json
diff -u openpilot/tools/jetson/carrot_external_catalog.json /tmp/carrot-reviewed.json
```

Linux x86 워크스테이션에서 ONNX Runtime과 NumPy로 이미 확보한 공식 ONNX를 검사한다. 공통 카메라·desire·traffic_convention·action_t는 모델별로 동일한 결정적 입력을 받는다. Nav 모델만 추가 입력을 받는다. 실행 시간은 CPU 세션 호출과 진단용 합성 루프를 구분한다. 파이프라인에는 합성 입력 생성, 해시, 상태·유한값 확인이 포함되며 카메라·USB 시간은 포함되지 않는다.

```sh
PYTHONPATH=. python3 tools/jetson/replay_carrot_candidate.py --candidate light-speed-2 --model /path/to/light-speed-2.onnx --frames 140
```

## Jetson 오프라인 재현

보호 패키지를 업데이트한 후 7000 → 젯슨 관리 → AI·HUD → **후보 모델·오프라인 시험 기록 확인**에서 후보, 설치 파일 크기 관측, 상류 커밋 및 3/140프레임 시험 기록을 조회한다. 통합진단 ZIP의 `remote/19_carrot_external_models.json`에도 포함된다. 라이브 GPU·온도·SSH·NCM 상태와 과거 시험 결과는 관측 시점이 다르다.

차량과 분리한 시험 환경에서 콤마4가 완전 Offroad이고 외부 AI가 꺼진 상태로 아래를 콤마4 터미널에서 실행한다. 첫 명령은 명시적 다운로드 또는 이미 있는 파일의 SHA 확인만 수행한다. 시험 명령은 다운로드하지 않는다. SSH 키·호스트 신뢰 설정은 기존 것을 사용한다.

```sh
carrot_trial() {
  ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes jetlink@192.168.100.250 \
    "cd /opt/carrot-jetlink/current && /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.carrot_external_trial --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519 $1"
}
carrot_trial --stage-model
carrot_trial '--frames 3'
```

3프레임이 `candidate_short_match`일 때 같은 셸에서 `carrot_trial '--frames 140'`로 전체 연속 비교를 진행한다. `candidate_accuracy_failed`이면 7000에서 단계·오차·메모리를 먼저 확인한다. 비교 대상은 각 상태 출력과 전체 예측 벡터이며 절대 허용 오차는 0.005, 상대 허용 오차는 0이다. 결과는 시험 길이별로 따로 기록된다. 시작에는 6.5 GiB RAM 및 4 GiB DATA 여유가 필요하다. 시험 중에는 RAM 2 GiB·DATA 1.5 GiB 하한, SSH 확인, 동일 설치·Display Only 조건을 유지한다. 메모리 미달 시 서비스를 중단하거나 보호값을 낮추지 않는다.

새 모델 저장 경로는 `cache/nexo-carrot-research/<전체 SHA>.onnx`이며, 기존 `cache/models/<SHA 앞 16자>.onnx`가 같은 원본이면 재사용한다. 임시 엔진과 프레임별 기준값은 시험 종료 시 정리된다. 전원 재인가·실제 HUD 출력·실시간 NCM 프레임 드롭·장시간 열 안정성은 별도 실물 확인 항목이다.

## Light speed 2 빌드 메모리 비교

상류의 서명된 Light speed 2 호스트는 L4T 36.4.7, TensorRT 10.3.0 및 런타임
`7c6be06a`를 지정한다. Light speed 2, N16 서명 호스트와 최신 carrot-wip의 빌더 소스 객체는
모두 cd750be7이다. NEXO 고정 서버의 94bdb94b와 비교하면 상류 변경은 plan 및
메타데이터 기록의 fsync·원자 교체에 집중되어 있고 workspace 및 정밀도 선택 식은 같다.
상류의 Orin Nano 8GB/MAXN_SUPER 기록과 Light speed 2
47초 빌드·정차 120초 실행 기록이 있지만, 그 실행의 시작 RAM, 실제 workspace,
tactic 풀, 캐시 온도 및 JetPack 세부 패키지가 모두 기록되지는 않았다.
상류 실행 평균은 Light speed 2 37.569ms, 이전 N16 40.662ms였고 Light speed 2의
전체 루프 최대는 61.614ms였다. NEXO의 분할 엔진 합계와 전체 루프는 측정 구간이 다르다.

사용자 장비에서 Light speed 2 SHA 검증, CPU 3프레임(평균 4940.65ms), ONNX 전처리가 끝났다.
256MiB tactic 시험의 RSS 최대는 5,044,039,680 B, 가용 RAM 최저는 2,127,413,248 B였고
147.5초에 2GiB 보호 중단이 발생했다. ORT와 전처리 프로세스는 각 단계에서 join한 뒤
다음 프로세스를 시작한다. TensorRT parser와 builder, 공유 GPU 메모리, 시스템의 다른
프로세스까지 포함한 전체 메모리에는 tactic 풀 상한이 적용되지 않는다.

완전 Offroad에서 위의 carrot_trial 함수를 사용해 다음 **한 번의** 독립 시험을 실행한다.

    carrot_trial '--frames 3 --tactic128'

기존 256MiB/3프레임 결과는 보존한다. 동일 SHA·입력·workspace 256MiB·최적화 레벨 0에서
tactic DRAM만 128MiB로 변경한다. 7000의 젯슨 상태 조회에서 두 프로필의 단계별
시작·종료 가용 RAM과 정리 후 RAM을 비교한다. 통합 진단의 모델별 JSON에는
프로세스 RSS, ONNX 파싱·빌더 호출 지점, 단계별 결과, 세션 호출 시간, 합성 루프 시간,
기준값 저장 또는 비교까지 포함한 전체 오프라인 프레임 시간이 남는다.
실험 종료 후 MemAvailable은 장치 전체 관측값이다. 이 값으로 단일 프로세스의
메모리 누수를 확정할 수 없다. 빌드에 실패하면 중단 단계 및 최저 RAM을 먼저 확인한다.
3프레임은 초기 선별이며 전체 정확도는 같은 조건에서 140프레임을 별도로 검증해야 한다.
128MiB 설정은 이번 3프레임 실험에 한정된다.

## 승인된 네트워크 설정 보존

보호 이미지의 /etc와 홈 오버레이에만 저장한 항목은 재부팅 때 사라질 수 있다.
보호 이미지의 기존 자격 증명 스냅샷과 NEXO의 고정 콤마 호스트 공개키 부팅 복원을 사용한다.
집에서 Offroad 상태로, 신뢰한 설치본의 젯슨 **로컬 관리자 셸**에서 아래 두 명령 중
필요한 항목을 실행한다. 예시 이름과 지문은 실제 승인한 값으로 바꾼다.

    cd /opt/carrot-jetlink/current
    /usr/bin/python3 -m openpilot.tools.jetson.preserve_network --wifi-profile '승인한프로필.nmconnection'
    /usr/bin/python3 -m openpilot.tools.jetson.preserve_network --comma-host-fingerprint 'SHA256:콤마4에서직접확인한지문'

Wi-Fi 명령은 지정한 root 소유 비공개 프로필 한 개를 기존 이미지의 identity 슬롯에 반영하고
DATA 기록을 검증한다. 나머지 프로필 및 키는 기존 세대의 값을 보존한다. SSH 명령은
이미 jetlink 사용자가 신뢰한 192.168.100.127 공개키와 지정한 지문이 일치할 때만 DATA에
부팅 복원용 공개키를 보관한다. 기존 seed 충돌은 운영자가 확인해야 한다.
재부팅 후에는 전에 승인한 무선 네트워크 연결과 양방향 BatchMode/StrictHostKeyChecking SSH를
실물에서 각각 확인한다. 암호·개인키·identity 슬롯 내용은 진단 로그에 붙여넣지 않는다.
