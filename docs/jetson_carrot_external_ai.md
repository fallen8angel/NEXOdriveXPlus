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

아래 명령은 e5259b64에서 완료한 기존 128MiB 실험의 재현 조건이다. 다음 실물 시험은 마지막 절의 파서 단독 모드를 사용한다.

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

## e5259b64 실측과 다음 파서 단독 시험

사용자가 보고한 Light speed 2 결과다. 두 빌드 모두 원본 SHA와 CPU 3프레임,
ONNX 전처리를 확인했고 엔진 생성 중 가용 RAM 하한 2GiB에서 중단됐다.

| tactic DRAM | CPU 평균 | 그룹 RSS 관측 최대 | 가용 RAM 관측 최저 | 중단 시점 |
|---|---:|---:|---:|---:|
| 256MiB | 4940.65ms | 5,044,039,680 B | 2,127,413,248 B | 147.5초 |
| 128MiB | 5024.32ms | 5,035,012,096 B | 2,098,262,016 B | 138.5초 |

그룹 RSS 차이는 약 8.61MiB이다. 128MiB 시험의 CPU 시작 전부터 전처리 종료까지
가용 RAM 순감소는 약 20.8MiB였고, 파싱 시작부터 완료까지 약 746MiB,
빌드 시작부터 최저점까지 약 2.80GiB 감소했다. 최저 CMA 여유는 268KiB였다.
서로 다른 시점의 장치 전체 측정값이며 프로세스별 CUDA 할당이나 OOM 원인까지
식별하는 값은 아니다. 종료 후 사용자가 관측한 RAM 여유는 6.5GiB, swap 사용은 0,
CMA 여유는 222036kB, GPU 사용률은 0%였으며 서비스 실패는 없었다.

carrot-wip의 28827bbf와 서명 호스트 7c6be06a는 같은 TensorRT 빌더 소스를 쓴다.
상류 TrtBackend.build는 보드·TRT 버전별 timing cache 경로를 제공한다.
47초 빌드에서 실제로 cache hit가 있었는지, CUDA 드라이버·런타임 패키지와 libc
할당기 설정, 시작 메모리 및 CMA가 무엇이었는지는 공개 기록에서 확정할 수 없다.
NEXO는 고정 서버 d0dc96fa의 빌더에 독립 전처리 파일과 스레드 1개, 보조 스트림 0개,
workspace 256MiB, 최적화 0, compilation cache 비활성, 영구 timing cache 경로 없음
조건을 적용했다. 상류 sidecar에 기록된 Orin-sm87 FP16 plan은 769,895,844바이트, 빌드 시간은 47.0초다.
콤마 f8e02ee19d가 Onroad/P/완전 정지·제어 비활성에서 120.004초 동안 2,405프레임을
수집했다. 37.569ms는 발행 모델 실행 평균이고, 같은 보고서의 호스트 GPU 평균은 21.159ms,
USB 교환 평균은 31.417ms다. NEXO의 수치는 차량에서 분리한 Offroad 합성 시험에 해당한다.
[상류 실측 상세](https://github.com/ajouatom/openpilot/blob/28827bbf9e561869b4d98b3ec98412140a1bc6ed/docs/light_speed_2_model_20261105.md#L65)
[시험 기록](https://github.com/ajouatom/openpilot/blob/28827bbf9e561869b4d98b3ec98412140a1bc6ed/AGENTS.md#L1160)
[상류 빌더 호출부](https://github.com/ajouatom/openpilot/blob/28827bbf9e561869b4d98b3ec98412140a1bc6ed/third_party/jetlink/jetlink/server/backends/trt/__init__.py#L44)

다음 비교에서는 위 두 빌드를 반복할 필요가 없다. 완전 Offroad에서 앞의 SSH 함수를 사용한다.

    carrot_trial --parser-memory-only

이 모드는 기존 ONNX의 SHA를 확인하고 독립 전처리와 TRT 10.3 파싱만 실행한다.
parser, network 및 가중치가 살아 있는 동안 glibc의 미사용 힙 페이지 반환 전후를
측정한 뒤 프로세스를 종료한다. CPU 기준값 재계산, 엔진 생성, GPU 추론 프레임은 0회다.
전처리 산출물은 기존 보호 감독자의 종료 처리에서 제거된다.
7000의 젯슨 상태 조회 및 통합진단 JSON에서 '파서 메모리 단독 시험'을 확인한다.
DATA 결과 파일은 cache/nexo-carrot-light-speed-2-parser-memory-result.json이고,
동일 접두어의 -memory.json은 제한된 최근 시계열이다. 기존 3/140프레임 결과와 별도다.

* builder_rss_samples와 maximum_builder_rss_bytes_sampled는 감독자가 같은 격리 세션과
  프로세스 그룹에서 실제 TRT 자식 PID를 검증하고 관측한 값이다. 그룹 RSS는 공유 페이지를
  중복 집계할 수 있다. RSS의 익명·파일·공유메모리 세부 값은 최근 시계열에 기록한다.
* parser_memory.parser_memory_trim의 before/after에는 해당 프로세스의 RSS,
  장치 전체 MemAvailable·CmaFree, CUDA가 보고한 free/total이 담긴다. CUDA 값은
  프로세스 전용 점유량 또는 피크가 아니며 RSS·CMA에 더할 수 없다. CUDA API가
  응답하지 않으면 원인을 남긴다. host_fingerprint에는 설치된 CUDA·TRT 패키지 정보가 있다.
* 힙 반환으로 RSS가 줄어도 전체 엔진 빌드가 가능하다는 뜻은 아니다. 2GiB 보호 기준과
  GPU 정확도 판정은 그대로 적용한다. 파서 시험 완료는 GPU 실행으로 표시되지 않는다.

## Light speed 2 빌더와 실행기 메모리 비교 (2026-12-05)

비교 기준은 [carrot-wip 28827bbf9e561869b4d98b3ec98412140a1bc6ed](https://github.com/ajouatom/openpilot/tree/28827bbf9e561869b4d98b3ec98412140a1bc6ed/third_party/jetlink/jetlink),
[carrot-jetson d0dc96fa32410403dfb2fefff3e2909c11ec109b](https://github.com/ajouatom/carrot-jetson/tree/d0dc96fa32410403dfb2fefff3e2909c11ec109b/third_party/jetlink/jetlink),
[NEXO 0585dc6de041b2a9e9b88afaa1900a89f9171cc3](https://github.com/fallen8angel/NEXOdriveXPlus/tree/0585dc6de041b2a9e9b88afaa1900a89f9171cc3/openpilot/tools/jetson)이다.
아래의 상류 경로는 두 저장소의 `third_party/jetlink/jetlink/`를 기준으로 한다. NEXO 빌더 원본은 두 번째 저장소에 고정되어 있다.
47초 기록의 서명 호스트와 최신 carrot-wip의 빌더 파일은 같은 Git 객체다. 이 사실만으로 성공 당시의 실행 옵션까지 알 수는 없다.

| 항목 및 확인한 소스 | 당근 구현 | NEXO 기존 경로와 이번 판단 |
|---|---|---|
| 빌더·파서 수명 / `server/backends/trt/build.py` | 임시 디렉터리 안에서 Builder → Network → Parser → Config → 직렬화. 파서와 가중치는 직렬화까지 생존 | 동일한 벤더 객체를 사용한다. CPU, 전처리, 빌드, 재생은 순차 자식 프로세스이며 종료 후 OS가 주소 공간을 회수한다. 파서 조기 해제는 적용하지 않았다. |
| Workspace / 위 파일, `server/platform.py` | Linux MemAvailable의 40%, 256MiB~4GiB. 측정 불가 시 4GiB | 고정 256MiB. 후보 tactic의 workspace 상한이며 빌더 전체 호스트·GPU 메모리 한도가 아니다. 이번 비교에서는 고정한다. |
| Tactic DRAM / 위 파일, NEXO `nexo_n16_trt_memory.py` | 해당 풀을 별도로 설정하지 않는다 | 256/128MiB 실측 그룹 최대 RSS 차이는 8.61MiB. 풀 축소에 따른 전체 피크 감소는 확인되지 않았다. |
| 빌더 스레드 / 같은 파일 | max_threads 명시 없음. 실제 개수 미확인 | 1개 지정 및 읽기 검증. 병렬 작업과 빌드 시간에 영향을 줄 수 있으나 절감량 미측정. |
| 보조 스트림 / 같은 파일 | max_aux_streams 명시 없음. 실제 수 미확인 | 0 고정. 다중 스트림에 필요한 버퍼와 병렬 실행의 절충이며 파서 메모리 절약 증거는 없다. |
| 최적화·타이밍 캐시 / `trt/__init__.py`, `trt/build.py` (모두 `server/backends/` 아래) | 기본 레벨 3. GPU·TRT별 파일을 읽어 불일치 무시 없이 등록하고 성공 후 원자 교체 | 기존 레벨 0에서는 TensorRT 10.3이 timing cache를 사용하지 않는다. 새 연구는 레벨 3에서 같은 조건의 빈 캐시/채운 캐시를 비교한다. 캐시 등록은 tactic 적중 증거가 아니다. |
| 컴파일 캐시 / `trt/build.py`, NEXO `nexo_n16_trt_memory.py` | DISABLE_COMPILATION_CACHE를 설정하지 않음 | 비활성 플래그를 양쪽에 동일 적용한다. 커널 재컴파일 비용과 캐시 크기에 영향이 있을 수 있다. 두 캐시 실험을 섞지 않는다. |
| ONNX 전처리·복사 / `onnx_patch.py`, `trt/build.py` | 원본을 패치한 임시 파일을 parse_from_file로 읽음 | 별도 프로세스에서 전처리하고 SHA 확인 후 같은 DATA 파일의 하드링크를 사용한다. 파서에 대형 Python bytes를 전달하지 않는다. CPU·전처리 종료 후 약 20.8MiB 순감소. |
| CUDA 공유 메모리·Swap·CMA / `server/platform.py`, NEXO `nexo_n16_diagnostics.py` | workspace 계산에 swap을 포함하지 않는다. 성공 당시 프로세스별 CUDA 할당과 CMA 최저치 미공개 | 통합 RAM에서 장치 여유, 시스템 MemAvailable, RSS 및 CMA는 범위가 겹친다. 파싱 완료 약 4.76GiB, 빌드 중 약 1.95GiB, CMA 최저 268KiB. 이 값만으로 단일 할당 실패 원인을 지정할 수 없다. |
| GPU 버퍼·CUDA Graph / `trt/engine.py`, `trt/cudart.py` | 바인딩마다 device·pinned host 버퍼를 생성·재사용. 준비 이후 그래프 캡처·재생, close 시 해제 | 고정 벤더 엔진을 재사용하고 일반 실행과 캡처 결과를 먼저 비교한다. 엔진 생성 후의 경로이므로 이번 빌드 중단을 해결하는 수단으로 사용하지 않는다. |
| 순환 상태 / carrot-wip `trt/engine.py`, `trt/state_buffers.py`, `trt/device_state.py` | 지원되는 상태 계약에서 장치 내부 피드백·유한값 확인. 고정 carrot-jetson에는 최신 device_state 코드가 없다 | `carrot_external_replay.py`에서 CPU/GPU 각각 모든 상태 출력과 원본 자료형을 확인한다. 이 경로를 GPU 내부 피드백으로 교체하면 비교 범위가 달라진다. |
| 반환 및 엔진 설치 / `trt/build.py`, `trt/engine.py` | carrot-wip은 plan을 fsync/replace. GPU 실행 자원은 소유자가 close | 연구 자식 종료, 임시 plan 제거, 단계별 RSS·CMA와 종료 후 가용 RAM 관측. 실물 종료 후 RAM 6.5GiB, swap 0. 운영 엔진을 교체하지 않는다. |
| JetPack·CUDA·TensorRT / 서명 호스트 기록, `nexo_n16_parser_memory.py` | L4T R36.4.7, TRT 10.3, Orin-sm87 FP16. 성공 당시 CUDA 패키지·할당기·캐시 내용·workspace 실효값은 미확인 | 실제 호스트 패키지는 파서 단독 결과의 host_fingerprint로 조회한다. SDK 버전이 같아도 시작 시점 가용 RAM과 서비스 점유까지 같다고 보지 않는다. |

TensorRT 10.3 헤더는 레벨 0에서 첫 실행 가능한 tactic을 선택하고 timing cache를 따르지 않는다고 명시한다.
캐시 재사용에 따른 메모리 **감소를 전제하지 않는다**. 캐시 로드·검사 자체가 호스트 RAM을 사용하고, 레벨 3에서는 더 많은 후보를 탐색할 수 있다.
[TensorRT 10.3 IBuilderConfig 문서](https://github.com/NVIDIA/TensorRT/blob/5b990f0a739d8faf962dfe54f4829942633c639c/include/NvInfer.h#L9395-L9406)

완전 Offroad에서 위 SSH 함수로 `carrot_trial --timing-cache-pair`를 실행하면 동일 원본·동일 전처리·동일 합성 3프레임 CPU 기준을 한 번 준비한다.
레벨 3·FP16·workspace/tactic 256MiB·스레드 1·보조 스트림 0·컴파일 캐시 비활성 조건에서 첫 자식이 빈 캐시로 빌드한다.
다음 자식은 CPU와 모든 출력을 비교하고 첫 plan을 제거한다. 새 빌더 자식은 첫 빌드가 남긴 같은 GPU/TRT 키의 scratch 캐시를 SHA 검증 후 등록한다.
모델별 운영 캐시, 네트워크 및 서비스에는 쓰지 않는다. 첫 실행에서 정상적인 캐시가 생성되지 않거나 2GiB 보호로 중단되면 재사용 빌드는 진행하지 않는다.
한쪽의 수치 실패도 결과에 보존한다. 3프레임과 캐시 등록은 140프레임 정확도·장기 안정성·실차 검증을 대신하지 않는다.

이미 같은 장치의 `cache/engines/timing.trt10.3.0.Orin-sm87.cache`가 있는 경우에는 `carrot_trial --seeded-timing-cache`로
읽기 전용 복사본을 사용한 레벨 3 단독 시험도 가능하다. 원본 부재, 심볼릭 링크, 32MiB 초과, SHA나 장치 불일치, TRT 거부 시 중단한다.
이 단독 결과를 과거 레벨 0과 비교해 타이밍 캐시 하나의 효과로 해석할 수 없다.

7000과 통합 진단은 `3-cache-pair` 및 `3-seeded` 기록을 각각 보존한다. DATA의 `cache/nexo-carrot-light-speed-2-3-cache-pair-result.json`에서
`phase_memory.trt_cold`와 `phase_memory.trt_build`의 최대 빌더 RSS, 최저 MemAvailable·CmaFree 및 표본 수를 비교한다.
`phase_handoffs`의 elapsed_s는 프로세스 시작·파싱·plan 기록을 포함하고, `replay_cold` 및 `gpu_replay`에 각 추론 지연과 오차가 있다.
측정 누락은 0 절감으로 간주하지 않는다. 순차 실험이므로 OS 파일 캐시·온도·클럭과 시작 RAM 차이가 남는다.

### Light speed 2 기존 엔진 확인과 동일 엔진 재생

당근의 성공 기준 [7c6be06a](https://github.com/ajouatom/openpilot/blob/7c6be06a5b67b49f48b4a68a5a73336ff199c529/tools/jetlink/prepare_cache.py),
[carrot-wip b32b2dc4](https://github.com/ajouatom/openpilot/blob/b32b2dc476ab33a1e9eb5dc2a514ab5e173a4f1a/tools/jetlink/prepare_cache.py),
[carrot-jetson d0dc96fa](https://github.com/ajouatom/carrot-jetson/blob/d0dc96fa32410403dfb2fefff3e2909c11ec109b/tools/jetlink/prepare_cache.py)의 import 도구는 같은 소스다.
오프라인 시험은 이 도구의 실제 Jetlink ONNX 계약 판독과 TRT 장치 확인을 재사용한다. 운영 캐시를 설치하는 단계와 마지막 로드 모델 갱신은 운영 도구에만 있다.
확인한 공개 릴리스 자산과 서명 카탈로그에는 직접 검증 가능한 Light speed 2 plan 및 그 SHA가 없었다. 배포 런타임 tar.gz는 명세의 SHA256(026453481bdfa271ff9cd4d96067f49ba4e95a7b4bfb8f131c351556113bf5b2)과 일치했고 내부 일반 파일 1,186개 중 .plan과 .engine은 0개였다. 상류의 측정치는 이 장치의 결과와 별도로 해석한다.

완전 Offroad에서 위 SSH 함수로 먼저 `carrot_trial --inventory-plans`를 실행한다. 보호된 DATA의 engines, models, nexo-carrot-research,
engine-candidates 캐시 및 기존 nexo-ai-validation 내부를 제한적으로 조회한다. `claimed_match`는 메타데이터의 모델 표기다.
`partial` 또는 `unscanned`는 수집 한도에 걸린 경로다. 스캔은 엔진 로드와 파일 복사를 수행하지 않는다.

기존 엔진을 시험하려면 같은 디렉터리에 `NAME.plan`, 원래 엔진 메타데이터 `NAME.json`, 신뢰한 제작자가 확인한
`NAME.provenance.json`이 필요하다. 제작자 기록은 `producer_commit`, `model_sha256`, `patched_sha256`, `plan_sha256`,
`metadata_sha256`, `plan_bytes`, `runtime`을 포함한다. runtime에는 `device`, `device_model`, `multiprocessors`, `device_memory_bytes`,
`l4t_package`, `trt_version`, `cuda_runtime`, `cuda_driver`가 있어야 한다. CUDA 버전은 Runtime API가 반환한 정수다.
출처를 확인한 독립적인 채널에서 받은 **제작자 기록 파일의 SHA256**을 사용한다. 옆에 있는 파일을 직접 해싱한 값만으로는 출처를 증명할 수 없다.
예를 들어 위 함수에 `--reviewed-plan cache/engines/NAME.plan --provenance-sha256 DIGEST`를 한 문자열로 전달한다.
검증 실패 시 중지하고, 통과 시 시험 폴더의 사본으로 합성 3프레임 전체 출력을 비교한다. 통과한 동일 엔진만 140프레임 연속 CPU·GPU 비교로 이어진다.

후보가 없거나 신뢰 자료를 확보할 수 없는 경우, 별도 선택인 `carrot_trial --upstream-workspace`로 격리 빌드를 시험할 수 있다.
당근 빌더의 실제 `workspace_bytes()`로 가용 메모리의 40%를 256MiB~4GiB로 제한하고 TRT 설정을 다시 읽어 확인한다.
이전 OPT3 cold 조건의 tactic 256MiB, 빌더 스레드 1, aux 0, 컴파일 캐시 해제, 빈 timing cache는 동일하다.
큰 workspace는 더 많은 tactic을 허용하여 메모리 압박을 **늘릴 수도 있다**. 2GiB 하한과 종료 후 정리는 그대로 적용된다.
전처리 SHA `9f6f01081942f93cd9175a51d69b98f44427d86f1461083e686496c21e766f96`를 검증하며 새 모델 다운로드는 필요하지 않다.
`cache/nexo-carrot-light-speed-2-{reviewed-140,workspace-140}-result.json`에 엔진 출처·빌드·3/140프레임 결과·측정 온도·시험 후 메모리가 단계별로 남는다.
workspace 시험의 memory.json에는 RAM 표본과 가장 최근에 관측한 TRT 하위 단계가 기록된다. 이 표본은 개별 CUDA 할당의 소유자를 확정하지 않는다.

### NEXO 자체 빌드와 연구용 엔진 보존

Light speed 2 성공 기록의 [probe_release.py](https://github.com/ajouatom/openpilot/blob/7c6be06a5b67b49f48b4a68a5a73336ff199c529/tools/jetlink/probe_release.py)는 EngineHost에 모델을 요청한다. [session.py](https://github.com/ajouatom/openpilot/blob/7c6be06a5b67b49f48b4a68a5a73336ff199c529/third_party/jetlink/jetlink/server/session.py)의 빌드 경로는 검증한 모델 spec을 TrtBackend.build에 전달한다. 부팅 probe는 합성 3프레임의 유한값을 확인한다. [실물 기록](https://github.com/ajouatom/openpilot/blob/b32b2dc476ab33a1e9eb5dc2a514ab5e173a4f1a/docs/light_speed_2_model_20261105.md)의 성공 장치에서 769,895,844바이트 엔진과 47초 빌드가 관측됐다. 정차 시 모델 실행 평균은 37.569ms, 호스트 GPU 평균은 21.159ms였다.

| 조건 | 당근 성공 버전 | NEXO 직전 실물 시험 | 새 독립 시험 |
|---|---|---|---|
| 빌드 구현 | openpilot 7c6be06a의 build_engine·EngineCache | carrot-jetson d0dc96fa 빌더에 NEXO 설정 적용 | 7c6be06a의 전처리, 캐시, CUDA 바인딩 및 빌드에 필요한 Python 파일 10개를 원문으로 격리. 소스 지문과 MIT 라이선스 포함 |
| 준비 과정 | 전처리·ONNX 파싱·엔진 생성을 한 빌더에서 실행 | 별도 프로세스에서 전처리, 파일 연결 후 파싱 | 원본 전처리 후 기존 실측 SHA와 대조하고 같은 프로세스에서 parse_from_file 실행 |
| TRT 설정 | FP16, OPT3, 가용 RAM 기반 workspace. tactic DRAM·thread·aux·컴파일 캐시를 TRT 기본값에 맡김 | workspace 2,861,095,321B, tactic 256MiB, thread 1, aux 0, 컴파일 캐시 끔 | 상류 기본 호출 전체를 비교. 개별 옵션의 절감 효과는 이 시험으로 분리할 수 없음 |
| 캐시·서비스 | GPU/TRT별 timing cache 및 plan. 부팅 활성화 경로는 기존 HUD·추론 서비스가 정지된 상태를 요구 | 서비스 유지, 빈 timing cache, 임시 plan | 매 실행 빈 전용 EngineCache. 작동 중인 HUD/NCM 서비스 유지. 상류 캐시가 성공 당시 비어 있었는지는 미확인 |
| 환경·메모리 | aarch64, L4T 36.4.7, TRT 10.3.0, Orin-sm87. 당시 단계별 RAM·CMA와 전체 패키지 실측 목록 미공개 | 파싱 완료 가용 RAM 4.73GiB, 최저 1.96GiB, 빌더 RSS 최대 4.00GiB. 마지막 관측 단계는 tactic 측정, 146.9초에 보호 중단 | build/patch/parse RSS·가용 RAM·CMA, CUDA 런타임·드라이버, Python·패키지·L4T 버전을 결과에 기록 |
| 검증·보존 | 캐시 초기화·삭제 및 last-loaded 갱신은 상류 운영 기능 | 운영 모델과 분리 | 3프레임 → 같은 plan의 140프레임 전체 출력·순환 상태 비교. 최종 Offroad·메모리·디스크·설치 확인 후 검증 후보만 DATA의 engine-candidates에 보존 |

상류 requirements-jetson.txt에는 numpy 1.26.4, onnx 1.23.0, cuda-python 12.9.0이 지정되어 있다. Python 바인딩의 버전과 시스템 CUDA 버전은 서로 다른 값이다. 실제 설치된 패키지·커널·CUDA 정보는 새 시험 결과의 builder_profile에서 확인한다. NEXO의 ONNX Runtime CPU 참조 및 2GiB 보호 조건은 유지한다. 최신 carrot-wip b32b2dc4와 성공 커밋 간 비교에서 이 빌드 경로의 build.py·onnx_patch.py·cache.py는 동일했다.

차량과 분리된 완전 Offroad에서 위 SSH 함수를 사용해 `carrot_trial --native-builder`를 실행한다. 6.5GiB 시작 여유와 진행 중 2GiB 메모리 하한을 그대로 검사한다. 운영 모델·네트워크·서비스 변경이나 모델 다운로드는 필요하지 않다. 메모리 보호로 중단되면 같은 명령을 반복하기 전에 `cache/nexo-carrot-light-speed-2-native-140-result.json`의 phase_memory와 builder_checkpoints, builder_profile을 검토한다. 기존 workspace 시험 결과는 독립 파일에 남는다.

성공 시 research_candidate에 DATA 상대 경로와 제작자 기록의 SHA256이 남는다. 후보 디렉터리에는 원래 엔진·메타데이터, 제작 기록, 상류가 생성한 경우 timing cache가 들어간다. 다른 호환 개발용 Jetson도 같은 보호 런타임, Offroad 확인 및 승인된 장비 구성이 있어야 이 명령을 사용할 수 있다. 제작 장치의 신뢰된 SSH 채널에서 제작 기록 해시를 별도로 확보하고 대상 DATA의 engine-candidates에 후보 파일을 복사한 뒤 `--reviewed-plan … --provenance-sha256 …`로 대상 장치에서 다시 검증한다. Orin 계열명만으로 전송 가능 여부를 판단하지 않는다. x86 GPU나 다른 SM·TRT·CUDA 조합으로 생성한 plan은 이 경로의 대상에서 제외된다.

향후 모델은 카탈로그의 원본 SHA·입출력 및 상태 계약, 검토한 전처리 SHA, 독립 CPU oracle을 먼저 등록해야 한다. 이번 경로는 Light speed 2의 검토된 계약에 한정된다.


### 원본 빌더 전처리 분리 비교 (연구 전용)

당근의 원본 빌더와 동일한 FP16·OPT3·adaptive workspace 및 TRT 기본 옵션을 유지하고,
기존 native-140 기록을 덮어쓰지 않는 새 시험 프로필을 추가한다. 원본 벤더 소스와 SHA는 수정하지 않는다.
ONNX 패치는 독립 spawn 자식에서 원본 patch_file로 완료하고 검토된 전체 SHA와 일치할 때만
읽기 전용으로 보존한다. 자식 종료 뒤 다음 빌더 프로세스가 새 private EngineCache에서 시작한다.
빌더 내부 patch_file 호출만 해당 DATA 파일의 검증된 하드링크로 연결하며 나머지 parser/build/sidecar 동작은 원본이다.
원본 ONNX와 운영 plan·last-loaded 및 서비스는 변경하지 않는다.

차량과 분리된 완전 Offroad에서 앞의 SSH 함수를 이용하는 명령은 다음과 같다.

    carrot_trial --native-split-builder

기존 시작 RAM 6.5GiB, 진행 중 2GiB·DATA 1.5GiB 하한, SSH 및 설치 상태 보호를 유지한다.
`cache/nexo-carrot-light-speed-2-native-split-140-result.json`과 별도 memory.json을 비교한다.
phase_handoffs의 onnx_prepatch 종료 전후 가용 RAM, trt_build 진입 RAM, builder_checkpoints,
최저 RAM·CMA 및 최대 RSS를 기존 native-140과 비교한다. adaptive workspace는 시작 RAM에 따라
달라질 수 있어 전처리만의 인과 효과를 확정할 수 없다. 엔진 성공 여부와 실제 메모리 절감은 실물 확인 전이다.
성공한 동일 plan도 합성 3/140프레임 검증에 통과해야 연구 후보로 보존한다. 운영 활성화는 하지 않는다.

상류 platform.py의 bench Jetson 25GB swap 주석은 특정 시험용 장비의 기록이며 Light speed 2의
47초 빌드에서 사용한 swap 구성이나 사용량이라는 증거는 아니다. 상류 workspace 계산은 swap을
포함하지 않고 고정 GPU 메모리는 swap으로 대체할 수 없다. 이번 변경은 swap 설정을 늘리거나
부팅 서비스 정지·운영 모델 전환을 자동 실행하지 않는다.
