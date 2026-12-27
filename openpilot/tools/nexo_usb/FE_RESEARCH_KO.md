# 넥쏘 FE 분리 시험 기록

2019년식 FE 전용으로 NEXO `66a7c9a44e95dd169ec12a7fa28aef5b5fb1e6aa`의 7000번 서버와 호환성을 확인했습니다.

## 시험 범위

- 정차 중 `fe_check.py --remote-status`는 콤마의 USB 구성과 표시 상태를 30초간 읽습니다. 동일한 표시 전용 세션에서 기존 관리 서버의 `performance_history` 동작을 한 번 요청합니다. 이 요청은 관리 SSH를 이용합니다. Jetson이 이미 수집한 최대 48개 표본만 읽으며 차량 촬영이나 엔진 시험은 시작하지 않습니다. 시간 기준이 달라 콤마와 Jetson 표본을 프레임별로 연결할 수 없습니다.
- `fe_bench.py`의 `--inspect-fe --wait-memory`는 Offroad 사전 검사입니다. 연결과 보호 조건을 감시하면서 기존 메모리 감시기의 최대 120초 대기를 재사용합니다. 시작 전 6,656MiB와 실행 중 2GiB 보호 조건을 그대로 적용합니다. 대기 후 시험을 자동으로 실행하지 않습니다.
- 부팅 파일 대조 대상은 `research/nexo-fe-parked-shadow`의 `765111b2c6bf4afdc96316a1d53b4f8c06abe7f8`입니다. `parked_stock.py`의 콤마 생성기와 `parked_roots.check_board`의 Jetson 생성기 규격을 사용합니다. Jetson UID 두 곳을 동일하게 확인한 뒤 내용 해시를 비교합니다. 파일과 소켓 확인만으로 등록 순서나 인터페이스 3 작동을 판정할 수 없습니다.
- 위 커밋의 `parked_kit.py`로 다시 빌드한 정비 패키지의 SHA-256은 `55af28ac5a07d6dcb73b60315f90e6c42abbbe2a28200b81c81261d30a857c43`입니다. 양쪽 비활성 파티션을 별도 정비 환경에서 취급할 때만 사용하는 도구입니다. 현재 실행 중인 시스템에 등록하지 않습니다. 양쪽 등록과 새 부팅 이후 현장 정차 조건에서만 기존 `--persistent-bulk` 경로로 실제 왕복을 확인합니다.
- `fe_gelu.py`에서 원본과 후보는 각각 독립적인 큐와 자체 출력을 사용합니다. 원본 CPU 세션을 닫고 148개 FP16 출력의 바이트열만 메모리에 보관합니다. CPU 후보와 격리 TensorRT의 출력 대조에 같은 기준을 사용합니다. 기준은 원본 ONNX의 CPU 실행 결과입니다. 실차 QCOM 출력은 별도 확인이 필요합니다.
- 개발 환경의 `python -m openpilot.tools.nexo_usb.fe_loopback --suite`는 고정된 Jetlink 패키지와 원본 FE 모델을 사용합니다. 9,001개 TCP 메시지 구간의 CPU 완료 횟수, 기한 초과, 7종 소켓 장애 복귀 결과를 구분합니다. 실제 HUD 패널 표시나 차량 복귀를 입증하지 않습니다.

## 읽기 전용 소스 대조

- ajouatom/openpilot `carrot-wip` `6e09f8042f6845cee47b864b4ed388484af0992e`에서 `third_party/jetlink/jetlink/queues.py`와 `spec.py`의 모델 내부 상태 확장, `server/backends/trt/build.py`의 가용 RAM 기반 작업 공간 산정, `transport/ffs.py`의 제어 엔드포인트 소유 조건, `tools/jetlink/protected_storage.py`의 런타임 복원 경로를 확인했습니다. FE의 기존 PolicyQueues 입력과 운영 모델을 유지했습니다.
- countpia-a/openpilot `carrot-wip` `de962fd01191e08e2e0bb1fe3a249947d64156e1`과 당근깃의 `ffs.py`는 같은 blob `213f9cc7a6ea5d5f9ef836d0df6bf8029a168349`입니다. 이미 바인딩된 USB 장치에 전송 엔드포인트가 없으면 원격으로 구성하지 않습니다.
- ajouatom/carrot-jetson `main` `d0dc96fa32410403dfb2fefff3e2909c11ec109b`의 Jetlink `queues.py`와 `spec.py`는 각각 `87095fc02fe557628f18493ac02100295a05e9c2`와 `97e6f48449b34fb8527df20ca5cb4b72f4520221`입니다. 기존 FE 시험 패키지와 일치합니다. 당근깃의 Jetlink MIT 고지와 기존 `openpilot/tools/jetson/LICENSE.jetlink`가 일치합니다. 외부 소스 신규 복사는 없습니다.

## 원격 시동과 분리 시험대의 추가 검사

- 당근 원본 ajouatom/openpilot의 `carrot-wip` 커밋 `b1a07b4625e85e1a94c79f767c6a2c82c5c9cffa`을 앞선 대조 버전과 비교했습니다. 변경 파일은 `.github/workflows/onroad-ui.yaml`입니다. MIT 고지와 기존 Jetlink 호환 조건을 유지했고, 신규 외부 소스 복사는 없습니다.
- 당근깃의 `tools/jetlink/hud.py`는 H.264 기본 10fps와 상태 기록 1초 주기를 사용합니다. NEXO `66a7c9a4`의 `openpilot/tools/jetson/hud.py`는 기본 10fps로 동작하며 마지막 청크 전송 후 최소 0.5초 간격으로 상태를 기록합니다. 기록의 나이와 두 프레임의 완료 간격을 구분해야 합니다.
- 원격 시동 중 정차 상태에서는 `fe_check.py --remote-profile`을 단독으로 사용합니다. 관리 서버에서 상태를 확인한 다음 `hud_trace`를 30초 관측 전후 한 번씩, `performance`와 `performance_history`를 각각 한 번 조회합니다. 관리 SSH 연결을 통해 기존 기록과 메모리 통계를 읽습니다. 출력에는 세션 토큰, 명령행, 경로 및 원본 응답을 포함하지 않습니다. H.264 전송 완료 횟수에는 대기 화면도 포함됩니다. 이전 펌웨어에서 전송률만 확인되는 경우 실제 패널 표시는 미검증으로 남습니다.
- 부팅 확인은 기존 `parked_boot.py`의 현재 부팅 식별자, 인터페이스 3, ep0 파일 식별자와 FunctionFS 마운트, 소유 프로세스, 표본 시각 및 NCM 리스너를 대조합니다. ep0를 열거나 바인딩을 변경하지 않습니다. 양쪽 생성기 설치와 최초 바인딩 전 실행 순서는 정비 환경과 새 부팅에서 검증해야 합니다.
- 연구 브랜치의 NCM 송신 루프는 20ms 주기에서 처리 시간을 차감하고 최소 5ms 쉽니다. 처리 지연을 만회하기 위한 연속 송신은 하지 않습니다. 50ms와 100ms 초과 계수기는 기존 150ms 지연 경보와 독립적으로 마지막 청크만 집계합니다. 검사기 단독 실행으로 이 코드가 설치되지는 않습니다.
- `fe_bench.py`의 `--paced-9001`은 차량과 분리된 시험대의 명시적 합성 시험 옵션입니다. 기존 Offroad, 모델, 메모리, 임시 저장소, 감시 시간 제한과 148개 GPU 원본 대조 및 반복 검사 통과 후에만 시작합니다. 148개 결정적 합성 입력을 독립 큐로 반복하며 50ms 고정 구간 9,001개에서 각 출력 2,576개의 FP16 비트를 대조합니다. 다른 부호의 0도 불일치입니다. 첫 오류 또는 구간 초과 시 중단합니다. 960초 전체 감시 한도에 빌드와 450초 이상의 반복 시험이 모두 포함됩니다.
- 장시간 시험은 초당 한 번 기존 Jetson 패널 상태 파일만 읽습니다. 두 경계 사이에서 같은 렌더러가 기록한 실제 관측 구간과 쓰기 횟수를 출력합니다. 최신 카운터가 없거나 시각·프로세스·계수기 연속성이 불명확하면 표시 결과를 보류합니다. 합성 시험 통과만으로 9,001개 실차 입력, 실제 패널 20fps, QCOM 결과 일치 또는 실차 장애 복귀를 승인할 수 없습니다.

| 원본 파일 | Git blob |
| --- | --- |
| `tools/jetlink/hud.py` | `62ccc25a7e8d8c1182f1cf8cf77f6f6bce48b45b` |
| `tools/jetlink/protected_storage.py` | `04218e03ef9145b08c86eefcf207d2a6a2aa330a` |
| `third_party/jetlink/jetlink/queues.py` | `8683ad46d8701636c07b0003e588bbd9630b343b` |
| `third_party/jetlink/jetlink/spec.py` | `243b0516c337c9ee941851d1cbe0d5fe7fb2b083` |
| `third_party/jetlink/jetlink/server/backends/trt/build.py` | `40a4efca5f87ea72b705d0a26e5b41b04e43e42a` |
| `third_party/jetlink/jetlink/transport/request_writer.c` | `d6ef90f8f09bbe7bdf2f85165105ea64988908fa` |

푸시 전 `carrot-wip`의 `d7b3edc08a4585064ff57930ccc093c10610b999`까지 다시 비교했습니다. 위 기준 이후 두 커밋의 변경 파일 47개는 `openpilot/selfdrive/carrot/webapp`과 `web_prebuilt`에 한정됩니다. 기존 NEXO의 7000번 관리 경로와 인증 절차를 유지했습니다.
