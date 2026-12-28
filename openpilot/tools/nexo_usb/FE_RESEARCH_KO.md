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

## FE 메모리와 출력 대조

- 당근 원본 ajouatom/openpilot `carrot-wip`의 `ebd5b1a5f27e0a3c294f521f0097a3d86e802663`까지 대조했습니다. `6e09f804` 이후 변경된 파일 55개에 Jetlink 빌더, FunctionFS 전송 및 Jetson HUD 변경은 없었습니다. 앞의 표에 있는 빌더와 보호 저장소의 파일 식별자가 동일합니다. `tools/jetlink/test_engine_memory.py`의 Git blob은 `328d5035a84948008424ad15c4d60e3c03497dee`입니다. Jetlink의 MIT 고지를 유지하며 이번 변경에서 외부 코드를 새로 복사하지 않았습니다.
- 당근의 Parallax 메모리 정리 순서와 256MiB 하한을 참고했습니다. FE 모델에는 기존 NEXO `nexo_n16_parser_memory.py`와 `nexo_n16_trt_memory.py`를 재사용했습니다. `fe_gelu.py`와 `engine_experiments.py`는 원본 및 후보 CPU 세션을 닫은 뒤 TensorRT를 불러옵니다. 변환 직후, 두 CPU 세션 종료 직후, 파서 처리 직후에 검사 프로세스가 더 이상 쓰지 않는 힙만 반환합니다. `trt_diagnostics.py`에서 네이티브 빌더 스레드 1개, 보조 스트림 0개, WORKSPACE와 TACTIC_DRAM 각 256MiB, 최적화 수준 1, FP16·TF32 플래그 해제를 재확인합니다. 각 풀의 상한만으로 전체 프로세스의 메모리 사용량을 보장할 수 없습니다.
- `fe_check.py --remote-profile`은 7000번 서버의 기존 성능 응답에서 가용 RAM과 스왑 사용량을 분리합니다. 시동 중에는 검사 전용으로 사용하세요. `fe_bench.py`와 `fe_study.py`는 기존 Offroad 조건과 6,656MiB 진입 기준, 2GiB 실행 중단 기준을 유지합니다. 캐시 강제 삭제, 시스템 스왑 변경, 서비스 종료, USB 재연결은 수행하지 않습니다.
- 개발 환경의 x86_64 CPU 비교에서 8+140개 합성 입력의 381,248개 FP16 출력이 일치했습니다. 전체 출력 SHA-256은 `e54a814045e9d00f6bb39a81f67f542fc295b21cb2ca2d1eb70cc123a221699f`입니다. 비교 후 프로세스 RSS는 기존 실행에서 359,988KiB, 변경 실행에서 152,960KiB였습니다. 최대 RSS는 각각 477,840KiB와 509,716KiB였습니다. 이 결과는 Jetson 시작 전 메모리나 GPU의 수치 일치를 입증하지 않습니다. GPU 검사는 동일 실행에서 원본과 CPU 후보 및 GPU 후보의 전체 출력 지문과 모든 비트, 반복 실행 및 시간 조건을 함께 확인합니다. 운영 엔진과 차량 제어는 변경하지 않습니다.

## 재설치 없이 기존 두 시스템 파티션을 정비하는 절차

`fe_maintenance.py`는 앞서 기록한 `765111b2`의 `parked_kit.py` 출력만 입력으로 받습니다. 별도 정비 환경에서 일반 계정으로 다음과 같이 패키지를 만들고 확인할 수 있습니다. 첫 명령은 해당 버전을 준비한 연구 저장소에서, 두 번째 명령은 이 문서와 같은 버전의 저장소에서 실행합니다. 두 명령의 출력 디렉터리는 동일한 외부 작업 공간으로 지정하세요.

```bash
python3 -B -m openpilot.tools.nexo_usb.parked_kit "$WORK/kit.pyz"
python3 -ISB openpilot/tools/nexo_usb/fe_maintenance.py "$WORK/kit.pyz" "$WORK/nexo-fe-offline.pyz"
python3 -ISB "$WORK/nexo-fe-offline.pyz" --self-test
```

배포용 정비 패키지의 SHA-256은 `8717b3a1e9270476c4687d2ea047d80e8f9854c4c33ceb82d379c62c0b48cc5f`입니다. 자체 검사는 두 종류의 부팅 생성기를 복원하고 지문을 대조합니다. 이 단계에서는 장치를 열지 않습니다.

실제 등록 전에는 차량에서 분리한 두 장치의 백업, 복구 방법 및 시스템 파티션 변경 허용 여부를 먼저 확인하세요. 신뢰하는 x86_64 Linux 정비 호스트에서 두 비활성 ext4 시스템 파티션을 별개로 연결해야 합니다. 콤마의 내부 시스템 파티션을 지원되는 방법으로 노출할 수 없거나 이미지 무결성 정책을 확인할 수 없으면 등록을 시도하지 마세요. 이 도구에는 마운트, 플래시, 실행 중인 시스템의 쓰기 전환 또는 보호 정책 변경 기능이 없습니다. Jetson의 DATA와 RAM 오버레이는 등록 위치가 아닙니다.

정비 호스트의 관리자 환경에서 `COMMA_ROOT`와 `JETSON_ROOT`는 실제 별도 마운트 경로이며 `RESEARCH_UID`는 이미 승인된 Jetson 연구 계정입니다. 관리 SSH UID를 자동으로 사용할 수 없습니다. 다음은 정비용 Bash 명령입니다. 한 단계씩 결과를 확인하세요.

```bash
kit=(python3 -ISB "${WORK:?}/nexo-fe-offline.pyz" --comma-root "${COMMA_ROOT:?}" --jetson-root "${JETSON_ROOT:?}" --jetson-research-uid "${RESEARCH_UID:?}")
"${kit[@]}" --check
```

`--check`에서 종료 코드 1과 양쪽 JSON 결과가 함께 나오면 등록 요건 검사는 끝났지만 하나 이상의 생성기가 없습니다. 오류 코드 2라면 정비를 중단하세요. 확인한 두 비활성 시스템 파티션에 쓰기가 허용되는 경우에만 같은 정비 세션에서 `"${kit[@]}" --register`를 실행합니다. 기존 파일을 덮어쓰지 않고 양쪽의 검사를 마친 뒤 누락된 `/usr/lib/systemd/system-generators/nexo-fe-boot`만 추가합니다. 도중에 전원이 끊기면 두 파티션을 모두 재확인하세요.

두 파티션을 분리하고 같은 경로에 읽기 전용으로 다시 연결한 뒤 `"${kit[@]}" --verify-readonly`를 실행하세요. 양쪽 파일 재검사가 통과해도 실제 부팅 순서와 인터페이스 3의 왕복 결과는 별도입니다. AGNOS 또는 Jetson 시스템 이미지 업데이트 후에는 다시 확인해야 합니다. 최초 부팅과 왕복 검사는 차량과 분리한 상태에서 시작하고, 주행에 적용하지 마세요. 검사 결과만으로 HUD의 물리적 표시나 장애 복귀가 검증되지는 않습니다.

## FE 원격 관측과 TensorRT 빌드 전 메모리 분리

이번 변경은 NEXO `66a7c9a4`와 연구 브랜치 `5a9feecd`를 기준으로 합니다. 당근 원본 `ajouatom/openpilot`의 `carrot-wip` 최신 커밋 `ebd5b1a5f27e0a3c294f521f0097a3d86e802663`을 재확인했습니다. 위 표의 TensorRT 빌더에서 파싱 후 임시 파일과 힙을 정리하는 방식을 검토했습니다. `ajouatom/carrot-jetson`의 `main` 커밋 `d0dc96fa32410403dfb2fefff3e2909c11ec109b`에서 제공하는 기존 빌더와 ModelSpec 직렬화를 사용합니다. Jetlink MIT 고지를 유지합니다. 이번 작업에서 외부 파일을 새로 복사하지 않았습니다.

1. 원격 시동 중 정차 상태에서 `fe_check.py --remote-fe`는 기존 7000번 서버의 상태와 네 가지 조회 동작만 사용합니다. `offroad_system_status`의 기존 APT 기록, 두 번의 `performance`와 `hud_trace`, 마지막 `performance_history`입니다. 이 경로에서 점화 조건을 변경하거나 정차 전용 시험을 호출하지 않습니다. 가용 RAM은 MemAvailable로 읽으며 캐시와 스왑을 더하지 않습니다. 부팅과 렌더러가 같고 Jetson 표본 시간과 관측 구간이 일치할 때만 증감을 표시합니다. 과거 APT 정리 후보 0바이트는 당시 휘발성 APT 캐시에서 확보할 수 있는 공간이 없다는 뜻입니다.
2. `hud.py`는 보호형 Jetson의 네이티브 렌더러에서 그래픽 리소스 초기화가 끝난 직후 기존 glibc 힙 반환 함수를 한 번 호출합니다. `manage.py`는 같은 프로세스의 시작 전후 RSS와 소요 시간만 전달합니다. 반환량은 할당 상태에 따라 달라지며 렌더링 루프, 기본 10fps, 패널 소유권 및 재연결 정책은 그대로 유지합니다. 이 변경의 효과는 해당 코드가 설치된 장치에서 확인해야 합니다. 검사기만 실행하면 기존 설치가 유지됩니다.
3. `fe_gelu.py`와 `engine_experiments.py`는 기존 N16의 CPU 프로세스 분리와 하드 링크 방식으로 FE 모델 변환과 수치 대조를 격리합니다. 부모 종료 보호와 동일 프로세스 그룹을 유지하며, 자식 종료 후 상한을 둔 익명 메모리 파일에서 JSON과 FP16 기준 출력 762,496바이트만 받습니다. 해시, 입력 규격, 순서와 길이를 확인하고 나서 TensorRT를 불러옵니다. 전용 임시 폴더 안에서 파서용 두 번째 파일 복사를 생략하고 파싱 후 링크를 해제합니다. 시작 전 6,656MiB와 실행 중 2GiB 기준, 256MiB 작업 공간과 256MiB 전술 메모리 제한을 유지합니다.
4. `fe_study.py`와 `fe_bench.py`는 임시 엔진 및 출력 SHA-256, 빌드 구간 최소 가용 RAM, 실패 단계 및 제한된 오류 분류를 전달합니다. 8개 고정 입력과 140개 순환 입력의 전체 FP16 값, 그래프 미사용 및 반복 실행 결과를 확인합니다. 비트가 모두 일치해도 50ms 기한을 어기면 시험은 실패합니다. 실제 카메라, QCOM 출력, 실제 패널, 실차 복귀 검증은 별도로 남습니다.
5. 두 부팅 생성기는 기존 정비 도구의 파일 소유권과 권한, 단일 링크 및 조회 중 변경 여부를 확인합니다. `--remote-fe`에서 확인하는 생성기는 콤마 쪽입니다. Jetson 파일 확인은 Offroad 사전 검사에서 수행합니다. 실제 등록에는 앞의 비활성 파티션 절차가 필요합니다. 실행 중인 UDC, ADB, NCM 및 관리 서버 설정을 변경하지 않습니다.

개발 환경의 x86_64 CPU 측정에서 원본과 후보의 381,248개 값이 모두 일치했습니다. 출력 지문은 앞선 기록과 같습니다. 자식이 비교를 마친 시점의 RSS는 151,052KiB였고 종료 후 TensorRT를 불러오기 전 부모 RSS는 18,460KiB였습니다. 자식의 최대 RSS는 514,320KiB였습니다. 서로 다른 프로세스의 시점별 측정이므로 차이를 Jetson 시작 전 확보량으로 사용할 수 없습니다.

## FE 모델 변환과 CPU 대조의 최대 메모리

기준은 연구 커밋 `7453215f4bcbcbc92e0ef25569383dcdcb6336f5`입니다. 당근 원본 `ajouatom/openpilot`의 `carrot-wip` 커밋 `ebd5b1a5f27e0a3c294f521f0097a3d86e802663`과 위 표의 TensorRT 빌더 Git blob `40a4efca5f87ea72b705d0a26e5b41b04e43e42a`을 다시 대조했습니다. 당근의 임시 그래프 정리 순서와 현행 Jetlink MIT 고지를 유지했습니다. 외부 소스를 새로 가져오지 않았습니다.

- `trt_conv_gelu_experiment.py`는 기존 `carrot_light2_seed_candidates.py`의 파일 기반 형상 추론을 적용했습니다. 전용 임시 폴더에서 원본과 중간 모델을 차례로 검사하고 FP16 경계와 새 FP32 경계를 확인합니다. 변환 도중 원본이 바뀌거나 대상 파일이 먼저 생성되면 덮어쓰지 않습니다. 중간 그래프 저장을 위해 임시 파일 쓰기가 두 번 추가됩니다. 기존 저장 공간 보호 기준과 검사 후 정리 절차를 유지합니다.
- `onnx_contract.py`는 원본 해시 검사 및 모델 해석이 끝나면 바이트 복사본을 해제합니다. `fe_gelu.py`는 이미지 처리 그래프를 바꾼 뒤 사용하지 않는 힙을 반환합니다. `model_accuracy.py`에서 FE 대조 세션만 기존 `nexo_n16_partition_cpu_parity.py`의 CPU 메모리 설정을 사용합니다. 양쪽 모두 그래프 최적화를 끄고 단일 스레드로 각자의 순환 출력을 입력에 반영합니다.
- `fe_study.py`와 `fe_bench.py`는 종료된 CPU 자식 프로세스의 최대 RSS를 별도로 표시합니다. 이 값으로 빌드 시작 여부를 정하지 않습니다. CPU와 GPU가 서로 다른 원본 기준을 보고하거나, 불일치 합계가 0이더라도 부호 있는 영점·은닉 상태 불일치 또는 첫 오류 위치가 기록되면 통과시키지 않습니다.

개발 환경 x86_64 Linux에서 ONNX Runtime 1.23.2를 사용해 독립 프로세스로 각 세 번 측정했습니다. 기존 최대 RSS는 472,768 / 473,012 / 473,096KiB, 변경 후 353,796 / 354,052 / 353,736KiB였습니다. 중앙값이 116.4MiB 감소했습니다. 고정 8개와 순환 140개 입력에서 매회 381,248개 FP16 값이 일치했고 원본과 후보 출력 지문은 모두 `e54a814045e9d00f6bb39a81f67f542fc295b21cb2ca2d1eb70cc123a221699f`였습니다. 같은 148개 입력을 반복했습니다. 파일 캐시와 GPU 메모리는 이 프로세스 측정에 포함되지 않습니다. Jetson의 시험 진입 전 가용 RAM, TensorRT 빌드 성공 및 GPU 수치 일치는 실기 검증이 필요합니다.

## 시동을 유지하는 넥쏘 FE 정차 사전 조회

`ajouatom/openpilot`의 `carrot-wip` 커밋 `ebd5b1a5f27e0a3c294f521f0097a3d86e802663`을 대조했습니다. `openpilot/selfdrive/modeld/jetlink/daemon.py`의 `CarrotTransport.enable_read_pipeline`은 최신 차량 상태, P단, 정지와 제어 해제를 확인합니다. 해당 Git blob은 `59106b5a0821089b9d7552df5979649393b1b9bf`입니다. 같은 커밋의 HUD와 TensorRT 빌더는 위 대조 기록과 같습니다. 기존 Jetlink MIT 고지를 유지했습니다. 외부 소스 복사나 AIO 활성화는 없습니다.

- 차량에 탑승한 상태에서 `fe_bench.py <고정 커밋> --inspect-parked`를 단독 사용합니다. NEXO `66a7c9a44e95dd169ec12a7fa28aef5b5fb1e6aa`의 `hud_update_safety._evaluate_park`, `snapshot.current_nexo`, `hud_ignition.panda_ignition`과 `probe.ssh_command`를 그대로 이용합니다. FE의 `vEgoRaw`가 0이고 기존 필터 속도·정지 조건도 충족해야 합니다. 주차 브레이크는 현대차 `TCS13.PBRAKE_ACT`에서 읽은 `carState.parkingBrake`를 확인합니다. 오토홀드만으로 진행할 수 없습니다.
- 차량·제어 신호, 점화와 외부 AI 비활성 조건을 확인하고 0.5초간 유지한 뒤, 로컬 모델과 SSH 설정 확인 후 다시 0.5초간 확인합니다. SSH 대기 중에도 정차 상태와 USB를 표본 검사합니다. 표본 간격이 250ms를 넘거나 조건이 깨지면 조회를 중단합니다. HUD 세션과 7000번 리스너는 시작·종료와 중간 약 1초 간격으로 확인합니다. 표본 사이의 화면 연속성과 실제 패널 FPS는 확인되지 않습니다.
- `fe_study.parked_main`은 메모리의 익명 파일에서 실행됩니다. 보호 저장소, 모델 해시, 표시 전용 NCM 설정, 설치 모듈 경로, Jetson 부팅 파일과 역방향 SSH 상태를 확인합니다. `ssh_preflight`의 상태 조회에서는 호스트 키 자동 갱신과 에이전트 전달을 끕니다. 역방향 연결을 검증할 수 없으면 메모리 관측값을 함께 보고하되 완료로 처리하지 않습니다. 반대편의 시동 관련 설정이 모순되면 중단합니다.
- 기존 메모리 감시기로 최대 120초간 RAM 6,656MiB 이상 3개 연속 표본과 DATA 4GiB 여유를 확인합니다. 자원을 회수하거나 엔진 잠금을 획득하지 않습니다. 기존 Offroad 검사와 분리 시험대의 승인 경로는 독립적입니다. 부팅 등록, USB 재연결, 엔진 빌드, GPU 실행, 차량 제어를 실행하지 않습니다.
- 개발 환경에서 릴리스 사본 `1879ae271f3bd01555375ca64c80e0a997224ad7`의 Jetlink 파일과 FE 모델 해시, 검사 모듈 14개의 Python 3.10 문법 및 메모리 로딩을 확인했습니다. Jetson 플랫폼 정보와 보호 저장소 연결은 모의 조건이었습니다. 실제 차량 신호, SSH와 장치 자원은 현장에서 확인해야 합니다.

## 넥쏘 FE의 별도 CPU 검증 패키지와 메모리 진단

- `8b59fcfe017596642a16c383ce869df24c330c1d` 실차 정차 조회에서 보호 저장소와 FE 모델, 표시 전용 설정 및 역방향 SSH가 확인됐습니다. 가용 RAM은 599개 표본에서 6,489~6,506MiB였고 마지막 6,497MiB는 기준보다 159MiB 낮았습니다. DATA 여유는 423,057MiB였습니다. 기본 Python 경로에서 `onnxruntime`을 발견하지 못했습니다. 이 결과만으로 별도 검증용 설치 유무나 메모리 부족의 원인을 판정할 수 없습니다.
- 당근 원본 `ajouatom/openpilot`의 `carrot-wip` 커밋 `ebd5b1a5f27e0a3c294f521f0097a3d86e802663`에서 `third_party/jetlink/jetlink/server/backends/__init__.py`의 백엔드 탐색 방식과 `trt/build.py`를 대조했습니다. Git blob은 각각 `d3834090d71766d5bb57d6f57e37067efaed72c0`, `40a4efca5f87ea72b705d0a26e5b41b04e43e42a`입니다. 외부 소스 이식 없이 기존 Jetlink MIT 고지를 유지했습니다. FE 원본 CPU 대조에는 ONNX Runtime을 사용합니다. TensorRT 탐색 성공만으로 CPU 대조가 성립하지 않습니다.
- `fe_bench.py <고정 커밋> --inspect-parked --resources`는 기존 정차 보호를 유지합니다. `fe_study.py`가 기존 `nexo_n16_partition_cpu_parity`와 `level5.cpu_references`의 두 고정 DATA 경로에서 선언 버전과 Python 3.10 ARM64 라이브러리 파일명 및 ELF 헤더만 확인합니다. 심볼릭 링크와 특수 파일은 거부합니다. 파일이 보이더라도 설치 신뢰, 모듈 실행과 수치 일치는 확인되지 않습니다. 패키지 설치나 검색 경로 변경은 없습니다.
- `memory_attribution`으로 0.5초 간격의 표본 5개를 읽습니다. `pss_snapshot`은 검사 프로세스의 PSS를 확인합니다. 서비스 통계는 읽을 수 있는 고정 cgroup의 v1 또는 v2 수치만 표시합니다. 항목 간 중복 가능성이 있어 합산하거나 회수 가능량으로 환산하지 않습니다. 이 모드는 조회 전용이며 기존 120초 사전 검사나 Offroad 승인을 대체할 수 없습니다.

## 검사 도중 Git 조회가 겹칠 때의 버전 확인

- 실차에서 실행한 `8b59fcfe`와 자원 조회를 추가한 `a0545666`은 명령과 검사기에서 각각 `FETCH_HEAD`를 읽었습니다. 첫 이력 확인과 SHA-256 대조 후 이 파일을 비우는 임시 저장소 실험에서 `Not a valid object name FETCH_HEAD`와 종료 코드 128을 재현했습니다. 실제 차량에서 어떤 작업이 파일을 바꿨는지는 확인되지 않았습니다.
- 당근 원본 `ajouatom/openpilot`의 `carrot-wip` 커밋 `ebd5b1a5f27e0a3c294f521f0097a3d86e802663`에서 `openpilot/system/updated/updated.py`의 별도 업데이트 작업 경로와 Git 조회 방식을 대조했습니다. Git blob은 `3874e7f8a452444589963e52d99877e691fa26fc`입니다. NEXO `66a7c9a4`의 `git_status.py`는 원격 추적 브랜치 이름을 명시합니다. 그 방식을 검사기에서 활용했습니다. 외부 소스를 복사하지 않았고 기존 라이선스와 운영 업데이트 코드를 그대로 유지합니다.
- 검사 명령은 `git fetch --no-write-fetch-head`와 명시적인 `refs/heads/research/nexo-fe-hud-ai-parity:refs/remotes/origin/research/nexo-fe-hud-ai-parity`를 사용합니다. `fe_bench.py`는 해당 원격 추적 브랜치의 커밋 ID를 한 번 읽고 지정한 40자리 버전의 이력을 확인한 후 그 버전의 파일과 전체 묶음 지문을 대조합니다. Git 단계 실패는 차량 검사 전에 별도로 표시합니다. 부팅 설정, 정차 판정, 메모리 보호 기준과 GPU 실행 조건은 변경하지 않았습니다.

## FE 원본 연산 유지 및 별도 CPU 비교 환경 검증

당근 원본 `ajouatom/openpilot`의 `carrot-wip` 커밋 `ebd5b1a5f27e0a3c294f521f0097a3d86e802663`에서 `tools/jetlink/hud.py`, `third_party/jetlink/jetlink/server/backends/__init__.py`와 `trt/build.py`의 표시 경로, 백엔드 지연 로딩 및 엔진 빌드 방식을 대조했습니다. Jetlink는 `ajouatom/carrot-jetson`의 `main` 커밋 `d0dc96fa32410403dfb2fefff3e2909c11ec109b`에서 `third_party/jetlink/jetlink/queues.py` 및 `spec.py`의 호출 규약을 확인했습니다. 기존 MIT 라이선스와 공급자 파일은 유지하며 외부 코드를 복사하지 않습니다.

- `fe_gelu.py`에서 FE 원본 `f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5`과 후보를 같은 환경에서 비교합니다. x86에서 일치했던 FP32 변환 후보 `259b210e6baeb571bba1c4ae624ca4e9ecfa515ee33cfb3228040ad78b78562d`는 QEMU AArch64, Python 3.10, ORT CPU 1.23.2의 고정 합성 입력 8개에서 FP16 출력 20,608개 중 17,378개가 달랐습니다. 은닉 상태 3,971개가 달랐고 최대 절대 오차는 24였습니다. 차이가 생긴 연산 하나를 특정할 수 없습니다.
- 새 후보 `53dd704e98270b70d3745dd906b3225ee592386cea51a45edf484e79a9548850`는 기존 `onnx_inputs.adapt`로 이미지 입력만 변환하고 Conv와 GELU를 유지합니다. 동일한 ARM 모의 환경에서 고정 입력 8개의 전체 출력 해시가 각각 원본과 일치했습니다. x86-64 ORT CPU 1.23.2에서 고정 입력 8개와 각자 이전 출력을 피드백하는 연속 140프레임을 합쳐 FP16 출력 381,248개 중 불일치가 0개였습니다. 후보 호출 148회 모두 50ms 이상이었습니다. 이 결과로 TensorRT의 기존 전술 선택 실패 해소, 실차 원본 출력 동등성, GPU 처리 속도를 판단할 수 없습니다.
- `fe_ort.py`는 PyPI의 MIT 배포본 `onnxruntime 1.23.2 cp310 manylinux aarch64` 휠 SHA-256 `8f7d1fe034090a1e371b7f3ca9d3ccae2fabae8c1d8844fb7371d1ea38e8e8d2`에서 필요한 파일 9개의 크기와 지문을 고정합니다. `fe_bench.py <고정 커밋> --inspect-parked --resources`는 RAM 표본 5개를 먼저 읽고 역방향 SSH 확인 후 파일을 읽기만 합니다. 9개가 일치해도 실행 성공을 뜻하지 않습니다. `fe_study.py`의 별도 Offroad 시험에서는 기본 경로에 ORT만 없을 때 파일을 다시 검사하고 격리된 CPU 자식 프로세스에서만 검증한 사본을 사용합니다. 캐시 경로를 Python 검색 경로에 추가하지 않습니다. 6,656 MiB 기준 및 차량 보호 조건은 유지합니다.
- `startup_animation.py`에서 사용이 끝난 시작 화면을 해제하고 `hud_encoder.py`에서 첫 대기 화면과 동일한 대기 화면을 공유합니다. 연결 끊김 경고는 분리합니다. x86 시험에서 800×480 화면 25장의 출력 해시를 유지하며 3회 측정한 전용 변경 페이지의 중앙값이 20,188 KiB에서 12,280 KiB로 줄었습니다. 실기 회수량은 확인하지 못했습니다. HUD 프로세스별 PSS와 서비스 메모리에는 중복이 있으므로 합산하지 않습니다.

## FE 장기 상태 비교와 첫 GPU 실행 전 검증

개발 기준은 NEXO `66a7c9a44e95dd169ec12a7fa28aef5b5fb1e6aa`입니다. 당근 원본 `ajouatom/openpilot`의 `carrot-wip` 커밋 `ebd5b1a5f27e0a3c294f521f0097a3d86e802663`과 설치 기준 `ajouatom/carrot-jetson`의 `main` 커밋 `d0dc96fa32410403dfb2fefff3e2909c11ec109b`을 대조했습니다. 참고 사본 `countpia-a/openpilot`의 `carrot-wip`은 `de962fd01191e08e2e0bb1fe3a249947d64156e1`입니다. 비교 파일은 모두 `third_party/jetlink/jetlink` 아래에 있습니다.

| 파일 | 당근 원본 Git blob | 설치 기준 Git blob |
|---|---|---|
| `queues.py` | `8683ad46d8701636c07b0003e588bbd9630b343b` | `87095fc02fe557628f18493ac02100295a05e9c2` |
| `spec.py` | `243b0516c337c9ee941851d1cbe0d5fe7fb2b083` | `97e6f48449b34fb8527df20ca5cb4b72f4520221` |
| `server/backends/trt/build.py` | `40a4efca5f87ea72b705d0a26e5b41b04e43e42a` | `94bdb94b1a5d01ba2d3076618d15049d5f6c44ef` |
| `server/backends/trt/engine.py` | `c27eb452da78be4a7fb989450c46b87d9e241f65` | `1734bca964c72ba70cd6e4a7f839cd893baca106` |
| `server/backends/trt/cudart.py` | `a65152a7448e4d2d0ef4fc401e887a915e70efc8` | `e415fd4167a4caa5e3b94d1154cc4b9509f91840` |

- 당근 원본의 그래프 내부 상태 모델과 Parallax 전용 빌드 설정은 FE 입력 규약과 다릅니다. 설치판의 `PolicyQueues.step_into`와 기존 `level5.usb_runner`의 원본 UINT8 이미지 큐를 `fe_gelu.py`에서 재사용합니다. GPU 전송 대조에 쓰는 입력과 엔진의 고정 메모리는 분리합니다. 설치판과 MIT 고지는 유지합니다. DM, 제어, USB, HUD 서비스와 운영 엔진 캐시를 변경하지 않습니다.
- `onnx_inputs.adapt_for_export`는 원본을 단독으로 읽고 이미지 경로의 작은 그래프만 전후로 비교합니다. 원본 파일과 최종 후보 파일의 전체 ONNX 검사와 SHA-256 검증을 유지합니다. x86-64 독립 프로세스 각 3회에서 모델 변환 중 최대 RSS의 중앙값은 396,192 KiB에서 241,208 KiB로 감소했습니다. 원본과 후보의 각 입력 6개는 각각 310프레임 동안 기존 큐의 출력과 비트 단위로 일치했습니다. 최초 10회를 제외한 입력 준비 스레드 CPU 시간 중앙값은 원본에서 3.190ms에서 0.202ms로, 후보에서 1.006ms에서 1.006ms로 측정됐습니다. 시작 전 Jetson의 가용 RAM과 GPU 속도에 관한 실측은 여전히 필요합니다.
- `engine_experiments.py`는 기존 `nexo_n16_candidate_strong_precision.inspect_bindings`를 이용해 FP16 입력 6개 및 출력 1개의 실제 메모리 위치, 형태, 크기, 주소 중복과 배치를 첫 실행 전에 확인합니다. `trt_observation.py`는 FE 전용 실험에서 CUDA 그래프 해제의 반환 상태를 확인합니다. `fe_study.py`는 바인딩 증거가 없을 때 통과시키지 않습니다. GPU 모의 시험과 실제 Jetson 실행은 구분합니다.
- 개발용 x86-64에서 위 설치판의 `third_party/jetlink`를 Python 검색 경로에 두고 ONNX Runtime 1.23.2 CPU 환경에서 `python -B -m openpilot.tools.nexo_usb.fe_continuous`를 실행합니다. 원본과 후보는 같은 합성 자극에 각자 이전 프레임의 은닉 상태를 반영합니다. 기존 할당 방식으로 9,001프레임을 연속 비교하며 148회마다 초기화하지 않습니다. 전체 FP16 출력과 부호 있는 0까지 비교합니다. 두 결과를 한 쌍씩 처리하고 숫자 요약과 출력 해시만 남깁니다. CPU 정확도 시험에는 실시간 또는 GPU 합격 판정이 없습니다.
- GitHub ARM64 검사에는 `tools/ci/fe_arm_handoff.py`를 추가합니다. 별도 Python 3.10 환경에서 공식 ARM64 휠과 파일 9개를 확인하고 CPU 자식 프로세스의 대조 결과를 부모에서 재검사합니다. 차량의 시작 조건을 대체하지 않습니다.
- 분리 시험대의 `--paced-9001`은 기존 148개 입력을 반복하는 GPU 시간 시험입니다. 고정 시간 구간과 개별 완료 간격을 구분합니다. `fe_bench.py`가 전체 출력 개수와 오차, 시간 모순을 재확인하고, 대기 화면 포함 쓰기 속도와 차량 화면 쓰기 속도를 분리합니다. 쓰기 관측으로 실물 패널의 동시 작동이나 차량 복귀를 승인하지 않습니다.

### HUD 지연 이력과 빌드 준비 메모리

- 직전 표의 저장소와 세 커밋, NEXO 기준 커밋을 다시 확인했습니다. 당근의 `build.py`는 파서 직전에 `onnx_patch`를 가져오며 FE의 CPU 자식 프로세스에서 이미 검증한 그래프를 전달하는 경로는 NEXO 전용입니다. 기존 Jetlink 구현과 MIT 고지를 유지했습니다. `onnx_inputs.py`는 256개 UINT8 값 검증에 필요한 `ReferenceEvaluator`를 그 검증 시점에만 불러옵니다. 설치판의 임시 링크, 원본과 후보 파일의 SHA-256 확인, 6,656MiB 및 2GiB 보호 조건은 유지합니다.
- x86-64에서 변경 전후 각각 독립 프로세스 5회로 `install_carrot_patch()`와 `checked_parser_input` 진입을 비교했습니다. RSS 중앙값은 57,472→45,368KiB, 익명 RSS는 41,380→31,936KiB였습니다. TensorRT나 GPU를 실행한 수치가 아니며 빌드 전 Jetson 가용량에 합산할 수 없습니다.
- `startup_animation.py`는 GIF의 RGBA 중복 사본과 다음 레이어를 만들 때 남아 있던 직전 레이어를 줄입니다. 세로 반전은 한 번의 전치로 처리합니다. 480×1920 세로 반전 합성 시험에서 원본 GIF의 9개 프레임과 페이드·종료를 포함한 12개 시점의 출력 해시가 같았습니다. 독립 실행 5회씩 최대 RSS 중앙값은 44,680→43,508KiB였습니다. 실물 화면과 장치의 상시 메모리는 확인하지 않았습니다.
- `fe_check.py`의 `--remote-fe` 및 `--remote-profile`은 NEXO의 기존 `hud_pipeline_trace.py`와 `performance_history.py` 기록을 재사용합니다. 관리 API 요청을 추가하지 않습니다. Jetson의 단조 시계로 누적값이 증가한 표본 구간과 쓰기 간격의 종료 시각, 만료 시각을 구분합니다. 48개 이벤트가 순환해도 별도 요약에 남은 마지막 시각은 표시합니다. 이력에는 렌더러 PID와 부팅 식별자가 없고 표본 시각은 추적 파일을 읽은 시각보다 늦을 수 있습니다. 같은 사건, 실제 화면 정지, CPU 원인으로 판정하지 않습니다.
- 구간 시험은 85초 이력에 지연 2회와 만료 1회를 넣고 그 안의 31.14초에는 송신 310회, 지연·만료 증가 0회로 구성했습니다. 합성 시각과 순서는 실제 관측의 누락된 기록을 복원한 결과가 아닙니다.

### HUD 초기화와 임시 엔진 메모리

- 위 표의 당근 원본 `carrot-wip` 커밋 `ebd5b1a5f27e0a3c294f521f0097a3d86e802663`을 다시 대조했습니다. `openpilot/selfdrive/carrot/cluster/cluster_navi_source.py`는 연구 기준 `446ece4d`와 같은 Git 객체 `50d93226acfd8b654253fe2785d20b2adc1080fe`입니다. 같은 디렉터리 상위의 `carrot_navi.py`와 `carrot_navi_cereal.py`는 당근 원본의 `c4b907dc486470396138cc35fc44adab208ef3a7`, `84871fa7b784a22fb955ae46a47ce1b0f668926a`와 차이가 있어 기존 NEXO 구현을 유지했습니다. MIT 고지를 유지하며 외부 코드를 복사하지 않았습니다.
- 실시간 HUD의 IPC 수신에는 7714번 웹 서버가 필요하지 않습니다. 기존 28개 항목과 큐 한도 60을 IPC 모듈에서 공유하고 수신기 실행에 필요한 시점에만 웹 서버를 불러옵니다. 직접 실행, 내장 수신기, 지도 설정 변경 시 재연결을 검사했습니다. x86-64 Python 3.12에서 독립 프로세스 전후 5쌍으로 어댑터 설치, 클러스터 모듈 가져오기, GIF 9장 디코드 후 회수 가능한 힙을 반환했습니다. RSS 중앙값은 70,620→58,660KiB, 익명 메모리는 52,200→42,736KiB였습니다. 이 실험은 `pyray`를 빈 모듈로 대체하여 그래픽 초기화, 실물 패널 및 Jetson 가용 RAM은 측정하지 않았습니다.
- `fe_study.py`와 `fe_bench.py`는 기존 정차 자원 조회 5개 표본에서 익명 페이지 등 8개 항목의 범위와 처음부터 끝까지의 변화를 표시합니다. HUD 파일·공유 PSS를 함께 표시하되 가용량에 더하지 않습니다. 이 경로는 빌드를 시작하지 않습니다.
- `engine_experiments.py`의 빌드 관측과 감독 프로세스 표본이 다를 수 있습니다. 모의 빌드에서 2GiB보다 1KiB 부족한 표본이 다른 시점의 정상값으로 가려지는 오류를 재현했습니다. CPU 준비 4단계의 여유량을 TensorRT 가져오기 전에 검사하고, 파서 직후와 빌드 전후·진행 중의 여유량을 확인합니다. 표본이 불완전하면 승인하지 않습니다. 정리 후 값과 감독 기록도 각각 검사합니다. 6,656MiB 시작 조건, 2GiB 유지 조건과 Offroad 보호는 그대로입니다.
- 당근 `trt/engine.py`의 동기 역직렬화와 NVIDIA/TensorRT `release/10.3`의 `5b990f0a739d8faf962dfe54f4829942633c639c`에서 `python/src/infer/pyCore.cpp`의 연속 버퍼 인자를 확인했습니다. NVIDIA 소스는 Apache-2.0이며 API만 참조했습니다. `trt_observation.py`에서 전용 FE 임시 파일을 읽기 전용으로 매핑하고 SHA-256과 파일 동일성을 검사합니다. 로더 오류 시 복사본으로 재시도하지 않습니다. 운영 캐시와 다른 시험 경로는 변경하지 않았습니다.
- 64MiB 합성 파일을 tmpfs에서 읽고 모의 TensorRT가 모든 바이트를 확인한 5쌍의 중앙값입니다. Python 추적 할당 최고치는 65,553.3→18.6KiB, 역직렬화 호출 중 익명 RSS 증가분은 65,540→0KiB였습니다. 매핑된 65,536KiB는 공유 메모리로 집계되어 전체 RSS 증가분은 65,656→65,680KiB였습니다. 빌드 후의 중복 복사를 줄인 결과이며 빌드 전 가용량이나 TensorRT 빌드 중 최대 메모리가 개선되었다고 판단할 수 없습니다.

### FE 변환기 메모리와 HUD 대기 화면 재사용

기준은 연구 커밋 `f39cb1ed9806c2dd745cd694eb5b1e7d428cf78f`입니다. 당근 원본 `ajouatom/openpilot`의 `carrot-wip` 커밋 `ebd5b1a5f27e0a3c294f521f0097a3d86e802663`을 다시 대조했습니다. 기존 MIT 고지와 설치판 Jetlink를 유지합니다. 외부 소스는 복사하지 않았습니다.

- 당근의 `third_party/jetlink/jetlink/onnx_patch.py` Git 객체는 `9fdd469b27b4dc4595d3cccb79aa817c8c07a156`이며 위 설치 기준의 객체는 `d6afc28fa9cef377e2c5349082a48fa5622f2be3`입니다. 두 빌더 모두 `build_engine`에서 `patch_file`을 가져옵니다. `onnx_inputs.py`와 `engine_experiments.py`는 이 호출 규약을 유지합니다. FE 전용 작업 프로세스에서만 공급자 파일을 다시 검증하고 이미 변환된 후보를 전달하는 동안 임시 어댑터를 사용합니다. 모듈 경로는 성공·실패 시 모두 복구합니다. 원본과 후보 모델, 256개 입력값 검증, CPU 대조와 파서의 파일 동일성 검사는 유지합니다. 실제 후보의 입출력 7개가 모두 FLOAT16임을 확인했으며 다른 자료형은 거부합니다.
- x86-64에서 실제 검증한 60,792,570바이트 후보와 임시 링크를 사용해 준비 단계부터 모의 빌더 호출까지 독립 프로세스 5쌍을 측정했습니다. CPU 재생은 별도로 실행했습니다. 준비 과정 최대 RSS 중앙값은 46,876→32,168KiB, 파싱 직후를 모의한 지점의 RSS는 44,044→29,668KiB였습니다. 실제 TensorRT 파서·전술 탐색·GPU 메모리와 Jetson의 시작 전 가용 RAM은 이 시험에 포함되지 않습니다.
- 당근의 `tools/jetlink/hud.py`(`62ccc25a7e8d8c1182f1cf8cf77f6f6bce48b45b`), `openpilot/selfdrive/carrot/cluster/cluster_h264_pipeline.py`(`6d9271df1df022858980d9128ebb7139d7f13a15`), `cluster_renderer.py`(`12bca89c87d07d492564c00379744ace7579db17`)와 비교했습니다. NEXO의 `hud.py`가 모듈 진입점으로 실행될 때 `hud_encoder.py`가 같은 프로세스에서 다른 모듈 이름으로 대기 화면을 중복 생성했습니다. 두 중립 화면의 캐시를 인코더 모듈 한 곳에서 관리합니다. 과거 좌우 반전 설정을 다시 선택하면 화면을 다시 만듭니다. 차량 픽셀은 저장하지 않습니다.
- 480×1920 세로 모의 캡처 5쌍에서 첫 대기 화면 RSS 중앙값은 27,552→23,716KiB, 반전 설정 변경 후 연결 끊김 화면까지는 41,968→27,376KiB였습니다. 네 가지 화면의 픽셀 해시가 동일했습니다. 실제 패널 동작과 지속적인 메모리 절감량은 미검증입니다.

### 별도 시험의 출력 판정과 시계 보정

- `prepare_engine.py`의 별도 FE 실험도 실행 수락 전과 작업 시작 직전 가용량 6,656MiB를 확인합니다. 시작 직전 Offroad·설치 상태를 재확인하고 기존 `fe_study.verdict`로 CPU·GPU 출력 지문 4개와 메모리·바인딩 증거를 검사합니다. `fe_gelu.py`는 출력 지문 누락·불일치를 거부합니다. 9,001회 시간 시험에서 첫 입력 생성도 첫 50ms에 포함하며 호출 후 시계 역행을 거부합니다. 오류 주입 18건과 정상 대조군 6건에서 수정 전 18건 실패, 수정 후 24건 통과를 확인했습니다.
- NEXO `66a7c9a4`의 `hud_pipeline_trace.py`와 `performance_history.py`를 대조했습니다. 기존 `fe_check.py`의 단조 시계 대조에서 벽시계 보정 전 기록이 섞여 있으면 보정 후 기록까지 누락됐습니다. 보정 경계와 같은 세대의 이벤트를 확인할 때만 이후 구간을 사용합니다. 보정이 두 조회 사이에서 발생하면 대조를 보류합니다. 보정 뒤의 합성 만료 사건을 +400초, −400초, +30.0001초 보정에서 각각 확인했습니다. 제공된 31.14초 송신 구간과 별도 85초 이력의 사건 관계 및 실물 화면 정지는 미확인입니다.

### HUD 첫 신호 대기와 빌드 진단 메모리

기준은 연구 커밋 `8653f2ce31d18e2f8913e99c22634159bb269743`와 NEXO `66a7c9a44e95dd169ec12a7fa28aef5b5fb1e6aa`입니다.
당근 원본 `ajouatom/openpilot`의 `carrot-wip` 커밋 `ebd5b1a5f27e0a3c294f521f0097a3d86e802663`에서
`third_party/jetlink/jetlink/server/backends/trt/build.py`의 파서, 힙 정리, 직렬화 경로를 다시 확인했습니다.
Git blob은 `40a4efca5f87ea72b705d0a26e5b41b04e43e42a`입니다. 설치판 Jetlink와 MIT 고지, 빌더 설정을 유지하며 외부 코드를 추가하지 않았습니다.

- FE HUD에서만 시작 GIF 디코드를 첫 유효 세션의 부팅 권한과 안전 조건 확인 뒤로 미룹니다. 첫 프레임은 그대로 전달합니다.
  신호 대기, 같은 부팅의 중복 실행, 안전 조건 미충족 시 553×309 RGBA 9장의 디코드를 요청하지 않습니다.
  픽셀 합계 6,151,572바이트는 상시 가용 RAM의 증가량이나 실측 RSS가 아닙니다.
- TensorRT 진단은 경고와 최근 로그의 같은 항목을 공유하고, 한 줄씩 분류하고, 임시 파일에 JSON을 순차 기록합니다.
  전체 진단 파일과 원자 교체는 유지합니다. 빌드 완료 후 실험 결과 수집기는 여전히 진단 파일을 읽습니다.
  빌드 전 6,656MiB와 시험 중 2GiB 조건에 이 예상 절감량을 더하지 않습니다.
- 설치판에 추가 요청 없이 기존 Jetson 성능 이력에서 현재 RAM 미달이 시작된 인접 표본을 표시합니다.
  누락되거나 10초를 넘는 구간은 연결하지 않습니다. 쓰기 완료 시각과 전체·차량 카운터가 모순되면 속도 표시를 보류합니다.
  12월 27일의 31.14초 송신 기록과 별도 85초 이력에서 사건 순서, CPU 원인, 실제 화면 정지는 확인되지 않았습니다.
- 단독 검사기는 압축 응답을 받은 뒤 CPU·GPU의 고정 8개, 순환 140개, GPU의 원시·반복 대조 148개씩과 GPU 50ms 기준을 다시 확인합니다.
  기존 9,001회 검사와 출력 개수 검사를 공유합니다. 개발용 JS 모의 비교에서 오류 문구 조합 512개가 일치했고,
  잘못된 합성 결과 74건을 거부했습니다. 실제 TensorRT 빌드 및 차량 추론은 미검증입니다.

## FE 부팅 메모리와 임시 엔진 출력 검증

연구 기준은 `b57cbc173c4d436bcea48d94903297bb7cd653ef`, 운영 기준은 `66a7c9a44e95dd169ec12a7fa28aef5b5fb1e6aa`입니다.
`ajouatom/openpilot`의 `carrot-wip` 커밋 `ebd5b1a5f27e0a3c294f521f0097a3d86e802663`에서 다음 Git blob을 읽기 전용으로 대조했습니다.

- `third_party/jetlink/jetlink/server/backends/trt/build.py`는 `40a4efca5f87ea72b705d0a26e5b41b04e43e42a`입니다.
- 같은 경로의 `engine.py`는 `c27eb452da78be4a7fb989450c46b87d9e241f65`입니다.
- `tools/jetlink/hud.py`는 `62ccc25a7e8d8c1182f1cf8cf77f6f6bce48b45b`입니다.

기존 MIT 고지와 설치판 빌더 지문을 유지합니다. 당근의 동기화된 호스트 반환 방식과 기존 FE 바인딩 검사를 재사용합니다.
모델과 DM, 제어, HUD 전송, 업데이트 정책을 변경하지 않습니다. 장치에 새 코드나 엔진을 설치하지 않았습니다.

### 메모리 증거

기존 설치판에서 `--remote-fe`는 같은 Jetson 시계에서 RAM 기준을 벗어난 인접 표본의 CPU, GPU, 실행 대기, HUD 기록 경과를 읽습니다.
33.203~38.199초에 6,877.7→6,572.8MiB로 감소한 사용자 기록은 전후 부하값이 없는 요약입니다.
이후 13개 표본도 기준 미달입니다. APT 후보가 없으며 렌더러 PSS 증가 0.5MiB만으로는 급감 원인을 특정할 수 없습니다.
이력은 최대 48개로 순환하므로 이미 빠진 구간은 복원하지 않습니다.

연구용 HUD와 관리 모듈에는 초기화·한글 글꼴 로드 전후의 RSS, 누적 최대 RSS와 시스템 가용량을 넣었습니다.
기존 5초 기록에 이미 읽은 렌더러 메모리만 선별합니다. PID가 다르거나 자료가 없으면 차이를 계산하지 않습니다.
단독 검사기 실행만으로 기존 설치판에 이 항목들이 생기지는 않습니다.

- x86-64에서 기존 GIF와 합성 RGBA 화면으로 5쌍을 비교했습니다. 정상 재생 후 디코더 스레드에서 한 번 힙을 반환하면
  종료 RSS 중앙값은 44,188→34,516KiB입니다. 25프레임 픽셀 해시가 일치했습니다.
- 소프트웨어 GL에서 한글 글꼴 11,940개 코드 포인트의 여백 변경을 시험했습니다. 4→2에서 텍스처가 64→32MiB로 줄었으나
  6개 글리프가 달라졌습니다. 여백 3도 화면 픽셀이 달라 기존 글꼴 설정을 유지합니다.
- 원본 60,792,584바이트의 SHA-256을 유지하면서 해시 계산의 Python 추가 할당 정점 중앙값은 2,102,152→133,041바이트입니다.
  합성 TensorRT 진단 한 줄 3,145,731바이트의 기록은 5,242,986→131,967바이트, 2,200행 JSON의 결과 수집은
  9,542,736→71,009바이트입니다. 모두 같은 입력을 사용한 5쌍의 tracemalloc 측정입니다.
  최초·최종 진단이 누락되거나 마지막 파일이 바뀌면 FE 결과를 승인하지 않습니다.
- 고정 입력의 정수 난수 순서를 유지하고 GPU 대조 과정에서 ONNX를 다시 불러오지 않습니다.
  실제 FE 형태와 모의 출력으로 148프레임을 각 3회 호출한 5쌍의 CPU 최대 RSS 중앙값이 56,864→39,508KiB였습니다.
  위 수치는 서로 더할 수 없으며 Jetson에서 빌드 전 6,656MiB를 확보했다는 증거가 아닙니다.

### 독립 대조

초기·원시·반복 실행 각각에 미기록, 마지막 원소 누락, 은닉 원소 누락, 다른 버퍼 반환을 주입했습니다.
기존 검증이 놓친 12건을 거부했습니다. 동기화 전에 호스트 출력을 NaN으로 초기화해 불완전한 전송을 검출합니다.
준비 실행과 시간 측정, 최종 출력, 선택적인 9,001회 재생에도 미기록 검사를 적용합니다.
실제 GPU 내부 연산이나 장치 버퍼 갱신 자체를 이 방법만으로 증명할 수 없습니다.

x86-64 ORT 1.23.2에서 원본과 FE 후보의 고정 8개·독립 순환 140개 합성 입력은 총 381,248개 출력 비트 차이 0개였습니다.
동일 버전 내에서 비교하며 다른 버전의 결과 해시를 기준으로 섞지 않습니다. 148회 모두 50ms 이상이었습니다.
Offroad, 6,656MiB 시작 조건, 2GiB 하한과 시간·정확도 기준을 유지합니다. 실제 Jetson TensorRT와 GPU 추론, 물리 HUD,
USB Bulk, 차량 입력 및 주행 적용은 미검증입니다.

### 부팅 화면을 HUD에 넘긴 뒤의 메모리

당근 원본 `ajouatom/openpilot`의 `carrot-wip` 커밋 `ac1dc247adc107c1efdb34546d49b1cae0bd0584`과
고정 공급본 `ajouatom/carrot-jetson`의 `main` 커밋 `d0dc96fa32410403dfb2fefff3e2909c11ec109b`에서
`tools/jetlink/boot_display.py`를 대조했습니다. 두 파일 모두 MIT 라이선스입니다. 펌웨어 안내 행은 다르지만
두 버전의 `main()` 모두 USB를 닫고 기다리는 동안 마지막 가로 이미지 참조를 유지합니다.
공급본을 유지하고 DATA의 `openpilot/tools/jetson/boot_display.py`에서만 일회용 가로 이미지를 변환 직후 닫습니다.
패널 잠금을 해제한 뒤 HUD 요청이 남아 있으면 기존 glibc 힙 반환 함수를 한 번 호출합니다.
패키지 조회 모듈은 `host_fingerprint()`에서만 불러옵니다.

개발 환경은 Linux x86-64, glibc 2.41, Python 3.12.14, Pillow 13.0.0입니다. 고정 공급본의 루프와 한글 글꼴,
1920×462 RGB, JPEG 품질 82를 사용했습니다. 상태 입력과 패널·잠금·대기는 모의 처리했습니다.
기준 커밋 `500cd7e2` 대비 두 미러 모드에서 1·3·6·15장 각 1회와 10장 3회씩 독립 프로세스로 비교했습니다.
총 110쌍의 JPEG 해시가 일치했습니다. 10장 후 인계 직후 익명 PSS 중앙값은 모드 0에서 22,372→12,600KiB,
모드 1에서 19,824→12,592KiB였습니다. 프로세스 최대 RSS 중앙값은 각각 35,884→32,420KiB, 33,092→32,256KiB였습니다.
Jetson의 가용 RAM 증가량과 TensorRT 빌드 절감량은 미측정입니다. 장치의 정차 표본 5개는 모두
6,656MiB보다 118.8~122.6MiB 부족했습니다. 별도 ORT 파일 9개의 지문 일치는 모듈 실행이나 GPU 검증을 의미하지 않습니다.

### 한글 글꼴 메모리와 FE 장치 출력 검증

연구 기준은 `44b7476162d59b6b5c91def1f2d75dee5898704e`입니다. 위의 당근 원본 `ac1dc247` 및
고정 공급본 `d0dc96fa`의 MIT 소스를 읽기 전용으로 비교했습니다. 두 버전의 `tools/jetlink/requirements-jetson.txt`는
raylib 5.5.0.4를 지정합니다. 당근의 `openpilot/selfdrive/carrot/cluster/cluster_renderer.py`에서 쓰는
한글 로더와 32px 글꼴, 여백, 코드 포인트, CPU 글리프, 필터를 유지합니다. 같은 디렉터리의
`cluster_gles_readback.py`에서 사용하는 픽셀 전송 상태 검사를 참고했습니다. AGNOS와 공용 렌더러에는 적용하지 않습니다.

Jetson 전용 `hud.py`와 `hud_font.py`는 첫 화면을 그리기 전 데스크톱 OpenGL 4.5 이상에서만
8192×4096 RG8 글꼴 텍스처의 회색값이 모두 255인지 검사합니다. 투명도만 128행씩 R8에 옮기고
RGB는 흰색, 알파는 R8 값으로 읽도록 지정합니다. 채널 매핑과 모든 투명도 바이트를 다시 확인한 뒤 교체합니다.
지원하지 않는 환경, 다른 픽셀 전송 상태, 검증 실패 시 원본을 유지합니다. 교체 중 잠시 두 텍스처가 공존합니다.
운영판에 이 변경이 없으면 검사기만 실행해도 변환 여부가 표시되지 않습니다.

Linux x86-64, Mesa 25.0.7 소프트웨어 GL 4.5, raylib 5.5.0.4에서 실제 FE 글꼴 로더로 독립 프로세스 5쌍을 비교했습니다.
11,940개 글리프의 정보·이미지와 32px 및 23.5px 전체 문자 화면 38장, CPU·GL 외곽선 화면 18장이 모두 일치했습니다.
로드 및 힙 반환 후 익명 PSS 중앙값은 168,224→135,488KiB, 최대 RSS 중앙값은 295,804→295,652KiB였습니다.
일회성 변환 시간 중앙값은 84.281ms입니다. GL 3.3, 픽셀 전송 설정 변경, 마지막 회색값 불일치에서 원본을 유지했습니다.
Jetson 실제 가용량, 초기화 지연 및 물리 HUD는 미검증입니다. 이 결과를 장치 가용 RAM에 합산하지 않습니다.

아래는 `third_party/jetlink/jetlink/server/backends/trt/`에서 비교한 원본과 고정 공급본의 Git blob입니다.

| 파일 | carrot-wip | carrot-jetson |
|---|---|---|
| build.py | `40a4efca5f87ea72b705d0a26e5b41b04e43e42a` | `94bdb94b1a5d01ba2d3076618d15049d5f6c44ef` |
| engine.py | `c27eb452da78be4a7fb989450c46b87d9e241f65` | `1734bca964c72ba70cd6e4a7f839cd893baca106` |
| cudart.py | `a65152a7448e4d2d0ef4fc401e887a915e70efc8` | `e415fd4167a4caa5e3b94d1154cc4b9509f91840` |

`engine_experiments.py`는 당근 Parallax 빌더의 파싱 후 캐시 반환 지침을 FE 임시 내보내기 파일에만 적용합니다.
검사한 파일 기술자를 유지하고 하드 링크 수가 2→1로 변한 뒤 반환을 요청합니다. 운영 모델은 대상에서 제외합니다.
OS의 요청 수락은 회수량이나 시작 조건의 증거가 아닙니다.
`fe_gelu.py`는 Jetlink의 동일 스트림 비동기 복사로 실행 전 FP16 출력 5,152바이트를 장치에도 NaN으로 설정합니다.
모의 장치의 전체·마지막·숨은 상태 미갱신을 첫 비교·그래프 없는 실행·반복 실행에 주입한 9건을 모두 거부했습니다.
실제 TensorRT 빌드, GPU 성능 및 실차 출력 일치는 미검증입니다. 6,656MiB, 2GiB, Offroad, 50ms와 비트 일치 조건은 유지합니다.

### 부팅 시 가용량 감소와 첫 화면 전환, 임시 엔진의 첫 출력

연구 기준은 `697507b7f1f944d236108c247a686e5aa2ecc166`입니다. 위의 당근 원본 `ac1dc247` 및
고정 공급본 `d0dc96fa`의 MIT 코드를 읽기 전용으로 다시 대조했습니다. 원본의 `tools/jetlink/host_performance.py`에서
프로세스 시작 틱을 확인하는 방법을 참고했습니다. `tools/jetlink/hud.py`의 초당 10회, 인코더 스레드 1개와
`openpilot/selfdrive/carrot/cluster/`의 `cluster_renderer.py` 글꼴 배치, `cluster_h264_pipeline.py`의
전송 순서와 GOP 1을 유지합니다. 위 표의 Jetlink 엔진을 교체하지 않고 임시 시험에서만 출력을 검사합니다.

사용자 표본에서 Jetson 부팅 후 31.242~36.243초에 가용량이 6,872.9→6,576.6MiB로 감소했습니다.
그 뒤 33.4초간 렌더러 PSS는 217.7MiB로 일정했습니다. 해당 감소 구간의 서비스별 증가량은 알 수 없습니다.
`hud_memory.py`, `fe_study.py`와 `fe_bench.py`의 정차 자원 검사는 현재 실행 중인 HUD 관리·렌더러·인코더의
시작 범위를 같은 부팅의 첫 90초 이력에 남은 첫 6,656MiB 미달 구간과 비교합니다.
시계 오차나 절전 누적 시간이 크면 시작 범위를 생략합니다. 구간이 겹쳐도 할당 원인으로 판정하지 않습니다.

연구판의 `performance_history.py`는 렌더러 PID가 없을 때도 5초마다 HUD·부팅 화면·Xorg·Jetlink의 메모리와
시스템 익명 페이지를 구분해 기록합니다. `hud.py`와 `hud_pipeline_trace.py`는 렌더러 초기화 전후를 남깁니다.
`fe_check.py`는 제공된 항목만 표시합니다. 검사기만 갱신하면 기존 설치판에 없는 자료는 수집되지 않습니다.
`manage.py`에서 글꼴 처리 시간(ms)이 CPU 표본 간격(초)을 덮어쓰던 문제도 수정했습니다.
0.25초 간격의 합성 입력에서 글꼴 시간이 없거나 84.281ms, 0.1ms일 때 각각 예외·누락·25%였고 수정 후 세 경우 모두 10%였습니다.

`hud_font.py`는 모든 글리프와 여백, 버릴 영역의 투명도를 검사하고 모서리 타일과 반복 경계를 보존합니다.
검증 후 R8 텍스처를 8,192×4,096에서 8,192×2,048로 줄입니다. Linux x86-64 소프트웨어 GL 4.5에서
기존 연구판과 5쌍 비교 시 로드 후 익명 PSS 중앙값은 135,536→119,268KiB, 최대 RSS는 295,740→295,888KiB였습니다.
글리프 11,940개와 글꼴 화면 56장, HUD 장면 24장이 일치했습니다. 이 차이를 Jetson 가용량에 합산하지 않습니다.

`hud_encoder.py`는 같은 크기와 방향의 중립 화면을 이미 대기열에 넣었을 때만 첫 차량 화면 앞의 중복 인코딩을 피합니다.
연결 중단 경고와 낡은 차량 프레임은 재사용하지 않습니다. x86-64 한 코어에서 FFmpeg로 대기 4장과 차량 1장을
20쌍 비교했습니다. 모의 전송까지의 마지막 두 프레임 간격 중앙값은 110.81→98.60ms, 150ms 초과는 2→0회였습니다.
코어를 고정하지 않은 별도 실험에서는 수정 후에도 170.58ms가 나왔습니다. 실기 기록의 36.8926초 만료와
93.8542~94.0165초 쓰기 간격은 시점이 다릅니다. 지연 시 해당 프레임의 생성·인코딩·전송 구간을 따로 남깁니다.

`engine_experiments.py`, `fe_gelu.py`와 `fe_study.py`는 임시 엔진의 첫 일반 실행과 선택적 첫 그래프 실행도
모든 출력을 초기화하고 검사합니다. 모의 장치의 결함 10건이 모두 다음 단계로 넘어가던 문제를 재현해 10건 모두 차단했습니다.
FE 원본과 CPU로 실행한 후보를 ORT 1.23.2 및 모의 CUDA 경로에서 고정 8개·순환 140개 합성 입력으로 비교했습니다.
381,248개 출력의 비트 차이는 0개였지만 148회 전부 50ms 이상이어서 실패로 판정하고 임시 결과를 폐기했습니다.
실제 Jetson 가용량, TensorRT 빌드, GPU 출력 일치, 물리 HUD는 미검증입니다. Offroad와 2GiB 유지 조건도 그대로입니다.
