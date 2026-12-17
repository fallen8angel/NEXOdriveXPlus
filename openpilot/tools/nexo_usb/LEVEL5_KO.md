# 넥쏘 FE 기본 모델 TensorRT 수준 5 검증

## 기존 Orin 기록에서 확인한 범위

콤마4 기준 NEXO `fd2873d0bdb041bd065f44b80d7f1580f403596d`와 별도 수집 도구 `ff036c8aa44af1ca28b31acb87c2589996869665`를 사용했습니다. 대상은 기본 driving_supercombo.onnx SHA256 `f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5`입니다. N16은 별도 연구입니다.

TensorRT 10.3.0, Orin-sm87에서 기본 FP16의 전체 SHA가 일치합니다. 수준 3 실패 기록의 같은 줄에서 Conv와 GELU 구현 선택 실패 및 해당 로그의 코드 10을 확인했습니다. 기록은 일부 잘렸습니다. 메모리 할당 오류와 워크스페이스 경고는 수집 범위에서 발견되지 않았습니다. 7개 실험 묶음의 18개 시험 중 11개는 GPU 합성 실행에 성공했고 7개는 빌드에서 중단됐습니다.

| 0번 묶음에서 비교한 경로 | 빌드 결과 및 합성 실행 |
|---|---|
| 기본 FP16, 강한 타입 지정, 절반 워크스페이스 | Conv/GELU 구현 선택 실패 |
| 해당 Conv, GELU 각각 | 각 20회 성공 |
| 해당 Conv와 GELU 결합 | 구현 선택 실패 |
| 기본 모델의 FP16 플래그 해제 | 20회 성공 |
| 기본 모델의 최적화 수준 5 | 20회 성공 |

0번에서 수준 3과 5의 워크스페이스는 2,510,951,219바이트로 같았습니다. 기존 engine_experiments.export_trials가 기본 시험과 같은 models/native_fp16.onnx 및 FP16 플래그를 사용합니다. 비교한 설정과 로그로는 TensorRT가 개별 구현을 배제한 내부 사유까지 확인할 수 없습니다. 수준 5를 먼저 검증하고 다른 경로로 자동 재시도하지 않습니다.

## 실행 조건과 범위

차량과 물리적으로 분리한 독립 시험대에서만 사용하십시오. 콤마4와 Jetson 간 USB NCM은 연결해 두고, 시동 OFF, 실제 Offroad, 외장 추론 비활성, 다른 연구 미실행을 확인합니다. 기존 HUD 전용 설정, 쓰기 보호된 DATA 구성, 사전에 신뢰한 양방향 SSH, 설치된 보호 런타임과 로컬 실험 원본이 필요합니다. 직접 생성하고 보존한 신뢰할 수 있는 시험 기록만 사용합니다. 로컬 기록과의 해시 일치는 외부에서 받은 엔진의 진위를 증명하지 않습니다.

```sh
python3 -B -m openpilot.tools.nexo_usb.level5 --parked-no-research --disconnected-bench
```

### 역방향 SSH 확인

기존 `b738ecc1`에서 관측된 `SSH_NO_IDENTITY`는 Jetson에서 콤마4에 접속할 때 인증이 거절되고 기본 키와 SSH 에이전트를 확인하지 못했다는 뜻입니다. 당시 수준 5 검증기는 기존 시험용 키 경로를 누락했습니다. 이 결과만으로 전용 키의 유무나 GPU의 성능을 판정할 수 없습니다.

수정본은 NEXO `fd2873d0`의 `nexo_n16_display_bench.py`에서 사용하는 Jetson 내부 경로 `/opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519`를 `ssh_preflight.probe`에 지정합니다. 최초 확인, 주기적 확인, 종료 확인 모두 같은 키를 지정하고 최초 확인에서 검증한 포트를 재사용합니다. 기존 호스트 키 검증과 Offroad 및 외장 추론 비활성 조건을 유지합니다. 별도 키를 만들거나 전송하지 않으며 SSH 진단 파일을 저장하지 않습니다.

| 중단 메시지 | 확인할 사항 |
|---|---|
| `missing or linked bench identity` | Jetson 실행 계정에서 지정한 경로가 일반 파일인지, 경로에 심볼릭 링크가 있는지 확인합니다. |
| `SSH_KEY_UNREADABLE` | 기존 시험용 키의 읽기 권한과 그룹 및 기타 사용자 접근 권한을 확인합니다. |
| `SSH_AUTH_DENIED` | 콤마4에 기존 시험용 공개키가 승인되어 있는지 확인합니다. |
| `Offroad or AI state denied` | 인증 후 콤마4의 Offroad 및 외장 추론 비활성 조건을 확인합니다. |

검증을 위해 보호 설정을 해제하거나 개인키를 공유하지 마십시오. 결과를 전달할 때는 출력된 JSON만 사용하십시오.

### CPU 기준값과 ONNX Runtime

`831686e5`의 실기 로그에서 역방향 SSH 확인, 보관된 엔진과 입력 그래프의 해시 검사, 장치 ABI 확인을 통과했습니다. 이후 `cpu_reference`에서 기본 Python 경로에 `onnxruntime`이 없어 중단됐습니다. 이 시점에는 GPU 엔진을 불러오지 않았습니다. 이 오류만으로 검증용 캐시에도 패키지가 없다고 판단할 수 없습니다.

수정본은 감독 중인 별도 프로세스에서 기존 `load_cpu_ort`를 호출합니다. 기본 환경에 패키지가 없으면 아래 두 경로를 순서대로 확인합니다. 보호된 가상환경의 패키지를 우선하며 세션 준비 후 Python 검색 경로를 복원합니다. 패키지를 내려받거나 설치하지 않습니다.

1. `/opt/carrot-jetlink/cache/nexo-n16-cpu-ort`
2. `/opt/carrot-jetlink/cache/nexo-ort-validation-deps`

결과의 `cpu_runtime.cache_entries`는 각 경로에 패키지 진입 파일이 보이는지를 나타냅니다. 실제로 불러온 위치와 버전은 `source`와 `version`에서 확인합니다. `cpu_sessions`는 실행 제공자가 CPUExecutionProvider 하나인 세션의 수입니다. 원본과 입력 변환 모델 모두 이 조건을 만족해야 GPU 엔진을 불러옵니다.

| 중단 단계 | 확인할 사항 |
|---|---|
| `cpu_runtime` | 기존 패키지의 존재 여부, Python과 시스템 아키텍처 호환성, CPU 실행 제공자를 확인합니다. |
| `cpu_reference` | 원본 ONNX 모델의 CPU 세션 생성 여부를 확인합니다. |
| `cpu_adapter` | 입력 변환 그래프의 CPU 세션 생성 여부를 확인합니다. |

### 검증 절차

- 콤마4에서 기존 SSH를 통해 설치된 Jetson 가상환경에 검증 코드만 전달합니다. 카메라와 차량 제어를 사용하지 않으며 5599번 세션에 연결하지 않습니다. 엔진 생성, 설정 변경, 서비스 재시작, 운영 캐시 쓰기, 후보 등록 및 배포를 수행하지 않습니다.
- 기존 공유 잠금이 사용 중이거나 보호 조건을 만족하지 못하면 중단합니다. 기존 감독기의 시작 가용 메모리 6.5GiB와 실행 중 하한 2GiB를 적용합니다. 별도 프로세스에서 최대 480초간 검증합니다. 세션 종료, 설치 변경, Offroad 확인 실패, 메모리 부족 시 해당 검증만 종료합니다. 기존 N16 시험을 중단하거나 임의로 메모리를 회수하지 마십시오.
- 기존 수준 5 시험이 정확히 하나여야 합니다. 원본과 보관된 입력 변환 그래프의 동일성, 엔진 해시, 별도 시험 결과와 상위 기록의 일치, 공급사 코드와 장치 ABI, 입력·출력 규격을 검사합니다. 엔진은 기존 격리 시험 디렉터리에서만 불러옵니다.
- 8가지 합성 입력으로 원본 CPU, 변환 CPU, 기존 GPU 후보의 출력과 일반 실행 및 반복 실행 오차를 비교합니다. 통과한 경우에만 두 독립 PolicyQueues로 난수와 단색 140프레임을 비교합니다. 각 경로에서 자체 hidden_state를 다음 입력에 사용합니다. 2,576개 전체 출력에 기존 검사와 절대 오차 0.005 이하를 모두 요구합니다.
- aborted는 보호 조건 또는 실행 오류로 인한 중단, accuracy_rejected는 오차 기준 미달, synthetic_passed는 이 합성 시험 통과입니다. gpu_ms는 20회 동기화 실행의 시간으로 호스트 입력 복사와 장치 전송이 포함됩니다. USB 프레임 왕복, HUD 동시 부하, 실제 카메라 정확도, 20Hz 또는 주행 승인은 검증하지 않습니다.

## 출처 및 호환성

- 당근 원본과 당근젯슨의 `third_party/jetlink/jetlink/server/backends/ort/worker.py`(blob `a8bc9962bc30f712bab5ddd415204b26c54f517b`)에서 세션의 실제 실행 제공자를 확인하는 방식을 검토했습니다. 넥쏘 FE의 CPU 기준값은 NEXO `fd2873d0bdb041bd065f44b80d7f1580f403596d`의 `nexo_n16_partition_cpu_parity.py`에 있는 의존성 로더와 `model_accuracy.py`의 CPUReference를 그대로 사용합니다. N16 모델과 출력 구간은 사용하지 않습니다.
- 당근 원본과 당근젯슨의 `docs/JETSON-SSH.md`는 동일한 blob `5cbb93ff623b3fe9f5756e53060b324e878ac56d`이며 PC에서 Jetson에 접속하는 절차를 설명합니다. Jetson에서 콤마4의 상태를 확인하는 코드는 엑스플러스의 `openpilot/tools/jetson/nexo_n16_display_bench.py`와 `ssh_preflight.py`를 참고했습니다. 설치된 모듈과 N16 소스는 변경하지 않습니다.
- ajouatom/openpilot carrot-wip `d572736421ec8c156ba3fda195bde73468c9679a`의 third_party/jetlink/jetlink/queues.py와 server/backends/trt/build.py를 확인했습니다. 기존 NEXO 입력 계약에 맞는 PolicyQueues를 유지했습니다.
- ajouatom/carrot-jetson 및 fallen8angel/carrot-jetson main `d0dc96fa32410403dfb2fefff3e2909c11ec109b`의 설치된 Jetlink를 사용합니다. queues.py blob `87095fc02fe557628f18493ac02100295a05e9c2`, spec.py `97e6f48449b34fb8527df20ca5cb4b72f4520221`와 기존 verify_whole_vendor가 검증하는 공급사 파일을 확인합니다. 당근 원본과 해당 고정 버전 모두 빌더 설정에 builder_optimization_level을 전달합니다.
- 기존 NEXO의 engine_candidates, model_accuracy, trt_observation, onnx_inputs, ssh_preflight와 독립 연구 감독 기능을 호출합니다. 기존 MIT 고지는 openpilot/tools/jetson/LICENSE.jetlink에 유지합니다. 공급사 소스와 엔진을 복사하거나 교체하지 않습니다.
