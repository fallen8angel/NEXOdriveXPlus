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

## 수준 5 수치 거부와 추가 비교

실기에서 `9e6eb9cb`는 기존 `nexo-ort-validation-deps`의 ONNX Runtime 1.23.2로 CPU 세션 2개를 열었습니다. 수준 5 엔진 SHA-256은 `041c4bde33e0ab63de6ab957e444c99e4f370bd21f3074dcbf6a2e9d365b4693`입니다. 합성 입력 8종에서 원본 CPU와 입력 변환 CPU의 최대 절대 오차는 0이었고 GPU와 원본 CPU의 차이는 전체 1,820, plan 1,796, lead 216.703125, lead_prob 6.365234375, hidden_state 0.211669921875였습니다. 허용치 0.005를 넘어 140프레임 시험 전에 거부했습니다. 동기화 GPU 실행은 평균 7.365ms, p95 7.534ms였습니다.

0번 사례에서는 일반 실행과 CUDA Graph 실행의 차이, 재실행 간 차이가 각각 0이었습니다. 기존 검사에서 두 경로를 직접 비교한 사례는 0번뿐입니다. TensorRT의 장치 간 엔진 호환성 경고와 ONNX Runtime의 DRM 장치 탐색 경고가 기록됐습니다. 실제 빌드 장치의 동일성이나 오차의 원인은 이 기록만으로 확정할 수 없습니다.

위의 독립 시험대 조건에서만 다음 명령으로 원인을 비교합니다.

```sh
python3 -B -m openpilot.tools.nexo_usb.level5 --parked-no-research --disconnected-bench --compare-precision
```

| 같은 실험 묶음의 엔진 | 입력 그래프와 빌드 조건 |
|---|---|
| `native_tactic_level5` | 기존 실기 엔진과 SHA 일치, 입력 변환 그래프, FP16 플래그 사용, 최적화 수준 5 |
| `native_no_fp16_flag` | 동일한 ONNX 바이트, FP16 플래그 해제, 최적화 수준 3 |
| `fp32_compute` | 기존 FP32 연산 변환과 동일한 그래프, 입출력 형식 유지, FP16 및 TF32 해제 실험, 최적화 수준 3 |

기존 `engine_experiments`의 변환을 메모리에서 재현해 파일 해시를 검증하고 엔진을 하나씩 열고 닫습니다. 시험 기록이 없거나 일치하지 않으면 중단합니다. 입력 해시, GPU 전송 직전 호스트 버퍼 값, 원본 CPU 출력 일치 여부를 검사합니다. 8개 입력마다 일반 실행과 통상 실행 및 반복 실행을 대조합니다. `graph_captured`가 거짓이면 통상 실행도 일반 실행입니다. 엔진 간에는 최적화 수준과 정밀도 설정 등 여러 조건이 달라지므로 단일 플래그의 효과를 단정할 수 없습니다.

- `candidate_cpu_vs_original`은 그래프 변환에 따른 CPU 차이, `gpu_vs_candidate_cpu`는 같은 그래프의 GPU 및 CPU 차이, `gpu_vs_level5`는 수준 5와의 GPU 출력 차이입니다.
- `worst`는 원본 CPU 대비 최대 절대 오차가 발생한 입력 번호, 출력 위치와 세 값을 표시합니다. 번호는 0부터 시작합니다. `above_absolute_limit`은 전체 20,608개 값 중 절대 오차가 0.005를 넘은 개수입니다.
- `precision_measured`는 진단 완료만 뜻합니다. 후보 선택이나 수치 동등성 판정, 순환 검증, 엔진 등록 또는 활성화는 수행하지 않습니다. 기존 수준 5 거부 결과를 유지합니다.

### 로컬 CPU 대조 기록

x86_64, Python 3.12.14, ONNX Runtime 1.23.2에서 실제 원본과 변환 그래프를 사용했습니다. GPU 실행은 CPU로 모의했습니다. 원본과 입력 변환 그래프의 최대 절대 오차는 0이었고 FP32 연산 그래프는 4.0이었습니다. 후자의 2번 사례에서 출력 위치 2026의 값은 원본 4236과 변환본 4232였습니다. 총 420개 값이 0.005를 초과했습니다. 이 결과는 Jetson GPU 측정값과 구분합니다.

`original_cpu.inputs_sha256`은 `347a845e303eddaf69d27f1ee70917d8f92af1c4da2033fdf1e1224bde81a2d3`, `outputs_sha256`은 `a0644d42aa6d36637f221b35df868100115a08a8ae6a72f84476e2ae7e9771f2`였습니다. 0번 사례의 원본 출력 범위는 −19.90625부터 18.03125까지였습니다. 장치 간 입력 해시가 같더라도 CPU 출력 해시가 다르면 수치 차이의 크기와 원인을 별도로 검사해야 합니다.

## 세 엔진 실기 결과와 정책 출력 추적

`c415212b` 실기 기록에서 세 엔진 모두 일반 실행과 CUDA Graph 실행, 반복 실행 간 최대 차이가 8종 전체에서 0이었습니다. 다음 값은 원본 Jetson CPU와 비교한 결과입니다. 건수의 분모는 각 20,608개입니다.

| 보관된 엔진 | 최대 절대 오차 | 0.005 초과 건수 | plan 최대 오차 | hidden_state 최대 오차 |
|---|---:|---:|---:|---:|
| 수준 5 | 1,820 | 19,606 | 1,796 | 0.211670 |
| FP16 플래그 해제 | 1,600 | 19,584 | 1,440 | 0.212524 |
| FP32 연산 변환 | 1,600 | 19,584 | 1,440 | 0.212524 |

세 엔진의 최대 오차는 모두 1번 입력의 2573번 출력에서 발생했습니다. 모델 계약상 이 위치는 desire_state의 마지막 값입니다. 원본 CPU는 −4,124, 수준 5 GPU는 −5,944, 나머지 두 GPU는 −5,724였습니다. FP32 변환 CPU는 −4,448이었고 같은 그래프의 GPU와 최대 1,276 차이가 났습니다. 변환 CPU와 원본 CPU 간 최대 차이는 Jetson에서 500, 로컬 x86_64에서 4였습니다. 두 장치에서 입력 해시는 같았고 Jetson 원본 CPU 출력 해시는 `0f0c91a91d4997254e19e09cf2f94c5b037842c3b6df74c43c703b88412b5240`이었습니다. CPU 기준값에도 장치 간 차이가 있으므로 특정 TensorRT 연산이 원인이라고 확정하지 않습니다.

### 후속 시험

같은 독립 시험대 조건에서 아래 옵션만 사용합니다. 기존 거부 판정과 합성 시험 기준은 유지합니다.

```sh
python3 -B -m openpilot.tools.nexo_usb.level5 --parked-no-research --disconnected-bench --trace-policy
```

수준 5와 FP32 연산용 엔진 두 개만 실기 SHA-256에 고정합니다. 각 엔진에 기존 입력 8종을 사용하고 desire_pulse만 다음과 같이 바꿉니다. 세 조건 모두 카메라와 CAN을 사용하지 않습니다.

- `stress`는 기존 model_accuracy 시험에서 25칸 모두에 같은 요청을 넣은 원본입니다. 기존 8종의 입력 해시가 달라지면 중단합니다.
- `quiet`는 모든 요청이 0인 대조군입니다.
- `edge`는 직전 요청이 없는 상태에서 마지막 네 프레임 동안 같은 요청을 유지합니다. 실제 Jetlink처럼 상승 시점에만 펄스를 생성하고 기존 RingQueue와 sample_desire로 집계합니다. 0번 요청은 무시합니다. 영상 및 과거 특징 등은 기존 합성 시험 값을 그대로 사용하므로 실제 주행 재현은 아닙니다.

엔진별로 세 조건의 영상 출력과 은닉 상태가 같은지 확인합니다. 각 후보의 해시가 확인된 메모리 내 그래프에서 current_hidden_flat 이후 정책 연산만 추출합니다. 나머지 입력은 고정하고 후보 CPU와 GPU가 각각 출력한 512개 은닉 값을 넣어 CPU에서 정책 출력을 다시 계산합니다. 원본과 엔진 파일은 변경하지 않습니다.

| 항목 | 의미 |
|---|---|
| `all_outputs`, `over_limit` | 원본 CPU 대비 전체 최대 절대 오차와 기준 초과 건수 |
| `gpu_vs_own_policy` | 같은 후보 그래프의 CPU와 GPU 정책 출력 차이 |
| `cpu_replay_error` | 후보 CPU 은닉 값으로 재계산한 정책과 후보 CPU 전체 실행의 차이 |
| `hidden_effect` | CPU와 GPU 은닉 값만 바꿨을 때 동일한 CPU 정책 연산에서 발생한 차이 |
| `gpu_replay_error` | GPU 은닉 값으로 CPU에서 재계산한 정책과 전체 GPU 실행의 차이 |
| `case1_index2573` | 세 조건 각각의 1번 입력, 출력 2573번 값과 재계산 결과 |

외부로 나온 은닉 값은 FP16으로 반올림되므로 엔진 내부 값과 다를 수 있습니다. 재계산 오차는 이 반올림과 분리 실행의 영향도 포함합니다. 각 지표는 독립적인 최댓값이므로 더하거나 빼서 기여율을 계산할 수 없습니다. `policy_measured`는 측정 완료만 표시합니다.

로컬 x86_64에서 GPU 역할도 CPU로 실행해 확인했습니다. 1번 입력의 FP32 변환 CPU 출력 2573번은 stress −4,448, quiet −24.25, edge −27.75였습니다. FP32 변환 CPU와 원본 CPU의 전체 최대 오차는 각각 4, 0.0625, 0.0625였습니다. 세 조건 모두 허용치를 넘었습니다. Jetson의 정책 재계산 결과는 별도로 확인해야 합니다.

## 정책 재계산 실측과 영상·정책 분리 시험

연구 커밋 `189b47f4`의 Jetson 실측에서 기존 합성 입력과 원본 CPU 출력, 두 엔진의 해시가 직전 실측과 일치했습니다. 다음 표는 단일 펄스 조건 8종의 최대 절대 오차입니다. 기준은 계속 0.005입니다.

| 엔진 | 영상 | 은닉 상태 | plan | CPU 재계산 대조 | 은닉 상태 교체 영향 | GPU 은닉 상태로 정책 재계산 후 남은 차이 | 전체 기준 초과 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 수준 5 | 216.703125 | 0.211670 | 123.390625 | 0 | 117.390625 | 76.9375 | 19,367 / 20,608 |
| FP32 연산 | 252.5625 | 0.212524 | 123.261719 | 0.03125 | 0.0625 | 53.4375 | 19,356 / 20,608 |

앞의 세 열은 원본 CPU와 비교합니다. 재계산 세 열은 각 후보의 정책 그래프를 사용합니다. 두 엔진의 영상 최대 오차는 요청 이력을 바꿔도 그대로였습니다. FP32 후보에서 자체 CPU와 GPU가 반환한 은닉 상태만 바꿔 계산하면 차이가 작지만 GPU 정책 출력과는 여전히 차이가 큽니다. 원본 CPU와 FP32 후보 CPU의 차이도 따로 확인해야 합니다. TensorRT가 장치 모델 간 엔진 사용에 관한 경고를 남겼으며 원인과의 관계는 미확인입니다.

### 원본 CPU 정책 연산 결합

위 독립 시험대 조건에서만 다음 명령을 사용합니다. 기존 승인 검사와 같은 잠금과 중단 조건을 적용합니다.

```sh
python3 -B -m openpilot.tools.nexo_usb.level5 --parked-no-research --disconnected-bench --check-hybrid
```

- 두 엔진에서 동일한 단일 펄스 입력 8종을 사용합니다. 이 조건의 입력 해시는 `421c8fc58a11deab7db69d942675ae4307ab8fa03ace13982d5ca892b3acb7c3`입니다. 0번 요청은 무시합니다.
- 원본의 입력 형식만 조정한 그래프에서 정책 부분을 메모리로 분리합니다. GPU의 첫 1,576개 출력은 그대로 유지하며 그중 마지막 512개와 기존 입력으로 원본 CPU 정책 출력 1,000개를 계산합니다. 두 경로 모두 원본 CPU의 2,576개 전체 출력과 비교합니다. 운영 경로, 엔진, 모델 파일을 바꾸지 않습니다.
- `gpu_max`, `hybrid_max`와 각각의 `over_limit`은 결합 전후의 최대 오차와 초과 건수입니다. `control`은 원본 CPU의 은닉 상태로 같은 정책 연산을 재계산한 대조 오차입니다. `own_vision`, `own_hidden`만 해당 엔진과 같은 후보 그래프의 CPU 출력을 기준으로 합니다.
- `original_l2`, `candidate_l2`, `gpu_l2`는 입력 순서대로 512개 은닉 값의 L2 노름입니다. 정규화된 벡터의 길이는 보통 1에 가깝습니다. 로컬 x86_64에서 FP32 연산 그래프의 `vision/linear_73` 제곱합은 0번에서 약 35,024, 나머지 7종에서 약 67,411~102,290이었습니다. FP16 최대 유한값은 65,504입니다. 내부 누산 자료형과 실행 순서는 엔진마다 다를 수 있어 이 수치만으로 오버플로를 확정할 수 없습니다.
- 1번 입력의 과거 특징을 0으로 두고 24개 위치의 첫 성분에 하나씩 1을 넣습니다. `cpu_slots`와 `gpu_slots`는 각각 동일한 GPU 은닉 상태를 이용한 원본 CPU 정책과 엔진 전체 실행에서 정책 출력이 달라진 위치입니다. 원본 `GatherND`는 25개 중 끝 9개를 읽으므로 과거 16~23번과 현재 은닉 상태가 해당합니다. 한 성분에 반응하지 않은 원인은 추가 검증이 필요합니다. 이력을 바꿀 때 영상 출력이 변하거나 대조 입력 재실행 결과가 다르면 중단합니다.
- `policy_median_ms`는 CPU 정책 재계산 8회 소요 시간의 중앙값입니다. `cpu_sessions`에는 기존 전체 모델 기준 세션 2개만 집계되며 별도로 정책 세션 1개를 사용합니다. `hybrid_measured`는 측정 완료만 표시합니다. 140프레임 검증, USB 왕복, HUD 동시 운용과 주행 승인은 포함하지 않습니다.

로컬 x86_64 ORT 1.23.2에서 GPU 역할도 CPU로 모의한 결과 두 경로 모두 16~23번에 반응했습니다. FP32 변환 경로의 최대 오차는 결합 전후 모두 0.0625였고 기준 초과 건수는 390개에서 402개로 늘었습니다. 이 결과로 결합 경로를 채택하지 않습니다.

## 출처 및 호환성

- 당근 원본 carrot-wip `562c031a688d388746ce153f3e4f6cffdd7e1886`의 카탈로그, modeld, Jetlink spec, queues 및 TensorRT build와 engine 변경을 대조했습니다. 별도 Parallax 모델의 작업 공간 조정과 로딩 시간 측정은 기본 넥쏘 엔진에 적용하지 않았습니다. 당근깃 사본 carrot-wip `b6299311d637d4d1ebaaa0827bc044640a46c633`과 당근젯슨의 기존 계약도 대조했습니다. 당근의 `onnx_patch.normalize_gather_indices`는 Gather 전용이며 이번 모델의 GatherND는 수정하지 않았습니다. 신규 모드는 엑스플러스 연구 브랜치의 기존 검증기와 CPU 정책 재계산 함수를 재사용합니다.

- 당근 원본 `openpilot/selfdrive/modeld/modeld.py`(blob `a04dfec4a1f59ec3803d96340ce6598ea91243a3`)와 엑스플러스 `openpilot/selfdrive/modeld/jetlink/model.py`(blob `1ac3c44bb4fc2197a532dfce210d87f1c4f03d8b`)의 상승 시점 처리 및 0번 제외 규칙을 대조했습니다. 기존 네이티브 모델 계약과 당근젯슨 큐를 유지합니다. 엑스플러스의 `nexo_n16_cpu_precision.cpu_session`만 재사용하며 N16 실험과 캐시는 수정하지 않습니다.

- 당근 원본의 `third_party/jetlink/jetlink/server/backends/base.py`는 당근젯슨과 동일한 blob `57852c17e9296fbb54f743fbb7b09a5a0e5f524d`입니다. 두 저장소의 TensorRT 실행 코드와 빌더는 버전이 다릅니다. 기존 설치본과 호환되는 당근젯슨의 `trt/engine.py`와 `trt/build.py` 및 엑스플러스의 `trt_observation`을 유지했습니다.

- 당근 원본과 당근젯슨의 `third_party/jetlink/jetlink/server/backends/ort/worker.py`(blob `a8bc9962bc30f712bab5ddd415204b26c54f517b`)에서 세션의 실제 실행 제공자를 확인하는 방식을 검토했습니다. 넥쏘 FE의 CPU 기준값은 NEXO `fd2873d0bdb041bd065f44b80d7f1580f403596d`의 `nexo_n16_partition_cpu_parity.py`에 있는 의존성 로더와 `model_accuracy.py`의 CPUReference를 그대로 사용합니다. N16 모델과 출력 구간은 사용하지 않습니다.
- 당근 원본과 당근젯슨의 `docs/JETSON-SSH.md`는 동일한 blob `5cbb93ff623b3fe9f5756e53060b324e878ac56d`이며 PC에서 Jetson에 접속하는 절차를 설명합니다. Jetson에서 콤마4의 상태를 확인하는 코드는 엑스플러스의 `openpilot/tools/jetson/nexo_n16_display_bench.py`와 `ssh_preflight.py`를 참고했습니다. 설치된 모듈과 N16 소스는 변경하지 않습니다.
- ajouatom/openpilot carrot-wip `d572736421ec8c156ba3fda195bde73468c9679a`의 third_party/jetlink/jetlink/queues.py와 server/backends/trt/build.py를 확인했습니다. 기존 NEXO 입력 계약에 맞는 PolicyQueues를 유지했습니다.
- ajouatom/carrot-jetson 및 fallen8angel/carrot-jetson main `d0dc96fa32410403dfb2fefff3e2909c11ec109b`의 설치된 Jetlink를 사용합니다. queues.py blob `87095fc02fe557628f18493ac02100295a05e9c2`, spec.py `97e6f48449b34fb8527df20ca5cb4b72f4520221`와 기존 verify_whole_vendor가 검증하는 공급사 파일을 확인합니다. 당근 원본과 해당 고정 버전 모두 빌더 설정에 builder_optimization_level을 전달합니다.
- 기존 NEXO의 engine_candidates, model_accuracy, trt_observation, onnx_inputs, ssh_preflight와 독립 연구 감독 기능을 호출합니다. 기존 MIT 고지는 openpilot/tools/jetson/LICENSE.jetlink에 유지합니다. 공급사 소스와 엔진을 복사하거나 교체하지 않습니다.
