# 넥쏘 FE 정차 영상 비교 절차

2019년식 FE의 실제 도로 카메라 입력을 대상으로 하는 수동 연구 도구입니다. 주행 제어, 기존 모델 프로세스, 엔진, DM, 운영 HUD, 서비스 설정을 바꾸지 않습니다. 결과를 차량에 발행하는 경로가 없습니다. 집에서 차량을 분리한 채 사용하는 9,001프레임 Bulk 시험과 검증 범위가 다릅니다.

## 검사 순서

1. 사유지의 안전한 주차 공간에서 P단과 주차 브레이크를 유지합니다. 차량이 완전히 멈춘 상태에서 기존 콤마4 자체 모델을 사용하고 주행 보조를 해제합니다. 카메라 보정이 완료되어 있어야 합니다. 다른 연구 시험과 동시에 실행하지 않습니다.
2. 이미 설정된 USB NCM, 7000번 관리 서버, 양방향 SSH 인증과 Jetson의 보호된 Display Only 구성을 사용합니다. ADB, USB 역할, 캐시, 접근 권한, 서비스 설정을 바꾸지 않습니다.
3. 동일한 검증 커밋의 `parked_shadow.py`와 `level5.py`를 같은 임시 디렉터리에 추출합니다. `PYTHONPATH=/data/openpilot python3 -B "$d/parked_shadow.py" --parked-fe-no-research --allow-offroad-camera-replay-to-jetson`으로 한 번 실행합니다. 두 번째 옵션은 변환된 도로 영상과 자체 모델 출력이 연결된 Jetson으로 전송되는 데 대한 명시적인 동의입니다. 영상에 사람이나 번호판 등이 담길 수 있으므로 촬영과 전송이 허용된 환경에서만 실행합니다.
4. 도로 영상 24개가 메모리에 확보됐다는 안내가 나오면 P단을 유지하고 90초 이내에 시동을 끕니다. 콤마4와 Jetson에 전원을 유지합니다. 차량의 전원 정책이 장치를 끄거나 연결을 끊으면 검사를 중단합니다. 안전 조건을 우회하지 않습니다.
5. Offroad와 새 pandaStates, deviceState 및 managerState로 시동이 꺼지고 기존 modeld가 종료된 상태를 확인한 뒤 설치된 콤마4의 영상 변환과 정책 모델을 별도 프로세스에서 재생합니다. 완료 후 원본 영상 버퍼를 지우고 변환된 24개 입력과 출력만 기존 USB NCM의 SSH로 보냅니다. 전송 크기는 9,684,480바이트입니다. Jetson은 기존 연구 잠금, 보존된 모델과 소스 확인, 역방향 Offroad 감시 및 메모리 제한을 사용합니다. 로컬 영상은 파일로 기록하지 않으며 로그에는 결과 요약만 남깁니다.
6. 종료 시까지 주차 상태를 유지합니다. 준비 조건을 충족하지 못하거나 검사 중 시동을 켜면 중단합니다. 같은 USB 인터페이스와 7000번 리스너를 검사 전후에 비교합니다. 연속 가용성, 실제 HUD 표시 속도, 실시간 Bulk 추론, 장애 시 차량 제어 복귀는 이 검사로 확인할 수 없습니다.

## 결과 해석

세 경로 모두 입력 이력을 초기화하고 좌핸들, 방향 요청 없음, 행동 시간 0을 사용합니다. 각 경로는 자기 출력의 은닉 상태를 다음 입력에 반영합니다. 따라서 운행 중 콤마4가 실제 발행한 결과와 직접 비교하는 검사는 아닙니다.

- `hybrid_vs_cpu`는 Jetson의 혼합 CPU·GPU 실행과 원본 ONNX CPU 실행을 비교합니다.
- `comma_vs_cpu`와 `comma_vs_hybrid`는 콤마4의 자체 재생 출력과 두 Jetson 경로를 비교합니다. FP16 기준값은 FP32로 정확히 확장합니다.
- `different_frames`와 `different_values`는 부호가 다른 0도 구별합니다. `over_limit`은 절대오차 0.005 초과 개수입니다. 세 비교의 모든 출력이 비트 단위로 일치해야 `parked_replay_exact`입니다. 불일치는 `accuracy_rejected`, 검증 불완전 또는 안전 조건 이탈은 `aborted`로 종료합니다.
- 콤마4와 원본 CPU가 다를 때만 CPU에 콤마4의 이전 은닉 상태를 넣어 다시 계산합니다. `diagnostic_cpu_with_comma_history`는 그 결과와 콤마4 출력의 차이입니다. `tiny_to_zero`는 기준의 0이 아닌 FP16 비정규화 값이 비교 대상에서 0인 개수입니다. 이 추가 비교는 합격 판정에 쓰지 않습니다.

## 개발 환경 근거

x86 CPU에서 예제 사진을 이동하고 두 변환 행렬을 적용한 합성 NV12 24프레임으로 입력 이력을 대조했습니다. 원본 ONNX는 `f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5`입니다. tinygrad CPU LLVM의 출력 형 변환을 거친 경우 원본 ORT CPU와 비교해 61,824개 중 707개가 달랐습니다. 은닉 상태 12개, 절대오차 0.005 초과 2개, 최대 0.03125였습니다. 동일한 이전 은닉 상태로 재검사한 차이 430개는 모두 작은 값이 0이 된 경우였습니다. 대조 실험으로 CPU 기준 출력을 NumPy에서 먼저 FP32로 변환하면 61,824개가 일치했습니다. 설치된 정책 모델의 연산은 그대로 유지합니다. 이 결과를 콤마4 QCOM이나 Jetson의 측정값으로 해석할 수 없습니다.

## 원본과 호환성

- 기준은 NEXO `9f1809099a94a9180d3d528c0c930e087419a75d`입니다. 기존 `hud_update_safety.py`, `modeld_local.py`의 입력 규약, `compile_modeld.py`, `probe.py`와 `level5.py`의 검증 경로를 사용합니다.
- ajouatom/openpilot carrot-wip `bb2e1232bf0f269e011c7345560e737063df04a2`와 countpia-a/openpilot carrot-wip `154fecc830f6163c1343aeb46eb3f054b98711c9`에서 `openpilot/selfdrive/modeld/jetlink/model.py`의 blob은 `3eb35719b66c4a11f47822b12746f689eca42e8d`, `third_party/jetlink/jetlink/transport/ffs.py`는 `213f9cc7a6ea5d5f9ef836d0df6bf8029a168349`입니다. 정상 연결 시 모델 반환 경로에 합류하는 동작을 피하기 위해 독립 실행합니다.
- ajouatom/carrot-jetson main `d0dc96fa32410403dfb2fefff3e2909c11ec109b`의 `third_party/jetlink/jetlink/queues.py`는 기존 검증 대상 `87095fc02fe557628f18493ac02100295a05e9c2`와 일치합니다. 당근깃 최신본의 모델 내부 상태 관리 확장은 이식하지 않고 기존 PolicyQueues의 초기화와 프레임별 입력 규약을 재사용합니다. 당근깃 `third_party/jetlink/LICENSE`와 기존 `openpilot/tools/jetson/LICENSE.jetlink`는 MIT 고지 `2186c1120213f8760cf2eab22e113f70eea44c16`으로 동일합니다. 신규 외부 소스 복사는 없습니다.
