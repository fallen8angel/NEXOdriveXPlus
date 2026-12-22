# 넥쏘 FE 1.0 소스 호환성 검사

1.0 호출 방식과 메시지를 넥쏘 FE의 기존 모델에 맞추는 독립 연구입니다.
`openpilot/tools/nexo_upgrade`에서만 동작하며 운영 modeld와 manager는 이 코드를 불러오지 않습니다.
AI 연구 브랜치, 운영 버전, 모델, DM, 안전 로직, HUD, 7000 서버, 부팅 이미지와 업데이트 경로는 변경하지 않습니다.

## 비교 기준

전체 커밋 SHA는 [refs.json](../openpilot/tools/nexo_upgrade/refs.json)에 고정했습니다.
당근 원본을 먼저 확인하고, 원본이 아직 0.11.1이라서 1.0 계열의 차이는 보조 저장소에서 확인했습니다.

| 저장소와 브랜치 | 확인한 커밋 | COMMA_VERSION | 콤마4의 AGNOS 기본값 |
|---|---|---|---|
| fallen8angel/NEXOdriveXPlus NEXO | 9f180909 | 0.11.1 | 18.4 |
| ajouatom/openpilot carrot-wip | e08ab3c5 | 0.11.1 | 20.8-carrot-bt1 |
| fallen8angel/openpilot_Carrot carrot-wip | dc3d6bb9 | 0.11.1 | 20.8-carrot-bt1 |
| fallen8angel/carrot-jetson main | d0dc96fa | 0.11.1 | Jetson 서버만 비교 |
| fallen8angel/sunnypilot master | fa0c401a | 1.0 | 20.8-sunnypilot.1 |
| fallen8angel/openpilot master의 1.0 출시본 | 5df3948e | 1.0 | 20.8 |
| fallen8angel/openpilot master | 91a66769 | 1.0.1 | 20.8 |
| countpia-a/openpilot carrot-wip | 154fecc8 | 0.11.1 | 20.8-carrot-bt1 |

ajouatom/carrot-jetson main도 d0dc96fa였습니다. AGNOS 값은 launch_env.sh의 기본값입니다.
기기 설치 버전은 측정하지 않았습니다. 기본값을 바꾸면 부팅과 복구에 영향을 줄 수 있어 그대로 둡니다.

## 전체 교체를 막는 차이

1. openpilot/cereal/log.capnp에서 Event의 modelV2 @75, drivingModelData @128, cameraOdometry @63은
   이름과 타입이 유지됩니다. 하위 필드와 직렬화 전체의 동등성은 별도 검증이 필요합니다.
   @107은 넥쏘와 당근의 carrotMan, 콤마의 customReserved0, 써니의 selfdriveStateSP가 각각 사용합니다.
   @108과 @109는 넥쏘의 carrotNavi와 carrotNaviMedia가 콤마의 예약 필드 및 써니의 모델 관리·종방향 계획과 충돌합니다.
   @152와 @153은 넥쏘와 당근의 youtubeRoadEncodeData·youtubeRoadEncodeIdx가 1.0 계열의 chestnutState·chestnutGpuState와 충돌합니다.
   ModelDataV2 @27은 현재 넥쏘에서 비어 있으나 당근의 parallaxHead(Text)와 1.0의 big(Bool)이 충돌합니다.
   넥쏘의 ModelDataV2.Action.desiredVelocity @3도 콤마와 써니의 1.0 계열에 없습니다.
   넥쏘의 modeld_local.py가 계산한 값을 fill_model_msg.py가 두 메시지로 전달합니다.
   controls/lib/longitudinal_planner.py는 modelV2의 값을 속도 계획에 쓰고 car/cruise.py는 drivingModelData의 값을 읽습니다.
   외부 메시지에 이 값이 빠졌을 때 0을 목표 속도로 사용하는 변환은 허용하지 않습니다.
2. 넥쏘의 openpilot/selfdrive/modeld/jetlink/model.py는 자체 추론 복귀 시
   small.run(bufs, transforms, inputs, prepare_only)를 호출합니다. modeld_local.py와 당근 modeld.py는
   마지막 인수로 불리언을 받습니다. 1.0 계열은 after_enqueue 콜백을 받으며 콤마는 None이 아니면 직접 호출합니다.
   생성자도 usbgpu에서 chestnut으로 달라집니다. 기존 자체 추론 경로와 준비 전용 프레임을 유지합니다. 인수 이름만 바꾸면 오동작할 수 있습니다.
3. driving_supercombo.onnx의 실제 NEXO SHA-256은
   `f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5`입니다.
   당근과 Git blob이 같습니다. 1.0 계열의 LFS 포인터는
   `586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c`를 가리킵니다.
   포인터만 읽었으며 가중치나 엔진을 설치하거나 실행하지 않았습니다.
4. 넥쏘 전용 네 프로세스 등록과 NexoJetsonUsb 설정, NCM 전송, HUD, 7000 관리 API 및 업데이트 파일은
   참조 브랜치와 구성이 다릅니다. 파일 차이는 검토 대상이며 그 자체가 장애를 의미하지 않습니다.
   1.0 계열의 opendbc_repo는 별도 Git 커밋을 가리키므로 아래와 같이 FE 식별값과 버튼 정의를 별도로 검사합니다. CAN 동등성은 미확인입니다.
5. 최신 당근의 third_party/jetlink/jetlink/queues.py 및 server/backends/trt/engine.py는
   고정된 당근젯슨과 다릅니다. StatefulQueues와 GPU 상태 입력 복사 순서를 확인했습니다.
   NEXO의 PolicyQueues와 동일한 모델 계약으로 간주하지 않습니다.

루트 LICENSE와 Jetlink LICENSE는 MIT 조건을 확인했습니다. 써니파일럿의 별도 LICENSE.md는
상업적·영리·비공개 사용에 서면 승인을 요구하며 고지 조항도 있습니다. 참조 소스나 모델을 복사하지 않았습니다.
해당 라이선스 확인은 모델 재배포 허가를 뜻하지 않습니다.

## 분리한 1.0 추론 호출 시험

- 당근 `modeld.py`와 `jetlink/model.py`의 준비 전용 프레임과 기존 넥쏘의 자체 추론 경로를 보존합니다.
  콤마 1.0과 1.0.1의 `modeld.py`에서 호출 인수, 정책 실행 직후 알림 순서, 예열 후 상태 초기화 방법을 확인했습니다.
  `model10.py`는 별도 FE 인스턴스의 정책 실행과 출력 읽기 사이에서만 콜백을 한 번 호출합니다.
  준비 전용 여부는 명시적으로 `prepare_only=True`를 사용합니다. 네 번째 위치의 불리언, 중첩 호출, 불완전한 두 카메라 입력과
  Chestnut 선택을 거부합니다. Chestnut과 Jetson을 같은 장치로 취급하지 않습니다.
- 최초 예열 후 기존 넥쏘 `JoiningModel._reset_small`과 같은 직접 복사 방식으로 영상 두 개, 특징, 경로 의도 이력을 초기화합니다.
  임시 영상 주소와 변환 캐시도 비웁니다. 실행 중 오류가 발생한 인스턴스는 다시 사용하지 않습니다.
- `test_model10.py`는 현재 커밋의 `compile_modeld.py` 입력 큐와 `modeld_local.py` 실행 함수를 CPU에서 검사합니다.
  모의 정책으로 총 140프레임을 재생해 133회 출력과 준비 전용 7회를 대조합니다. 모의 시간 초과 시 최초 연결 전에는 같은 프레임을
  자체 처리하고 활성화 후에는 FAULT 기록과 초기화 후 재시작을 요청하는 예외가 발생하는지 확인합니다.
  이 결과로 실기 추론 정확도, 20Hz, HUD 동시 작동 또는 실차 복귀를 판정할 수 없습니다.

## 1.0 차량 라이브러리와 FE 식별 검사

콤마 1.0과 1.0.1의 `opendbc_repo`는 모두 [commaai/opendbc](https://github.com/commaai/opendbc/tree/66b4002800e30b0ca28f91f73e7dd872da147c76)의
`66b4002800e30b0ca28f91f73e7dd872da147c76`을 가리킵니다. MIT 라이선스이며 비교 목적으로만 읽었습니다.
두 커밋의 하위 모듈 포인터를 확인한 후 `opendbc/car/car.capnp`와 `hyundai/fingerprints.py`를 대조합니다.

- 공통 버튼 열거값 12개를 누름·해제 두 상태로 양방향 직렬화한 48건은 일치했습니다.
  넥쏘 스키마에 추가된 `lfaButton`, `paddleLeft`, `paddleRight`는 상대 정의가 없어 6건이 불일치했습니다.
  이 결과는 스키마 범위이며 모든 버튼이 해당 차량에 장착됐다는 뜻은 아닙니다.
- 넥쏘의 펌웨어 식별값 6개 중 4개가 일치했습니다. 전방 카메라와 전동식 조향장치 각 1개가 콤마 쪽에 없습니다.
  `hyundai/values.py` 양쪽 모두 넥쏘 1세대가 등록돼 있지만 이것만으로 2019년식 FE의 인식 성공을 보장할 수 없습니다.
  넥쏘의 `carstate.py` CLU11 처리와 `carcontroller.py` 버튼 제한은 그대로 유지합니다.
- `test_fe_car.py`는 기존 `test_nexo_action_curvature.py`의 모의 궤적과 넥쏘 제어 목표 계산 함수를 재사용합니다.
  속도 13종, 횡가속도 입력 4종, 평활화 설정 2종을 조합한 104건에서 `fill_driving_model_data`를 거쳐 원본 스키마로 읽은
  목표 속도, 가속도, 곡률 및 정지 판단이 임시 FE 스키마와 일치했습니다. 차량으로 데이터를 보내지 않습니다.

로컬에 참조 저장소들과 `../commaai_opendbc`의 고정 커밋을 준비한 후
`python3 -B openpilot/tools/nexo_upgrade/fe_car.py ..`로 재현합니다. 불일치가 남으면 종료 코드 2를 반환합니다.
빌드 후의 자체 시험에는 외부 복제본이 필요하지 않습니다.

## 재현 방법

저장소 루트에서 실행합니다. 첫 검사는 현재 커밋만 사용합니다. 두 번째 검사는 저장소 빌드 환경에서 실행합니다. 세 번째 검사는 refs.json의 커밋과
해당 Git 객체를 담은 로컬 복제본을 상위 디렉터리에 owner_repository 이름으로 준비한 환경에서 사용합니다.
부분 복제본에서는 Git이 누락된 객체를 읽기 위해 원격에 접근할 수 있습니다.

```bash
python3 -B -m unittest discover -s openpilot/tools/nexo_upgrade -p test_compat.py
PARAMS_ROOT="$(mktemp -d)" python3 -B -m pytest -q --noconftest -o addopts= openpilot/tools/nexo_upgrade/{test_fe_buttons,test_model10,test_profile,test_fe_car}.py
python3 -B openpilot/tools/nexo_upgrade/compat.py .. --check > /tmp/nexo-compat.json
```

세 번째 명령은 검토 항목이 남으면 종료 코드 2를 반환합니다. 자료 누락과 파싱 오류는 실패로 처리합니다.
비교기는 고정된 커밋의 선택된 코드만 확인합니다. 새 브랜치를 자동 승인하지 않습니다.
실제 차기 이식 전에는 기준 SHA를 갱신하고 스키마, 장치별 OS와 복원, 벤치 추론과 HUD의 장시간 동시 동작,
장애 복귀 및 FE 실차 안전 회귀를 각각 검증해야 합니다.

## 모의 메시지 교차 해석

`pycapnp`가 있는 환경에서 `python3 -B openpilot/tools/nexo_upgrade/wire.py ..`로 실행합니다.
각 저장소의 log, deprecated, custom 스키마를 독립적으로 읽고 NEXO의 car.capnp를 공통으로 연결합니다.
부적합한 메시지 번호는 실제 내용에 접근하기 전에 거부합니다. 값이나 이벤트가 달라지면 종료 코드 2입니다.

넥쏘에서 만든 8가지 입력을 7개 소스에서 읽었습니다. 기존 3종 검사에서 발견한 6건을 포함해 56건 중 21건이 불일치합니다.

| 검사 대상 | 일치 건수 | 불일치 원인 |
|---|---:|---|
| 내비게이션과 도로 영상 등 5종 | 20/35 | 콤마 1.0·1.0.1 및 써니의 이벤트 번호 충돌 |
| modelV2와 drivingModelData | 8/14 | 위 세 소스에서 목표 속도 13.5를 읽을 수 없음 |
| cameraOdometry | 7/7 | 프레임 번호와 시각 보존 |

반대 방향으로도 세 소스에서 두 메시지를 각각 새로 만들었습니다. 넥쏘는 6건 모두 생략된 목표 속도를 0.0으로 읽었습니다.
원본 1.0 메시지를 넥쏘 제어에 연결하면 안 됩니다.

`wire.py`는 넥쏘의 이벤트 번호와 목표 속도를 유지하고 두 메시지의 `big` 표시만 추가한 임시 스키마도 생성합니다.
양방향 16건과 표시값 2건이 일치합니다. 이 파일은 시험 후 삭제하며 당근의 `parallaxHead`와 함께 사용하지 않습니다.
검사 범위는 지정한 필드에 한정합니다. 원본 간 충돌과 검토 대상을 그대로 보고합니다.

당근 e08ab3c5의 `parallax_wire.py`는 표준과 NOO의 접속 식별자를 분리합니다.
이전 5737c130의 grid8 설정을 새 버전에 그대로 사용할 수 없습니다. 넥쏘에서 이 모델을 활성화하지 않았습니다.

빌드 시험은 AI 연구 브랜치의 189b47f415854b08714b8caea9b3c853532d5ee0에서 확인한
uv 0.13.17 고정을 재사용합니다. uv 0.14가 기존 capnpc-c++ 진입점을 거부하기 때문입니다.
기존 버튼 시험의 모의 열거형에는 gapAdjustCruise가 없어 취소 시험이 실패합니다. 보호된 opendbc_repo는 그대로 두고 별도 시험에서 실제 car.capnp 열거형과 GAP 매핑으로 기존 시나리오를 실행합니다.
차량 입력 처리나 안전 설정은 변경하지 않습니다.
