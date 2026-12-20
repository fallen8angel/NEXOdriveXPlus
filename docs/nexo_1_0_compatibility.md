# 넥쏘 FE 1.0 소스 호환성 검사

현재 NEXO를 유지합니다. 이 브랜치는 업그레이드 검토 도구와 회귀 시험만 추가합니다.
AI 연구 브랜치, 운영 버전, 모델, DM, 안전 로직, HUD, 7000 서버, 부팅 이미지와 업데이트 경로는 변경하지 않습니다.

## 비교 기준

전체 커밋 SHA는 [refs.json](../openpilot/tools/nexo_upgrade/refs.json)에 고정했습니다.
당근 원본을 먼저 확인하고, 원본이 아직 0.11.1이라서 1.0 계열의 차이는 보조 저장소에서 확인했습니다.

| 저장소와 브랜치 | 확인한 커밋 | COMMA_VERSION | 콤마4의 AGNOS 기본값 |
|---|---|---|---|
| fallen8angel/NEXOdriveXPlus NEXO | fd2873d0 | 0.11.1 | 18.4 |
| ajouatom/openpilot carrot-wip | 5737c130 | 0.11.1 | 20.8-carrot-bt1 |
| fallen8angel/openpilot_Carrot carrot-wip | 3b139fab | 0.11.1 | 20.8-carrot-bt1 |
| fallen8angel/carrot-jetson main | d0dc96fa | 0.11.1 | Jetson 서버만 비교 |
| fallen8angel/sunnypilot master | 5e47de5d | 1.0 | 20.8-sunnypilot.1 |
| fallen8angel/openpilot master의 1.0 출시본 | 5df3948e | 1.0 | 20.8 |
| fallen8angel/openpilot master | 1b90e806 | 1.0.1 | 20.8 |
| countpia-a/openpilot carrot-wip | 65a43b0b | 0.11.1 | 20.8-carrot-bt1 |

ajouatom/carrot-jetson main도 d0dc96fa였습니다. AGNOS 값은 launch_env.sh의 기본값입니다.
기기 설치 버전은 측정하지 않았습니다. 기본값을 바꾸면 부팅과 복구에 영향을 줄 수 있어 그대로 둡니다.

## 전체 교체를 막는 차이

1. openpilot/cereal/log.capnp에서 Event의 modelV2 @75, drivingModelData @128, cameraOdometry @63은
   이름과 타입이 유지됩니다. 하위 필드와 직렬화 전체의 동등성은 별도 검증이 필요합니다.
   @107은 넥쏘와 당근의 carrotMan, 콤마의 customReserved0, 써니의 selfdriveStateSP가 각각 사용합니다.
   @153은 넥쏘와 당근의 youtubeRoadEncodeIdx와 1.0 계열의 chestnutGpuState가 충돌합니다.
   ModelDataV2 @27은 현재 넥쏘에서 비어 있으나 당근의 parallaxHead(Text)와 1.0의 big(Bool)이 충돌합니다.
   기존 번호를 유지하고 별도 스키마로 직렬화 왕복 시험을 먼저 해야 합니다.
2. 넥쏘의 openpilot/selfdrive/modeld/jetlink/model.py는 자체 추론 복귀 시
   small.run(bufs, transforms, inputs, prepare_only)를 호출합니다. modeld_local.py와 당근 modeld.py는
   마지막 인수로 불리언을 받습니다. 1.0 계열은 after_enqueue 콜백을 받으며 콤마는 None이 아니면 직접 호출합니다.
   생성자도 usbgpu에서 chestnut으로 달라집니다. 기존 자체 추론 경로를 보존하고 준비 전용 프레임과
   같은 프레임 복귀를 따로 검증해야 합니다. 인수 이름만 바꾸면 오동작할 수 있습니다.
3. driving_supercombo.onnx의 실제 NEXO SHA-256은
   `f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5`입니다.
   당근과 Git blob이 같습니다. 1.0 계열의 LFS 포인터는
   `586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c`를 가리킵니다.
   포인터만 읽었으며 가중치나 엔진을 설치하거나 실행하지 않았습니다.
4. 넥쏘 전용 네 프로세스 등록과 NexoJetsonUsb 설정, NCM 전송, HUD, 7000 관리 API 및 업데이트 파일은
   참조 브랜치와 구성이 다릅니다. 파일 차이는 검토 대상이며 그 자체가 장애를 의미하지 않습니다.
   1.0 계열의 opendbc_repo는 별도 Git 커밋을 가리키므로 FE 지원과 CAN 동등성은 미확인입니다.
5. 최신 당근의 third_party/jetlink/jetlink/queues.py 및 server/backends/trt/engine.py는
   고정된 당근젯슨과 다릅니다. StatefulQueues와 GPU 상태 입력 복사 순서를 확인했습니다.
   NEXO의 PolicyQueues와 동일한 모델 계약으로 간주하지 않습니다.

루트 LICENSE와 Jetlink LICENSE는 MIT 조건을 확인했습니다. 써니파일럿의 별도 LICENSE.md는
상업적·영리·비공개 사용에 서면 승인을 요구하며 고지 조항도 있습니다. 참조 소스나 모델을 복사하지 않았습니다.
해당 라이선스 확인은 모델 재배포 허가를 뜻하지 않습니다.

## 재현 방법

저장소 루트에서 실행합니다. 첫 검사는 현재 커밋만 사용합니다. 두 번째 검사는 refs.json의 커밋과
해당 Git 객체를 담은 로컬 복제본을 상위 디렉터리에 owner_repository 이름으로 준비한 환경에서 사용합니다.
부분 복제본에서는 Git이 누락된 객체를 읽기 위해 원격에 접근할 수 있습니다.

```bash
python3 -B -m unittest discover -s openpilot/tools/nexo_upgrade -p test_compat.py
python3 -B openpilot/tools/nexo_upgrade/compat.py .. --check > /tmp/nexo-compat.json
```

두 번째 명령은 검토 항목이 남으면 종료 코드 2를 반환합니다. 자료 누락과 파싱 오류는 실패로 처리합니다.
비교기는 고정된 커밋의 선택된 코드만 확인합니다. 새 브랜치를 자동 승인하지 않습니다.
실제 차기 이식 전에는 기준 SHA를 갱신하고 스키마, 장치별 OS와 복원, 벤치 추론과 HUD의 장시간 동시 동작,
장애 복귀 및 FE 실차 안전 회귀를 각각 검증해야 합니다.

## 모의 메시지 교차 해석

`capnp` CLI가 있는 환경에서 `python3 -B openpilot/tools/nexo_upgrade/wire.py ..`로 실행합니다.
각 저장소의 log, deprecated, custom 스키마에 공통으로 NEXO의 car.capnp를 연결합니다.
차량 하위 모듈을 바꾸지 않고 이벤트 번호 차이만 분리해서 확인합니다. 값이나 이벤트가 달라지면 종료 코드 2입니다.

NEXO에서 만든 3개 입력을 7개 소스에서 읽었습니다. modelV2.frameId 42는 모두 유지했습니다.
carrotMan은 콤마 1.0과 1.0.1에서 customReserved0, 써니에서 selfdriveStateSP로 해석됐습니다.
youtubeRoadEncodeIdx는 세 경우 모두 chestnutGpuState로 해석됐습니다. 21개 중 6개가 불일치합니다.
이는 선택한 필드의 결과이며 전체 통신 규격과 차량 제어 동등성은 검증하지 않았습니다.

최신 당근 5737c130의 parallax_wire.py는 8프레임 간격에 맞춰 연결 식별자에 grid8을 추가했습니다.
db28363f의 이전 식별자를 재사용하면 안 됩니다. NEXO에서 이 모델을 활성화하지 않았습니다.

빌드 시험은 AI 연구 브랜치의 189b47f415854b08714b8caea9b3c853532d5ee0에서 확인한
uv 0.13.17 고정을 재사용합니다. uv 0.14가 기존 capnpc-c++ 진입점을 거부하기 때문입니다.
기존 버튼 시험의 모의 열거형에는 gapAdjustCruise가 없어 취소 시험이 실패합니다. 보호된 opendbc_repo는 그대로 두고 별도 시험에서 실제 car.capnp 열거형과 GAP 매핑으로 기존 시나리오를 실행합니다.
차량 입력 처리나 안전 설정은 변경하지 않습니다.
