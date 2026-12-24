# 넥쏘 FE 전방 영상 중단 진단과 시동 ON 정차 검사

2019년식 넥쏘 FE용 연구 브랜치입니다. 차량에 설치하거나 주행 제어에 사용하기 전 단계입니다. 운영 NEXO, 모델, 안전 설정, DM, 7000번 관리 서버 및 HUD 설정을 바꾸지 않습니다.

## 근거와 적용 범위

기존 차량 로그에는 주·광각과 modelV2가 동시에 10초 동안 0건인 구간이 있습니다. 프로세스는 살아 있었고 cameraMalfunction이 관측됐습니다. 이전에 기록된 카메라 0·1 초기화 각 249회는 마지막 두 시작 기록보다 앞에 있습니다. 이동하는 로그 파일 집합의 누계를 더해 현재 장애 횟수로 사용하지 않습니다. 기동 때의 266은 CAM_SENSOR_PROBE_CMD입니다. openSensor가 AR0231, OS04C10, OX03C10을 차례로 시도하므로 개별 ENODEV와 최종 센서 초기화 실패를 구분합니다. 수신 루프 진입이나 cam_sync_wait 표본만으로 정상화 또는 원인 확정을 판단할 수 없습니다.

당근 원본 ajouatom/openpilot carrot-wip `37aecf1c6f5d8a048a1a5a11dcfa6d0f375ff423`과 countpia-a/openpilot carrot-wip `a00bbf2937fd4b68e20623c1dc1aeda2a83a1b1b`의 해당 카메라 구현을 대조했습니다. 원본 MIT 라이선스는 이 저장소의 LICENSE와 동일합니다. 아래는 openpilot/system/camerad 기준 원본 Git 객체입니다.

|경로|원본 객체|적용|
|---|---|---|
|cameras/async_frame_wait.h|d98c807a32f275564fc0b6ab7f0584a7c32531e8|동일한 단일 대기 작업자와 eventfd|
|cameras/camera_event_timing.h|4b8a29d942f85b010762b45defab17de06333f24|SOF 간격과 수신 지연, 전방 무출력 관측 추가|
|cameras/camera_qcom2.cc|d62541ef506a5310f473e2329983d615253a4c7a|단일 소유자 폴링과 카메라별 32개 이벤트 상한|
|cameras/spectra.cc|f8bfd20e716feb2a761a8b4cf27a8d7ce94f30e6|주·광각에만 IFE와 BPS 대기 분리, 오래된 프레임 발행 제한|
|cameras/spectra.h|47928b16613162e5784b4ae0a8e4be86f1ee4223|대기 상태, 관측 필드|
|test/test_async_frame_wait.cc|150af0e74b744707a69927a5469253d7b88e0eac|주 카메라 대기 중 광각 24회 완료 검사|
|test/test_camera_event_timing.cc|098eafbe83f75b52fce25e035ff245e4e68854b9|기존 시험과 만료·무출력 경계 검사|
|test/SConscript|a2a77471a4db1f0434161f71d89f03ef50be7297|카메라 대기와 시간 계측 시험만 등록|

당근의 비동기 대기 구조를 전방 두 스트림에 한정해 적용했습니다. 운전자 센서 부재 시 계속 진행하는 분기, 노출 설정 및 hw.h의 동기화 오프셋 변경은 제외했습니다. 버퍼 재사용, 재등록, 노출 및 발행은 기존 스레드가 소유합니다. 지연된 성공도 SOF부터 150ms 이상이면 발행하지 않습니다. 실패하면 기존 큐 초기화와 타임스탬프 검사를 유지합니다. 무효 요청 임계값, IFE 100ms와 BPS 50ms, 카메라 경고 및 유효성 기준은 유지합니다.

진단 기준은 원본 docs/camera_sof_gap_20260923.md의 BOOT_TS 설명을 따릅니다. SOF 간격 또는 수신 지연이 75ms를 넘을 때 카메라별 초당 최대 한 번 보고합니다. 200ms 이상 출력이 없으면 road stall에서 마지막 이벤트가 얼마나 오래됐는지, 동기화 대기 시간, 대기 건수, 무효 요청 수와 마지막 재등록 시점을 확인합니다. 긴 SOF 간격 하나로 센서 결함과 커널 지연을 구별할 수 없습니다. 실행 중인 camerad를 강제로 종료하거나 경고를 지우지 않습니다.

## 정차 전용 진단

현장에서 P단과 주차 브레이크를 유지하고 주행 제어를 끈 상태에서만 실행합니다. 카메라 경고가 있으면 먼저 장치 상태를 점검합니다. 검사 중 차량을 이동하거나 시동을 끄지 않습니다. 중단하려면 Ctrl+C를 누릅니다. 시동을 끌 때 두 장치가 같이 꺼지는 환경을 위해 별도 진단을 제공합니다. 기존 parked_shadow.py의 Offroad 확인 및 독립 엔진 검사 절차는 그대로 유지됩니다.

실행 파일은 openpilot/tools/nexo_usb/parked_cpu.py입니다. 같은 커밋의 parked_shadow.py와 level5.py가 함께 필요합니다. --parked-fe-no-research 및 --allow-parked-camera-cpu-to-jetson 두 옵션을 모두 명시합니다. 세 파일을 임시 추출해 실행해도 설치된 카메라 바이너리는 교체되지 않습니다.

1. FE 식별, 정차, 무제어, 유효 CAN, 시동과 Panda, 주·광각 상태와 보정, 경고, 프로세스, 온도, USB 및 Display Only 상태를 점검합니다. 카메라나 모델 출력이 없으면 전송 전에 중단합니다.
2. 메모리에서 실차 24쌍을 로컬 모델의 주·광각 프레임 번호와 주 영상 EOF에 맞춥니다. 보정한 두 전방 영상의 모델 입력만 기존 인증된 USB NCM SSH로 제트슨에 전송합니다. 영상과 출력을 파일로 저장하거나 운전자 영상을 사용하지 않습니다.
3. 제트슨의 기존 모델 SHA-256 `f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5` 및 설치 계약을 검증합니다. 단일 원본 CPU 세션에서 Jetlink PolicyQueues와 UINT8 링 버퍼·입출력 바인딩 경로를 독립된 이력으로 비교합니다. ajouatom/carrot-jetson main `d0dc96fa32410403dfb2fefff3e2909c11ec109b`의 구조를 검토했으며 설치된 검증본과 기존 level5 함수를 재사용합니다. 외부 엔진을 생성하거나 교체하지 않습니다.
4. 모든 61,824개 출력이 유한하고 부호 비트까지 같아야 합니다. 정차 확인 응답이 150ms 기한을 넘기면 별도 작업을 종료합니다. 첫 진행 확인 뒤 최신 로컬 모델의 영상 종료 시각과 번호가 갱신돼야 하며 마지막 CPU 추론 직전 확인을 별도로 요구합니다.
5. 독립 소켓에서 700ms 지연, 종료, 오래된 순번, 잘린 응답, NaN, 인증 실패, 237ms 지연을 주입합니다. 같은 입력 재계산과 다음 이력 일치, 5초 후 새 연결, 기존 복귀 기한 및 7000번 수신 소켓과 USB 상태를 확인합니다.

성공 상태 parked_cpu_passed는 위 범위만 의미합니다. 중립 정책 입력과 초기화된 이력을 사용합니다. 실제 콤마4 QCOM 출력과 제트슨 GPU의 수치 비교, USB Bulk 20Hz, HUD 20fps 또는 차량 제어 복귀를 인증하지 않습니다. CPU 전처리는 Tinygrad CPU와 대조했으며 기기 QCOM 전처리와의 일치는 별도 확인 대상입니다.

## 검증과 다음 단계

개발용 Linux에서 test_async_frame_wait, test_camera_event_timing 및 openpilot/tools/jetson/tests/test_nexo_parked_cpu.py를 실행합니다. 콤마4에서는 별도로 빌드된 전방 카메라 변경본의 기동·재동기화·종료 및 장시간 무중단 여부를 검증해야 합니다. 시동 ON 검사만으로 Offroad가 필요한 기존 GPU 비교를 대체할 수 없습니다. 경고가 반복되거나 실측 근거가 부족한 상태에서는 병합과 주행 적용을 보류합니다.
