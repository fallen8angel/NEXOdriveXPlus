# N16 first-Conv FP16 accumulation attribution

## 목적

2026-12-11 젯슨 실험에서 TensorRT FP32 Conv와 FP32 Conv 출력의 FP16 변환은 CPU 기준과 일치했지만, FP16 CPU Conv는 독립 FP64 기준과 큰 차이를 보였습니다. 기존 `conv-mixed` 실행은 FP32 control과 FP32-to-FP16 경로를 측정했으며 실제 FP16 TensorRT 엔진 결과는 아직 수집하지 않았습니다.

이번 변경은 기존 격리형 Conv 실험에 제한된 산술 후보 비교를 추가합니다. 실제 N16 모델이나 설치된 Carrot 빌더는 수정하지 않습니다.

## 변경 내용

- 첫 Conv의 검증된 합성 입력과 원본 FP16 weight/bias만 사용합니다.
- CPU FP16 결과와 FP64 기준의 차이가 큰 좌표 64개 및 균일 좌표 64개까지 최대 128개를 표본으로 선택합니다.
- FP16 피연산자 곱은 FP32에서 정확히 표현되므로 동등한 FP32 FMA/분리 곱셈 후보는 중복 계산하지 않습니다. 다음 산술 가설을 CPU FP16 결과와 비교합니다.
  - FP32 FMA 유사 누적 후 FP16 출력 변환
  - FP16 곱 결과를 FP32로 누적한 뒤 FP16 출력 변환
  - FP16 FMA 유사 누적
  - FP16 분리 곱셈/덧셈 누적
- `conv-isolated` GPU 단계에서는 실제 TensorRT FP16 결과도 같은 표본 및 후보와 비교합니다.
- 모든 후보 비교는 진단용입니다. 후보와의 유사도만으로 ORT/TensorRT 내부 커널의 실제 연산 방식을 확정하지 않습니다.

## 실행

젯슨에서 기존 Offroad 및 SSH 보호 검사를 유지한 상태로 실행합니다.

```bash
ssh -T jetlink@192.168.100.250 '
cd /opt/carrot-jetlink/current

/opt/carrot-jetlink/venv/bin/python \
-m openpilot.tools.jetson.nexo_n16_trt_trial \
--comma-ssh comma@192.168.100.127 \
--identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519 \
--partition-gpu-parity \
--partition-cut 360 \
--gpu-trace-left conv-isolated
'
```

`conv-isolated`는 기존 FP16 및 FP32 scratch 엔진을 차례로 생성하고 검증합니다. 이 preset에는 `--carrot-builder-profile`을 추가하지 않습니다. Carrot 원본 빌더와 설치 파일은 변경하지 않습니다.

## 승인 및 안전 범위

- 원본 N16 ONNX SHA와 기존 cut-360 CPU 기준 검사를 그대로 요구합니다.
- 기존 Offroad, SSH, 메모리, 디스크, 임시 엔진 및 정리 보호를 유지합니다.
- 실험 엔진은 scratch에만 생성하고 운영 엔진 캐시에 게시하지 않습니다.
- 전체 N16 GPU 추론, 140프레임 GPU 동등성, 실제 넥쏘 카메라 전처리, 카메라-HUD 투영은 이번 변경으로 검증되지 않습니다.
- HUD 예측 표시, 카메라 입력, 차량 제어, CAN, 운전자 모니터링 및 기존 안전 보호 로직은 변경하지 않습니다.
- 배포 및 실제 주행 승인은 별도 검증이 끝날 때까지 허용되지 않습니다.

## 검증

- 추가된 단위 테스트: `openpilot/tools/jetson/tests/test_nexo_n16_conv_isolated.py`
- CI에서 해당 테스트와 기존 Jetson 회귀 테스트를 확인한 후에만 병합을 검토합니다.
- GitHub CI 성공은 실제 젯슨 GPU 및 차량 검증을 대체하지 않습니다.

## 2026-12-12 CPU bias ablation follow-up

The Jetson sequential stem trial completed in 50.5 s with 3.43 GiB minimum available RAM. Mixed Conv matched the rounded FP64 oracle exactly, but differed from the observed CPU Conv (max 0.21875, 385024 outside tolerance). Mixed Conv + mixed LayerNorm matched the rounded mathematical oracle but not the original CPU stem (max 0.046875, 61440 outside tolerance). Do not replace the original model or relax tolerance.

The new `conv-cpu-bias` preset reuses the guarded cut-360 CPU trace and existing isolated Conv graph writer. It executes five CPU Conv graphs serially: native with bias, native without bias, native with explicit zero bias, FP32 with bias and FP32 without bias. Actual CPU runs, post-Conv addition/rounding counterfactuals, original trace anchor and mathematical oracle are reported separately. If the anchor is not exact, candidate comparisons are exploratory only. No GPU plan is built and no physical camera or vehicle input is used.

Run the existing guarded command above with `--gpu-trace-left conv-cpu-bias` instead of `conv-isolated`. Do not add the Carrot builder profile. Existing Offroad, SSH, resource, source identity and cleanup protections remain. No production activation, model or tolerance change. Real Jetson execution and CI are required before subsequent GPU experiments.
