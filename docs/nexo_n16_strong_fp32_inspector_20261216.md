# Candidate 114 strongly typed explicit FP32 study
Physical 562e1939: weak FP32 constraints read back but identical maximum errors
0, 0.00146484375, 0.0068359375, 0.0068359375 (2/4, tolerance 0.005).
The identical maxima do not establish identical arrays or actual accumulation.
GPU inference and memory guard passed. No production authorization.
Review: ajouatom/openpilot carrot-wip c05440c4f45ce72fc77c1cca6fdf06f3070c8807,
builder blob cd750be7aa5fa4639451d03346f1797950458270: strong typing for TRT 11,
weak on TRT 10. Retain pinned TRT 10.3 builder 94bdb94b1a5d01ba2d3076618d15049d5f6c44ef.
NVIDIA precision-control and engine-tools docs describe strong tensor types,
TF32 control, and detailed inspector. No donor source modified.
New explicit --probe-strong-fp32 (requires --verify-parity and pinned --resume-cold).
Private derived ONNX: Cast original FP16 input and weights to FP32, MatMul,
Cast to original FP16 output. Original candidate unchanged; derived CPU
reference checked against original rounded FP64 oracle for every case.
Request STRONGLY_TYPED, disable global FP16 and TF32, no weak constraints,
verify parsed MatMul FP32 tensor types. NVIDIA_TF32_OVERRIDE=0 only in child.
Detailed native engine inspector, dense linear IO, byte/stride/address checks
before enqueue, device input readback, output digests and worst-element/count.
Native accumulation still not directly measured. No change to oracle/ATOL.
Fresh disposable cache, original seed only provenance, no reusable derived
plan or cache. Separate report last-candidate-strong-precision.json.
Same memory, guard, offroad, timeout and disk limits. No automatic retry.
CPU test doubles/ONNX reference are not physical GPU evidence. Passing only
candidate 114 does not validate full model, driving, or actual GPU accumulator.

## 통합 오프라인 시험과 단계별 승인 조건

P0에서 TensorRT 10.3의 [NvInferRuntime.h](https://github.com/NVIDIA/TensorRT/blob/release/10.3/include/NvInferRuntime.h)에 명시된
getTensorComponentsPerElement 및 getTensorBytesPerComponent의 비벡터 반환값 -1을 처리합니다.
잘못된 이름에도 같은 값이 올 수 있으므로 먼저 엔진이 열거한 두 이름과 방향, 정적 형상, 자료형,
DEVICE 및 LINEAR 여부를 확인합니다. 길이 1인 축에서만 주소에 영향을 주지 않는 음이 아닌
stride 차이를 허용합니다. 호스트와 장치 버퍼 각각에서 주소 범위 중첩을 거부합니다.
기존 일반 오류만으로 실물의 어느 필드가 실패했는지는 확정할 수 없습니다.

P1에서 114의 원래 FP16 입출력을 유지한 강한 타입 FP32 MatMul 시험을 수행합니다.
실제 엔진 Inspector와 보고된 원시 구성 요소 값, 유효 크기, 장치 입력 재확인,
동기화된 실행 시간과 반올림한 FP64 대비 오차를 저장합니다. 네 입력 각각에서 CPU와 GPU,
두 결과와 독립 기준값 간의 모든 절대 오차가 0.005 이하여야 합니다. 상대 오차는 0입니다.
기존 단독 시험은 last-candidate-strong-precision-v2.json에 저장합니다.

P2는 차량에서 물리적으로 분리된 Offroad 장비에서만 명시적으로 요청하세요.
이전 114 시험에 사용한 비공개 입력 디렉터리 이름과 독립적으로 보관한 콜드 체크포인트
승인 SHA256이 필요합니다. 현재 파일의 해시를 스스로 승인값으로 사용하지 마세요.
보호 패키지 설치 후 젯슨의 current 디렉터리에서 다음 명령을 사용합니다.

```bash
/opt/carrot-jetlink/venv/bin/python -B -m openpilot.tools.jetson.nexo_n16_candidate_supervisor \
  --comma-ssh comma@192.168.100.127 --identity-file /opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519 \
  --inventory-sha256 594362a09431de59413f069fabb621f96ef31975fe5e36ef2c67e89437efc871 \
  --input "${INPUT_DIR:?}" --index 114 --resume-cold "${APPROVED_RECEIPT_SHA256:?}" \
  --confirm-disconnected --verify-parity --probe-strong-fp32 --reviewed-suite
```

기존 114 체크포인트는 출처 검증에만 사용합니다. 정밀도가 바뀐 그래프에는 이전 캐시를 적용하지 않습니다.
114의 네 사례와 종료 안전 검사가 모두 성공할 때만 나머지 11개 원본 연산을 순차 실행합니다.
각 후보는 독립된 콜드 빌드에서 생성한 타이밍 캐시를 같은 후보의 웜 빌드에만 적용합니다.
캐시 승인 여부와 실제 tactic 적중 여부를 구분합니다. 웜 측정에는 추론도 포함되므로
콜드 대비 성능 향상을 판정하지 않습니다. 실패 시 그 자리에서 중단하고 자동으로 재시도하지 않습니다.
실행별 suite-식별자-후보번호.json 파일은 보호된 DATA의 nexo-n16-candidate-research에 저장합니다.
개별 엔진과 임시 캐시는 폐기합니다. 부분 통과 결과는 다음 실행의 승인 근거로 사용하지 않습니다.

| 단계 | 다음 단계 진입 근거 |
| --- | --- |
| P2 | 12개 독립 연산의 48개 사례가 전부 통과하고 안전 종료한 기록 |
| P3 | 별도의 전체 N16 엔진 빌드, 로딩 및 독립 상태를 유지하는 140프레임 전 출력 검증 |
| P4 | 전송을 포함한 프레임별 지연, p95·p99·최대, 유실과 장시간 복구 측정으로 20Hz 평가 |
| P5 | 외장 HUD 실물 20fps, NCM 지연·단절 복구, 차량 표시 회귀와 패키지 무결성 확인 |

이 명령은 P2에서 종료합니다. 이후 단계는 자동 실행하지 않습니다.
전체 모델, 주행 제어, DM, 실제 HUD 예측 및 운영 엔진에 대한 승인 권한이 없습니다.

## 읽기 전용 비교 근거

- ajouatom/openpilot carrot-wip 61cd4b89f10360e46afdb4d2a4d46f9453b01639와
  countpia-a/openpilot carrot-sidevision 5c790a1caea90d2ff49c33a452c0d3c334641d15의
  third_party/jetlink/jetlink/server/backends/trt/engine.py는 동일한 Git blob입니다.
  당근의 build.py와 고정 버퍼 및 동기화 경로를 비교했습니다. 장치 내 순환 상태 유지와
  CUDA Graph는 별도 전체 모델 성능 검증까지 보류합니다.
- ajouatom/carrot-jetson main d0dc96fa32410403dfb2fefff3e2909c11ec109b의 같은 경로
  engine.py 및 build.py를 기존 설치본의 해시 검증을 거쳐 재사용합니다. Jetlink는 MIT입니다.
- sunnypilot/sunnypilot master 273a337e4017665a383d8dbbc1f2fd9735d769a9와
  commaai/openpilot master 5df3948e31e94c423a7402d06a19d7c3cf64383d의
  openpilot/selfdrive/modeld/modeld.py는 tinygrad 기반입니다. 이 경로는 Jetson TensorRT
  바인딩 검증에 사용하지 않습니다. 참고한 MIT 소스의 새 복사본은 포함하지 않았습니다.
