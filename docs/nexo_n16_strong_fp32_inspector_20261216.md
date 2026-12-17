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
개별 엔진과 임시 캐시는 폐기합니다. 부분 통과한 후보는 승인하지 않습니다. 114번 네 사례 전체가 통과한 경우에만 아래 별도 재검증 절차를 사용할 수 있습니다.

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

## 후보 사이의 자원 회복과 114번 기록 재검증

14b618c1에서 실물 후보 114의 네 사례는 통과했습니다. GPU와 CPU 간 최대 절대 오차는
0.0009765625였고, 동기화 실행 평균은 0.8125ms였습니다. 이는 단일 연산 측정입니다.
111 진입 시 기존 코드가 RAM과 디스크를 한 조건으로 검사해 어느 자원이 부족했는지는
확정할 수 없습니다. ONNX Runtime의 DRM 탐색 경고 이후에도 114의 네 사례가 실행됐습니다.

새 통합 시험은 후보마다 진입 전 RAM과 DATA 여유 공간을 기록합니다. 4GiB 미만의 DATA,
2GiB 미만의 가용 RAM, 잘못된 측정값, 설치 변경, 안전 확인 실패는 즉시 중단합니다.
가용 RAM이 6.5GiB 이상인 표본 3개가 연속으로 확인될 때까지 최대 120초 기다립니다.
이 대기는 새 엔진 빌드 전 한 번만 적용합니다. 기존 웜 빌드의 32MiB 비교 조건과
작업자 시작 직전 검사도 유지합니다. 캐시 삭제나 시스템 서비스 종료는 하지 않습니다.
실패 시 entry_reserve와 failure_code를 확인하세요.

이전 114번 성공 기록을 사용하려면 기존 통합 명령에
`--resume-strong SUITE_ID EVIDENCE_SHA256`을 추가하세요. 외부에 따로 보관한
성공 당시 콘솔의 네 입력별 cases와 synchronized_run_us가 필요합니다.
독립적으로 보관한 자료에서 다음 해시를 계산합니다.

```python
import hashlib, json
fields = [suite_id, original_source_commit, approved_cold_receipt_sha256, cases, synchronized_run_us]
print(hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest())
```

같은 장치의 현재 파일에서 승인값을 자동 생성하지 마세요. 이 해시는 보관한 측정값을
대조하기 위한 것으로 보고서 전체의 전자서명 기능은 없습니다. 현재 설치와 동일 버전 또는
검토한 14b618c1의 원본 성공 기록만 받습니다. 입력·체크포인트·감독 기록·정밀도·런타임을 재검증합니다.
재사용한 경우 reused_indices에 114가 기록됩니다. 불일치 시 새 빌드로 대체하지 않습니다.
111부터는 기존 114 실행 환경과 같은 런타임을 요구합니다. 이후 단계의 실사용 승인은 없습니다.

### 참고 소스 재확인

- ajouatom/openpilot carrot-wip a8506841a8ab2e49988cdd0914fded7d3495f3c3의 Jetlink
  build.py와 engine.py는 앞서 검토한 61cd4b89와 같은 Git blob입니다.
  ajouatom/carrot-jetson main d0dc96fa32410403dfb2fefff3e2909c11ec109b도 그대로입니다.
- sunnypilot/sunnypilot master 042e07f4e391fbad9b16ade5e1c5908be8d35ac4와
  commaai/openpilot master 6c03e6e9c2501340804721e3d69432996ac21758의 modeld.py도
  이전 검토와 동일합니다. MIT 참고 코드를 새로 복사하지 않고 기존 NEXO 자원 감독 절차를 재사용합니다.

### 보고서 권한과 이전 증거가 거부된 경우

eea543a9에서 previous_strong_evidence 단계의 Unsafe previous strong report는
기존 보고서의 파일 안전 검사에서 발생합니다. 이 단계에서는 GPU를 다시 실행하지 않습니다.
당시 로그에는 권한과 소유자, 링크 수, 파일 종류, 장치와 크기가 없어 거부 사유를 특정할 수 없습니다.

기존 저장 방식은 실행 계정의 umask가 0002일 때 0664 파일을 만들 수 있었습니다.
새 후보 시험은 실행 계정 설정을 바꾸지 않고 매번 같은 디렉터리의 고유 임시 파일에
0600으로 기록합니다. 쓰기를 마치고 파일을 동기화한 후 원자적으로 교체합니다.
기존 읽기 제한인 256KiB와 소유자, 동일 장치, 일반 파일, 단일 링크 조건을 유지합니다.
그룹 또는 기타 사용자 쓰기가 허용된 파일은 재사용하지 않습니다. 새 오류에는 거부 조건을 남깁니다.

이전 보고서의 권한이나 소유자를 바꿔 승인하지 마세요. 기존 기록을 그대로 두고 기존
콜드 체크포인트의 별도 보관 SHA256으로 --resume-cold를 유지한 채 --resume-strong과
그 뒤의 두 인수만 제외해 114번 시험부터 다시 시작할 수 있습니다.
새 시험의 네 사례와 마지막 안전 확인이 통과하면 콘솔의 strong_suite와
strong_evidence_sha256을 장비 밖에 별도로 보관하세요. 이 값은 측정값 대조용이며
전자서명이 아닙니다. 시험 실패나 보고서 쓰기 실패 시에는 새 승인값을 출력하지 않습니다.

당근 carrot-wip a8506841a8ab2e49988cdd0914fded7d3495f3c3의
third_party/jetlink/jetlink/server/backends/trt/build.py에서 검토한 원자적 교체 방식은
유지했습니다. 기존 MIT 소스를 새로 복사하지 않았습니다. 운용 엔진이나 공용 진단 파일의
권한은 변경하지 않습니다.

## 2026-12-17 독립 연산 후보 재개 및 진단

차량에서 물리적으로 분리한 Offroad 실험대에서만 사용합니다. 디스플레이 전용 설정,
외장 AI 비활성, 승인된 SSH 호스트 키, 기존 7초 안전 확인과 별도 잠금을 유지합니다.
시작 시 가용 RAM 6,656 MiB와 저장 공간 4 GiB, 실행 중 RAM 2 GiB 기준을 그대로 적용합니다.
NvMap 풀은 일반 계정으로 읽을 수 있을 때만 기록합니다. 풀을 비우거나 가용 RAM에 더하지 않습니다.

1. 최초 실행에서 별도로 보관한 cold 영수증과 114번의 strong_suite, strong_evidence_sha256을
   기존 명령의 `--resume-cold`, `--resume-strong`에 그대로 지정합니다.
   153a4287의 승인 기록은 동일한 모델·입력·프로필·모니터 검증을 거칩니다.
2. 111번부터 통과할 때마다 터미널에 누적 `resume_passed` 값이 출력됩니다.
   중단 뒤에는 같은 설치 버전의 같은 명령에 `--resume-passed '마지막으로 보관한 값'`을 추가합니다.
   순서가 연속된 원본 보고서만 인정합니다. 현장에서 보관한 해시를 사용하고
   디스크에서 발견한 임의 보고서의 해시를 다시 만들어 승인하지 마십시오.
3. 이전 통과 기록은 과거 증거로만 표시합니다. 변경된 보고서, 미확인 장치 환경,
   안전 확인 실패 또는 자원 부족 시 중단합니다. 재사용한 항목은 새 추론 횟수에서 제외합니다.
   연산 후보가 모두 통과해도 전체 모델, 140프레임, 실차 및 HUD 출력 승인은 별도입니다.

7000 통합 ZIP의 12번과 00_function_status.json에 마지막으로 기록된 연산 후보 묶음과
설치 버전 일치 여부를 표시합니다. 이전 설치에서 요약 파일이 없으면 미수집입니다.
14번의 연속 CPU, 기본 GPU, 당근 설정 GPU는 각기 다른 시험입니다.
15번은 경계 진단 파일 번호이며 실제 분할 지점은 cut_node_index를 확인합니다.
기록이 없으면 추정하지 않습니다. 패널 출력 간격과 같은 시간대의 수신 이벤트는 원인 확정 근거로 쓸 수 없습니다.

### 읽기 전용 비교

- ajouatom/openpilot carrot-wip `44540dd5ed94dcbe01160fea35f08ee7e219cb37`의
  `third_party/jetlink/jetlink/server/backends/trt/{build,engine}.py` (Jetlink MIT).
  빌더는 가용량의 40%를 256 MiB~4 GiB 사이로 제한하며 같은 장치·버전의 타이밍 캐시만 연결합니다.
  실행기는 고정 호스트 버퍼, 상태 재사용 및 선택적 CUDA Graph를 지원합니다.
  현재 승인된 NEXO 후보 빌더와 입력 역복사 검증을 유지했습니다.
  `tools/jetlink/test_hud_media.py`의 미디어 수신 시험은 넥쏘 USB 패널 성능을 보증하지 않습니다.
- ajouatom/carrot-jetson main `d0dc96fa32410403dfb2fefff3e2909c11ec109b`을 대조했습니다.
  상류 코드를 복사하거나 빌더 버전, 운영 캐시, 모델 가중치를 교체하지 않았습니다.
