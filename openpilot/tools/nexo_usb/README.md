# 2019 넥쏘 FE USB NCM 독립 진단

기준은 NEXO `93670bb3105ce426b145165ca4b6a9bdde0dd35d`입니다. 이 도구는 자동 실행되지 않습니다. 차량 서비스, N16 연구, DM, HUD, 7000 서버, 모델 및 커널 설정을 수정하지 않습니다.

## 정차 상태에서만 실행해 주세요

차량을 안전하게 주차하고 시동을 끈 뒤 실제 Offroad이고 N16 시험 등 다른 연구가 진행 중이지 않을 때만 실행해 주세요. 진행 중인 연구를 중단하지 마세요. 이 도구는 모든 연구 프로세스의 실행 여부를 판별하지 못합니다. 기존 실사용 체크아웃을 전환하지 말고 별도의 연구용 소스 루트에서 실행해 주세요.

콤마4에서 기존에 인증한 Jetson 공개 키 SSH 연결, 양쪽의 python3, ip, iperf3 및 콤마4의 iputils ping이 필요합니다. 기존 키가 기본 경로에 없다면 --identity 경로를 지정해 주세요. 호스트 키를 자동 등록하지 않습니다. tc 및 ethtool 권한이 없으면 해당 근거가 비어 있을 수 있습니다. Jetson은 기존 04d8:1234 및 cdc_ncm 검증을 적용합니다. 다른 식별자가 나오면 보호 조건을 완화하지 말고 장치 정보를 확인해 주세요.

```sh
python3 -B -m openpilot.tools.nexo_usb.probe --parked-no-research > /tmp/nexo-usb-before.json
```

기본 검사는 정방향 6초와 동일 방향의 TCP MSS 700 요청 6초입니다. 후자는 해당 소켓에만 적용됩니다. 두 구간에서 부하 중 ping, 양단 통계, 큐와 CPU를 함께 수집합니다. 기존 측정에 동시 통계가 없어 대조 구간 한 번이 필요합니다. --matrix는 4개 정방향 및 1개·4개 역방향을 추가합니다. --repeat 60은 6초 정방향을 60회 추가하는 간헐 시험입니다. 연속 내구 시험과는 다릅니다. 변경 후 --baseline /tmp/nexo-usb-before.json을 추가하고 **새 파일**로 저장하면 같은 이름의 첫 구간 대비 차이를 계산합니다. 같은 장치, 버전, 부하 조건인지 확인해 주세요.

콤마4의 IsOffroad=1, IsOnroad=0, Jetlink 활성화 표식 부재, SuperSpeed UDC와 carrier를 부하 중 약 50ms 간격으로 확인합니다. 통신 경로는 구간 전후에 확인합니다. Jetson에는 SSH로 일회용 서버를 USB 주소의 TCP 55201에만 열며 20초 제한을 둡니다. 로컬 중단 시 자식 프로세스를 정리하고 원격은 입력 종료 또는 제한 시간에 정리합니다. 설정 복구를 위한 쓰기 작업은 없습니다. 오류·드롭·ping 손실은 구간 종료 시 다음 구간을 차단합니다. aborted 또는 누락된 통계를 정상 수치로 간주하지 마세요. complete는 수집 완료만 뜻합니다.

## 측정 해석

- 사용자 측정에서 방향별 단일 스트림 비는 359/22.3 ≈ 16.1입니다. 정방향 4개는 22.6Mbps, 재전송 0회로 공통 경로 제한이 의심됩니다. ping 평균 3.555ms를 TCP RTT로 가정한 대역폭·지연 곱은 약 9.9kB입니다. 실제 창 크기나 큐 깊이를 뜻하지 않습니다.
- Linux v5.15의 drivers/usb/gadget/function/f_ncm.c:104–117, 656–676, 1023–1101은 16KiB 기본 NTB와 호스트의 입력 크기 협상, DPE 한계 32, 300µs 집계 타이머를 정의합니다. u_ether.c:92–101, 464–466, 539, 1106은 고속 이상에서 요청 큐 깊이를 2×qmult로 계산하며 요청 소진과 완료 시 네트워크 큐를 정지·재개합니다. drivers/usb/dwc3/gadget.c의 dwc3_thread_interrupt와 dwc3_gadget_giveback이 완료 처리에 관여합니다. drivers/net/usb/cdc_ncm.c:398–425, 1827–1828은 호스트 rx_max와 URB 크기, 수신 NTB 카운터를 연결합니다. 이는 공개 커널 참조이며 두 장치의 실제 빌드 상수와 런타임 값은 미확인입니다.
- 먼저 tc의 rate, overlimits, backlog, drop과 TCP 창·RTT·재전송 추이를 확인합니다. MSS가 실제 줄었을 때 처리량이 비례해 줄고 패킷률이 유지되면 패킷별 비용을 조사합니다. 처리량이 유지되면 바이트 단위 제한과 집계를 비교합니다. Jetson rx_bytes_per_ntb, rx_packets_per_ntb는 구간 전체 인터페이스의 근사치입니다. 다른 트래픽과 GRO가 섞일 수 있습니다. NTB가 작고 IRQ가 특정 코어에 집중되더라도 인과관계 확정에는 DWC3 요청 제출·완료 간격과 큐 고갈 시점이 추가로 필요합니다. 역방향 재전송은 별도로 분석합니다.
- python3 -B -m openpilot.tools.nexo_usb.framing은 ONNX와 NumPy가 설치된 분석 PC에서 실행합니다. NEXO driving_supercombo.onnx의 형상과 Jetlink v2 실제 프레이밍을 사용합니다. 요청 393216+2096+8+32=395352바이트, 응답 최소 10356바이트입니다. 20Hz에 각 방향 최소 63.25632/1.65696Mbps가 필요합니다. 22.3Mbps라면 요청만 약 141.83ms입니다. 미리 할당된 합성 입력과 메모리 수신기를 사용하므로 카메라 변환, 소켓 복사, 추론, HUD, N16 실행 시간은 포함되지 않습니다.

## 참고 코드와 라이선스

| 저장소 | 브랜치와 커밋 |
|---|---|
| ajouatom/openpilot | carrot-wip d572736421ec8c156ba3fda195bde73468c9679a |
| fallen8angel/openpilot_Carrot | carrot-wip 4f321114d8ca970b54979c416b59c01e2983bc5e |
| fallen8angel/carrot-jetson 및 ajouatom/carrot-jetson | main d0dc96fa32410403dfb2fefff3e2909c11ec109b |
| fallen8angel/sunnypilot | master 042e07f4e391fbad9b16ade5e1c5908be8d35ac4 |
| fallen8angel/openpilot | master 5df3948e31e94c423a7402d06a19d7c3cf64383d |
| countpia-a/openpilot | carrot-sidevision 5c790a1caea90d2ff49c33a452c0d3c334641d15 (HEAD만 확인) |

당근 계열 tools/jetlink/setup_gadget.sh는 FunctionFS용입니다. 원본·포크 blob은 8921ca5aa146f15fa3cede16b7b2435fb9139945, Jetson은 a93f00cce137db292dc02f13a3bd81fb90a82203입니다. 세 저장소의 third_party/jetlink/jetlink/transport/tcp.py는 동일한 28c2f0aa72ea2b24a11cccb62d2df26e10b5c071입니다. sendmsg와 TCP_NODELAY는 NEXO에 이미 있습니다. 원본의 4MiB 소켓 버퍼 요청은 iperf3 자체 병목을 설명하지 못하며 자동 조정에 영향을 줄 수 있어 이식하지 않았습니다. USB 완료 스케줄링 실험도 별도 경로이므로 FIFO를 적용하지 않았습니다. 써니와 콤마의 openpilot/common/hardware/usb.py는 동일한 6658b2d4b4babfb216acfb972ba37aa5d69ff571이며 장치 감지용입니다.

NEXO의 ncm_transport.require_usb_route, bench_pressure.driver_evidence, ncm_rx_diagnostics.counter_delta 및 parse_driver_stats, ssh_preflight.ssh_args, lte_share.offroad를 재사용합니다. 외부 소스 복사 없이 기존 MIT 및 Jetlink MIT 저작권 고지를 유지합니다. 써니의 LICENSE.md 별도 사용 조건과 Linux GPL-2.0 코드를 참고만 했습니다.

## SSH 사전 검사 및 구간별 큐 관찰

7000 관리 서버의 jetson.py와 같은 순서로 NEXO_JETSON_SSH_TARGET, /data/carrot/jetson-management.json의 ssh_target, 기본 jetlink@192.168.100.250을 확인합니다. 기존 SSH 설정과 키 경로를 사용하며 ssh -G 결과가 192.168.100.250인 경우에만 해당 주소로 직접 연결합니다. 각 구간의 서버 실행 전에 true 명령으로 인증을 확인합니다. SSH_HOST_KEY_UNKNOWN이면 신뢰할 수 있는 Jetson 로컬 콘솔에서 ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub로 지문을 확인하고 기존 SSH 대상에 대해 지문을 대조해 주세요. SSH_HOST_KEY_CHANGED이면 즉시 중단하고 장치 신원을 확인해 주세요. 자동 등록, 기존 키 삭제 및 검증 우회는 수행하지 않습니다.

일반 Linux v4.9 drivers/usb/gadget/function/u_ether.c 94–103행에서 SuperSpeed와 qmult 5의 요청 수 계산값은 10입니다. AGNOS 송신에는 아래의 별도 배수가 있습니다. 531–544행은 요청 부족 시 NETDEV_TX_BUSY 반환 또는 송신 큐 정지를 처리하고, 590–610행은 usb_ep_queue 오류 등에서 tx_dropped를 증가시킵니다. 실제 공급사 커널의 할당 수와 드롭 원인은 확인되지 않았습니다. root_requeues_delta는 구간 전후 tc의 첫 qdisc 재큐잉 횟수 차이입니다. tx_dropped와는 별개의 지표이며 두 누적값을 패킷 손실률로 환산하지 마세요.

## 결과 수신 중 연결 유지

이전 2fa11c2에서는 로컬 iperf3가 끝난 뒤 peer.communicate()가 SSH 입력을 닫아, 원격 서버가 종료를 확인하기 전에 연결 종료로 판정할 수 있었습니다. 이제 SSH 입력을 열어 둔 채 최대 7초 동안 출력 파이프를 비우고 종료 상태를 확인합니다. 원격의 20초 제한과 연결 종료 시 중단 동작은 유지합니다. 수신 실패 시 확보한 로컬 결과는 partial_trial에 남으며 기준 비교에는 사용할 수 없습니다. tcp_mss_source의 requested는 iperf3에 요청한 값이며 control_default는 제어 소켓의 기본값입니다. 실제 전송된 모든 세그먼트의 크기를 뜻하지 않습니다.

로컬 Linux에서 iperf3 3.16의 일회용 서버와 클라이언트를 사용했습니다. SSH는 로컬 파이프로, USB 경로는 루프백으로 대체하고 ping 출력은 모의했습니다. 22Mbps로 제한한 조건에서 이전 버전의 연결 종료 오류를 재현하고 수정 후 기본 및 MSS 700 두 구간의 보고서 수신을 확인했습니다. 실제 장치의 대역폭 측정은 별도로 필요합니다.

## 부하 중 송신 대기 구간 분리

연구 커밋 1295b10의 실장치 로그에서 기본 MSS와 MSS 700 요청의 수신 처리량은 각각 22.182와 20.919Mbps였습니다. Jetson의 수신 패킷은 12,271개에서 24,191개로 늘었고 수신 NTB는 1,422개와 1,416개였습니다. NTB당 약 12.8kB가 전달됐습니다. 콤마4 qdisc 재큐잉은 969회와 925회 증가했고 양쪽의 오류, 드롭 및 TCP 재전송은 각 구간 0회였습니다. 부하 시 평균 ping은 85.944ms와 85.459ms였습니다. 전후 backlog가 모두 0이어도 부하 중 쌓인 양은 알 수 없습니다. Jetson의 tx_reason_timeout은 역방향 집계 통계입니다. Linux v4.9 u_ether.c의 tx_complete는 요청 완료마다 tx_packets를 증가시키므로 이 값을 Ethernet 패킷 수로 간주하지 마세요.

기존 정차 및 연구 보호 조건에서만 다음 검사를 실행해 주세요.

```sh
python3 -B -m openpilot.tools.nexo_usb.probe --parked-no-research --queue-test
```

기존 MSS 시험을 건너뛰고 TCP 쓰기를 16KiB로 고정해 iperf3의 해당 송신 프로세스에만 16Mbps와 30Mbps를 각각 6초간 요청합니다. 목표 속도는 송신 요청값이며 실제 수신 속도는 mbps로 확인합니다. 약 0.5초마다 콤마4 usb0의 root qdisc backlog 및 재큐잉과 이 테스트 목적지의 연결된 IPv4 TCP 소켓 송신 대기 바이트 합계를 수집합니다. TCP 값에는 전송 후 ACK 대기 중인 데이터도 포함되므로 qdisc와 더하지 마세요. 권한 부족으로 읽지 못한 값은 누락으로 처리합니다. 짧은 대기 현상은 표본 사이에 빠질 수 있습니다. 부하를 높였을 때 지속적인 backlog와 RTT 증가가 함께 나타나는지 확인해 주세요. 이 결과만으로 DWC3 완료 지연이나 USB 요청 부족을 확정할 수 없습니다. 본 검사는 qmult, tc, sysctl 및 실제 Jetlink 송신 경로를 변경하지 않습니다.

## 시험용 TCP 소켓 버퍼 비교

a48fbf3의 정차 실측에서는 요청 16/30Mbps에서 수신 15.906/22.140Mbps, 평균 ping 5.398/85.280ms, 콤마4 재큐잉 증가 0/1,004회였습니다. 각 11개 표본에서 TCP 미전송 및 ACK 대기 합계의 중앙값은 16,384/485,080바이트였습니다. 30Mbps 구간의 root qdisc 대기량은 최초 세 표본 0, 이후 여덟 표본 3,028바이트였습니다. 표본 사이의 순간 최대치와 USB 요청별 완료 지연은 확인되지 않았습니다. iperf3 송신 측 CPU는 16Mbps에서 99.15%, 30Mbps에서 6.04%여서 낮은 목표 속도에서의 페이싱 비용도 비교해야 합니다.

기존 정차 및 연구 보호 조건에서 아래 옵션으로 실행할 수 있습니다. 이전 JSON이 없으면 --baseline과 그 경로를 생략해 주세요.

```sh
python3 -B -m openpilot.tools.nexo_usb.probe --parked-no-research --buffer-test --baseline /tmp/nexo-usb-queue.json
```

기존 paced30과 같은 16KiB 쓰기, 30Mbps 요청, 6초 조건에서 iperf3 -w 32K 및 64K만 비교합니다. iperf3 3.16 src/iperf_tcp.c의 양단 소켓 송수신 버퍼 요청이며 단독 송신 버퍼 효과를 분리할 수 없습니다. client_buffers는 콤마4가 읽은 실제 값이며 Linux에서 요청값의 두 배로 표시될 수 있습니다. 기준 파일에 paced30이 있으면 각 change는 해당 구간 대비 차이입니다. 시험 소켓이 닫히면 설정이 사라집니다. 기존 Jetlink, 커널 및 장치 설정은 변경하지 않습니다.

ss가 지원하면 해당 USB 시험 연결의 ss_notsent(미전송 바이트), ss_unacked(확인 대기 세그먼트)를 추가로 기록합니다. 누락은 0으로 해석하지 않습니다. 부하 중 처리량과 ping, 재전송, CPU를 함께 비교하세요. 이 검사는 지연 완화 가능성을 평가하며 USB 대역폭 상한의 원인을 단독으로 확정하지 않습니다. 당근 원본 carrot-wip d572736421ec8c156ba3fda195bde73468c9679a의 TCP 버퍼 요청은 기존 분석과 동일하며 외부 코드 이식은 없습니다.

검증 환경은 x86_64 로컬 루프백, iperf3 3.16 클라이언트 및 3.9 서버입니다. SSH는 로컬 파이프, ping과 tc 출력은 모의했습니다. 두 버퍼 구간 각각 11개 표본 수집과 기존 paced30 기준 비교를 확인했습니다. 장치 성능 개선 여부는 실제 정차 시험에서 확인해야 합니다.

## 송신 버퍼만 바꾼 JLNK v2 합성 왕복 시험

494ad64 정차 결과는 아래와 같습니다. 각 구간은 30Mbps를 요청한 단일 6초 관측입니다.

| iperf3 요청값 | 수신 Mbps | 평균 ping(ms) | 최대 ping(ms) | TCP 대기량 중앙값(B) | 콤마4 재큐잉 | 송신 iperf CPU |
|---|---:|---:|---:|---:|---:|---:|
| 이전 paced30 | 22.140 | 85.280 | 108.396 | 485080 | 1004 | 6.04% |
| 32KiB | 21.219 | 6.194 | 10.177 | 22632 | 0 | 15.91% |
| 64KiB | 22.320 | 11.075 | 17.159 | 36200 | 0 | 16.43% |

재전송과 양단 드롭은 세 구간 모두 0회였습니다. 콤마4에서 확인한 실제 송수신 버퍼는 64KiB와 128KiB입니다. 양단 버퍼를 함께 바꾼 결과만으로 송신 측 단독 효과나 22Mbps 상한의 원인을 확정할 수 없습니다. 64KiB 조건의 처리량으로 395352바이트 전송에만 약 141.7ms가 필요합니다. 짧은 ping 응답이 20Hz 추론 가능성을 보장하지 않습니다.

기존 정차·시동 OFF·다른 연구 미실행 조건에서만 실행해 주세요.

```sh
python3 -B -m openpilot.tools.nexo_usb.probe --parked-no-research --frame-test
```

이 모드는 iperf3를 실행하지 않습니다. 전용 TCP 55202에서 기본값, 콤마4 SO_SNDBUF 요청 64KiB, 32KiB 순으로 각 20회만 시험합니다. 매 구간 새 연결을 사용하고 Jetson 수신 버퍼는 기본값으로 둡니다. 카메라 및 추론 없이 기본 NEXO v2 요청과 최소 응답 크기에 맞춘 395352바이트 PING과 10356바이트 PONG을 전송합니다. 이전 응답 수신 후 다음 요청을 시작하며 요청 시작 간격은 최소 50ms입니다. send_ms는 로컬 쓰기 함수 반환까지, roundtrip_ms는 전체 응답까지의 시간입니다. over_50ms와 over_150ms는 20Hz 주기와 기존 클라이언트 기본 기한의 초과 횟수입니다. 시험용 제한 시간은 운영 코드의 기한과 독립적입니다. complete는 수집 완료를 의미합니다.

당근 원본 carrot-wip d572736421ec8c156ba3fda195bde73468c9679a tools/jetlink/bench.py(blob 2c0db092a4647530a7ef8e6f655cdc257f0cc401)의 합성 프레임 주기와 왕복 지연 분포 측정 방식을 참고했습니다. 기존 NEXO ncm_display.connect_display_ncm의 비특권 주소·경로 확인과 JetlinkNcmTcpTransport의 송수신 구현을 활용합니다. 외부 소스 복사 없이 기존 MIT 고지를 유지합니다. 시험 서버는 단일 연결에서 고정 길이와 순번만 처리하며 SSH 종료 또는 시간 제한 시 종료합니다. 운영 5599, 7000, N16, DM, HUD 및 차량 기능은 건드리지 않습니다. 합성 시험에는 실제 추론, 영상 변환, HUD 동시 부하가 포함되지 않습니다.

## AGNOS 송신 요청 소진 확인

e51f5a85580f3b3ecb003bd853ccd85c610c6027 정차 합성 왕복 실측입니다. 각 구간에서 송신 소켓 재전송과 양쪽 인터페이스 드롭 증가량은 0입니다.

| 콤마 송신 버퍼 요청 | 왕복 중앙값(ms) | p95(ms) | 50ms 초과 | 150ms 초과 | 콤마 재큐잉 |
|---|---:|---:|---:|---:|---:|
| 기본 | 144.7705 | 148.257 | 20/20 | 1/20 | 60 |
| 64KiB | 147.0525 | 149.002 | 20/20 | 0/20 | 0 |
| 32KiB | 150.437 | 158.138 | 20/20 | 12/20 | 0 |

재큐잉을 줄여도 왕복시간이 개선되지 않아 운영 버퍼를 유지합니다. 요청만 초당 20개 보내려면 63.25632Mbps가 필요합니다. 이 수치에는 헤더 외의 네트워크 비용, 응답, 처리 시간과 HUD가 빠져 있습니다.

commaai/agnos-builder master 이력 c58d12b539d863edcec0f2daabda43604d7d9b38 (VERSION 18.4)의 서브모듈 commaai/agnos-kernel-sdm845 a587fa59fb034d1182bc3fb089e804a4caad4109를 참고했습니다. GPL-2.0 커널 소스는 복사하지 않았습니다. 실제 기기의 바이너리 일치 여부는 미확인입니다.

- drivers/usb/gadget/function/u_ether.c 122–143, 467, 1648행에서 SuperSpeed 송신 요청 할당 목표는 2 × qmult × tx_qmult입니다. 관측한 qmult 5와 소스 기본 tx_qmult 2라면 20개입니다. 실제 할당 수는 별도 확인이 필요합니다.
- 820–868행에서 송신 진입을 기록하고 마지막 요청을 가져가면 tx_throttle을 증가시키며 네트워크 큐를 정지합니다. NTB 집계 처리 전에 기록하므로 이 횟수만으로 정지 시간이나 DWC3 지연을 계산할 수 없습니다. f_ncm.c의 집계 타이머 설정은 300µs입니다.
- 정차 및 연구 미실행 조건에서만 기존 명령에 --driver-test 하나를 지정합니다. /VERSION, /sys/module/u_ether/parameters/tx_qmult 및 /sys/kernel/debug/uether_rndis/status를 읽습니다. 상태 파일을 읽지 못하면 SSH와 부하 전에 중단합니다. 권한을 바꾸거나 카운터를 초기화하지 마세요.
- 기본 버퍼 20회 한 구간에서 uether_delta.tx_throttle과 tx_pkts_rcvd를 확인합니다. 상태 파일에 인터페이스 이름이 없으므로 comma.root_packets_delta와 트래픽 규모를 대조하세요. 두 값의 측정 구간과 계층이 다르고 다른 트래픽도 포함될 수 있습니다. 패킷 증가가 없거나 카운터 역행이 관측되면 중단합니다.

## 일반 권한으로 송신 완료와 수신 간격 비교

dffa5e4133da65b147fd64e5a45b825bc3c6a914 실차 로그에서 AGNOS 18.4, qmult 5, tx_qmult 2를 확인했습니다. 할당 목표는 20개이며 실제 잔여 요청 수는 알 수 없습니다. debugfs 상태 파일에 PermissionError가 발생해 부하 전에 중단했습니다. 앞선 기본 버퍼 20회에서 콤마 tx_packets는 767, Jetson rx_ntbs는 763 증가했습니다. 측정 범위가 달라 일대일로 대응시키거나 차이를 손실로 해석할 수 없습니다.

위 정차·시동 OFF·연구 미실행 조건에서 다음 모드 하나만 사용하세요.

```sh
python3 -B -m openpilot.tools.nexo_usb.probe --parked-no-research --timing-test
```

기존 당근 bench.py의 단조 시계 측정 방식과 NEXO 합성 PING/PONG을 활용합니다. 새 관측 코드는 표준 라이브러리만 추가로 사용합니다. 기본 소켓 설정으로 20회 한 구간만 전송합니다. debugfs를 열거나 권한을 변경하지 않습니다.

- AGNOS u_ether.c 589–618행에서 tx_complete가 tx_packets를 증가시킵니다. tx_timing은 usb0의 이 값이 증가한 표본을 기록합니다. units는 관측한 증가량의 합입니다. 다른 통신도 포함될 수 있습니다. tx_poll_ms는 약 1ms를 목표로 한 실제 표본 간격입니다. 긴 간격과 묶음 증가는 관측 프로세스 스케줄링의 영향도 받습니다.
- recv_timing은 Jetson에서 각 recv_into 반환을 기록합니다. units는 수신 바이트 합계이며 7,907,040이어야 합니다. TCP는 여러 블록을 한 번에 반환하거나 나누어 반환할 수 있습니다.
- gap_ms는 프레임 내부 관측 간격, span_ms는 프레임별 최초부터 최종 관측까지의 시간입니다. 관측이 두 번 미만이면 해당 구간은 null입니다. 양쪽 시계는 독립적입니다. 전송 초기 대기와 응답 시간은 span_ms에 포함되지 않습니다. 두 분포만으로 tx_throttle, IRQ 지연 또는 단방향 전송 시간을 확정하지 마세요.

## TCP 확인 응답 영향 분리

af5cf92ca7ae95dd0cdc907695e26e51b7155825 정차 실측에서 20회 왕복 중앙값은 145.114ms, Jetson 첫 수신부터 마지막 수신까지 중앙값은 135.420ms였습니다. 송신 완료 관측 폭의 중앙값은 138.2135ms였습니다. 콤마 표본 간격이 최대 11.769ms여서 10ms 초과 송신 관측 간격 3건을 USB 정지로 판정할 수 없습니다. Jetson에서는 수신 간격이 최대 9.016ms였습니다. 양쪽 드롭 증가량과 측정 소켓 재전송은 0이었습니다.

Jetson tx_ntbs와 tx_reason_timeout은 모두 633 증가했습니다. Linux v5.15 drivers/net/usb/cdc_ncm.c 1375–1393, 1494–1505행에서 후자는 집계 타이머에 의한 송신 사유입니다. 통신 실패 횟수가 아니며 ACK 전용 카운터도 아닙니다. 이 구간의 Jetson tx_timer_usecs는 400입니다.

정차·시동 OFF·Offroad·연구 미실행 조건에서 다음 단독 모드로만 시험합니다.

```sh
python3 -B -m openpilot.tools.nexo_usb.probe --parked-no-research --udp-test
```

기존 USB 경로 검사와 일회용 iperf3 서버를 재사용합니다. TCP 제어 연결과 UDP 데이터는 55201 포트를 이용합니다. 정방향 UDP 데이터그램 1400바이트, 목표 30Mbps, 3초 한 구간입니다. TCP 확인 응답과 혼잡 제어가 없는 데이터 경로를 비교하며 Jetlink 운영 프로토콜은 그대로 유지합니다. iperf3를 외부 실행하며 소스를 복사하지 않았습니다. 기존 MIT 고지를 유지합니다.

로컬 iperf3 3.16 클라이언트와 3.9 서버에서 클라이언트의 손실 0과 서버의 누락 55가 동시에 관측됐습니다. 서버 JSON의 수신 바이트가 0인 경우도 있었습니다. 따라서 클라이언트 sum_received.bytes와 서버의 측정 시간으로 수신 Mbps를 구하고 서버 누락, 송수신 개수 차이와 클라이언트 손실 보고를 별도로 보존합니다. 차이에는 종료 시 미도착분도 포함될 수 있습니다. 손실 또는 개수 차이가 있으면 구간 종료 시 aborted로 기록합니다. 재시도하지 마세요.

수신 속도가 무손실로 22Mbps를 크게 넘으면 TCP 경로와 패킷 집계 차이를 우선 비교합니다. 수신 속도가 낮으면 실제 송신 속도와 양쪽 CPU·드롭·NTB부터 확인합니다. UDP 시험만으로 병목 위치나 20Hz 가용성을 확정할 수 없습니다.

## 저장된 UDP 결과 재분석

실차에서 e44edf30a64d6646010320362bb6a842ca54a0e0로 수집한 보고서는 iperf3 종료 코드가 0이고 원본 표준 출력과 파싱된 JSON이 일치했습니다. 기존 검사에서 송신 패킷 수와 바이트 수가 정확히 일치해야 한다는 조건 때문에 지표를 출력하기 전에 중단됐습니다. 아래 명령은 저장된 보고서 하나를 읽습니다. 터미널 프롬프트를 포함한 텍스트도 지원합니다. SSH 연결이나 장치 설정 변경, 재전송 시험은 없습니다.

```sh
python3 -B -m openpilot.tools.nexo_usb.udp_report /tmp/nexo-udp-e44edf30-result.log
```

원본이 중단됐거나 카운터가 불일치하면 지표를 출력해도 종료 코드는 1입니다. 원본에 담긴 iperf 쿠키와 장치 정보는 공유하지 마세요.

| 항목 | 콤마 송신 | Jetson 수신 |
|---|---:|---:|
| 보고된 패킷 수 또는 최종 순번 | 6,275 | 6,270 |
| 구간별 바이트 합계 | 8,783,600 | 8,778,000 |
| 1,400바이트 단위 환산 | 6,274 | 6,270 |
| 측정 시간 | 3.011107초 | 3.178185초 |
| 유효 속도 | 23.337Mbps | 22.096Mbps |

송신 1개 집계 불일치와 양단 4개 분량 차이를 분리합니다. 서버 순번 누락은 0이며 마지막 순번 이후의 손실이나 종료 시 미수신 여부는 알 수 없습니다. 각 구간 합계와 최종 바이트가 다르거나 패킷 수가 맞지 않으면 통과시키지 않습니다. 서버 3.9의 최종 sum.bytes는 0이므로 클라이언트 sum_received.bytes와 서버의 구간별 수신량 합계를 비교합니다.

서버 수신 속도는 처음 세 구간에서 각각 21.614, 22.288, 22.355Mbps였고 마지막 0.178126초에도 495,600바이트를 받았습니다. 서로 다른 시계를 사용하므로 양쪽 측정 시간 차이를 단방향 지연으로 해석하지 않습니다. TCP 목표 30Mbps 시험의 22.14Mbps와 유사해 TCP ACK만으로 상한을 설명하기 어렵습니다. UDP의 콤마 재큐잉은 44회, 양단 인터페이스 오류와 드롭 증가량은 0입니다. 공통 송신 경로의 대기 위치와 USB 호스트 수신 지연은 미분리 상태입니다.

- esnet/iperf 3.16 f9481e1cd35159929458513692e4a8f9fdd1bd6f의 src/iperf_udp.c 221–264행은 쓰기 전에 순번을 증가시키고 쓰기가 끝나면 바이트를 더합니다. src/iperf_client_api.c 706–727행에서 종료 시 송신 스레드를 취소할 수 있습니다. 해당 순서로 집계 차이가 생길 가능성이 있으나 이번 실행의 취소 시점은 알 수 없습니다.
- esnet/iperf 3.9 1f8fb13297f3e3e40169ebcd12e171167e394473의 src/iperf_udp.c 96–170행은 수신 바이트와 최고 순번, 순번 누락을 따로 집계합니다. 두 버전은 BSD 3-Clause 조건을 확인하고 참조만 했습니다.
- 당근 원본 d572736421ec8c156ba3fda195bde73468c9679a의 tools/jetlink/usb_priority.py는 실시간 스케줄링 변경을 포함해 이번 판독에 적용하지 않았습니다. 기존 MIT 진단 코드와 일회용 서버를 재사용했습니다.

### 기술 자문 초안

SuperSpeed CDC NCM에서 Linux 4.9 DWC3 gadget → Linux 5.15 cdc_ncm 방향이 TCP와 UDP 모두 약 22Mbps이고 반대 방향 TCP는 359Mbps입니다. 정방향 UDP에서 NTB당 약 13KB, 인터페이스 드롭 증가 0, gadget 재큐잉 44회가 관측됩니다. debugfs 접근과 커널 설정 변경 없이 gadget의 송신 요청 대기와 호스트 URB 재제출 지연을 구분할 수 있는 검증된 읽기 전용 관측 지표가 있을까요? FunctionFS와 NCM에 공통으로 적용 가능한 진단 사례가 있다면 근거 소스도 부탁드립니다.

## 기본 AI 추론 요청 무손실 전송 실험

이 실험은 NEXO의 기존 driving_supercombo.onnx (SHA256 f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5)와 고정된 Jetlink v2 추론 계약만 대상으로 합니다. N16 엔진, 모델 그래프, 카메라 경로, 제어 출력 및 차량용 데몬은 바꾸지 않습니다.

- 당근 원본 ajouatom/openpilot carrot-wip d572736421ec8c156ba3fda195bde73468c9679a의 third_party/jetlink/jetlink/block_codec.py (959782b3b854f6c128ecc890cd873e33d3683f80)에서 시스템 LZ4 호출과 크기 제한, 원본 전송 방식을 이식했습니다. 같은 디렉터리의 client.py (77f4ab2c5a15d4f2d6f41feef20fb97fb2e60c1d), server/session.py (f4480bcd1cbcbd69979851088f055f4bc07f9f20)의 협상 방식을 참고했습니다. MIT 고지는 openpilot/tools/jetson/LICENSE.jetlink에 있습니다.
- 고정한 carrot-jetson main d0dc96fa32410403dfb2fefff3e2909c11ec109b의 server/session.py (1f2c1ba148df708c1134ef9bef4d224be4393702)는 고정 길이만 받습니다. 기존 queues.py (87095fc02fe557628f18493ac02100295a05e9c2) 호출 전에 원래 요청을 복원합니다. 원본의 stateful 계약을 가정하지 않고 NEXO 전용 HELLO 키를 양쪽이 명시한 세션에서만 사용합니다.
- lz4는 시스템 liblz4 (BSD-2-Clause)를 사용합니다. LZ4만으로 사진 입력 전송이 50ms를 넘어 delta_zstd를 추가했습니다. 기존 프로젝트 의존성인 python-zstandard (시험 버전 0.26.0, BSD-3-Clause)를 사용합니다. 설치나 시스템 설정 변경은 수행하지 않습니다.
- delta_zstd는 두 카메라의 393216바이트를 256열씩 독립적으로 차분한 뒤 Zstandard level 1로 압축합니다. 각 행의 첫 픽셀과 나머지 2096바이트의 상태 입력은 그대로 유지합니다. 이전 프레임에 의존하지 않습니다.
- 압축된 INFER_REQ에는 내부 플래그 0x10과 원본 추론 헤더 및 데이터의 CRC32를 사용합니다. CRC는 오류 감지용이며 인증 기능이 없습니다. 계약 크기, 복원 길이와 CRC가 맞지 않으면 큐 갱신 전에 연결을 실패 처리합니다. 1024바이트 이상 절약되지 않으면 해당 요청만 원본으로 보냅니다. 압축에도 기존 150ms 기한을 적용합니다.
- 기본 클라이언트는 협상을 요청하지 않습니다. Jetson 측도 기본적으로 비활성입니다. 기존 HUD, 업로드 금지, 모델 SHA 확인, 상주 엔진 제한을 유지합니다.

### 개발 PC에서 검증

CARROT_JETSON에 위 커밋의 로컬 체크아웃을 지정하고 ONNX, ONNX Runtime, Pillow, NumPy, liblz4, zstandard를 갖춘 테스트 환경에서 실행합니다. pytest에서 skip은 통과 근거가 될 수 없습니다.

```sh
python3 -m pytest -s -q -rs -o addopts='' --confcutdir=openpilot openpilot/selfdrive/modeld/tests/test_jetlink_ncm_server.py -k native_lossless_onnx_replay
```

실제 TCP 루프백과 기존 Carrot 세션에서 모델을 세 경로로 각각 140회 실행했습니다. 매 경로마다 큐를 새로 만들고 각 출력의 hidden_state를 독립적으로 다음 입력에 반영했습니다. 동일한 테스트 사진의 이동·반전 112회, 단색 14회, 난수 14회입니다. 원본 ONNX Runtime 1.32.0 CPU, 그래프 최적화 비활성 조건에서 매 프레임의 입력 해시와 2576개 출력의 바이트가 일치했습니다.

| 경로 | 사진 요청 중앙값(B) | 사진 p95(B) | 전체 평균(B) | 전체 p95(B) |
|---|---:|---:|---:|---:|
| 기본 | 395352 | 395352 | 395352 | 395352 |
| LZ4 | 162061 | 162539 | 169543 | 395352 |
| 차분 + Zstandard | 103020.5 | 103613 | 122206 | 395352 |

사진은 저장소의 tinygrad_repo/test/models/efficientnet/car.jpg 한 장입니다. 두 실제 카메라의 연속 주행 영상에 대한 예측에는 사용할 수 없습니다. 실제 20Hz, USB 처리량 개선, GPU 동등성 또는 주행 승인을 의미하지 않습니다. CPU 재생 테스트에서만 응답 기한을 5초로 설정합니다.

### 별도 시험 장비에서만 실행

실사용 배포는 보류합니다. 동일 소스의 별도 연구용 NCM 서버 프로세스에만 NEXO_JETLINK_BENCH_CODEC=delta_zstd 또는 lz4가 지정되고 보호된 기존 기본 TensorRT 엔진이 이미 상주해 있어야 합니다. 기존 서비스 재시작, 장치 쓰기 보호 해제, HUD 소유자 전환, 타 연구 중단은 하지 마세요. 차량이 안전하게 주차되고 시동 OFF, Offroad 확인, 다른 연구와 HUD 및 추론 클라이언트가 실행되지 않는 경우에만 연구용 콤마 체크아웃에서 실행합니다. 양쪽 코덱과 콤마의 테스트 사진 및 Pillow가 필요합니다.

```sh
python3 -B -m openpilot.tools.nexo_usb.inference --parked-no-research --codec delta_zstd
```

협상이나 엔진 확인에 실패하면 추론을 시작하지 않습니다. 준비 2회 후 시험용 사진 입력 20회의 전송량, 왕복 시간, GPU 및 서버 처리 시간을 출력합니다. 결과를 차량에 게시하지 않습니다. complete는 시험 수집 완료만 뜻합니다.

## HUD가 켜져 있을 때 기본 모델의 TensorRT 빌드 기록 확인

`fd2873d0` 실장치에서 HUD 전용 설치와 현재 기본 모델 엔진 부재가 확인됐습니다. 기존 요약의 `conv_gelu_tactic_unavailable`만으로는 해당 모델의 실패인지 판별할 수 없습니다. 정차, 시동 OFF, Offroad, 다른 연구 미실행 상태에서만 콤마4에서 아래 명령을 사용합니다.

```sh
python3 -B -m openpilot.tools.nexo_usb.trt_evidence --parked-no-research
```

기존 USB 경로와 엄격한 SSH 인증을 사용합니다. 콤마4 원본 ONNX의 SHA를 확인하고 Jetson에서는 설치된 모델과 엔진을 열지 않고 저장된 진단 JSON만 읽습니다. HUD나 AI 소켓에 연결하지 않습니다. 서버 전환, 시험 시작, 설정 변경, 자동 재시도는 없습니다. 콤마4의 Offroad 조건이 해제되면 SSH 수집을 중단합니다. 다른 연구의 동작 여부는 자동으로 판단하지 못합니다.

- `builds`의 `full_sha`는 빌드 기록의 모델 SHA 전체와 파일명 접두사가 기준에 일치합니다. `prefix_only`는 파일명만 일치하고 `sha_conflict`와 `filename_conflict`는 기록이 충돌합니다. 후자의 세 경우에는 현재 모델의 오류로 단정하지 않습니다.
- `pair_rejection_same_line`은 한 줄에 두 노드명과 구현 선택 실패 문구가 모두 있는지 나타냅니다. 로그가 잘리거나 줄이 나뉘면 확인되지 않을 수 있습니다. 코드 10, 메모리 경고, 워크스페이스 크기만으로 원인을 확정할 수 없습니다.
- `preparations`에는 보호 빌드 기록을, `experiment_runs`와 `trials`에는 같은 원본 모델에서 파생된 별도 시험 기록을 표시합니다. `run`은 이번 수집에서만 유효한 그룹 번호입니다. 개별 시험의 `state`를 확인하세요. 상위 `passed`는 결과 수집 완료를 뜻하며 `running`은 과거 기록일 수 있습니다. 부분 그래프나 변형된 연산의 성공은 원본 전체 모델의 성공을 보장하지 않습니다.
- 각 디렉터리에서 최대 1,024개 항목을 살펴보고 빌드 8개, 보호 준비 8개, 독립 실험 16개까지 읽습니다. `limited`, `unreadable`, `unmatched`와 빈 목록을 구분하세요. 누락된 기록은 시험 미실시의 증거가 아닙니다. 이 결과는 기본 모델 전용이며 N16 성능이나 실제 주행 승인과 무관합니다.

참고한 경로는 세 저장소의 `third_party/jetlink/jetlink/server/backends/trt/build.py`입니다. ajouatom/openpilot carrot-wip `d572736421ec8c156ba3fda195bde73468c9679a`와 fallen8angel/openpilot_Carrot carrot-wip `606506bdbf15d506b0b5d50c7359dad0a839c8c1`의 blob은 `cd750be7aa5fa4639451d03346f1797950458270`입니다. 고정된 fallen8angel/carrot-jetson main `d0dc96fa32410403dfb2fefff3e2909c11ec109b`의 blob은 `94bdb94b1a5d01ba2d3076618d15049d5f6c44ef`입니다. 저장 방식 차이를 확인했으며 빌더와 정밀도 설정은 유지했습니다. Jetlink MIT 고지를 유지하고 외부 코드를 새로 복사하지 않았습니다. NEXO의 `manage.record`, `build_failure_diagnosis`, `trt_diagnostics.classify_failure`, `engine_experiments.TRIALS`와 기존 USB 진단 함수를 재사용합니다.
