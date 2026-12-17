import json
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from openpilot.tools.nexo_usb import probe as p


def test_remote_source(monkeypatch):
  monkeypatch.setenv('NEXO_JETSON_SSH_TARGET', p.lte_share.TARGET)
  monkeypatch.setattr(p.subprocess, 'run', lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout='hostname ' + p.JETSON))
  args = p.remote(None)
  assert 'StrictHostKeyChecking=yes' in args and 'jetlink@192.168.100.250' in args
  source = shlex.split(args[-1])[-1]
  env = {}
  exec(source.removesuffix('host()'), env)
  assert env['PORT'] == p.PORT
  assert env['parse_driver_stats']('rx_ntbs: 7') == {'rx_ntbs': 7}
  env['optional'] = lambda *args: '[{"dev": "lo"}]'
  with pytest.raises(RuntimeError):
    env['host']()


def test_guard(monkeypatch):
  monkeypatch.setattr(p.lte_share, 'offroad', lambda: False)
  with pytest.raises(RuntimeError, match='Offroad'):
    p.guard()
  monkeypatch.setattr(p.lte_share, 'offroad', lambda: True)
  monkeypatch.setattr(p, 'os', SimpleNamespace(lstat=lambda _: True))
  with pytest.raises(RuntimeError, match='Jetlink'):
    p.guard()

  def missing(_):
    raise FileNotFoundError
  monkeypatch.setattr(p, 'os', SimpleNamespace(lstat=missing))
  monkeypatch.setattr(p, 'read', lambda _: 'high-speed')
  with pytest.raises(RuntimeError, match='SuperSpeed'):
    p.guard()
  monkeypatch.setattr(p, 'read', lambda path: {'current_speed': 'super-speed', 'state': 'configured', 'carrier': '1'}[path.name])
  p.guard()


def test_abort_during_load(monkeypatch):
  states = iter([True, False])

  def check():
    if not next(states):
      raise RuntimeError('onroad')
  monkeypatch.setattr(p, 'guard', check)
  with pytest.raises(RuntimeError, match='onroad'), p.child([sys.executable, '-c', 'import time; time.sleep(20)']) as load:
    p.wait_load(load, 6)
  assert load.poll() is not None


def test_large_json_does_not_block(monkeypatch):
  monkeypatch.setattr(p, 'guard', lambda: None)
  with p.child([sys.executable, '-c', 'print("a"*200000)']) as load:
    assert len(p.wait_load(load, 1)) == 200001


def test_counter_evidence():
  a = dict(state='observed', interface='usb0', carrier='1', boot_id='a', interface_index=2,
           sample_mono=1, cpu_irq={'stat/cpu0': [1, 0, 0, 1, 0], 'softirqs/NET_RX': [2]}, available_kib=42,
           qdisc='backlog 0b 0p requeues 7751', totals=dict(rx_errors=1, tx_dropped=0, rx_packets=10, rx_bytes=1000), driver_stats={'totals': {'rx_ntbs': 1}})
  b = dict(a, sample_mono=7, qdisc='backlog 0b 0p requeues 7758', totals=dict(a['totals'], rx_packets=16, rx_bytes=7000),
           cpu_irq={'stat/cpu0': [2, 0, 0, 4, 0], 'softirqs/NET_RX': [7]}, driver_stats={'totals': {'rx_ntbs': 3}})
  row = p.summarize(a, b)
  assert row['root_requeues_delta'] == 7
  assert row['rx_packets_per_ntb'] == 3 and row['rx_bytes_per_ntb'] == 3000
  assert row['cpu_busy_pct']['stat/cpu0'] == 25 and row['irq_delta']['softirqs/NET_RX'] == [5]
  for changed in [dict(boot_id='b'), dict(interface_index=3), dict(sample_mono=40), dict(driver_stats={'totals': {'rx_ntbs': 0}})]:
    with pytest.raises(ValueError):
      p.summarize(a, dict(b, **changed))


def test_metrics():
  data = {'start': {}, 'end': {'sum_sent': {'retransmits': 361}, 'sum_received': {'bits_per_second': 359e6}}}
  row = p.metrics(data, '0% packet loss\nrtt min/avg/max/mdev = 1/2/3/0.1 ms')
  assert (row['retransmits'], row['mbps'], row['ping_ms']['avg']) == (361, 359, 2)
  with pytest.raises(ValueError):
    p.metrics(data, '100% packet loss')


def test_cases_and_comparison(tmp_path, monkeypatch):
  assert p.cases(False, 0) == [('forward', []), ('mss700', ['-M', '700'])]
  assert len(p.cases(True, 60)) == 65
  baseline = tmp_path / 'old.json'
  baseline.write_text(json.dumps(dict(status='complete', trials=[dict(case='forward', mbps=20, ping_ms={'avg': 3}, ping_loss_pct=0)])))
  args = SimpleNamespace(udp_test=False, timing_test=False, driver_test=False, frame_test=False, buffer_test=False, queue_test=False, matrix=False,
                         repeat=0, baseline=baseline, identity=None)
  monkeypatch.setattr(p, 'guard', lambda: None)
  monkeypatch.setattr(p, 'require_usb_route', lambda _: None)
  monkeypatch.setattr(p, 'settings', lambda _: {})
  monkeypatch.setattr(p.bench_pressure, 'driver_evidence', lambda _: {'quality': 'verified', 'interface': 'usb0'})
  delta = dict(rx_errors=0, tx_errors=0, rx_dropped=0, tx_dropped=0)
  monkeypatch.setattr(p, 'trial', lambda name, *_: dict(case=name, mbps=22, ping_ms={'avg': 2}, ping_loss_pct=0,
                                                      comma={'delta': delta}, jetson={'delta': delta}))
  report = {'trials': []}
  p.run(args, report)
  assert report['status'] == 'complete' and report['trials'][0]['change']['mbps'] == 2
  delta['rx_errors'] = 1
  report = {'trials': []}
  with pytest.raises(RuntimeError):
    p.run(args, report)
  assert len(report['trials']) == 1


def test_deadline(monkeypatch):
  monkeypatch.setattr(p, 'guard', lambda: None)
  with pytest.raises(TimeoutError), p.child([sys.executable, '-c', 'import time; time.sleep(5)']) as load:
    p.wait_load(load, -5)
  assert load.returncode is not None


def test_framing():
  pytest.importorskip('onnx')
  from openpilot.tools.nexo_usb.framing import measure
  result = measure()
  assert (result['request_bytes'], result['response_min_bytes']) == (395352, 10356)
  assert result['forward_mbps_20hz'] == pytest.approx(63.25632)


def test_ssh_loss_stops_load(monkeypatch):
  monkeypatch.setattr(p, 'guard', lambda: None)
  with pytest.raises(RuntimeError, match='SSH'), p.child([sys.executable, '-c', 'import time; time.sleep(5)']) as load:
    p.wait_load(load, 6, peer=SimpleNamespace(poll=lambda: 255))
  assert load.returncode is not None


def test_trusted_management_alias(tmp_path, monkeypatch):
  config = tmp_path / 'config'
  config.write_text('Host nexo-jetson\n  HostName 192.168.100.250\n  User jetlink\n' +
                    '  UserKnownHostsFile /example/trusted\n  IdentityFile /example/id\n')
  monkeypatch.setenv('NEXO_JETSON_SSH_TARGET', 'nexo-jetson')
  run = subprocess.run

  def isolated(args, **kwargs):
    assert '-F' not in args and '-G' in args
    return run(['ssh', '-F', str(config), *args[1:]], **kwargs)
  monkeypatch.setattr(p.subprocess, 'run', isolated)
  cmd = p.ssh_command(None)
  assert cmd[-1] == 'nexo-jetson' and 'Hostname=' + p.JETSON in cmd
  output = isolated([*cmd[:-2], '-G', *cmd[-2:]], capture_output=True, text=True, check=True).stdout
  assert 'userknownhostsfile /example/trusted' in output and 'identityfile /example/id' in output
  assert 'stricthostkeychecking yes' in output or 'stricthostkeychecking true' in output
  config.write_text('Host nexo-jetson\n  HostName 192.168.100.251\n')
  with pytest.raises(p.ssh.SSHFailure, match='SSH_CONFIG_INVALID'):
    p.ssh_command(None)


@pytest.mark.parametrize(('message', 'code'), [
  ('No ED25519 host key is known for 192.168.100.250 and you have requested strict checking.', 'SSH_HOST_KEY_UNKNOWN'),
  ('REMOTE HOST IDENTIFICATION HAS CHANGED!', 'SSH_HOST_KEY_CHANGED'),
  ('Permission denied (publickey)', 'SSH_AUTH_DENIED'),
])
def test_auth_fails_before_load(monkeypatch, message, code):
  monkeypatch.setattr(p, 'guard', lambda: None)
  monkeypatch.setattr(p, 'require_usb_route', lambda _: None)
  monkeypatch.setattr(p, 'remote', lambda _: ['ssh', 'target', 'script'])

  def reject(args, **kwargs):
    assert args == ['ssh', 'target', 'true']
    return SimpleNamespace(returncode=255, stderr=message)
  monkeypatch.setattr(p.subprocess, 'run', reject)
  with pytest.raises(p.ssh.SSHFailure, match=code) as error:
    p.trial('forward', [], None)
  assert message not in str(error.value) and not error.value.diagnosis['settings_changed']


def test_keep_controller_open_through_delayed_large_report(monkeypatch):
  monkeypatch.setattr(p, 'guard', lambda: None)
  script = """
import json, select
print('ready', flush=True)
if select.select([0], [], [], .15)[0]:
  raise SystemExit(2)
print(json.dumps({'result': 'a'*200000}))
"""
  with p.child([sys.executable, '-c', script]) as peer:
    p.read_peer(peer, ready=True)
    assert p.read_peer(peer)['result'] == 'a'*200000
    assert peer.returncode == 0 and not peer.stdin.closed


def test_wait_for_report_stays_bounded(monkeypatch):
  monkeypatch.setattr(p, 'guard', lambda: None)
  with pytest.raises(TimeoutError, match='report deadline'), p.child([sys.executable, '-c', 'import time; time.sleep(5)']) as peer:
    p.read_peer(peer, timeout=.1)
  assert peer.returncode is not None


def test_partial_iperf_retained_on_remote_exit(monkeypatch):
  monkeypatch.setattr(p, 'guard', lambda: None)
  monkeypatch.setattr(p, 'require_usb_route', lambda _: None)
  monkeypatch.setattr(p, 'remote', lambda _: ['sh', '-c', 'echo ready; exit 1'])
  monkeypatch.setattr(p, 'snapshot', lambda _: {})
  monkeypatch.setattr(p, 'summarize', lambda *_: {'root_requeues_delta': 7})
  raw = json.dumps({'start': {'tcp_mss': 700}, 'end': {'sum_received': {'bits_per_second': 22e6}, 'sum_sent': {'retransmits': 0}}})
  launch = p.child

  def local(args):
    if args[0] == 'iperf3':
      return launch([sys.executable, '-c', f'print({raw!r})'])
    if args[0] == 'ping':
      return launch([sys.executable, '-c', "print('0% packet loss = 1/2/3/0.1 ms')"])
    return launch(args)
  monkeypatch.setattr(p, 'child', local)
  monkeypatch.setattr(p, 'wait_load', lambda proc, *_: proc.communicate(timeout=2)[0])
  partial = {}
  with pytest.raises(RuntimeError, match='Jetson observation failed'):
    p.trial('mss700', ['-M', '700'], None, partial)
  assert partial['tcp_mss'] == 700 and partial['tcp_mss_source'] == 'requested'
  assert partial['mbps'] == 22 and partial['comma']['root_requeues_delta'] == 7 and 'jetson' not in partial


def test_queue_test_is_separate():
  assert p.cases(False, 0, True) == [('paced16', ['-l', '16K', '-b', '16M']), ('paced30', ['-l', '16K', '-b', '30M'])]
  for matrix, repeat in [(True, 0), (False, 1)]:
    with pytest.raises(ValueError):
      p.cases(matrix, repeat, True)


def test_queue_sample(monkeypatch):
  peer = f'FA64A8C0:{int(p.PORT):04X}'
  monkeypatch.setattr(p, 'read', lambda _: f'1: 7F64A8C0:AAA1 {peer} 01 00010000:0\n2: 7F64A8C0:AAA2 {peer} 01 0000000A:0\n' +
                      f'3: 7F64A8C0:AAA3 {peer} 06 00020000:0\n4: 7F64A8C0:AAA4 0100007F:FFFF 01 FFFFFFFF:0')
  monkeypatch.setattr(p.subprocess, 'check_output', lambda *a, **kw: 'qdisc pfifo_fast 0: root refcnt 2\n backlog 200Kb 128p requeues 9713')
  assert p.queue_sample(.5) == {'elapsed_s': .5, 'packets': 128, 'backlog': '200Kb', 'requeues': 9713,
                                'tcp_outstanding_bytes': 65546}
  monkeypatch.setattr(p, 'read', lambda _: None)
  monkeypatch.setattr(p.subprocess, 'check_output', lambda *a, **kw: 'not available')
  assert p.queue_sample(1) == {'elapsed_s': 1}


def test_paced_abort_cleans_up(monkeypatch):
  def fail():
    raise RuntimeError('onroad')
  monkeypatch.setattr(p, 'guard', fail)
  args = [sys.executable, '-c', 'import time; time.sleep(5)']
  with p.child(args) as load, p.child(args) as ping:
    with pytest.raises(RuntimeError, match='onroad'):
      p.paced_load(load, None, ping, {})
    assert load.wait(timeout=1) != 0 and ping.wait(timeout=1) != 0


def test_buffer_cases_are_isolated():
  assert p.cases(False, 0, buffer_test=True) == [
    ('buffer32', ['-l', '16K', '-b', '30M', '-w', '32K']),
    ('buffer64', ['-l', '16K', '-b', '30M', '-w', '64K'])]
  for args in [(True, 0, False), (False, 1, False), (False, 0, True)]:
    with pytest.raises(ValueError):
      p.cases(*args, buffer_test=True)


def test_buffer_reference_and_missing_readback(tmp_path, monkeypatch):
  baseline = tmp_path / 'queue.json'
  baseline.write_text(json.dumps(dict(status='complete', trials=[
    dict(case='paced30', mbps=22.14, ping_ms={'avg': 85.28}, ping_loss_pct=0, retransmits=0)])))
  args = SimpleNamespace(udp_test=False, timing_test=False, driver_test=False, frame_test=False, buffer_test=True, queue_test=False, matrix=False,
                         repeat=0, baseline=baseline, identity=None)
  monkeypatch.setattr(p, 'guard', lambda: None)
  monkeypatch.setattr(p, 'require_usb_route', lambda _: None)
  monkeypatch.setattr(p, 'settings', lambda _: {})
  monkeypatch.setattr(p.bench_pressure, 'driver_evidence', lambda _: {'quality': 'verified', 'interface': 'usb0'})
  side = dict(delta=dict(rx_errors=0, tx_errors=0, rx_dropped=0, tx_dropped=0))
  valid = True

  def trial(name, options, *_):
    size = int(options[-1][:-1]) * 1024
    return dict(case=name, mbps=21.14, ping_ms={'avg': 10.28}, ping_loss_pct=0, retransmits=0,
                comma=side, jetson=side, queue_samples=[{'packets': 0}],
                client_buffers=dict(sock_bufsize=size, sndbuf_actual=size*2 if valid else None, rcvbuf_actual=size*2))
  monkeypatch.setattr(p, 'trial', trial)
  report = {'trials': []}
  p.run(args, report)
  assert 'mss700_rate_ratio' not in report and report['status'] == 'complete'
  assert [r['change']['avg_ms'] for r in report['trials']] == [-75, -75]
  valid = False
  report = {'trials': []}
  with pytest.raises(RuntimeError, match='unverified'):
    p.run(args, report)
  assert len(report['trials']) == 1


def test_ss_only_retains_counters(monkeypatch):
  monkeypatch.setattr(p, 'read', lambda _: None)
  monkeypatch.setattr(p.subprocess, 'check_output', lambda *a, **kw: 'peer unacked:4 notsent:1700\npeer unacked:1')
  assert p.queue_sample(1) == {'elapsed_s': 1, 'ss_unacked': 5, 'ss_notsent': 1700}


@pytest.mark.parametrize('timing', [False, True])
def test_frame_probe_real_loopback(monkeypatch, timing):
  from openpilot.selfdrive.modeld.jetlink import ncm_transport as ncm
  monkeypatch.setattr(p, 'COMMA', '127.0.0.1')
  monkeypatch.setattr(p, 'JETSON', '127.0.0.1')
  with p.socket.socket() as tmp:
    tmp.bind((p.JETSON, 0))
    monkeypatch.setattr(p, 'FRAME_PORT', tmp.getsockname()[1])
  monkeypatch.setattr(p, 'guard', lambda: None)
  monkeypatch.setattr(ncm, 'comma_interface', lambda: 'usb0')
  monkeypatch.setattr(p, 'require_usb_route', lambda _: None)
  monkeypatch.setattr(p.socket, 'if_nametoindex', lambda _: 1)
  monkeypatch.setattr(p, 'ssh_command', lambda _: ['sh', '-c'])
  source = shlex.split(p.remote(None, 'timing' if timing else True)[-1])[-1]
  entry = "host('timing')" if timing else 'host(True)'
  assert source.endswith(entry)
  source = source.removesuffix(entry) + f"print(json.dumps(frame_server({timing})))"
  if timing:
    values = iter(range(100000))
    monkeypatch.setattr(p.Path, 'read_text', lambda _: str(next(values)))
  for size in ([0] if timing else [0, 65536, 32768]):
    row = {'case': 'frame_timing'} if timing else {}
    with p.child([sys.executable, '-I', '-B', '-S', '-c', source]) as peer:
      p.read_peer(peer, ready=True)
      p.frame_client(size, row)
      received = p.read_peer(peer)
      if timing:
        assert received['units'] == 20 * 395352
        assert len(received['span_ms']) == len(row['tx_timing']['span_ms']) == 20
        assert row['tx_poll_ms']['samples'] >= 20
      else:
        assert received is None
    assert row['request_bytes'] == 395352 and row['reply_bytes'] == 10356
    assert len(row['roundtrip_ms']) == len(row['send_ms']) == 20
    assert row['initial_sndbuf'] >= size and not row['inference']
    assert row['median_ms'] <= row['p95_ms'] and row['over_150ms'] <= row['over_50ms']


def test_frame_response_must_match():
  from openpilot.selfdrive.modeld.jetlink import protocol as wire
  reply = SimpleNamespace(msg_type=wire.Msg.PONG, seq=8, flags=0, payload=memoryview(bytes(10324)))
  link = SimpleNamespace(send=lambda *a, **kw: None, recv=lambda **kw: reply, last_send={'bytes_written': 395352})
  with pytest.raises(ValueError, match='invalid synthetic'):
    p.frame_exchange(link, 7, ())


def test_frame_test_no_other_load(monkeypatch):
  monkeypatch.setattr(p, 'guard', lambda: None)
  monkeypatch.setattr(p, 'require_usb_route', lambda _: None)
  monkeypatch.setattr(p, 'settings', lambda _: {})
  monkeypatch.setattr(p.bench_pressure, 'driver_evidence', lambda _: {'quality': 'verified', 'interface': 'usb0'})
  side = dict(delta=dict(rx_errors=0, tx_errors=0, rx_dropped=0, tx_dropped=0))
  monkeypatch.setattr(p, 'trial', lambda name, *_: dict(case=name, comma=side, jetson=side))
  args = SimpleNamespace(udp_test=False, timing_test=False, driver_test=False, frame_test=True, matrix=False, queue_test=False, buffer_test=False,
                         repeat=0, baseline=None, identity=None)
  report = {'trials': []}
  p.run(args, report)
  assert report['status'] == 'complete'
  assert [row['case'] for row in report['trials']] == ['frame_default', 'frame_tx64', 'frame_tx32']
  args.timing_test = True
  with pytest.raises(ValueError, match='alone'):
    p.run(args, {'trials': []})
  args.frame_test = False
  report = {'trials': []}
  p.run(args, report)
  assert [row['case'] for row in report['trials']] == ['frame_timing']
  args.udp_test = True
  with pytest.raises(ValueError, match='alone'):
    p.run(args, {'trials': []})
  args.timing_test = False
  monkeypatch.setattr(p, 'trial', lambda name, *_: dict(case=name, comma=side, jetson=side, server_sequence_gaps=2,
                                                       unaccounted_datagrams=2, client_reported_loss=0))
  report = {'trials': []}
  with pytest.raises(RuntimeError, match='UDP loss'):
    p.run(args, report)
  assert [row['case'] for row in report['trials']] == ['udp30']
  args.matrix = True
  with pytest.raises(ValueError, match='alone'):
    p.run(args, {'trials': []})


def test_frame_offroad_transition(monkeypatch):
  from openpilot.selfdrive.modeld.jetlink import ncm_transport as ncm
  monkeypatch.setattr(p, 'COMMA', '127.0.0.1')
  monkeypatch.setattr(p, 'JETSON', '127.0.0.1')
  monkeypatch.setattr(ncm, 'comma_interface', lambda: 'usb0')
  monkeypatch.setattr(p, 'require_usb_route', lambda _: None)
  monkeypatch.setattr(p.socket, 'if_nametoindex', lambda _: 1)
  calls = []

  def check():
    if calls:
      raise RuntimeError('onroad')

  def exchange(link, seq, parts):
    calls.append(seq)
    return 1, 2

  monkeypatch.setattr(p, 'guard', check)
  monkeypatch.setattr(p, 'frame_exchange', exchange)
  with p.socket.socket() as listener:
    listener.bind((p.JETSON, 0))
    listener.listen(1)
    monkeypatch.setattr(p, 'FRAME_PORT', listener.getsockname()[1])
    with pytest.raises(RuntimeError, match='onroad'):
      p.frame_client(0, {})
  assert calls == [0]


def test_uether_stats(monkeypatch):
  monkeypatch.setattr(p.Path, 'read_text', lambda _: 'tx_throttle = 7\ntx_pkts_rcvd=31\nrx_throttle = 9\n')
  first = p.uether_stats()
  assert first == {'tx_throttle': 7, 'tx_pkts_rcvd': 31}
  assert p.uether_delta(first, dict(tx_throttle=9, tx_pkts_rcvd=60)) == dict(tx_throttle=2, tx_pkts_rcvd=29)
  for count, packets in [(6, 60), (7, 31), (7, 0), (12, 32)]:
    with pytest.raises(ValueError, match='discontinuous'):
      p.uether_delta(first, dict(tx_throttle=count, tx_pkts_rcvd=packets))
  for bad in ['', 'tx_throttle = 0', 'tx_throttle=1\ntx_throttle=2\ntx_pkts_rcvd=5']:
    monkeypatch.setattr(p.Path, 'read_text', lambda _, raw=bad: raw)
    with pytest.raises(ValueError, match='ambiguous'):
      p.uether_stats()


def test_driver_gate(monkeypatch):
  monkeypatch.setattr(p, 'guard', lambda: None)
  monkeypatch.setattr(p, 'require_usb_route', lambda _: None)
  monkeypatch.setattr(p, 'settings', lambda _: {})
  monkeypatch.setattr(p, 'read', lambda path: '2' if str(path).endswith('tx_qmult') else '18.4')
  monkeypatch.setattr(p.bench_pressure, 'driver_evidence', lambda _: {'quality': 'verified', 'interface': 'usb0'})
  calls = []
  side = dict(delta=dict(rx_errors=0, tx_errors=0, rx_dropped=0, tx_dropped=0))

  def fake_trial(name, *_):
    calls.append(name)
    return dict(case=name, comma=side, jetson=side)

  def denied(_):
    raise PermissionError

  monkeypatch.setattr(p, 'trial', fake_trial)
  monkeypatch.setattr(p.Path, 'read_text', denied)
  args = SimpleNamespace(udp_test=False, timing_test=False, driver_test=True, frame_test=False, matrix=False, queue_test=False, buffer_test=False,
                         repeat=0, baseline=None, identity=None)
  report = {'trials': []}
  with pytest.raises(RuntimeError, match='PermissionError'):
    p.run(args, report)
  assert not calls and report['tx_qmult'] == 2 and report['agnos'] == '18.4'
  monkeypatch.setattr(p.Path, 'read_text', lambda _: 'tx_throttle=0\ntx_pkts_rcvd=1')
  p.run(args, report)
  assert calls == ['frame_driver'] and report['status'] == 'complete'
  args.frame_test = True
  with pytest.raises(ValueError, match='alone'):
    p.run(args, {})


def test_driver_trial_brackets_default_frames(monkeypatch):
  from contextlib import nullcontext
  events = []

  def counters():
    events.append('read')
    return dict(tx_pkts_rcvd=len(events)*10, tx_throttle=len(events))

  monkeypatch.setattr(p, 'guard', lambda: None)
  monkeypatch.setattr(p, 'require_usb_route', lambda _: None)
  monkeypatch.setattr(p, 'remote', lambda *_: ['ssh', 'server'])
  monkeypatch.setattr(p.subprocess, 'run', lambda *_a, **_kw: SimpleNamespace(returncode=0))
  monkeypatch.setattr(p, 'child', lambda _: nullcontext())
  monkeypatch.setattr(p, 'read_peer', lambda *_a, **_kw: ({}, {}, {}))
  monkeypatch.setattr(p, 'snapshot', lambda _: {})
  monkeypatch.setattr(p, 'summarize', lambda *_: {})
  monkeypatch.setattr(p, 'uether_stats', counters)
  monkeypatch.setattr(p, 'frame_client', lambda size, _: events.append(size))
  row = p.trial('frame_driver', [], None)
  assert events == ['read', 0, 'read']
  assert row['uether_delta'] == dict(tx_pkts_rcvd=20, tx_throttle=2)


def test_timing_groups_and_reset(monkeypatch):
  monkeypatch.setattr(p, 'FRAME_COUNT', 3)
  groups = [[(0, 2), (.004, 1)], [(2, 3)], [(4, 1), (4.012, 4)]]
  summary = p.timing_summary(groups)
  assert summary['span_ms'] == [4, None, 12]
  assert summary['gap_ms'] == dict(median=8, p95=12, maximum=12)
  assert summary['units'] == 11 and summary['gaps_over_10ms'] == 1
  assert p.timing_summary([[(i, 1)] for i in range(3)])['gap_ms'] is None
  with pytest.raises(ValueError, match='incomplete'):
    p.timing_summary([[], [], []])
  values = iter(['1', '3', '2'])
  monkeypatch.setattr(p.Path, 'read_text', lambda _: next(values))
  events, intervals = [], []
  prev = p.tx_sample(events, None, intervals)
  prev = p.tx_sample(events, prev, intervals)
  assert events[0][1] == 2
  with pytest.raises(ValueError, match='reset'):
    p.tx_sample(events, prev, intervals)


def test_udp_cross_version_loss():
  start = dict(test_start=dict(protocol='UDP', blksize=1400, num_streams=1, duration=3, reverse=0, target_bitrate=30000000))
  server = dict(packets=8034, lost_packets=96, sender=False, seconds=3.041252, jitter_ms=.0589, bytes=0)
  data = dict(start=start, end=dict(sum_sent=dict(packets=8034, bytes=11247600, seconds=3.002319),
                                   sum_received=dict(bytes=11113200, lost_packets=0)),
              server_output_json=dict(start=start, end=dict(sum=server)))
  result = p.udp_metrics(data)
  assert result['server_sequence_gaps'] == result['unaccounted_datagrams'] == 96
  assert result['client_reported_loss'] == 0 and result['mbps'] == pytest.approx(29.2332, abs=.001)
  server['lost_packets'] = -1
  with pytest.raises(ValueError, match='UDP counters'):
    p.udp_metrics(data)
  del data['server_output_json']
  with pytest.raises(KeyError):
    p.udp_metrics(data)


def udp_evidence():
  # Reduced field values from the parked 3.16 / 3.9 report. No device IDs.
  start = dict(test_start=dict(protocol='UDP', blksize=1400, num_streams=1, duration=3, reverse=0, target_bitrate=30000000))
  server = dict(start=start, intervals=[dict(sum=dict(bytes=b)) for b in (2702000, 2786000, 2794400, 495600)],
                end=dict(sum=dict(packets=6270, lost_packets=0, sender=False, seconds=3.178185, jitter_ms=.453, bytes=0)))
  return dict(start=start, intervals=[dict(sum=dict(bytes=b)) for b in (3206000, 2797200, 2780400)],
              end=dict(sum_sent=dict(packets=6275, bytes=8783600, seconds=3.011107),
                       sum_received=dict(packets=6270, bytes=8778000, lost_packets=0)), server_output_json=server)


def test_udp_offline_recovery(monkeypatch, tmp_path, capsys):
  from openpilot.tools.nexo_usb import udp_report
  data = udp_evidence()
  data['start']['cookie'] = 'omit-this'
  row = dict(case='udp30', iperf_exit_code=0, iperf_json=data, iperf_raw_stdout=json.dumps(data))
  text = 'shell output\n' + json.dumps(dict(status='aborted', trials=[], partial_trial=row)) + '\n$'
  path = tmp_path / 'saved.log'
  path.write_text(text)
  monkeypatch.setattr(sys, 'argv', ['udp_report', str(path)])
  monkeypatch.setattr(p, 'trial', lambda *_: pytest.fail('offline replay started a trial'))
  assert udp_report.main() == 1
  output = capsys.readouterr().out
  assert 'omit-this' not in output
  report = json.loads(output)
  assert report['source_status'] == 'aborted' and not report['counter_check_passed'] and not report['root_cause_confirmed']
  m = report['metrics']
  assert m['counter_issues'] == ['sender_packets_vs_bytes']
  assert [m[k] for k in ('reported_sent_packets', 'sent_datagrams', 'received_datagrams')] == [6275, 6274, 6270]
  assert m['unaccounted_datagrams'] == 4 and m['server_sequence_gaps'] == 0
  assert m['sender_mbps'] == pytest.approx(23.336534) and m['mbps'] == pytest.approx(22.095630)
  with pytest.raises(ValueError, match='single'):
    udp_report.analyze(text + '\n' + text)
  row['iperf_json']['end']['sum_sent']['packets'] = 6274
  with pytest.raises(ValueError, match='inconsistent'):
    udp_report.analyze(json.dumps(dict(status='aborted', trials=[row])))


def test_udp_counter_mismatch_alone_still_aborts():
  from openpilot.tools.nexo_usb import udp_report
  data = udp_evidence()
  tx = data['end']['sum_sent']
  tx.update(bytes=8778000, packets=6270)
  data['intervals'][-1]['sum']['bytes'] -= 5600
  row = dict(case='udp30', iperf_exit_code=0, iperf_json=data, iperf_raw_stdout=json.dumps(data))
  assert udp_report.analyze(json.dumps(dict(status='complete', trials=[row])))['counter_check_passed']
  tx['packets'] += 1
  with pytest.raises(RuntimeError, match='mismatch'):
    p.validate_udp(p.udp_metrics(data))
  tx['packets'] -= 1
  data['server_output_json']['intervals'][-1]['sum']['bytes'] -= 1400
  assert p.udp_metrics(data)['counter_issues'] == ['receiver_interval_bytes']
  with pytest.raises(RuntimeError, match='mismatch'):
    p.validate_udp(p.udp_metrics(data))
  tx['bytes'] -= 1
  with pytest.raises(ValueError, match='invalid UDP counters'):
    p.udp_metrics(data)
