"""Parked-only Comma4 NCM experiments. No installation, tuning or model calls."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
import inspect
import json
import math
import os
from pathlib import Path
import re
import select
import shlex
import socket
import statistics
import struct
import sys
import subprocess
import time

from openpilot.selfdrive.modeld.jetlink.ncm_transport import require_usb_route
from openpilot.tools.jetson import bench_pressure, lte_share, ncm_rx_diagnostics as diag, ssh_preflight as ssh

COMMA, JETSON = ssh.COMMA, ssh.JETSON
COUNTERS, DRIVER_STATS = diag.COUNTERS, diag.DRIVER_STATS
parse_driver_stats = diag.parse_driver_stats
UDC = Path('/sys/class/udc/a600000.dwc3')
NET = Path('/sys/class/net')
PORT = '55201'
FRAME_PORT = 55202
FRAME_COUNT = 20
REQUEST_BYTES = 395352
REPLY_BYTES = 10356


def read(path):
  try:
    return Path(path).read_text().strip()
  except OSError:
    return None


def optional(*args):
  try:
    return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=2)[:16384].strip()
  except (OSError, subprocess.SubprocessError):
    return None


def settings(dev):
  base = NET / dev
  files = ['net/core/' + key for key in ('rmem_max', 'wmem_max', 'netdev_max_backlog')]
  files += ['net/ipv4/' + key for key in ('tcp_rmem', 'tcp_wmem', 'tcp_congestion_control')]
  return {'kernel': os.uname().release, 'iperf': optional('iperf3', '--version'),
          'sysctl': {k: read('/proc/sys/' + k) for k in files},
          'link': {k: read(base / k) for k in ('mtu', 'tx_queue_len', 'speed', 'duplex')},
          'ncm': {p.name: read(p) for p in (base / 'cdc_ncm').glob('*')},
          'offload': optional('ethtool', '-k', dev), 'rings': optional('ethtool', '-g', dev),
          'tc': {k: optional('tc', '-s', k, 'show', 'dev', dev) for k in ('qdisc', 'class', 'filter')}}


def snapshot(dev):
  base = NET / dev
  rows = {}
  for name, pattern in [('stat', r'cpu\d+ '), ('softirqs', r'\s*(NET_TX|NET_RX):'),
                        ('interrupts', r'.*(dwc3|xhci|usb|ipa\b)')]:
    for line in (read('/proc/' + name) or '').splitlines():
      if re.match(pattern, line, re.I):
        fields = line.split()
        rows[name + '/' + fields[0]] = [int(x) for x in fields[1:] if x.isdecimal()]
  return dict(host=os.uname().machine, interface=dev, interface_index=int(read(base / 'ifindex')),
              boot_id=read('/proc/sys/kernel/random/boot_id'), carrier=read(base / 'carrier'),
              sample_mono=time.monotonic(), state='observed', cpu_irq=rows,
              available_kib=int(re.search(r'MemAvailable:\s+(\d+)', read('/proc/meminfo'))[1]),
              totals={k: int(read(base / 'statistics' / k)) for k in COUNTERS},
              driver_stats={'totals': parse_driver_stats(optional('ethtool', '-S', dev) or '')},
              qdisc=optional('tc', '-s', 'qdisc', 'show', 'dev', dev))


def summarize(a, b):
  result = diag.counter_delta(a, b)
  if result['state'] != 'observed' or result['driver_delta'] is None:
    raise ValueError('device or counter discontinuity')
  result.update(available_kib=[a['available_kib'], b['available_kib']], cpu_busy_pct={}, irq_delta={},
                qdisc=[a['qdisc'], b['qdisc']])
  for key, old in a['cpu_irq'].items():
    new = b['cpu_irq'].get(key, [])
    if len(new) != len(old):
      continue
    delta = [y-x for x, y in zip(old, new, strict=True)]
    if min(delta, default=0) < 0:
      continue
    if key.startswith('stat/'):
      total = sum(delta[:8])
      if total:
        result['cpu_busy_pct'][key] = round(100 * (1 - sum(delta[3:5])/total), 2)
    else:
      result['irq_delta'][key] = delta
  queues = [re.search(r'\brequeues (\d+)', q or '') for q in result['qdisc']]
  if all(queues) and int(queues[1][1]) >= int(queues[0][1]):
    result['root_requeues_delta'] = int(queues[1][1]) - int(queues[0][1])
  packets = [re.search(r'\bSent \d+ bytes (\d+) pkt\b', q or '') for q in result['qdisc']]
  if all(packets) and int(packets[1][1]) >= int(packets[0][1]):
    result['root_packets_delta'] = int(packets[1][1]) - int(packets[0][1])
  ntbs = result['driver_delta'].get('rx_ntbs')
  if ntbs:
    result['rx_bytes_per_ntb'] = result['delta']['rx_bytes']/ntbs
    result['rx_packets_per_ntb'] = result['delta']['rx_packets']/ntbs
  return result


def timing_summary(groups):
  # Intervals never cross frame boundaries or clock domains.
  gaps = [group[i][0]-group[i-1][0] for group in groups for i in range(1, len(group))]
  units = [n for group in groups for _, n in group]
  if len(groups) != FRAME_COUNT or not units or min(units) <= 0:
    raise ValueError('incomplete timing observations')

  def stats(values):
    if not values:
      return None
    ordered = sorted(values)
    return dict(median=round(statistics.median(values), 3), p95=round(ordered[math.ceil(.95*len(values))-1], 3),
                maximum=round(ordered[-1], 3))

  return dict(events=len(units), units=sum(units), units_per_event=stats(units),
              gap_ms=stats([v*1000 for v in gaps]), gaps_over_10ms=sum(v > .01 for v in gaps),
              span_ms=[round((g[-1][0]-g[0][0])*1000, 3) if len(g) > 1 else None for g in groups])


def tx_sample(events, previous, intervals):
  count = int((NET / 'usb0/statistics/tx_packets').read_text())
  now = time.monotonic()
  if previous:
    when, old = previous
    if count < old:
      raise ValueError('TX counter reset')
    intervals.append((now-when)*1000)
    if count > old:
      events.append((now, count-old))
  return now, count


def frame_server(timing=False):
  # Fixed-size JLNK v2 PING/PONG only. Never contact a model server or consume camera data.
  with socket.socket() as listener:
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((JETSON, FRAME_PORT))
    listener.listen(1)
    print('ready', flush=True)
    readable = select.select([listener, 0], [], [], 10)[0]
    if 0 in readable or listener not in readable:
      raise RuntimeError('frame controller missing')
    conn, addr = listener.accept()
    with conn:
      if addr[0] != COMMA:
        raise RuntimeError('unexpected test peer')
      conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
      conn.settimeout(1)
      deadline = time.monotonic() + 15
      buf = bytearray(REQUEST_BYTES)
      header = struct.Struct('<IHHIIIQ4x')
      groups = []
      for seq in range(FRAME_COUNT):
        groups.append([])
        pending = memoryview(buf)
        while pending:
          if time.monotonic() >= deadline or select.select([0], [], [], 0)[0]:
            raise RuntimeError('frame controller disconnected or expired')
          n = conn.recv_into(pending)
          if not n:
            raise RuntimeError('incomplete test frame')
          if timing:
            groups[-1].append((time.monotonic(), n))
          pending = pending[n:]
        if header.unpack_from(buf) != (0x4B4E4C4A, 2, 15, seq, 0, REQUEST_BYTES-header.size, 0):
          raise ValueError('unexpected test frame')
        conn.sendall(header.pack(0x4B4E4C4A, 2, 16, seq, 0, REPLY_BYTES-header.size, 0) + bytes(REPLY_BYTES-header.size))
  if timing:
    return timing_summary(groups)


def host(frames=False, udp=False):
  route, = json.loads(optional('ip', '-j', '-4', 'route', 'get', COMMA, 'from', JETSON))
  dev = route['dev']
  base = NET / dev
  usb = (base / 'device').resolve().parent
  if (route.get('gateway') or route.get('prefsrc', route.get('src', JETSON)) != JETSON or (base / 'device/driver').resolve().name != 'cdc_ncm'
      or read(base / 'carrier') != '1' or float(read(usb / 'speed')) < 5000
      or (read(usb / 'idVendor'), read(usb / 'idProduct')) != ('04d8', '1234')):
    raise RuntimeError('unverified Jetson USB path')
  config = settings(dev)
  config.update(dev=dev, usb_mbps=read(usb / 'speed'))
  before = snapshot(dev)
  if frames:
    timing = frame_server(frames == 'timing')
    if timing:
      config['recv_timing'] = timing
  else:
    if not config['iperf']:
      raise RuntimeError('iperf3 missing')
    server_args = ['iperf3', '-s', '-1', '-B', JETSON, '-p', PORT]
    if udp:
      server_args.append('-J')
    with subprocess.Popen(server_args,
                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as server:
      try:
        time.sleep(.25)
        if server.poll() is not None:
          raise RuntimeError('server start failed')
        print('ready', flush=True)
        deadline = time.monotonic() + 20
        while server.poll() is None:
          if time.monotonic() > deadline:
            raise TimeoutError('Jetson one-shot server deadline')
          if select.select([0], [], [], .1)[0]:
            raise RuntimeError('controller input closed or unexpected input')
        if server.returncode:
          raise RuntimeError('server failed')
      finally:
        if server.poll() is None:
          server.kill()
  if float(read(usb / 'speed')) < 5000:
    raise RuntimeError('Jetson link speed changed')
  print(json.dumps([config, before, snapshot(dev)]))


def ssh_command(identity):
  # Match the 7000 management target, retaining its trusted host and identity files.
  target = os.environ.get('NEXO_JETSON_SSH_TARGET')
  if not target:
    config = Path('/data/carrot/jetson-management.json')
    try:
      target = json.loads(config.read_text()).get('ssh_target')
    except FileNotFoundError:
      pass
  target = target or lte_share.TARGET
  if not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.@:-]{0,127}', target):
    raise ValueError('invalid management SSH target')
  args = ssh.ssh_args(lte_share.TARGET, identity)
  args[-1] = target
  args[1:1] = ['-S', 'none', '-4', '-b', COMMA, '-o', 'ClearAllForwardings=yes',
               '-o', 'UpdateHostKeys=no', '-o', 'ProxyCommand=none', '-o', 'ProxyJump=none',
               '-o', 'CanonicalizeHostname=no', '-o', 'PermitLocalCommand=no', '-o', 'ForwardAgent=no',
               '-o', 'ControlMaster=no', '-o', 'RemoteCommand=none']
  check = subprocess.run([*args[:-2], '-G', *args[-2:]], capture_output=True, text=True, timeout=4)
  hosts = [line.split()[1] for line in check.stdout.splitlines() if line.startswith('hostname ')]
  if check.returncode or hosts != [JETSON]:
    raise ssh.SSHFailure(ssh.classify_failure('bad configuration option', 255, direction='comma_to_jetson'))
  args[1:1] = ['-o', 'Hostname=' + JETSON]
  return args


def remote(identity, frames=False, udp=False):
  # Send fixed, standard-library-only code through the existing trusted SSH path.
  source = 'import json, math, statistics, os, re, select, socket, struct, subprocess, time\nfrom pathlib import Path\n'
  for key in ('COMMA', 'JETSON', 'NET', 'PORT', 'COUNTERS', 'DRIVER_STATS', 'FRAME_PORT', 'FRAME_COUNT', 'REQUEST_BYTES', 'REPLY_BYTES'):
    source += f'{key} = ' + ('Path("/sys/class/net")' if key == 'NET' else repr(globals()[key])) + '\n'
  source += '\n'.join(inspect.getsource(f) for f in (read, optional, settings, parse_driver_stats, snapshot, timing_summary, frame_server, host))
  args = ssh_command(identity)
  entry = "host('timing')" if frames == 'timing' else 'host(True)' if frames else 'host()'
  if udp:
    entry = 'host(udp=True)'
  return args + ['python3 -I -B -S -c ' + shlex.quote(source + '\n' + entry)]


def guard():
  if not lte_share.offroad():
    raise RuntimeError('Offroad required')
  try:
    os.lstat('/data/nexo_jetlink_enabled')
  except FileNotFoundError:
    pass
  else:
    raise RuntimeError('Jetlink enabled')
  if read(UDC / 'current_speed') not in ('super-speed', 'super-speed-plus') or read(UDC / 'state') != 'configured':
    raise RuntimeError('SuperSpeed UDC required')
  if read(NET / 'usb0/carrier') != '1':
    raise RuntimeError('carrier lost')


@contextmanager
def child(args):
  with subprocess.Popen(args, stdout=subprocess.PIPE, stdin=subprocess.PIPE, text=True,
                        env=dict(os.environ, LC_ALL='C')) as proc:
    try:
      yield proc
    finally:
      if proc.poll() is None:
        proc.kill()


def queue_sample(elapsed):
  # tc may be slow. Never block the Offroad watchdog on this optional observation.
  row = {'elapsed_s': round(elapsed, 3)}
  # Only retain aggregate unacknowledged + unsent bytes for this USB test.
  local = f"{int.from_bytes(socket.inet_aton(COMMA), sys.byteorder):08X}:"
  remote = f"{int.from_bytes(socket.inet_aton(JETSON), sys.byteorder):08X}:{int(PORT):04X}"
  queues = []
  for line in (read('/proc/net/tcp') or '').splitlines():
    fields = line.split()
    if len(fields) >= 5 and fields[1].startswith(local) and fields[2] == remote and fields[3] == '01':
      queues.append(int(fields[4].split(':')[0], 16))
  if queues:
    row['tcp_outstanding_bytes'] = sum(queues)
  try:
    text = subprocess.check_output(['tc', '-s', 'qdisc', 'show', 'dev', 'usb0'],
                                   stderr=subprocess.DEVNULL, text=True, timeout=.35)
  except (OSError, subprocess.SubprocessError):
    return row
  first = text.split('\nqdisc ', 1)[0]
  match = re.search(r'backlog\s+(\S+)\s+(\d+)p\s+requeues\s+(\d+)', first)
  if match and ' root ' in first:
    row.update(backlog=match[1], packets=int(match[2]), requeues=int(match[3]))
  # ss omits some zero counters and older kernels lack some fields. Keep missing values unknown.
  try:
    details = subprocess.check_output(['ss', '-tinH', 'state', 'established', 'src', COMMA, 'dst', f'{JETSON}:{PORT}'],
                                      stderr=subprocess.DEVNULL, text=True, timeout=.25)
  except (OSError, subprocess.SubprocessError):
    return row
  for key in ('notsent', 'unacked'):
    values = re.findall(rf'\b{key}:(\d+)\b', details)
    if values:
      row['ss_' + key] = sum(map(int, values))
  return row


def wait_load(proc, seconds, peer=None, ping=None, sampler=None):
  started = time.monotonic()
  deadline = started + seconds + 4
  while True:
    guard()
    if sampler is not None:
      sampler(time.monotonic() - started)
    if peer is not None and peer.poll() not in (None, 0):
      raise RuntimeError('SSH observation lost')
    if ping is not None and ping.poll() not in (None, 0):
      raise RuntimeError('ping failed')
    if time.monotonic() > deadline:
      raise TimeoutError('load deadline')
    try:
      output = proc.communicate(timeout=.05)[0]
      break
    except subprocess.TimeoutExpired:
      continue
  guard()
  if proc.returncode:
    raise RuntimeError('iperf3 failed')
  return output


def paced_load(load, peer, ping, row):
  futures = []

  def sample(elapsed):
    if .5 * (len(futures) + 1) <= elapsed < 6 and (not futures or futures[-1].done()):
      futures.append(worker.submit(queue_sample, elapsed))

  with ThreadPoolExecutor(max_workers=1) as worker:
    try:
      output = wait_load(load, 6, peer, ping, sample)
    except BaseException:
      # Stop our traffic before waiting on any slow diagnostic subprocess.
      for proc in (load, ping):
        if proc.poll() is None:
          proc.kill()
      raise
  row['queue_samples'] = [f.result() for f in futures]
  return output


def udp_metrics(data):
  # In 3.16 -> 3.9 tests the client can report zero loss despite gaps at
  # the server. Conversely, 3.9 server JSON may report zero received bytes.
  server = data['server_output_json']
  for report in (data, server):
    start = report['start']['test_start']
    if (start['protocol'], start['blksize'], start['num_streams'], start['duration'], start['reverse']) != ('UDP', 1400, 1, 3, 0):
      raise ValueError('unexpected UDP test')
  tx, rx = data['end']['sum_sent'], data['end']['sum_received']
  summary = server['end']['sum']
  # The sender sequence can advance before the corresponding write finishes.
  # Keep the reported sequence and payload counts separate even on abort.
  reported, seen, lost = tx['packets'], summary['packets'], summary['lost_packets']
  counters = (reported, seen, lost, tx['bytes'], rx['bytes'], rx['lost_packets'])
  if (not all(type(n) is int and n >= 0 for n in counters) or not 0 <= lost < seen <= reported or
      tx['bytes'] % 1400 or rx['bytes'] % 1400 or not 0 < rx['bytes'] <= tx['bytes'] or summary['sender'] or
      data['start']['test_start']['target_bitrate'] != 30000000):
    raise ValueError('invalid UDP counters')
  sent, received = tx['bytes'] // 1400, rx['bytes'] // 1400
  seconds, jitter = float(summary['seconds']), float(summary['jitter_ms'])
  sender_seconds = float(tx['seconds'])
  if not (math.isfinite(seconds) and seconds > 0 and math.isfinite(sender_seconds) and sender_seconds > 0 and
          math.isfinite(jitter) and jitter >= 0):
    raise ValueError('invalid UDP timing')
  issues = []
  if reported != sent:
    issues.append('sender_packets_vs_bytes')
  if seen - lost != received or rx.get('packets', seen) != seen:
    issues.append('receiver_packets_vs_bytes')
  interval_bytes = {}
  for label, report, total in (('sender', data, tx), ('receiver', server, rx)):
    if report.get('intervals'):
      values = [item['sum']['bytes'] for item in report['intervals']]
      if any(type(v) is not int or v < 0 or v % 1400 for v in values):
        raise ValueError('invalid UDP interval bytes')
      interval_bytes[label] = values
      if sum(values) != total['bytes']:
        issues.append(label + '_interval_bytes')
  return dict(reported_sent_packets=reported, sent_datagrams=sent, received_datagrams=received,
              server_max_sequence=seen, server_sequence_gaps=lost, client_reported_loss=rx['lost_packets'],
              unaccounted_datagrams=sent-received, counter_issues=issues, interval_bytes=interval_bytes,
              sender_seconds=sender_seconds, receiver_seconds=seconds,
              sender_mbps=tx['bytes']*8/sender_seconds/1e6, mbps=rx['bytes']*8/seconds/1e6, jitter_ms=jitter,
              iperf_cpu=data['end'].get('cpu_utilization_percent'))


def validate_udp(row):
  if row['server_sequence_gaps'] or row['unaccounted_datagrams'] or row['client_reported_loss'] or row['counter_issues']:
    raise RuntimeError('UDP loss or packet count mismatch')


def metrics(data, ping):
  end = data['end']
  rate = float(end['sum_received']['bits_per_second']) / 1e6
  loss = re.search(r'([\d.]+)% packet loss', ping)
  rtt = re.search(r'= ([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms', ping)
  if not loss or not rtt or not math.isfinite(rate) or rate <= 0:
    raise ValueError('missing loaded ping or TCP result')
  return dict(mbps=rate, retransmits=end['sum_sent'].get('retransmits'), ping_loss_pct=float(loss[1]),
              ping_ms=dict(zip(('min', 'avg', 'max', 'mdev'), map(float, rtt.groups()), strict=True)),
              client_buffers={k: data['start'].get(k) for k in ('sock_bufsize', 'sndbuf_actual', 'rcvbuf_actual')},
              iperf_cpu=end.get('cpu_utilization_percent'), tcp_mss=data['start'].get('tcp_mss', data['start'].get('tcp_mss_default')),
              tcp_mss_source='requested' if 'tcp_mss' in data['start'] else 'control_default',
              tcp_samples=[{k: stream.get(k) for k in ('snd_cwnd', 'rtt', 'rttvar', 'snd_wnd', 'pmtu', 'retransmits')}
                           for interval in data.get('intervals', []) for stream in interval['streams']])


def read_peer(peer, *, ready=False, timeout=7):
  # communicate() closes SSH stdin. The remote watchdog interprets EOF as abort.
  # Drain stdout concurrently with the writer, including reports larger than a pipe.
  expected = b'ready\n'
  deadline = time.monotonic() + timeout
  data = bytearray()
  while True:
    guard()
    remaining = deadline - time.monotonic()
    if remaining <= 0:
      raise TimeoutError('Jetson readiness deadline' if ready else 'Jetson report deadline')
    if not select.select([peer.stdout], [], [], min(.05, remaining))[0]:
      continue
    chunk = os.read(peer.stdout.fileno(), len(expected) - len(data) if ready else 65536)
    if not chunk:
      break
    data.extend(chunk)
    if ready:
      if not expected.startswith(data):
        raise RuntimeError('unexpected Jetson greeting')
      if data == expected:
        return None
    elif len(data) > 512 * 1024:
      raise ValueError('oversized Jetson report')
  if ready:
    raise RuntimeError('Jetson preflight or one-shot server failed')
  if peer.wait(timeout=max(0, deadline - time.monotonic())):
    raise RuntimeError('Jetson observation failed')
  return json.loads(data)


def frame_exchange(link, seq, parts):
  from openpilot.selfdrive.modeld.jetlink import protocol as wire
  start = time.monotonic()
  link.send(wire.Msg.PING, seq, parts, timeout=.5)
  written = time.monotonic()
  reply = link.recv(timeout=.5)
  end = time.monotonic()
  if (reply.msg_type != wire.Msg.PONG or reply.seq != seq or reply.flags or
      reply.payload.nbytes + wire.HEADER_SIZE != REPLY_BYTES or link.last_send['bytes_written'] != REQUEST_BYTES):
    raise ValueError('invalid synthetic response or frame length')
  return (written-start)*1000, (end-start)*1000


def frame_client(size, row):
  from openpilot.selfdrive.modeld.jetlink import ncm_transport as ncm
  from openpilot.selfdrive.modeld.jetlink import protocol as wire
  if size not in (0, 32768, 65536):
    raise ValueError('unexpected buffer')
  if ncm.comma_interface() != 'usb0':
    raise RuntimeError('unexpected USB interface')
  index = socket.if_nametoindex('usb0')
  timing = row.get('case') == 'frame_timing'
  groups, intervals = [], []
  parts = (bytes(wire.INFER_REQ_SIZE), bytes(393216), bytes(2096))
  if sum(map(len, parts)) + wire.HEADER_SIZE != REQUEST_BYTES:
    raise ValueError('JLNK contract changed')
  row.update(request_bytes=REQUEST_BYTES, reply_bytes=REPLY_BYTES, inference=False, requested_sndbuf=size,
             send_ms=[], roundtrip_ms=[])
  with socket.socket() as sock:
    # Same unprivileged source and route checks as connect_display_ncm, separate test port.
    if size:
      sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, size)
    sock.bind((COMMA, 0))
    sock.settimeout(2)
    sock.connect((JETSON, FRAME_PORT))
    if sock.getsockname()[0] != COMMA or sock.getpeername() != (JETSON, FRAME_PORT) or ncm.comma_interface() != 'usb0':
      raise RuntimeError('frame endpoints changed')
    require_usb_route('usb0')
    link = ncm.JetlinkNcmTcpTransport(sock)
    row['initial_sndbuf'] = sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
    with ThreadPoolExecutor(max_workers=1) as worker:
      try:
        for seq in range(FRAME_COUNT):
          guard()
          if socket.if_nametoindex('usb0') != index:
            raise RuntimeError('USB interface changed')
          if timing:
            groups.append([])
            prev = tx_sample(groups[-1], None, intervals)
          start = time.monotonic()
          task = worker.submit(frame_exchange, link, seq, parts)
          while not task.done():
            guard()
            if time.monotonic() - start > 1.1:
              raise TimeoutError('frame deadline')
            if timing:
              until = time.monotonic() + .025
              while not task.done() and time.monotonic() < until:
                wait([task], timeout=.001)
                prev = tx_sample(groups[-1], prev, intervals)
            else:
              wait([task], timeout=.03)
          sent, rtt = task.result()
          if timing:
            tx_sample(groups[-1], prev, intervals)
          row['send_ms'].append(round(sent, 3))
          row['roundtrip_ms'].append(round(rtt, 3))
          time.sleep(max(0, start + .05 - time.monotonic()))
      except BaseException:
        try:
          sock.shutdown(socket.SHUT_RDWR)
        except OSError:
          pass
        raise
    row['final_sndbuf'] = sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
    # Linux UAPI tcp_info: tcpi_total_retrans is the 24th u32 after 8 bytes.
    info = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 104)
    row['retransmits'] = struct.unpack_from('=I', info, 100)[0] if len(info) >= 104 else None
  if timing:
    row['tx_timing'] = timing_summary(groups)
    row['tx_poll_ms'] = dict(samples=len(intervals), median=round(statistics.median(intervals), 3),
                             maximum=round(max(intervals), 3), over_3ms=sum(v > 3 for v in intervals))
  times = row['roundtrip_ms']
  row.update(median_ms=statistics.median(times), p95_ms=sorted(times)[math.ceil(.95*len(times))-1],
             over_50ms=sum(v > 50 for v in times), over_150ms=sum(v > 150 for v in times))


def uether_stats():
  # AGNOS exposes shared gether counters under this name even for NCM.
  try:
    raw = Path('/sys/kernel/debug/uether_rndis/status').read_text()
  except OSError as exc:
    raise RuntimeError(f'uether status unavailable ({type(exc).__name__})') from exc
  stats = {}
  for key in ('tx_throttle', 'tx_pkts_rcvd'):
    values = re.findall(rf'^{key}[ \t]*=[ \t]*([0-9]+)[ \t]*$', raw, re.M)
    if len(values) != 1:
      raise ValueError(f'missing or ambiguous {key}')
    stats[key] = int(values[0])
  return stats


def uether_delta(first, last):
  delta = {k: last[k] - v for k, v in first.items()}
  if not 0 <= delta['tx_throttle'] <= delta['tx_pkts_rcvd'] or not delta['tx_pkts_rcvd']:
    raise ValueError('inactive or discontinuous uether counters')
  return delta


def trial(name, options, identity, partial=None):
  guard()
  require_usb_route('usb0')
  sizes = {'frame_default': 0, 'frame_tx64': 65536, 'frame_tx32': 32768, 'frame_driver': 0, 'frame_timing': 0}
  frames = name in sizes
  udp = name == 'udp30'
  if udp:
    cmd = remote(identity, udp=True)
  elif frames:
    cmd = remote(identity, 'timing' if name == 'frame_timing' else True)
  else:
    cmd = remote(identity)
  auth = subprocess.run([*cmd[:-1], 'true'], capture_output=True, text=True, timeout=8)
  if auth.returncode:
    raise ssh.SSHFailure(ssh.classify_failure(auth.stderr, auth.returncode, direction='comma_to_jetson'))
  guard()
  require_usb_route('usb0')
  row = partial if partial is not None else {}
  with child(cmd) as peer:
    read_peer(peer, ready=True, timeout=12)
    before = snapshot('usb0')
    require_usb_route('usb0')
    guard()
    if frames:
      row['case'] = name
      if name == 'frame_driver':
        row['uether_before'] = uether_stats()
      frame_client(sizes[name], row)
      if name == 'frame_driver':
        row['uether_after'] = uether_stats()
        row['uether_delta'] = uether_delta(row['uether_before'], row['uether_after'])
    elif udp:
      args = ['iperf3', '-c', JETSON, '-B', COMMA, '-p', PORT, '-t', '3', '-J', '-u', '-l', '1400', '-b', '30M', '--get-server-output']
      with child(args) as load:
        row['iperf_raw_stdout'] = wait_load(load, 3, peer)
        row['iperf_exit_code'] = load.returncode
      result = json.loads(row['iperf_raw_stdout'])
      row['iperf_json'] = result
      row['case'] = name
    else:
      args = ['iperf3', '-c', JETSON, '-B', COMMA, '-p', PORT, '-t', '6', '-J', *options]
      with child(['ping', '-n', '-I', 'usb0', '-i', '0.25', '-c', '21', '-W', '1', JETSON]) as ping, child(args) as load:
        if '-b' in options:
          data = json.loads(paced_load(load, peer, ping, row))
        else:
          data = json.loads(wait_load(load, 6, peer, ping))
        output = ping.communicate(timeout=2)[0]
        if ping.returncode:
          raise RuntimeError('ping failed')
      row.update(case=name, **metrics(data, output))
    row['comma'] = summarize(before, snapshot('usb0'))
    config, first, last = read_peer(peer)
    if name == 'frame_timing':
      row['recv_timing'] = config.pop('recv_timing')
      if row['recv_timing']['units'] != FRAME_COUNT * REQUEST_BYTES:
        raise ValueError('incomplete receiver timings')
  guard()
  require_usb_route('usb0')
  row.update(jetson=summarize(first, last), jetson_settings=config)
  if udp:
    row.update(udp_metrics(result))
  return dict(row)


def cases(matrix, repeats, queue_test=False, buffer_test=False):
  if buffer_test:
    if matrix or repeats or queue_test:
      raise ValueError('buffer test must run alone')
    return [(f'buffer{size}', ['-l', '16K', '-b', '30M', '-w', f'{size}K']) for size in (32, 64)]
  if queue_test:
    if matrix or repeats:
      raise ValueError('queue test must run alone')
    return [(f'paced{rate}', ['-l', '16K', '-b', f'{rate}M']) for rate in (16, 30)]
  tests = [('forward', []), ('mss700', ['-M', '700'])]
  if matrix:
    tests.extend([('forward4', ['-P', '4']), ('reverse', ['-R']), ('reverse4', ['-R', '-P', '4'])])
  return tests + [('forward', [])] * repeats


def run(args, report):
  guard()
  require_usb_route('usb0')
  report['comma_settings'] = settings('usb0')
  report['udc_speed'] = read(UDC / 'current_speed')
  report['gadget'] = bench_pressure.driver_evidence('comma')
  if report['gadget']['quality'] != 'verified' or report['gadget']['interface'] != 'usb0':
    raise RuntimeError('unverified gadget')
  modes = sum((args.frame_test, args.driver_test, args.timing_test))
  frames = modes > 0
  if args.udp_test and (frames or args.matrix or args.repeat or args.queue_test or args.buffer_test or args.baseline):
    raise ValueError('UDP test must run alone')
  if frames and (args.matrix or args.repeat or args.queue_test or args.buffer_test or args.baseline or modes > 1):
    raise ValueError('frame, timing or driver test must run alone')
  if args.driver_test:
    version = read('/VERSION') or ''
    mult = read('/sys/module/u_ether/parameters/tx_qmult') or ''
    report['agnos'] = version if re.fullmatch(r'[0-9.]+', version) else None
    report['tx_qmult'] = int(mult) if mult.isdecimal() else None
    report['uether_preflight'] = uether_stats()
  previous = {}
  if args.baseline:
    old = json.loads(args.baseline.read_text())
    if old.get('status') != 'complete':
      raise ValueError('incomplete baseline')
    for row in old['trials']:
      previous.setdefault(row['case'], row)
  if args.udp_test:
    plan = [('udp30', [])]
  elif args.timing_test:
    plan = [('frame_timing', [])]
  elif args.driver_test:
    plan = [('frame_driver', [])]
  elif args.frame_test:
    plan = [(name, []) for name in ('frame_default', 'frame_tx64', 'frame_tx32')]
  else:
    plan = cases(args.matrix, args.repeat, args.queue_test, args.buffer_test)
  for name, options in plan:
    report['partial_trial'] = {'case': name}
    row = trial(name, options, args.identity, report['partial_trial'])
    del report['partial_trial']
    report['trials'].append(row)
    reference = 'paced30' if args.buffer_test and 'paced30' in previous else name
    if reference in previous:
      old = previous[reference]
      row['compared_to'] = reference
      row['change'] = {'mbps': row['mbps'] - old['mbps'], 'avg_ms': row['ping_ms']['avg'] - old['ping_ms']['avg'],
                       'loss_pct_points': row['ping_loss_pct'] - old['ping_loss_pct']}
      if all(type(r.get('retransmits')) is int for r in (row, old)):
        row['change']['retransmits'] = row['retransmits'] - old['retransmits']
    if args.buffer_test:
      requested = int(options[-1][:-1]) * 1024
      buffers = row['client_buffers']
      if buffers['sock_bufsize'] != requested or any((buffers[key] or 0) < requested for key in ('sndbuf_actual', 'rcvbuf_actual')):
        raise RuntimeError('unverified iperf3 client buffers')
    if (args.queue_test or args.buffer_test) and not any('packets' in x for x in row['queue_samples']):
      raise RuntimeError('no readable root queue samples')
    if args.udp_test:
      validate_udp(row)
    if (not frames and not args.udp_test and row['ping_loss_pct']) or any(row[side]['delta'][key] for side in ('comma', 'jetson')
                                  for key in ('rx_errors', 'tx_errors', 'rx_dropped', 'tx_dropped')):
      raise RuntimeError('loss, errors or drops observed')
  if not (frames or args.udp_test or args.queue_test or args.buffer_test):
    first, small = report['trials'][:2]
    report['mss700_rate_ratio'] = small['mbps'] / first['mbps']
  report['status'] = 'complete'


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--parked-no-research', required=True, action='store_true')
  parser.add_argument('--udp-test', action='store_true')
  parser.add_argument('--timing-test', action='store_true')
  parser.add_argument('--driver-test', action='store_true')
  parser.add_argument('--frame-test', action='store_true')
  parser.add_argument('--buffer-test', action='store_true')
  parser.add_argument('--queue-test', action='store_true')
  parser.add_argument('--matrix', action='store_true')
  parser.add_argument('--repeat', type=int, choices=range(61), default=0, metavar='0..60')
  parser.add_argument('--baseline', type=Path)
  parser.add_argument('--identity')
  args = parser.parse_args()
  report = {'status': 'aborted', 'trials': [], 'root_cause_confirmed': False}
  try:
    run(args, report)
  except ssh.SSHFailure as exc:
    report['ssh'] = exc.diagnosis
    report['error'] = str(exc)
  except (Exception, KeyboardInterrupt) as exc:
    report['error'] = f'{type(exc).__name__}: {exc}'
  print(json.dumps(report, indent=2, allow_nan=False))
  return int(report['status'] != 'complete')


if __name__ == '__main__':
  raise SystemExit(main())
