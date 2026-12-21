"""No USB device, sudo, vehicle or external service. Exercise the shipped JLNK data path."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import hashlib
import shlex
import socket
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.modeld.jetlink import protocol as wire
from openpilot.tools.jetson.transport.base import StreamTransport
from openpilot.tools.jetson.transport.usbbulk import UsbBulkTransport
from openpilot.tools.nexo_usb import level5 as bench
from openpilot.tools.nexo_usb.inference import photo_frame


def files(root, **values):
  root.mkdir(parents=True, exist_ok=True)
  for field, value in values.items():
    (root / field).write_text(str(value)+'\n')


@pytest.fixture
def gadget(tmp_path):
  g, m, mounts, udc = (tmp_path / key for key in ('g1', 'ffs-nexo-ai', 'mountinfo', 'udc'))
  files(g, UDC='a600000.dwc3', idVendor='0x1209', idProduct='0x0001')
  files(udc / 'a600000.dwc3', current_speed='super-speed', state='configured')
  files(m, ep0='', ep1='', ep2='')
  mounts.write_text(f'45 23 0:1 / {m} rw - functionfs nexo-ai rw\n')
  config = g / 'configs/c.1'
  config.mkdir(parents=True)
  for name in ('ncm.0', 'ffs.adb', 'ffs.nexo-ai'):
    fn = g / 'functions' / name
    files(fn, **({'ifname': 'usb0'} if name == 'ncm.0' else {}))
    (config / name).symlink_to(fn)
  return g, m, mounts, udc


@pytest.mark.parametrize('fault', ['missing', 'adb', 'hs', 'ifname', 'other', 'absent', 'state'])
def test_g1_requires_existing_composite(gadget, fault):
  g, m, mounts, udc = gadget
  assert bench.bulk_gadget(*gadget) == (0x1209, 1)
  if fault == 'missing':
    (g / 'configs/c.1/ffs.nexo-ai').unlink()
    assert bench.bulk_gadget(*gadget) is None
    return
  if fault == 'adb':
    mounts.write_text(mounts.read_text().replace('functionfs nexo-ai', 'functionfs adb'))
  if fault == 'hs':
    files(udc / 'a600000.dwc3', current_speed='high-speed')
  if fault == 'ifname':
    files(g / 'functions/ncm.0', ifname='usb1')
  if fault == 'other':
    (g / 'configs/c.2').mkdir()
  if fault == 'absent':
    (m / 'ep2').unlink()
  if fault == 'state':
    files(udc / 'a600000.dwc3', state='suspended')
  with pytest.raises(ValueError):
    bench.bulk_gadget(*gadget)
  assert (g / 'UDC').read_text() == 'a600000.dwc3\n' and (m / 'ep0').read_text() == '\n'


@pytest.fixture
def host(tmp_path):
  device = tmp_path / '1-4'
  net, ai = [device / f'1-4:1.{i}' for i in (0, 5)]
  files(device, idVendor='1209', idProduct='0001', speed=5000, busnum=1, devnum=4, bConfigurationValue=1)
  files(net, interface='NCM')
  files(tmp_path / 'cdc_ncm')
  (net / 'driver').symlink_to(tmp_path / 'cdc_ncm')
  files(ai, interface='NEXO FE AI bench', bInterfaceClass='ff', bInterfaceSubClass='ff', bInterfaceProtocol='ff',
        bAlternateSetting=0, bInterfaceNumber='05')
  for address in ('86', '07'):
    files(ai / ('ep_'+address), bmAttributes='02', wMaxPacketSize='0400', bEndpointAddress=address)
  return net, ai


@pytest.mark.parametrize('fault', ['number', 'owner', 'adb', 'speed', 'duplicate', 'direction', 'packet', 'interrupt', 'label'])
def test_bulk_endpoint_scope(host, fault):
  net, ai = host
  assert bench.bulk_target(net, (0x1209, 1)) == (1, 4, 1, 5, 0x86, 7)
  if fault == 'number':
    files(ai.parent, idProduct='0002')
  if fault == 'owner':
    (ai / 'driver').symlink_to(net / 'driver')
  if fault == 'adb':
    files(ai, bInterfaceSubClass='42', bInterfaceProtocol='01')
  if fault == 'speed':
    files(ai.parent, speed=480)
  if fault == 'duplicate':
    files(ai.parent / '1-4:1.6', interface='NEXO FE AI bench')
  if fault == 'direction':
    files(ai / 'ep_86', bEndpointAddress='06')
  if fault == 'packet':
    files(ai / 'ep_07', wMaxPacketSize='0200')
  if fault == 'interrupt':
    files(ai / 'ep_07', bmAttributes='03')
  if fault == 'label':
    files(ai, interface='NEXO display link')
  with pytest.raises(ValueError):
    bench.bulk_target(net, (0x1209, 1))


@pytest.mark.parametrize('claim', [True, False])
def test_libusb_claim_only_ai(monkeypatch, host, claim):
  net, _ = host
  calls = []
  class Device:
    def getBusNumber(self): return 1
    def getDeviceAddress(self): return 4
    def getVendorID(self): return 0x1209
    def getProductID(self): return 1
    def getDeviceSpeed(self): return 4
    def open(self): return self
    def getConfiguration(self): return 1
    def claimInterface(self, index):
      calls.append(('claim', index))
      if not claim:
        raise OSError('busy')
    def releaseInterface(self, index): calls.append(('release', index))
    def close(self): calls.append('close')

  @contextmanager
  def context():
    yield SimpleNamespace(getDeviceIterator=lambda **kwargs: [Device()])

  monkeypatch.setitem(sys.modules, 'usb1', SimpleNamespace(USBContext=context, SPEED_SUPER=4))
  monkeypatch.setattr(bench, 'usb_interface', lambda: 'test')
  monkeypatch.setattr(bench, 'bulk_target', lambda path, ids, resolve=bench.bulk_target: resolve(net, ids))
  with pytest.raises(OSError, match='stopped' if claim else 'busy'), bench.bulk_host((0x1209, 1)) as stream:
    assert stream.wire_protocol is wire and (stream.ep_in, stream.ep_out) == (0x86, 7)
    raise OSError('stopped')
  assert calls == [('claim', 5), *([('release', 5)] if claim else []), 'close']


@pytest.fixture
def planes():
  return np.random.default_rng(114).integers(256, size=(6, 128, 256), dtype=np.uint8)


def test_bounded_fixture_preserves_independent_reference(monkeypatch, planes):
  frames = bench.HomeReplay(planes, 9001)
  assert frames.retained == 1179648 and len(frames) == 9001
  batch = frames[:24]
  for i in [*range(256), 256, 4097, 6000, 9000]:
    assert frames[i].readonly and frames[i] == photo_frame(planes, i).tobytes()
  assert batch == [photo_frame(planes, i).tobytes() for i in range(24)]
  with pytest.raises(IndexError):
    _ = frames[9001]
  monkeypatch.setattr(bench, 'HOME_HUD', True)
  monkeypatch.setattr(bench, 'SOAK_FRAMES', 9000)
  frames.photo.planes[0, 0, 0] ^= 1
  with pytest.raises(ValueError, match='fixture drift'):
    bench.panel_reference(planes, None, frames, None)


def test_short_write_fails_closed(monkeypatch):
  stream = bench.bulk_ffs(1, 2)
  def short_write(fd, bufs):
    assert fd == 2 and sum(v.nbytes for v in bufs) == 409600
    return 1024
  monkeypatch.setattr(bench.os, 'writev', short_write)
  with pytest.raises(ValueError, match='Short'):
    bench.usb_send(stream, bytes(32), wire.Msg.INFER_REQ, 1, bytes(bench.RAW_SIZE))


@pytest.mark.parametrize('fault', ['late', 'stale', 'tag', 'disconnect', 'blocked'])
def test_unusable_bulk_session_never_retries(monkeypatch, fault):
  calls, release, closed = [], threading.Event(), threading.Event()
  key = bytes(32)
  class Endpoint:
    def send(self, kind, seq, parts, **kwargs):
      calls.append(seq)
      if fault == 'disconnect':
        raise OSError('disconnected')
      if fault == 'late':
        monkeypatch.setattr(bench, 'time', SimpleNamespace(perf_counter_ns=lambda: limit+1))
      if fault == 'blocked':
        release.wait(1)
    def recv(self, **kwargs):
      seq = 2 if fault == 'stale' else 1
      kind = wire.Msg.INFER_RESP
      payload = b'ok'
      tag = bench.usb_tag(key, kind, seq, b'bad' if fault == 'tag' else payload)
      return SimpleNamespace(msg_type=kind, seq=seq, flags=0, payload=memoryview(tag+payload))
  @contextmanager
  def opener(ids):
    try:
      yield Endpoint()
    finally:
      closed.set()
  try:
    with pytest.raises((TimeoutError, RuntimeError, ValueError)), bench.bulk_io((1, 1), key, opener) as exchange:
      limit = time.perf_counter_ns()+(80_000_000 if fault == 'blocked' else 500_000_000)
      exchange(1, b'packet', limit)
  finally:
    release.set()
  assert closed.wait(1) and calls == [1]


@pytest.mark.parametrize('fault', ['slot', 'first', 'duplicate', 'digest', 'mode', 'mixed', 'peak', 'stage'])
def test_bulk_evidence_cannot_mask_misses(fault):
  def event(i):
    return dict(frame=i, wake_ns=100, guard_ns=100, pack_ns=100, exchange_ns=9_999_700, service_ns=1_000_000, total_ns=10_000_000)
  sha = 'a'*64
  control = dict(image_sha256=sha, output_sha256=sha)
  path = dict(control, bulk=dict(interface=3, frames=9001), service_ms=[1.0]*3)
  data = dict(transport='ffs_bulk', frames=9001, first_ms=10., first_missed=False, trace=dict(first=event(0), worst=event(10)),
              misses=0, skipped=0, service_over_50ms=0, steady_elapsed_s=450.01, steady_slot_hz=20,
              worst_ms=dict(total=10.), image_sha256=sha, received_sha256=sha)
  bench.verify_bulk(path, data, control, 9000)
  if fault == 'slot':
    data['skipped'] = 1
  if fault == 'first':
    data['first_missed'] = True
  if fault == 'duplicate':
    path['bulk']['frames'] += 1
  if fault == 'digest':
    data['received_sha256'] = 'b'*64
  if fault == 'mode':
    data['transport'] = 'ncm_tcp'
  if fault == 'mixed':
    data['response_pair'] = {}
  if fault == 'peak':
    data['worst_ms']['total'] = 51.
  if fault == 'stage':
    data['trace']['worst']['wake_ns'] = 200
  with pytest.raises(ValueError):
    bench.verify_bulk(path, data, control, 9000)


class HostStream(UsbBulkTransport):
  wire_protocol = wire

  def _read_into(self, dest, timeout):
    self.handle.settimeout(timeout)
    return self.handle.recv_into(dest)

  def _write(self, bufs):
    return self.handle.sendmsg(bufs)


class Control(StreamTransport):
  wire_protocol = wire

  def __init__(self, sock):
    super().__init__()
    self.sock = sock

  def _read_into(self, dest, timeout):
    self.sock.settimeout(timeout)
    return self.sock.recv_into(dest)

  def _write(self, bufs):
    return self.sock.sendmsg(bufs)

  def close(self):
    self.sock.close()


def test_shipped_bulk_reset_feedback_and_receipt(monkeypatch, planes):
  # The worker ships only for a 9001-frame home trial. Use six frames for the socket test.
  for flag in ('HOME_HUD', 'JETLINK_RENDERER'):
    monkeypatch.setattr(bench, flag, True)
  monkeypatch.setattr(bench, 'SOAK_FRAMES', 9000)
  monkeypatch.setattr(bench, 'HOME_BULK', (0x1209, 1))
  worker = {}
  source = bench.bundle_source(bench.native_usb_source(tuned=True, stem=True, policy_gpu=True, front_gpu=True,
                                                       bundle=True, middle=True, fused=True, soak=True, panel=True))
  assert len(shlex.quote(source).encode()) < 130000
  exec(source, worker)
  monkeypatch.setattr(bench, 'SOAK_FRAMES', 5)
  spec = SimpleNamespace(warped_shape=(2, 6, 128, 256), output_slices={'hidden_state': slice(1064, 1576)})
  expected = [np.full(2576, i+1, np.float16) for i in range(6)]
  reference = [bench.home_output_token(i, v.tobytes()) for i, v in enumerate(expected)]
  session = SimpleNamespace(durations=[[] for _ in range(4)], front_cpu=[])
  gpu = SimpleNamespace(times=[], middle=SimpleNamespace(frames=0), policy=SimpleNamespace(times=[]), bundle=SimpleNamespace(times=[]))
  panel = SimpleNamespace(check=lambda: None, summary=dict)
  received, records, samples = [], {}, []
  class Run:
    def reset(self):
      self.i = 0

    def __call__(self, image, packed):
      for row in (*session.durations, session.front_cpu, gpu.times, gpu.policy.times, gpu.bundle.times):
        row.append(1)
      gpu.middle.frames += 1
      if len(received) < 10:
        assert not image.any() and not packed.any()
      else:
        assert image.tobytes() == photo_frame(planes, self.i).tobytes()
        assert np.all(packed[12:] == self.i)
      received.append(self.i)
      self.i += 1
      return np.full(2576, self.i, np.float16)

  with ExitStack() as sockets:
    x, y, c, d = [sockets.enter_context(s) for s in (*socket.socketpair(), *socket.socketpair())]
    @contextmanager
    def host(ids):
      yield HostStream(y, interface=4)
    @contextmanager
    def comma(ids):
      yield bench.bulk_ffs(x.fileno(), x.fileno())
    worker.update(bulk_host=host, SOAK_FRAMES=5, HudWindow=lambda: SimpleNamespace(observe=lambda: None, result=dict))
    monkeypatch.setattr(bench, 'bulk_io', lambda ids, key, start=bench.bulk_io: start(ids, key, comma))
    key = bytes(32)
    pool = sockets.enter_context(ThreadPoolExecutor(max_workers=1))
    task = pool.submit(worker['bulk_serve'], SimpleNamespace(links=[Control(d)]), key, spec, Run(), bench.HomeReplay(planes, 6), expected,
                       session, gpu, samples, panel, ExitStack(), records)
    data = bench.bulk_stream(Control(c), key, planes, lambda: None, reference, {})
    assert len(task.result(timeout=2)) == len(samples) == 6
  row = records['native_tuned']
  bench.verify_warmup(data['warmup'], row['warmup_sha256'])
  assert row['image_sha256'] == data['image_sha256']
  assert row['output_sha256'] == data['received_sha256'] == hashlib.sha256(b''.join(v.tobytes() for v in expected)).hexdigest()
  assert received == [0]*10 + list(range(6)) and row['bulk'] == {'interface': 4, 'frames': 6}
  assert panel.frame == 5 and 0 < panel.start <= panel.end


@pytest.mark.parametrize('mode', ['ready', 'no_function', 'denied'])
def test_only_explicit_home_can_select_bulk(monkeypatch, mode):
  def probe():
    if mode == 'denied':
      raise PermissionError('denied')
    return (1, 2) if mode == 'ready' else None
  monkeypatch.setattr(bench, 'bulk_gadget', probe)
  monkeypatch.setattr(bench, 'run_cli', lambda args, parser: bench.HOME_BULK)
  args = ['level5.py', '--parked-no-research', '--disconnected-bench', '--prefer-home-bulk']
  monkeypatch.setattr(sys, 'argv', args)
  with pytest.raises(SystemExit):
    bench.main()
  args.append('--test-jetlink-home-hud')
  assert bench.main() == ((1, 2) if mode == 'ready' else None)
  assert bench.HOME_BULK is None


@pytest.mark.parametrize('partial', [0, 1, 29])
@pytest.mark.parametrize('cut', [35, 65])
def test_idle_prefix_survives_pause_after_one_read(monkeypatch, partial, cut):
  from openpilot.tools.jetson.transport import base
  monkeypatch.setattr(bench, 'HOME_HUD', True)
  tick = [1.]
  monkeypatch.setattr(base, 'time', SimpleNamespace(monotonic=lambda: tick[0]))
  key, kind, data = bytes(32), wire.Msg.INFER_RESP, b'\x04\x00\x00\x00'
  packet = wire.pack_header(kind, 1, 32+len(data), 0)+bench.usb_tag(key, kind, 1, data)+data
  with ExitStack() as stack:
    sender, receiver = [stack.enter_context(s) for s in socket.socketpair()]
    lane = bench.bench_tcp(receiver)
    if partial:
      lane.rx.writable()[:partial] = packet[:partial]
      lane.rx.committed(partial)
    sender.sendall(packet[partial:cut])
    lane.idle_probe = True
    original = lane._read_into
    def paused(dest, timeout):
      n = original(dest, timeout)
      tick[0] += .001
      return n
    monkeypatch.setattr(lane, '_read_into', paused)
    with pytest.raises(base.LinkTimeout):
      bench.usb_receive(lane, key, kind, 1, 4, timeout=.0008)
    assert lane.rx.available == cut and lane.direct_reads == 1 and not lane.wait_reads
    lane.idle_probe = False
    sender.sendall(packet[cut:])
    assert bench.usb_receive(lane, key, kind, 1, 4) == data and not lane.rx.available


def test_idle_read_stops_at_shortest_authenticated_packet(monkeypatch):
  monkeypatch.setattr(bench, 'HOME_HUD', True)
  with ExitStack() as stack:
    a, b = [bench.bench_tcp(stack.enter_context(s)) for s in socket.socketpair()]
    b.idle_probe = True
    key, kind = bytes(32), wire.Msg.INFER_RESP
    for seq in (1, 2):
      bench.usb_send(a, key, kind, seq, bytes([seq]))
    for seq in (1, 2):
      assert bench.usb_receive(b, key, kind, seq, 1) == bytes([seq])
      assert not b.rx.available and b.direct_reads == seq


@pytest.mark.parametrize(('resume_ms', 'sample_ms'), [(230, [120, 230]), (249, [120, 249]), (250, [120]), (251, [120])])
def test_unpaced_silence_never_collects_after_cutoff(monkeypatch, resume_ms, sample_ms):
  """Keep the wall-clock test as well. No second probe may extend a blacked-out request."""
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport
  from openpilot.tools.nexo_usb import probe
  now = [10_000_000_000]
  def expire(read, write, errors, timeout):
    now[0] += round(timeout*1e9)
    if now[0] == 10_230_000_000:
      now[0] = 10_000_000_000 + resume_ms*1_000_000
    return [], [], []
  monkeypatch.setattr(bench, 'time', SimpleNamespace(monotonic=lambda: now[0]/1e9, perf_counter_ns=lambda: now[0]))
  monkeypatch.setattr(bench, 'select', SimpleNamespace(select=expire))
  monkeypatch.setattr(bench, 'tcp_outage', lambda _: [dict(unacked=1)]*2)
  monkeypatch.setattr(probe, 'read', lambda _: None)
  with ExitStack() as scope:
    a, _, b, _, c, _ = [JetlinkNcmTcpTransport(scope.enter_context(s)) for _ in range(3) for s in socket.socketpair()]
    tx = bench.PairedUSB((a, b), 1, reserve=c, duplex=True, recovery=True)
    tx.three_way = tx.intake = True
    tx.REQUEST_SILENCE_MS = 36
    with pytest.raises(ValueError, match=r'frame 1 reply aborted .*limit 250 ms'):
      bench.bounded_exchange(tx, bytes(32), 2, b'input', now[0])
    assert tx.rescue_count == 1 and tx.next_frame == 2
    assert [item['elapsed_ms'] for item in tx.last_probe['stalls']] == sample_ms
    assert now[0] == 10_000_000_000 + max(250, resume_ms)*1_000_000
