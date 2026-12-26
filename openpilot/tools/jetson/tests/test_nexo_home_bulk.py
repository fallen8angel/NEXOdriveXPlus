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


def test_bulk_bound_inputs_preserve_views_and_recurrent_wire(planes):
  inputs = bench.BulkInputs(planes)
  rng = np.random.default_rng(445)
  owners = {}
  saved = {}
  for i in [*range(258), 445, 1826, 8999, 9000]:
    hidden = rng.normal(size=512).astype(np.float16)
    hidden[0] = -0.
    pixels, packet = inputs.fill(i, hidden)
    assert packet.readonly and pixels.readonly and pixels.obj is packet.obj
    assert owners.setdefault(i % 2, packet.obj) is packet.obj
    original = photo_frame(planes, i).tobytes()
    assert pixels == original
    assert packet == original + bench.bridge_state(bench.usb_controls(i, hidden))
    other = (i + 1) % 2
    if other in owners:
      assert owners[other] is not packet.obj and owners[other] == saved[other]
    saved[i % 2] = bytes(packet)
  assert len(owners) == 2
  with pytest.raises(ValueError, match='fixture'):
    bench.BulkInputs(planes[..., :-1])


@pytest.mark.parametrize('size', [0, -1, 1])
def test_shared_packet_boundary(planes, size):
  dest = memoryview(bytearray(bench.RAW_SIZE+size))
  if not size:
    dest = dest.toreadonly()
  with pytest.raises(ValueError, match='destination'):
    bench.BulkInputs(planes, shared=dest)


@pytest.mark.parametrize('delay', ['tag', 'write', 'expire'])
def test_bulk_send_cost_and_deadline(monkeypatch, delay):
  import hmac
  import struct
  stream = bench.bulk_ffs(1, 2)
  key = bytes(range(32))
  packet = memoryview(bytes(bench.RAW_SIZE))
  kind = wire.Msg.INFER_REQ
  expected = hmac.digest(key, struct.pack('<II', kind, 445)+bytes(packet), 'sha256')
  now = [0]
  called = []
  stream.frame_until = 250_000_000
  original = hmac.new
  def auth(*args):
    now[0] += {'tag': 15_788_958, 'write': 0, 'expire': stream.frame_until}[delay]
    return original(*args)
  def write(fd, bufs):
    called.append(fd)
    assert bufs[1] == expected and bufs[2] == packet
    now[0] += 127_192_780 if delay == 'write' else 1
    return sum(part.nbytes for part in bufs)
  monkeypatch.setattr(hmac, 'new', auth)
  monkeypatch.setattr(bench.time, 'perf_counter_ns', lambda: now[0])
  monkeypatch.setattr(bench.os, 'writev', write)
  if delay == 'expire':
    with pytest.raises(ValueError, match='deadline'):
      bench.usb_send(stream, key, kind, 445, packet, timeout=.25)
    assert not called
  else:
    bench.usb_send(stream, key, kind, 445, packet, timeout=.25)
    assert called == [2]
    assert stream.auth_ns == (15_788_958 if delay == 'tag' else 0)
    assert stream.writev_ns == (127_192_780 if delay == 'write' else 1)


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


@pytest.mark.parametrize('fault', ['slot', 'first', 'duplicate', 'digest', 'mode', 'mixed', 'peak', 'stage', 'dispatch',
                                   'partial', 'wake', 'verify', 'overlap', 'auth', 'send_sum', 'late', 'queue',
                                   'samples', 'expirations', 'resume', 'clock', 'early', 'read_cost', 'first_read', 'fixture', 'over_release'])
def test_bulk_evidence_cannot_mask_misses(fault):
  def event(i):
    return dict(frame=i, wake_ns=100, guard_ns=100, pack_ns=100, exchange_ns=9_999_700, service_ns=1_000_000, total_ns=10_000_000,
                wait_entry_late_ns=20, final_wake_late_ns=80, dispatch_ns=200, write_ns=500_000, read_ns=9_499_000, finish_ns=500)
  sha = 'a'*64
  control = dict(image_sha256=sha, output_sha256=sha)
  path = dict(control, bulk=dict(interface=3, frames=9001), service_ms=[1.0]*3)
  data = dict(transport='ffs_bulk', frames=9001, first_ms=10., first_missed=False, trace=dict(first=event(0), worst=event(10)),
              misses=0, skipped=0, service_over_50ms=0, steady_elapsed_s=450.01, steady_slot_hz=20,
              worst_ms=dict(total=10.), image_sha256=sha, received_sha256=sha)
  data['bulk_hello'] = dict(interface=3, elapsed_ns=100, request_wire_bytes=16384)
  bench.verify_bulk(path, data, control, 9000)
  data['wake'] = wake = dict(clock='absolute_timerfd', samples=9000, late_before_guard=0,
                             queue_samples=9000, max_queue_ns=60, expirations=9000,
                             worst=dict(frame=10, wake_ns=100, entry_late_ns=20, resume_late_ns=80, wait_queue_ns=55))
  bench.verify_bulk(path, data, control, 9000)
  if fault == 'late':
    wake['late_before_guard'] = 1
  if fault == 'queue':
    wake['max_queue_ns'] = 54
  if fault == 'samples':
    wake['samples'] = 8999
  if fault == 'expirations':
    wake['expirations'] = 9001
  if fault == 'resume':
    wake['worst']['resume_late_ns'] += 1
  if fault == 'clock':
    wake['clock'] = 'sleep'
  if fault == 'early':
    wake['worst'].update(wake_ns=99, entry_late_ns=19)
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
  if fault == 'auth':
    data['trace']['worst'].update(auth_ns=100)
  if fault == 'send_sum':
    data['trace']['first'].update(auth_ns=200_001, writev_ns=300_000)
  if fault == 'overlap':
    data['trace']['first']['post_write_ns'] = 9_499_001
  if fault == 'verify':
    data['trace']['worst'].update(verify_ns=501, finish_cpu_ns=100)
  if fault == 'dispatch':
    data['trace']['first']['dispatch_ns'] += 1
  if fault == 'partial':
    del data['trace']['first']['read_ns']
  if fault == 'wake':
    data['trace']['worst']['final_wake_late_ns'] = 100
  if fault == 'stage':
    data['trace']['worst']['wake_ns'] = 200
  if fault in ('fixture', 'over_release'):
    data['fixture_staging'] = dict(frames=9001 if fault == 'fixture' else 50, max_ns=300, over_release=51)
  if fault in ('read_cost', 'first_read'):
    data['trace']['worst'].update(read_calls=1, readv_ns=9_499_001 if fault == 'read_cost' else 0,
                                  after_first_read_ns=9_499_001 if fault == 'first_read' else 0)
  with pytest.raises(ValueError):
    bench.verify_bulk(path, data, control, 9000)


class HostStream(UsbBulkTransport):
  wire_protocol = wire

  def _read_into(self, dest, timeout):
    self.handle.settimeout(timeout)
    return self.handle.recv_into(dest, self._clamp_read(dest))

  def _write(self, bufs):
    return self.handle.sendmsg(bufs)


@pytest.mark.parametrize('fault', ['ok', 'fragment', 'truncated', 'tag', 'sequence', 'length', 'layout', 'expired'])
def test_fixed_bulk_request_keeps_auth_and_deadline(monkeypatch, fault):
  key, packet, frame = bytes(32), bytes(range(256))*(bench.RAW_SIZE//256)+bytes(bench.RAW_SIZE%256), bytearray()
  def write(fd, bufs):
    frame.extend(b''.join(bufs))
    return len(frame)
  monkeypatch.setattr(bench.os, 'writev', write)
  bench.usb_send(bench.bulk_ffs(1, 2), key, wire.Msg.INFER_REQ, 7, packet)
  assert len(frame) == 409600
  now = 0
  class Reader(HostStream):
    def __init__(self):
      super().__init__(None)
      self.calls = []
      self.pos = 0

    def _read_into(self, dest, timeout):
      nonlocal now
      assert 0 < timeout <= .25
      n = self._clamp_read(dest)
      self.calls.append(n)
      if fault == 'expired':
        now += 260_000_000
      if fault == 'fragment':
        n = min(n, 16384)
      if self.pos >= len(frame):
        raise EOFError
      n = min(n, len(frame)-self.pos)
      dest[:n] = frame[self.pos:self.pos+n]
      self.pos += n
      return n
  reader = Reader()
  if fault == 'ok':
    old = Reader()
    assert bench.usb_receive(old, key, wire.Msg.INFER_REQ, 7, bench.RAW_SIZE, timeout=.25) == packet
    assert old.calls == [1024, 262144, 146432]
  if fault == 'expired':
    monkeypatch.setattr(bench.time, 'perf_counter_ns', lambda: now)
  if fault == 'truncated':
    del frame[-1024:]
  if fault == 'length':
    frame[:wire.HEADER_SIZE] = wire.pack_header(wire.Msg.INFER_REQ, 7, len(frame)+8192)
  if fault == 'tag':
    frame[wire.HEADER_SIZE] ^= 1
  if fault == 'layout':
    reader.read_chunk = 4096
  if fault in ('ok', 'fragment'):
    assert bench.bulk_request(reader, key, 7) == packet and not reader.rx.available
    assert reader.calls == [262144, 147456] if fault == 'ok' else len(reader.calls) == 25
  else:
    with pytest.raises(EOFError if fault == 'truncated' else ValueError):
      bench.bulk_request(reader, key, 8 if fault == 'sequence' else 7)
    assert reader.calls == ([] if fault == 'layout' else [262144, 147456, 1024] if fault == 'truncated' else [262144, 147456])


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


def test_bulk_cadence_counts_expirations_and_rejects_drift():
  period = 10_000_000
  with bench.bulk_clock(False, period) as wait:
    assert wait is None
  with bench.bulk_clock(True, period) as wait:
    initial = time.perf_counter_ns()-25_000_000
    ticks = wait(initial)
    assert ticks >= 3
    target = initial+ticks*period
    assert wait(target) >= 1 and time.perf_counter_ns() >= target
    with pytest.raises(ValueError, match='release sequence'):
      wait(target+1)


@pytest.mark.parametrize('fault', ['timeout', 'zero', 'short', 'expired', 'future'])
def test_bulk_cadence_closes_on_failure(monkeypatch, fault):
  import os
  fds = []
  now = time.perf_counter_ns()
  def read(fd, size):
    fds.append(fd)
    if fault == 'timeout':
      monkeypatch.setattr(bench.time, 'perf_counter_ns', lambda: now+250_000_000)
      return (1).to_bytes(8, sys.byteorder)
    return bytes(size-int(fault == 'short'))
  monkeypatch.setattr(bench, 'os', SimpleNamespace(O_CLOEXEC=os.O_CLOEXEC, close=os.close, read=read))
  with pytest.raises(ValueError, match='receipt|too far|deadline'), bench.bulk_clock(True, 50_000_000) as wait:
    wait(now+{'expired': -300_000_000, 'future': 500_000_000}.get(fault, 0))
  assert len(fds) == int(fault not in ('expired', 'future'))
  for fd in fds:
    with pytest.raises(OSError):
      os.fstat(fd)


@pytest.mark.parametrize('delay_frame', [None, 0, 3, 'overlap', 'qcom', 'wake'])
def test_shipped_bulk_reset_feedback_and_receipt(monkeypatch, planes, delay_frame):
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
    stream = sockets.enter_context(worker['bulk_ready']({}))
    trial = pool.submit(worker['bulk_hello_host'], Control(d), key, stream)
    hello = bench.bulk_hello(Control(c), key, lambda: None)
    trial.result(timeout=2)
    assert bench.valid_bulk_hello({'bulk_hello': hello}, 4)
    task = pool.submit(worker['bulk_serve'], SimpleNamespace(links=[Control(d)]), key, spec, Run(), bench.HomeReplay(planes, 6), expected,
                       session, gpu, samples, panel, ExitStack(), records, stream)
    stages = []
    def capture(fn):
      def call(*args, **kwargs):
        stages.append((fn.__name__, threading.get_ident()))
        if fn.__name__ == 'home_output_token' and args[0] == delay_frame:
          time.sleep(.055)
        return fn(*args, **kwargs)
      return call
    for fn in (bench.usb_send, bench.bridge_values, bench.home_output_token):
      monkeypatch.setattr(bench, fn.__name__, capture(fn))
    checks, triggers = [], []
    def guard():
      checks.append(threading.get_ident())
    def request_sample():
      triggers.append(len(checks))
      if delay_frame == 'overlap':
        time.sleep(.055)
    guard.request_sample = request_sample
    shadow = None
    if delay_frame == 'wake':
      @contextmanager
      def paused_clock(enabled, period, clock=bench.bulk_clock):
        assert enabled
        with clock(enabled, period) as wait:
          def paused(target):
            ticks = wait(target)
            if stats['frames'] == 2:
              time.sleep(.055)
            return ticks
          yield paused
      monkeypatch.setattr(bench, 'bulk_clock', paused_clock)
    if delay_frame in ('qcom', 'wake'):
      import struct
      from openpilot.tools.nexo_usb import parked_shadow
      slot = bytearray(bench.RAW_SIZE+4*parked_shadow.OUTPUTS)
      local = np.frombuffer(slot, np.float32, offset=bench.RAW_SIZE)
      stats = {}
      class Local:
        def send_bytes(self, data):
          self.frame, = struct.unpack_from('<I', data)
          self.start = time.perf_counter_ns()
          assert slot[:parked_shadow.PIXELS] == photo_frame(planes, self.frame).tobytes()
          local.fill(self.frame+1)

        def poll(self, timeout):
          if delay_frame == 'qcom' and self.frame == 3:
            time.sleep(.055)
          return True

        def recv_bytes(self, size):
          return struct.pack('<IQQ', self.frame, self.start, time.perf_counter_ns())
      shadow = parked_shadow.BulkShadow(slot, Local(), stats)
    data = bench.bulk_stream(Control(c), key, planes, guard, reference, {}, shadow=shadow)
    wake = data['wake']
    assert wake['samples'] == 5 and 1 <= wake['worst']['frame'] <= 5
    assert wake['worst']['wake_ns'] == wake['worst']['entry_late_ns'] + wake['worst']['resume_late_ns']
    assert wake['clock'] == ('absolute_timerfd' if shadow else 'sleep')
    assert (6 <= wake['expirations'] <= 5+data['skipped']) if shadow else wake['expirations'] == 0
    staged = data['fixture_staging']['frames']
    assert 0 <= staged <= 5 and (shadow is not None or staged == 0)
    assert len(checks) == 18+staged and triggers in ([13], [14])
    if staged in (0, 5):
      assert triggers == [13+int(staged == 5)]
    for rec in data['trace'].values():
      assert 0 < rec['auth_ns']+rec['writev_ns'] <= rec['write_ns']
      assert 1 <= rec['read_calls'] and 0 < rec['readv_ns'] <= rec['read_ns']
      assert 0 < rec['after_first_read_ns'] <= rec['read_ns']
    assert 0 < data['trace']['first']['post_write_ns'] <= data['trace']['first']['read_ns']
    assert {name for name, _ in stages} == {'usb_send', 'bridge_values', 'home_output_token'}
    owners = {tid for _, tid in stages}
    assert len(owners) == 1 and threading.get_ident() not in owners
    if delay_frame == 'wake':
      assert wake['late_before_guard'] >= 1 and wake['worst']['wake_ns'] >= 55_000_000
      assert stats['frames'] == 6 and stats['different_values'] == 0
      assert data['misses'] >= 1 and data['skipped'] >= 1
    elif delay_frame == 'qcom':
      assert stats['frames'] == stats['overlaps'] == 6 and stats['different_values'] == 0
      assert stats['peak_wait_ns'] >= 55_000_000 and data['misses'] >= 1 and data['skipped'] >= 1
    elif delay_frame == 'overlap':
      assert data['misses'] >= 1 and data['skipped'] >= 1
      assert data['trace']['worst']['post_write_ns'] >= 55_000_000
    elif delay_frame is not None:
      trace = data['trace']['first' if not delay_frame else 'worst']
      assert trace['finish_ns'] >= trace['verify_ns'] >= 55_000_000 and trace['finish_cpu_ns'] >= 0
      if not delay_frame:
        assert data['first_missed']
      else:
        assert data['misses'] >= 1 and data['skipped'] >= 1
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


@pytest.mark.parametrize('change', ['none', 'carrier', 'index', 'new_listener', 'closed', 'loopback', 'no_table', 'ipv6'])
def test_passive_management_samples(tmp_path, change):
  net, proc = tmp_path/'usb0', tmp_path/'proc'
  files(net, carrier=1, ifindex=11)
  line = '0: 00000000:1B58 00000000:0000 0A 0:0 0:0 0 0 0 233'
  files(proc, tcp=line)
  before = bench.home_ncm_snapshot(net, proc)
  assert before['port7000_listeners'] == [233]
  if change == 'carrier':
    files(net, carrier=0)
  if change == 'index':
    files(net, ifindex=12)
  if change == 'new_listener':
    files(proc, tcp=line.replace('233', '234'))
  if change == 'closed':
    files(proc, tcp=line.replace(' 0A ', ' 01 '))
  if change == 'loopback':
    files(proc, tcp=line.replace('00000000:', '0100007F:'))
  if change == 'no_table':
    proc = tmp_path/'none'
  if change == 'ipv6':
    files(proc, tcp='', tcp6=line.replace('00000000:', '0'*32+':'))
  keep = bench.home_preservation(before, bench.home_ncm_snapshot(net, proc))
  assert keep['same_usb0'] is (change not in ('carrier', 'index'))
  assert keep['same_listener'] is (change in ('none', 'index', 'carrier', 'ipv6'))


@pytest.mark.parametrize('mode', ['bulk', 'ncm', 'aborted', 'partial', 'mixed', 'digest', 'missing', 'iface', 'copies', 'receipts', 'stale'])
def test_home_measured_transport_requires_receipts(mode):
  digest = bench.RENDERER_BASELINE
  usb = dict(received_sha256=digest)
  row = dict(output_sha256=digest, usb=usb)
  report = dict(status='native_usb_measured', frames=9001, usb_inference_measured=True, paths=dict(native_tuned=row),
                bulk_probe='dedicated function present', ai_path_requested='ffs_bulk')
  if mode in ('bulk', 'mixed', 'iface', 'partial', 'stale'):
    row['bulk'] = dict(interface=True if mode == 'iface' else 4, frames=9001)
    usb.update(transport='ffs_bulk', frames=9000 if mode == 'partial' else 9001,
               bulk_hello=dict(interface=4, elapsed_ns=100, request_wire_bytes=16384))
  if mode not in ('bulk', 'iface', 'partial', 'missing', 'stale'):
    row['request_pair'] = dict(copies_verified=9000, receipts=8999, rescue_first=1)
    usb.update(response_pair=dict(copies_verified=8999 if mode == 'copies' else 9000, receipts=9000 if mode == 'receipts' else 8999),
               first_lanes=[14424, 14058, 14472])
  if mode == 'aborted':
    report['status'] = 'aborted'
  if mode == 'digest':
    usb['received_sha256'] = '0'*64
  if mode == 'stale':
    report['usb_inference_measured'] = False
  measured = bench.home_ai_path(report)
  assert measured == {'bulk': 'ffs_bulk', 'ncm': 'ncm_tcp'}.get(mode)
  report['ai_path_measured'] = measured
  assert bench.home_verdict(report)['transport'] is (mode == 'bulk')
  if mode == 'ncm':
    report['ai_path_requested'] = 'ncm_tcp'
    assert bench.home_verdict(report)['transport'] and not bench.home_verdict(report)['opening']


def test_home_priming_round_trip(monkeypatch):
  import zstandard as zstd
  for flag in ('HOME_HUD', 'JETLINK_RENDERER'):
    monkeypatch.setattr(bench, flag, True)
  monkeypatch.setattr(bench, 'SOAK_FRAMES', 9000)
  worker = {}
  source = bench.native_usb_source(tuned=True, stem=True, policy_gpu=True, front_gpu=True,
                                   bundle=True, middle=True, fused=True, soak=True, panel=True)
  exec(bench.bundle_source(source), worker)
  session = SimpleNamespace(durations=[[] for _ in range(4)], front_cpu=[])
  gpu = SimpleNamespace(times=[], middle=SimpleNamespace(frames=0), policy=SimpleNamespace(times=[]), bundle=SimpleNamespace(times=[]))
  resets = []
  class Run:
    def reset(self):
      resets.append(1)

    def __call__(self, image, packed):
      assert not packed.any() and not image.any()
      for row in (*session.durations, session.front_cpu, gpu.times, gpu.policy.times, gpu.bundle.times):
        row.append(1)
      gpu.middle.frames += 1
      return np.ones(2576, np.float16)

  key = bytes(32)
  encoder = bench.StreamEncoder(bench.StripCompressor(zstd.ZstdCompressor(level=1), None))
  encoder.prepare_opening()
  spec = SimpleNamespace(warped_shape=(2, 6, 128, 256))
  with ExitStack() as stack, worker['usb_decode'](strips=True, reuse=True) as restore, ThreadPoolExecutor(max_workers=1) as pool:
    endpoints = [socket.socketpair() for _ in range(3)]
    client, host = [SimpleNamespace(links=lanes[:2], reserve=lanes[2], three_way=True) for lanes in
                    zip(*[(bench.bench_tcp(stack.enter_context(a)), worker['bench_tcp'](stack.enter_context(b))) for a, b in endpoints], strict=True)]
    task = pool.submit(worker['serve_warmup'], host, key, restore, spec, session, gpu, Run())
    proof = bench.warm_candidate(client, key, lambda: None, prepared=(encoder, {}))
    bench.verify_warmup(proof, task.result())
  assert len(resets) == 11 and not gpu.times and not gpu.middle.frames and not encoder.short_head
  samples = proof['window_primes']
  assert [(p['reset'], p['bytes_per_lane']) for p in samples] == [(9, 16384), (10, 24576)]
  assert bench.valid_window_primes(samples)
  assert not bench.valid_window_primes(samples[::-1])
  samples[1]['after'] = [dict(cwnd=True, mss=1448)]*3
  assert not bench.valid_window_primes(samples)


@pytest.mark.parametrize('fault', ['late', 'different_round', 'wrong_lane', 'content', 'short'])
def test_authenticated_window_prime_rejects_faults(monkeypatch, fault):
  for flag in ('HOME_HUD', 'JETLINK_RENDERER'):
    monkeypatch.setattr(bench, flag, True)
  monkeypatch.setattr(bench, 'PANEL_WARMUPS', 2)
  size, domain = bench.window_prime(0, b'key')
  other = bench.window_prime(1, b'key')[1]
  tick = [1.]
  monkeypatch.setattr(bench, 'time', SimpleNamespace(monotonic=lambda: tick[0]))
  with ExitStack() as stack:
    a, b = [Control(stack.enter_context(s)) for s in socket.socketpair()]
    for i in range(3):
      secret = (other if fault == 'different_round' else domain)+bytes([(i+1)%3 if fault == 'wrong_lane' else i])
      payload = bytearray(size-int(fault == 'short'))
      payload[-1] = int(fault == 'content')
      bench.usb_send(a, secret, wire.Msg.INFER_REQ, 1, bytes(payload))
    def receive(*args, **kwargs):
      result = original(*args, **kwargs)
      if fault == 'late':
        tick[0] += .09
      return result
    original = bench.usb_receive
    monkeypatch.setattr(bench, 'usb_receive', receive)
    expected = 'Late window prime' if fault == 'late' else 'authentication' if fault in ('different_round', 'wrong_lane') else 'Invalid window prime'
    with pytest.raises(ValueError, match=expected):
      bench.serve_warmup(SimpleNamespace(links=[b, b], reserve=b), b'key', None, None, None, None, None)


def test_short_opening_defers_32_rows_and_checks_both_views():
  native = bench.home_native_overlap()
  if native is None:
    pytest.skip('No native helper')
  src = np.random.default_rng(116).integers(0, 256, (6, 128, 256), np.uint8)
  image = bytearray(src.tobytes()+src[..., ::-1].tobytes())
  expected = np.empty((184, 512), np.uint8)
  bench.OpeningBlocks.luma(src[:, :92], expected)
  scratch = np.bitwise_not(expected)
  assert native.pack(image, None, scratch, short=True)
  assert np.array_equal(scratch[:104], expected[:104]) and np.all(scratch[104:] != expected[104:])
  native.rest(src, scratch[104:], False, short=True)
  assert np.array_equal(scratch, expected)
  image[-1] ^= 1
  assert not native.pack(image, None, scratch, short=True)
  with pytest.raises(ValueError, match='Short opening buffer'):
    native.pack(image, None, scratch[:103], short=True)
  with pytest.raises(ValueError, match='Invalid opening tail'):
    native.rest(src, scratch[105:], False, short=True)


@pytest.mark.parametrize('mode', ['tcp', 'bulk', 'wrong_link', 'lost_listener', 'lost_usb', 'missing_prime', 'late_first'])
def test_preferred_home_cli_requires_measured_path_and_preservation(monkeypatch, capsys, mode):
  import json
  use_bulk = mode in ('bulk', 'wrong_link')
  samples = iter([dict(usb0_ifindex=11, carrier=True, port7000_listeners=[123]),
                  dict(usb0_ifindex=11, carrier=mode != 'lost_usb', port7000_listeners=[] if mode == 'lost_listener' else [123])])
  monkeypatch.setattr(bench, 'home_ncm_snapshot', lambda: next(samples))
  monkeypatch.setattr(bench, 'bulk_gadget', lambda: (0x1209, 1) if use_bulk else None)

  def trial(*args, **kwargs):
    usb = dict(prefix_6001_sha256=bench.PANEL_BASELINE_SHA, received_sha256=bench.RENDERER_BASELINE,
               steady_slot_hz=20, misses=0, skipped=0, service_over_50ms=0, first_ms=50.586915 if mode == 'late_first' else 40,
               worst_ms=dict(total=49))
    panel = dict(missed=0, skipped=0, late_total=0, writes=9001, peak_render_and_output_ns=48_000_000)
    tuned = dict(usb=usb, output_sha256=bench.RENDERER_BASELINE, panel20=panel,
                 sample_20hz_exact=True, sample_byte_identical=True, original=[0]*6, static_original=[0]*6)
    if mode == 'bulk':
      usb.update(transport='ffs_bulk', frames=9001, bulk_hello=dict(interface=4, elapsed_ns=100, request_wire_bytes=16384))
      tuned['bulk'] = dict(frames=9001, interface=4)
    else:
      primes = [dict(reset=i, bytes_per_lane=n, before=[None]*3, after=[None]*3) for i, n in [(9, 16384), (10, 24576)]]
      tuned['request_pair'] = dict(copies_verified=9000, receipts=9000, rescue_first=0)
      usb.update(first_lanes=[14424, 14058, 14472], response_pair=dict(copies_verified=9000, receipts=9000),
                 warmup=dict(window_primes=primes[:1] if mode == 'missing_prime' else primes))
    renderer = dict(source='cluster_sim_drive', writes_20fps=True, render_and_output_within_50ms=True, simultaneous_pass=True)
    control = dict(recovery=dict(before_700ms=True, before_237ms=True))
    return dict(status='native_usb_measured', frames=9001, renderer_bench=renderer, paths=dict(native_control=control, native_tuned=tuned))
  monkeypatch.setattr(bench, 'client', trial)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench',
                                   '--test-jetlink-home-hud', '--prefer-home-bulk'])
  passed = mode in ('tcp', 'bulk')
  assert bench.main() == int(not passed)
  result = json.loads(capsys.readouterr().out)
  assert result['home_bench']['passed'] is passed
  assert result['ai_path_measured'] == ('ffs_bulk' if mode == 'bulk' else 'ncm_tcp')
  assert ('prime_bytes_per_lane' in result) is not use_bulk
  assert not result['driving_approved'] and not result['vehicle_fallback_verified']


@pytest.mark.parametrize('mode', ['absent', 'invalid', 'other', 'mixed'])
def test_strict_bulk_stops_before_ssh(monkeypatch, capsys, mode):
  import json
  def unavailable():
    if mode == 'invalid':
      raise ValueError('Changed UDC')
  monkeypatch.setattr(bench, 'bulk_gadget', unavailable)
  monkeypatch.setattr(bench, 'run_cli', lambda *args: pytest.fail('unexpected connection'))
  args = ['level5.py', '--parked-no-research', '--disconnected-bench', '--require-home-bulk']
  if mode != 'other':
    args.append('--test-jetlink-home-hud')
  if mode == 'mixed':
    args.append('--prefer-home-bulk')
  monkeypatch.setattr(sys, 'argv', args)
  if mode in ('mixed', 'other'):
    with pytest.raises(SystemExit):
      bench.main()
  else:
    assert bench.main() == 1
    result = json.loads(capsys.readouterr().out)
    assert result['phase'] == 'bulk_preflight' and result['ai_path_measured'] is None and not result['home_bench']['passed']
  assert bench.HOME_BULK is None


@pytest.mark.parametrize('bad', [None, {}, dict(interface=4), dict(interface=3), dict(interface=True),
                                 dict(elapsed_ns=0), dict(elapsed_ns=True), dict(elapsed_ns=250000001), dict(request_wire_bytes=0)])
def test_bulk_challenge_invalid_receipt(bad):
  row = dict(interface=1, elapsed_ns=200000, request_wire_bytes=16384)
  assert bench.valid_bulk_hello(dict(bulk_hello=row), 1)
  assert not bench.valid_bulk_hello(dict(bulk_hello=dict(row, **bad) if bad else bad), 1)


@pytest.mark.parametrize('failure', ['prefix', 'digest', 'late'])
def test_bulk_handshake_does_not_fall_back(monkeypatch, failure):
  clock = [10]
  monkeypatch.setattr(bench, 'usb_receive', lambda *a, **k: b'bad' if failure == 'prefix' else b'ffs1\x03')
  monkeypatch.setattr(bench.time, 'perf_counter_ns', lambda: clock[0])
  @contextmanager
  def opener(ids, secret):
    assert failure != 'prefix' and secret == bytes(32)+b'ffs-test'
    def exchange(seq, packet, until):
      assert len(packet) == 16319 and seq == 1
      if failure == 'late':
        clock[0] = until+1
      return bytes(32) if failure == 'digest' else hashlib.sha256(packet).digest()
    yield exchange
  monkeypatch.setattr(bench, 'bulk_io', opener)
  with pytest.raises(ValueError, match='Missing dedicated|mismatch|deadline'):
    bench.bulk_hello(None, bytes(32), lambda: None)


@pytest.mark.parametrize('fault', ['guard', 'worker', 'disk', 'deadline', 'memory_floor'])
def test_monitor_evidence_precedes_cleanup(monkeypatch, fault):
  calls = []
  monkeypatch.setattr(bench, 'HOME_HUD', True)
  monkeypatch.setattr(bench, 'JETLINK_PANEL', True)
  monkeypatch.setattr(bench.time, 'monotonic', lambda: 1600 if calls and fault == 'deadline' else 0)
  def write(fd, line):
    assert fd == 1
    calls.append(bench.home_reply_failure(None, None, 0, line))
    return len(line)
  monkeypatch.setattr(bench.os, 'write', write)
  monkeypatch.setattr(bench.select, 'select', lambda *a: ([], [1], []))
  supervisor = SimpleNamespace(available=lambda: 0 if calls and fault == 'memory_floor' else 7 << 30,
                               RUNTIME_FLOOR=2 << 30, stop_child=lambda c: calls.append('stop'))
  code = -9 if fault == 'worker' else None
  child = SimpleNamespace(start=lambda: calls.append('start'), is_alive=lambda: False, join=lambda: None, exitcode=code)
  with pytest.raises(ValueError):
    bench.monitor_resident(supervisor, child, lambda: not calls or fault != 'guard', lambda: not calls or fault != 'disk', native_usb=True)
  assert calls == ['start', dict(source='supervisor', reason=fault, exitcode=code), 'stop']


@pytest.mark.parametrize('line', [b'{}', b'{"reason":"worker","exitcode":true}', b'{"reason":"guard","exitcode":3,"extra":2}',
                                  b'{"reason":"bad","exitcode":0}', b'{"reason":"worker","exitcode":256}'])
def test_monitor_evidence_invalid(line):
  assert bench.home_reply_failure(None, None, 0, b'NEXO_MON1 '+line+b'\n') is None


@pytest.mark.parametrize('index', [0, 1, 2])
@pytest.mark.parametrize('blocking', [True, False])
def test_close_on_each_lane(monkeypatch, index, blocking):
  monkeypatch.setattr(bench, 'HOME_HUD', True)
  with ExitStack() as scope:
    sockets = [[scope.enter_context(s) for s in socket.socketpair()] for _ in range(3)]
    lanes = [bench.bench_tcp(a) for a, _ in sockets]
    sockets[index][0].setblocking(blocking)
    sockets[index][1].shutdown(socket.SHUT_WR)
    with pytest.raises(OSError, match='peer disconnected'):
      lanes[index].recv(timeout=.1)
    evidence = bench.home_tcp_close(SimpleNamespace(links=lanes[:2], reserve=lanes[2]))
    assert [r['eof'] for r in evidence] == [i == index for i in range(3)]


@pytest.mark.parametrize('width', [464, 480])
@pytest.mark.parametrize('outcome', ['ok', 'short', 'failure'])
def test_aligned_nv12_borrow_only_inside_encoder(width, outcome):
  pixels = bytearray(width*2880-int(outcome == 'short'))
  alive = []
  class UI:
    @contextmanager
    def render_to_nv12_buffer(self, state, *layout, flip_x):
      assert layout == (width, 1920, width, 1920, 960, width*1920, width*2880) and flip_x
      alive.append(True)
      try:
        yield pixels
      finally:
        alive.pop()
  bench.home_nv12_capture(UI, SimpleNamespace(guarded_capture=lambda f, _: f))
  manager = UI().render_to_rgba_buffer(None, portrait_upload=True, output_width=width, output_height=1920, flip_x=False)
  if outcome == 'short':
    with pytest.raises(ValueError, match='packed SIM'), manager:
      pytest.fail('short frame reached encoder')
  else:
    with ExitStack() as stack:
      if outcome == 'failure':
        stack.enter_context(pytest.raises(OSError))
      with manager as (raw, w, h):
        assert alive and raw.readonly and raw.obj is pixels and raw.nbytes == w*h*3//2
        if outcome == 'failure':
          raise OSError('pipe')
    with pytest.raises(ValueError):
      raw.tobytes()
  assert not alive


@pytest.mark.parametrize('late', [0, 2_000_000, 20_909_755])
def test_home_wakes_without_moving_slot(monkeypatch, late):
  now = [0]
  def wait(*args):
    timeout = round(args[3]*1e9)
    assert timeout == 47_000_000
    now[0] += timeout+late
    return [], [], []
  monkeypatch.setattr(bench, 'HOME_HUD', True)
  monkeypatch.setattr(bench.select, 'select', wait)
  monkeypatch.setattr(bench.time, 'perf_counter_ns', lambda: now[0])
  monkeypatch.setattr(bench.time, 'sleep', lambda left: now.__setitem__(0, now[0]+round(left*1e9)))
  reserve = SimpleNamespace(sock=object())
  link = SimpleNamespace(reply_count=0, receipts=0, reserve=reserve, links=[], pending={})
  assert bench.home_idle(link, None, None, 50_000_000, 0, {}) == (0, 0, 0)
  bench.home_wait(50_000_000)
  assert now[0] == max(50_000_000, 47_000_000+late) and not reserve.idle_probe


def test_bulk_signals_only_blocked_in_endpoint_worker():
  import signal
  def current():
    return signal.pthread_sigmask(signal.SIG_BLOCK, [])
  before = current()
  seen = []
  @contextmanager
  def opener(ids):
    seen.append(current())
    raise OSError('failed open')
    yield
  with pytest.raises(RuntimeError, match='failed open'), bench.bulk_io((1, 1), bytes(32), opener) as exchange:
    exchange(1, b'packet', time.perf_counter_ns()+500_000_000)
  assert len(seen) == 1 and signal.SIGUSR2 in seen[0] and current() == before


def test_unknown_agnos_never_runs_installed_setup(tmp_path):
  files(tmp_path, VERSION='18.4')
  files(tmp_path / 'usr/comma', **{'set_adb.sh': 'private unrecognized bytes'})
  result = bench.agnos_profile(tmp_path)
  assert result == dict(version='18.4', setup='different', watcher='unavailable', adbd='unavailable', bind_sequence='unknown')


def test_bulk_abandoned_replay_does_not_submit_again():
  release, closed = threading.Event(), threading.Event()
  sent = []
  key = bytes(32)
  class Endpoint:
    def send(self, kind, seq, parts, **kwargs):
      sent.append(seq)

    def recv(self, **kwargs):
      tag = bench.usb_tag(key, wire.Msg.INFER_RESP, 1, b'ok')
      return SimpleNamespace(msg_type=wire.Msg.INFER_RESP, seq=1, flags=0, payload=memoryview(tag+b'ok'))

  @contextmanager
  def opener(ids):
    try:
      yield Endpoint()
    finally:
      closed.set()

  def blocked(transfer, fd):
    assert transfer(1, b'one', until) == b'ok'
    release.wait(2)
    transfer(2, b'two', time.perf_counter_ns()+250_000_000)

  try:
    with pytest.raises(TimeoutError), bench.bulk_io((1, 1), key, opener) as exchange:
      until = time.perf_counter_ns()+150_000_000
      exchange.run(blocked, until)
  finally:
    release.set()
  assert closed.wait(1) and sent == [1]


@pytest.mark.parametrize('mode', ['normal', 'fast', 'ack', 'short'])
def test_sim_display_shortens_only_optional_drain(monkeypatch, mode):
  from pathlib import Path
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'selfdrive/carrot/cluster'))
  import cluster_usb_display as usb
  reads, writes = [], []
  panel = bench.home_panel(usb.TuringUsbDisplay)(fast_write=mode == 'fast')
  panel.dev = object()
  panel._build_command_packet_header = lambda _: bytearray(16)
  panel._encrypt_command_packet = bytes

  def read(size, timeout):
    reads.append(timeout)
    return b'ok'

  def write(data, timeout):
    writes.append((data, timeout))
    return len(data)-int(mode == 'short')

  panel._ep_in = SimpleNamespace(read=read)
  panel._ep_out = SimpleNamespace(write=write)
  raw = b'picture'
  if mode == 'short':
    with pytest.raises(RuntimeError, match='chunk write failed') as error:
      panel.send_h264_chunk(raw, is_last=True, wait_for_ack=False)
    assert 'Short TURZX H264 transfer' in str(error.value.__cause__.__cause__)
  else:
    panel.send_h264_chunk(raw, is_last=True, wait_for_ack=mode == 'ack')
    assert panel.sim_write_ns > 0
    assert (panel.sim_drain_ns > 0) is (mode != 'ack')
  assert reads == ([usb.USB_FRAME_TIMEOUT_MS] if mode == 'ack' else [1]*(3 if mode == 'fast' else 2))
  assert writes == [(panel._build_h264_chunk_payload(raw, is_last=True), usb.USB_FRAME_TIMEOUT_MS)]
  panel._drain_input(1, 2)
  assert reads[-1] == 2


@pytest.mark.parametrize('prefix', [0, 16])
def test_bulk_watchdog_distinguishes_waiting_for_first_and_remaining_bytes(monkeypatch, prefix):
  release, closed = threading.Event(), threading.Event()
  def read(fd, bufs):
    nonlocal delivered
    if prefix and not delivered:
      delivered = True
      bufs[0][:prefix] = bytes(prefix)
      return prefix
    release.wait(2)
    return 0
  delivered = False
  monkeypatch.setattr(bench, 'os', SimpleNamespace(readv=read, writev=lambda fd, bufs: sum(b.nbytes for b in bufs),
                                                  pread=bench.os.pread))
  @contextmanager
  def opener(ids):
    try:
      yield bench.bulk_ffs(1, 2)
    finally:
      closed.set()
  try:
    with pytest.raises(TimeoutError), bench.bulk_io((1, 1), bytes(32), opener) as exchange:
      exchange(1, b'frame', time.perf_counter_ns()+150_000_000)
    progress = exchange.read_status()
    assert progress['completed_calls'] == int(bool(prefix)) and progress['received_bytes'] == prefix
    assert progress['pending_readv_ns'] > 0
  finally:
    release.set()
  assert closed.wait(1)


def test_bulk_stalled_post_write_never_reaches_read():
  release, closed = threading.Event(), threading.Event()
  stages = []
  class Endpoint:
    def send(self, *args, **kwargs):
      stages.append('send')
    def recv(self, **kwargs):
      stages.append('recv')

  @contextmanager
  def opener(ids):
    try:
      yield Endpoint()
    finally:
      closed.set()

  def work(transfer, fd):
    transfer(1, b'frame', until, lambda: release.wait(2))

  try:
    with pytest.raises(TimeoutError), bench.bulk_io((1, 1), bytes(32), opener) as exchange:
      until = time.perf_counter_ns()+150_000_000
      exchange.run(work, until)
  finally:
    release.set()
  assert closed.wait(1) and stages == ['send'] and exchange.stage == 'image_digest'


@pytest.mark.parametrize('case', ['unverified', 'verified', 'expired', 'idle', 'duplicate', 'late_send'])
def test_bulk_watchdog_between_slots(monkeypatch, case):
  now, sent = [0], []
  key = bytes(32)
  class Endpoint:
    def send(self, kind, seq, parts, **kwargs):
      sent.append(seq)

    def recv(self, **kwargs):
      seq = sent[-1]
      tag = bench.usb_tag(key, wire.Msg.INFER_RESP, seq, b'ok')
      return SimpleNamespace(msg_type=wire.Msg.INFER_RESP, seq=seq, flags=0, payload=memoryview(tag+b'ok'))

  @contextmanager
  def opener(ids):
    yield Endpoint()

  def late(transfer, fd):
    assert transfer(1, b'first', until) == b'ok'
    assert transfer.stage == 'verify'
    now[0] = until if case == 'expired' else 237_000_000
    if case != 'unverified':
      transfer.verified(now[0])
      if case == 'duplicate':
        transfer.verified(now[0])
    transfer.progress('pack', now[0])
    assert transfer.stage == 'pack'
    now[0] = now[0]+until if case == 'idle' else until
    transfer(2, b'next', until if case == 'late_send' else until*2)

  until = 250_000_000
  monkeypatch.setattr(bench.time, 'perf_counter_ns', lambda: now[0])
  if case == 'verified':
    with bench.bulk_io((1, 1), key, opener) as exchange:
      exchange.run(late, until)
    assert sent == [1, 2]
  else:
    with pytest.raises(RuntimeError, match='Abandoned bulk session|Bulk deadline exceeded'), bench.bulk_io((1, 1), key, opener) as exchange:
      exchange.run(late, until)
    assert sent == [1]
    if case in ('unverified', 'idle'):
      assert exchange.stage == 'dispatch'
