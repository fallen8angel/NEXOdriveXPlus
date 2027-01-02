"""Delayed real TCP and real software codec tests, without claiming USB pixels."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport
from openpilot.selfdrive.modeld.jetlink.protocol import Msg
from openpilot.tools.jetson import hud, hud_tx, ncm_display
from openpilot.tools.jetson.transport.base import LinkError


@contextmanager
def tcp_pair():
  with socket.socket() as listener:
    listener.bind(('127.0.0.1', 0))
    listener.listen(1)
    with socket.create_connection(listener.getsockname()) as sock:
      peer, _ = listener.accept()
      with peer:
        yield JetlinkNcmTcpTransport(sock), JetlinkNcmTcpTransport(peer)


class DelayedSocket:
  def __init__(self, sock, delay, partial=0):
    self.sock, self.until, self.partial = sock, time.monotonic() + delay, partial
  def __getattr__(self, key):
    return getattr(self.sock, key)
  def send(self, raw):
    if self.partial:
      count, self.partial = self.partial, 0
      return self.sock.send(raw[:count])
    if time.monotonic() < self.until:
      raise BlockingIOError()
    return self.sock.send(raw)
  def sendmsg(self, parts):
    return self.send(b''.join(parts))


def packet():
  return json.dumps({'version': 1, 'sent': time.monotonic(), 'session': 'a' * 32,
    'events': {}, 'params': {}, 'cameras': {}, 'mono': {}, 'received': {}, 'valid': {}, 'alive': {}}).encode()


def test_12ms_deadline_abandons_partial_stream_but_hud_writer_resumes():
  with tcp_pair() as (original, peer):
    original.sock = DelayedSocket(original.sock, .06, partial=8)
    with pytest.raises(LinkError):
      original.send(Msg.HUD, 1, [packet()], timeout=.012)
    assert original.last_send['failed'] and original.last_send['bytes_written'] == 8
  with tcp_pair() as (original, peer):
    original.sock = DelayedSocket(original.sock, .06, partial=8)
    tx = hud_tx.HudTx(original)
    tx.send(Msg.HUD, 1, [packet()], timeout=.012)
    deadline = time.monotonic() + 1
    ticks = 0
    while not tx.idle and time.monotonic() < deadline:
      tx.pump()
      ticks += 1
      time.sleep(.005)
    msg = peer.recv(.2)
    assert msg.seq == 1 and json.loads(msg.payload.tobytes())['hud_link']['seq'] == 1
    assert ticks > 2 and not tx.last_send['failed']
    assert tx.status['hud_send_ms'] >= 40


@pytest.mark.parametrize('preempted', [False, True])
def test_latest_unsent_snapshot_replaces_old_without_reordering_or_unbounded_queue(preempted):
  with tcp_pair() as (original, peer):
    tx = hud_tx.HudTx(original)
    for seq in range(1, 101):
      tx.send(Msg.HUD, seq, [packet()])
    assert len(tx.queue) == 1 and tx.status['tx_coalesced'] == 99
    deadline = time.monotonic() + .1
    if preempted:
      # Lose the first 12 ms pump budget before it can dequeue anything.
      def interrupted():
        tx.clock = time.monotonic
        start = time.monotonic()
        time.sleep(.013)
        return start
      tx.clock = interrupted
    tx.pump()
    if preempted:
      assert len(tx.queue) == 1 and tx.last_hud_seq is None
    # The writer is nonblocking. Include subsequent ticks in the same
    # 100 ms limit instead of assuming one pump always wrote the packet.
    while not tx.idle and time.monotonic() < deadline:
      tx.pump()
    remaining = deadline - time.monotonic()
    assert tx.idle and remaining > 0 and tx.status['tx_dropped'] == 0
    assert peer.recv(remaining).seq == 100
    assert tx.last_hud_seq == 100 and tx.status['tx_coalesced'] == 99


def test_partial_expiry_closes_but_unsent_expiry_drops_and_retains_connection():
  for partial in (0, 8):
    with tcp_pair() as (original, peer):
      original.sock = DelayedSocket(original.sock, 1, partial=partial)
      now = [time.monotonic()]
      tx = hud_tx.HudTx(original, lambda now=now: now[0])
      tx.send(Msg.HUD, 1, [packet()])
      tx.pump()
      now[0] += .31
      if partial:
        with pytest.raises(LinkError, match='partial message'):
          tx.pump()
        assert tx.last_send['error_reason'] == 'partial_send_expired'
      else:
        tx.pump()
        assert tx.idle and tx.status['tx_dropped'] == 1 and original.sock.fileno() >= 0


def test_broken_pipe_is_recorded_and_stream_closed():
  with tcp_pair() as (original, peer):
    class Broken(DelayedSocket):
      def send(self, raw):
        raise BrokenPipeError(32, 'injected broken pipe')
    original.sock = Broken(original.sock, 0)
    tx = hud_tx.HudTx(original)
    tx.send(Msg.HUD, 1, [packet()])
    with pytest.raises(BrokenPipeError):
      tx.pump()
    assert tx.last_send['errno'] == 32 and tx.last_send['failed']
    assert original.sock.fileno() == -1


def test_clock_bound_prevents_delayed_packet_becoming_fresh_again(tmp_path, monkeypatch):
  monkeypatch.setattr(ncm_display, 'SNAPSHOT', tmp_path / 'hud.json')
  monkeypatch.setattr(ncm_display, 'RUNTIME', tmp_path)
  now = [9000.]
  transport = SimpleNamespace(send_json=lambda *a: None, close=lambda: None)
  session = ncm_display.DisplaySession(transport, SimpleNamespace(close=lambda: None), lambda: now[0])
  def message(kind, seq, value):
    return SimpleNamespace(msg_type=kind, seq=seq, payload=json.dumps(value).encode())
  session.handle(message(Msg.HELLO_REQ, 1, {'client': {'name': 'nexo-ncm-display'}}))
  value = json.loads(packet())
  value['sent'] = 100.
  value['hud_link'] = {'connection_id': 'b' * 32, 'seq': 2, 'comma_produced_mono': 100.,
                       'comma_tx_mono': 100.01, 'jetson_clock_floor': 8900.}
  now[0] += .7  # TCP-delayed data, not a new generation.
  session.handle(message(Msg.HUD, 2, value))
  saved = json.loads(ncm_display.SNAPSHOT.read_text())
  assert saved['updated'] == 9000. and now[0] - saved['updated'] > .5
  assert session.link['source_age_upper_s'] == pytest.approx(.7)


def test_waiting_screen_preserves_both_mirror_modes():
  from PIL import Image
  normal = Image.frombytes('RGBA', (80, 320), hud.waiting_frame(80, 320, True, False))
  mirrored = Image.frombytes('RGBA', (80, 320), hud.waiting_frame(80, 320, True, True))
  assert normal.transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes() == mirrored.tobytes()


@pytest.mark.parametrize('entrypoint', [False, True])
def test_encoder_prime_reuses_neutral_waiting_pixels_but_not_disconnection_warning(monkeypatch, entrypoint):
  import importlib.util

  # -m executes hud.py in a separate namespace. Do not launch the actual renderer or panel.
  renderer = hud
  if entrypoint:
    spec = importlib.util.spec_from_file_location('renderer_entry', hud.__file__)
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
  from openpilot.tools.jetson.hud_encoder import pipeline_class
  sent = []
  class Encoder:
    def check_error(self):
      pass
    def submit_rgba(self, pixels, width, height):
      sent.append(pixels)

  @contextmanager
  def capture(**kwargs):
    yield b'ignored', 80, 320

  timing = dict(display_mode='vehicle', portrait_upload=True, flip_x=True)
  link = {'state': 'connected'}
  monkeypatch.setattr(renderer, 'RENDER_TIMING', timing)
  monkeypatch.setattr(renderer, 'read_fresh', lambda *_: link)
  monkeypatch.setattr(renderer, 'atomic_json', lambda *_: None)
  monkeypatch.setattr(renderer, 'HUD_TRACE', SimpleNamespace(input=lambda *a, **kw: None))
  render = renderer.guarded_capture(capture, lambda: None)
  renderer.waiting_frame.cache_clear()
  try:
    pipeline_class(Encoder, timing)().submit_rgba(b'vehicle', 80, 320)
    with render(portrait_upload=True, flip_x=True) as (waiting, _, _):
      assert len(sent) == 2 and sent[1] == b'vehicle'
      assert sent[0] is waiting
      assert renderer.waiting_frame.cache_info().currsize == 1
    link['state'] = 'retrying'
    with render(portrait_upload=True, flip_x=True) as (warning, _, _):
      assert warning != waiting
      assert renderer.waiting_frame.cache_info().currsize == 2
  finally:
    renderer.waiting_frame.cache_clear()


def test_waiting_cache_keeps_only_two_screens_after_live_mirror_change():
  hud.waiting_frame.cache_clear()
  try:
    for mirror in (False, True, False):
      waiting = hud.waiting_frame(80, 320, True, mirror, offline=False)
      warning = hud.waiting_frame(80, 320, True, mirror, offline=True)
      assert waiting != warning
      assert hud.waiting_frame(80, 320, True, mirror, offline=False) is waiting
      assert hud.waiting_frame(80, 320, True, mirror, offline=True) is warning
      assert hud.waiting_frame.cache_info().currsize == 2
  finally:
    hud.waiting_frame.cache_clear()


def test_encoder_backlog_skips_unsubmitted_input_without_shifting_metadata():
  from openpilot.tools.jetson.hud_encoder import pipeline_class
  class Encoder:
    def check_error(self):
      pass
    def submit_rgba(self, *args):
      pass
  timing = {'capture_mono': 0}
  pipeline = pipeline_class(Encoder, timing)()
  for i in range(5):
    timing['capture_mono'] = i
    pipeline.submit_rgba(b'', 1, 1)
  assert timing['encoder_queue_skips'] == 1
  assert [frame['capture_mono'] for frame in pipeline._hud_frames] == [0, 1, 2, 3]


def test_state_observation_distinguishes_source_stall_from_tcp_delay(tmp_path, monkeypatch):
  monkeypatch.setattr(ncm_display, 'SNAPSHOT', tmp_path / 'hud.json')
  monkeypatch.setattr(ncm_display, 'RUNTIME', tmp_path)
  session = ncm_display.DisplaySession(SimpleNamespace(send_json=lambda *a: None), None, lambda: 9000.)
  session.hello = True
  def state(seq, produced):
    return SimpleNamespace(msg_type=Msg.STATE_REQ, seq=seq,
      payload=json.dumps({'comma_state_mono': 100., 'comma_produced_mono': produced}).encode())
  session.handle(state(1, 99.))
  assert session.source_state['reason'] == 'snapshot_producer_stalled'
  session.handle(state(2, 99.95))
  assert session.source_state['reason'] == 'source_running'
  # A newly sampled old packet is evidence; an old sampling timestamp is not.
  for seq, (sampled, expected) in enumerate([(99.9, 'snapshot_producer_stalled'),
                                             (98., 'source_observation_unconfirmed'),
                                             (None, 'source_observation_unconfirmed')], 3):
    session.handle(SimpleNamespace(msg_type=Msg.STATE_REQ, seq=seq,
      payload=json.dumps({'comma_state_mono': 100., 'comma_produced_mono': 97.,
                          'comma_file_observed_mono': sampled}).encode()))
    assert session.source_state['reason'] == expected
  assert session.last_hud is None  # TCP is alive, but HUD has not arrived.


@pytest.mark.parametrize('initial_wait', [False, True])
def test_actual_encoder_survives_gap_and_decodes_waiting_then_fresh_frames(tmp_path, monkeypatch, initial_wait):
  ffmpeg = os.environ.get('NEXO_TEST_FFMPEG')
  if not ffmpeg:
    pytest.skip('Set NEXO_TEST_FFMPEG to exercise actual libx264')
  import numpy as np
  sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'selfdrive/carrot/cluster'))
  from cluster_h264_pipeline import H264UsbPipeline
  from openpilot.tools.jetson.hud_encoder import pipeline_class
  sent, starts, stops = [], [], []
  panel = SimpleNamespace(start_h264_stream=lambda _: starts.append(True) or 65536,
    stop_h264_stream=lambda: stops.append(True), send_h264_chunk=lambda raw, **kw: sent.append(raw))
  timing = {}
  pipeline = pipeline_class(H264UsbPipeline, timing)(panel, 64, 64, 1, 10, '200k', 1,
    'ffmpeg', '', ffmpeg, 'libx264', '', 'nv12', 0, 'vbr-cfr', False, 65536, False, False, '', False,
    ffmpeg_threads=1)
  pipeline.start()
  pid = pipeline._proc.pid
  try:
    for index in range(16):
      now = time.monotonic()
      mode = 'vehicle' if index < 4 or index >= 10 else 'waiting_data'
      color = (240, 0, 0, 255) if index < 4 else (0, 240, 0, 255) if index >= 10 else (8, 12, 16, 255)
      # One deliberately expired red frame must never reach the decoder.
      if initial_wait and index == 0:
        mode = 'waiting_data'
      expires = now - 1 if index == int(initial_wait) else now + .5 if mode == 'vehicle' else None
      timing.update(capture_mono=now, frame_expires_mono=expires, display_mode=mode)
      pixels = hud.waiting_frame(64, 64, False, False, offline=False) if mode == 'waiting_data' else bytes(color) * (64 * 64)
      pipeline.submit_rgba(pixels, 64, 64)
      deadline = time.monotonic() + 1
      while len(sent) <= index and time.monotonic() < deadline:
        pipeline.check_error()
        time.sleep(.005)
      assert len(sent) == index + 1  # no next RGBA submission or EOF required
      pipeline.check_error()
      assert pipeline._proc.pid == pid and pipeline._proc.poll() is None
    assert starts == [True] and not stops and pipeline.hud_expired_frames == 1
    assert pipeline._debug_stdout_reads == 16 + int(not initial_wait)
  finally:
    pipeline.close()
  assert stops == [True]
  decoded = subprocess.run([ffmpeg, '-v', 'error', '-f', 'h264', '-i', 'pipe:0',
                            '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'],
                           input=b''.join(sent), capture_output=True, check=True, timeout=10).stdout
  frames = np.frombuffer(decoded, np.uint8).reshape(-1, 64, 64, 3).mean(axis=(1, 2))
  assert len(frames) == 16
  n = int(initial_wait) + 1
  assert all(f[0] < 100 for f in frames[:n])  # neutral IDR replaces the expired first red frame
  assert all(f[0] > 200 and f[1] < 30 for f in frames[n:4])
  assert all(35 < min(f) and max(f) < 120 for f in frames[4:10])
  assert np.allclose(frames[n-1], frames[4], atol=4)  # neutral IDR matches the actual waiting scene
  assert all(f[1] > 200 and f[0] < 30 for f in frames[10:])

def test_avi_reader_handles_large_split_packet_and_rejects_truncation():
  from io import BufferedReader, BytesIO
  import struct
  from openpilot.tools.jetson.hud_encoder import avi_pictures
  class Fragmented(BytesIO):
    def readinto(self, buffer):
      return super().readinto(memoryview(buffer)[:17])
  payload = b'\x00\x00\x00\x01\x65' + bytes(70000)
  movie = b'RIFF' + bytes(4) + b'AVI LIST' + bytes.fromhex('ffffffff') + b'movi00dc'
  stream = movie + struct.pack('<I', len(payload)) + payload + b'\x00'
  assert list(avi_pictures(BufferedReader(Fragmented(stream)))) == [payload]
  with pytest.raises(EOFError):
    list(avi_pictures(BytesIO(stream[:-20])))
  with pytest.raises(ValueError):
    list(avi_pictures(BytesIO(movie + struct.pack('<I', 0xffffffff))))

@pytest.mark.parametrize('wait,strict', [(False, False), (True, False), (True, True)])
def test_short_usb_out_never_counts_as_panel_write(wait, strict, monkeypatch):
  from threading import RLock
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'selfdrive/carrot/cluster'))
  from cluster_usb_display import TuringUsbDisplay
  panel = TuringUsbDisplay()
  panel.dev = object()
  panel._usb_lock = RLock()
  panel._ep_out = SimpleNamespace(write=lambda payload, timeout: len(payload) - 1)
  panel._ep_in = SimpleNamespace(read=lambda *a: b'')
  monkeypatch.setattr(panel, '_build_h264_chunk_payload', lambda chunk, **kw: chunk)
  monkeypatch.setattr(panel, '_drain_input', lambda **kw: None)
  with pytest.raises(RuntimeError, match='write failed'):
    panel.send_h264_chunk(b'chunk', wait_for_ack=wait, require_ack_response=strict)
  panel._ep_out.write = lambda payload, timeout: len(payload)
  def timeout(*a):
    raise TimeoutError('optional reply')
  panel._ep_in.read = timeout
  monkeypatch.setattr(panel, '_h264_flow_control', lambda **kw: None)
  if wait and strict:
    with pytest.raises(RuntimeError, match='reply unavailable'):
      panel.send_h264_chunk(b'chunk', wait_for_ack=wait, require_ack_response=strict)
  else:
    panel.send_h264_chunk(b'chunk', wait_for_ack=wait, require_ack_response=strict)


@pytest.mark.parametrize('lag', [.1, .2, .5])
def test_one_late_state_reply_cannot_consume_the_vehicle_lease(lag):
  tx = hud_tx.HudTx(None, clock=lambda: 100., host_clock_floor=9000.)
  received = 100.25 + lag
  tx.observe_reply_clock(9100.25, received)
  floor = tx.clock_floor(received, received)
  assert 8999.998 <= floor <= 9000.
  # A real wire delay still consumes the original 500 ms source lease.
  assert received + 9000. + .5 - (received + floor) >= .5
  assert hud_tx.HudTx(None).clock_floor(received, received) is None


def test_camera_tx_and_host_receipt_only_after_completed_hud_packet(tmp_path, monkeypatch):
  from base64 import b64encode
  from io import BytesIO
  from PIL import Image
  from openpilot.tools.jetson.camera import preview_stamp
  jpg = BytesIO()
  Image.new('RGB', (384, 240)).save(jpg, 'JPEG')
  sample = json.loads(packet())
  sample['cameras']['road'] = {'width': 384, 'height': 240, 'time': sample['sent'] - .02,
                                'jpeg': b64encode(jpg.getvalue()).decode()}
  with tcp_pair() as (transport, peer):
    writer = hud_tx.HudTx(transport)
    writer.send(Msg.HUD, 1, [json.dumps(sample).encode()])
    assert 'last_camera_tx_mono' not in writer.status
    writer.pump()
    assert writer.status['last_camera_tx_mono'] >= sample['sent']
    monkeypatch.setattr(ncm_display, 'SNAPSHOT', tmp_path / 'hud.json')
    session = ncm_display.DisplaySession(SimpleNamespace(), None, lambda: 10000.)
    session.hello = True
    session.handle(peer.recv(.2))
    assert session.camera_received == 10000.
    assert .019 < 10000. - session.camera_capture < .3
  sample['cameras']['road']['time'] -= .5
  assert preview_stamp(sample) is None


def test_waiting_font_failure_uses_ascii_safe_fallback(monkeypatch):
  from PIL import ImageFont
  from openpilot.tools.jetson import hud
  hud.waiting_frame.cache_clear()
  original_truetype = ImageFont.truetype
  def missing_font(font, *args, **kwargs):
    if str(font).endswith('KaiGenGothicKR-Bold.ttf'):
      raise OSError('font unavailable')
    return original_truetype(font, *args, **kwargs)
  monkeypatch.setattr(ImageFont, 'truetype', missing_font)
  try:
    pixels = hud.waiting_frame(80, 320, True, False)
    assert len(pixels) == 80 * 320 * 4
  finally:
    hud.waiting_frame.cache_clear()


def test_state_unsent_expiry_retries_on_same_socket():
  with tcp_pair() as (original, peer):
    delayed = DelayedSocket(original.sock, 10)
    original.sock = delayed
    now = [100.]
    tx = hud_tx.HudTx(original, lambda: now[0])
    numbers = iter(range(1, 10))
    client = SimpleNamespace(t=tx, _next_seq=lambda: next(numbers), hud_source_status={})
    receipt = ncm_display.HudReceipt(tx, True)
    poll = ncm_display.StatePoll(client, lambda: now[0])
    assert poll.poll(receipt) is None and tx.state_wire['state'] == 'queued'
    tx.pump()
    now[0] += 1.01
    tx.pump()
    assert tx.state_wire['state'] == 'dropped' and tx.last_send['bytes_written'] == 0
    assert poll.poll(receipt) is None and poll.pending is None
    assert client.hud_source_status['state_unsent_drops'] == 1 and original.sock.fileno() >= 0
    delayed.until = 0
    now[0] += .11
    assert poll.poll(receipt) is None
    tx.pump()
    msg = peer.recv(.2)
    assert msg.msg_type == Msg.STATE_REQ and msg.seq == 2
    assert tx.state_wire['state'] == 'sent'
    peer.send_json(Msg.STATE_RESP, msg.seq, {'hud_rx_seq': None, 'hud_rx_age': None})
    assert poll.poll(receipt)[0] is False


def test_state_response_deadline_begins_on_wire_not_enqueue():
  with tcp_pair() as (original, peer):
    now = [100.]
    tx = hud_tx.HudTx(original, lambda: now[0])
    client = SimpleNamespace(t=tx, _next_seq=lambda: 1, hud_source_status={})
    receipt = ncm_display.HudReceipt(tx, True)
    poll = ncm_display.StatePoll(client, lambda: now[0])
    assert poll.poll(receipt) is None
    now[0] += .25
    tx.pump()
    assert tx.state_wire == {'seq': 1, 'state': 'sent', 'at': now[0], 'hud_seq': None}
    assert peer.recv(.2).seq == 1
    now[0] += .3
    assert poll.poll(receipt) is None  # .55 since enqueue, .3 since wire.
    now[0] += .21
    assert poll.poll(receipt) is None
    assert client.hud_source_status['state_health'] == 'delayed_unconfirmed'
    now[0] += 2.0
    with pytest.raises(TimeoutError, match='response hard deadline'):
      poll.poll(receipt)


def test_partial_state_expiry_still_closes_corrupted_stream():
  with tcp_pair() as (original, _):
    original.sock = DelayedSocket(original.sock, 10, partial=8)
    now = [100.]
    tx = hud_tx.HudTx(original, lambda: now[0])
    tx.send(Msg.STATE_REQ, 1, [b'{}'])
    tx.pump()
    now[0] += 1.01
    with pytest.raises(LinkError, match='STATE partial control deadline'):
      tx.pump()
    assert original.sock.fileno() == -1


def test_active_unsent_hud_is_replaced_by_latest_without_stream_damage():
  with tcp_pair() as (original, peer):
    original.sock = DelayedSocket(original.sock, 10)
    tx = hud_tx.HudTx(original)
    tx.send(Msg.HUD, 1, [packet()])
    tx.pump()
    assert tx.active['offset'] == 0
    tx.send(Msg.HUD, 2, [packet()])
    assert tx.active is None and tx.status['tx_coalesced'] == 1
    original.sock.until = 0
    tx.pump()
    assert peer.recv(.2).seq == 2


@pytest.mark.parametrize('partial', [0, 8])
def test_state_priority_never_interrupts_partial_frame(partial):
  with tcp_pair() as (original, peer):
    original.sock = DelayedSocket(original.sock, 10, partial=partial)
    now = [time.monotonic()]
    tx = hud_tx.HudTx(original, lambda: now[0])
    tx.send(Msg.HUD, 1, [packet()])
    tx.pump()
    assert not tx.prepare_state()
    now[0] += .12
    if partial:
      assert not tx.prepare_state()
      assert tx.active['offset'] == partial
      return
    assert tx.prepare_state() and tx.idle
    assert tx.status['state_backpressure_skips'] == 1
    tx.send(Msg.STATE_REQ, 2, [b'{}'])
    original.sock.until = 0
    tx.pump()
    message = peer.recv(.2)
    assert message.seq == 2 and message.msg_type == Msg.STATE_REQ


def test_host_recovery_counts_only_completed_hello(tmp_path, monkeypatch):
  monkeypatch.setattr(ncm_display, 'STATUS', tmp_path / 'status.json')
  monkeypatch.setattr(ncm_display, '_diagnostic_events', ncm_display.deque(maxlen=32))
  monkeypatch.setattr(ncm_display, '_last_observations', {})
  for name, value in (('_diagnostic_state', None), ('_connection_anomalies', 0),
                      ('_transport_recoveries', 0), ('_recovery_pending', False), ('_last_transport_error', None)):
    monkeypatch.setattr(ncm_display, name, value)
  ncm_display.publish('connected', hello_complete=True)
  ncm_display.publish('retrying', error='test disconnect')
  ncm_display.publish('waiting_comma_ncm')
  ncm_display.publish('connected', hello_complete=False)
  assert json.loads(ncm_display.STATUS.read_text())['transport_recoveries'] == 0
  ncm_display.publish('connected', hello_complete=True)
  result = json.loads(ncm_display.STATUS.read_text())
  assert result['hello_complete'] is True
  assert result['connection_anomalies'] == result['transport_recoveries'] == 1


def test_late_ordered_state_reply_keeps_socket_but_never_renews_receipt():
  with tcp_pair() as (original, peer):
    now = [100.]
    tx = hud_tx.HudTx(original, lambda: now[0])
    tx.last_hud_seq = 7
    numbers = iter((8, 9))
    client = SimpleNamespace(t=tx, _next_seq=lambda: next(numbers), hud_source_status={})
    receipt = ncm_display.HudReceipt(tx, True)
    poll = ncm_display.StatePoll(client, lambda: now[0])
    assert poll.poll(receipt) is None
    assert not poll.optional_admission_paused()
    tx.pump()
    assert peer.recv(.2).seq == 8
    now[0] += .3
    assert poll.optional_admission_paused()
    now[0] += .5
    assert poll.poll(receipt) is None
    assert client.last_state is None and receipt.fresh_for == 0
    peer.send_json(Msg.STATE_RESP, 8, {'hud_rx_seq': 7, 'hud_rx_age': .01})
    assert poll.poll(receipt)[0] is False
    assert receipt.fresh_for == 0 and client.last_state is None
    assert client.hud_source_status['state_late_replies'] == 1
    assert original.sock.fileno() >= 0
    assert poll.poll(receipt) is None
    tx.pump()
    assert peer.recv(.2).seq == 9
    peer.send_json(Msg.STATE_RESP, 9, {'hud_rx_seq': 7, 'hud_rx_age': .01})
    assert poll.poll(receipt)[0] is True
    assert client.hud_source_status['state_health'] == 'fresh'
    assert not poll.optional_admission_paused()


def test_state_never_queued_is_bounded_by_no_progress_watchdog():
  now = [100.]
  client = SimpleNamespace(t=SimpleNamespace(pump=lambda: None, prepare_state=lambda: False),
                           hud_source_status={})
  receipt = ncm_display.HudReceipt(client.t, True)
  poll = ncm_display.StatePoll(client, lambda: now[0])
  assert poll.poll(receipt) is None
  now[0] += .6
  assert poll.poll(receipt) is None
  assert client.hud_source_status['state_health'] == 'delayed_unconfirmed'
  now[0] += 2.5
  with pytest.raises(TimeoutError, match='no progress hard deadline'):
    poll.poll(receipt)


@pytest.mark.parametrize('partial', [0, 8])
def test_optional_pause_drops_only_unsent_hud_and_media_preserves_state(partial):
  with tcp_pair() as (original, peer):
    original.sock = DelayedSocket(original.sock, 10, partial=partial)
    tx = hud_tx.HudTx(original)
    tx.send(Msg.HUD, 1, [packet()])
    tx.pump()
    tx.send(Msg.NAVI_MEDIA, 2, [b'optional'])
    tx.send(Msg.STATE_REQ, 3, [b'{}'])
    tx.suspend_optional()
    assert tx.status['state_optional_drops'] == (1 if partial else 2)
    assert [item['seq'] for item in tx.queue] == [3]
    assert (tx.active is not None) == bool(partial)
    assert tx.state_wire['state'] == 'queued'
    original.sock.until = 0
    tx.pump()
    if partial:
      assert peer.recv(.2).seq == 1
    msg = peer.recv(.2)
    assert msg.msg_type == Msg.STATE_REQ and msg.seq == 3
    assert tx.state_wire['state'] == 'sent'
    assert tx.state_wire['hud_seq'] == (1 if partial else None)
    assert original.sock.fileno() >= 0


def test_send_session_suspends_optional_data_during_delayed_state(tmp_path, monkeypatch):
  from openpilot.tools.jetson.transport.base import LinkTimeout
  with tcp_pair() as (original, peer):
    now = [100.]
    def clock():
      return now[0]
    sequence = iter(range(1, 1000))
    tx = hud_tx.HudTx(original, clock)
    client = SimpleNamespace(t=tx, _next_seq=lambda: next(sequence),
      hello=lambda **kw: {ncm_display.DISPLAY_CAPABILITY: True, ncm_display.CAPABILITY: True,
                          ncm_display.ACK_CAPABILITY: True})
    calls, statuses, replies = [], [], []
    last_hud = [None]
    def send(sender):
      calls.append(clock())
      raw = json.loads(packet())
      raw['sent'] = clock()
      sender.t.send(Msg.HUD, sender._next_seq(), [json.dumps(raw).encode()])
    publisher = SimpleNamespace(status={}, send=send)
    monkeypatch.setattr(ncm_display, 'publish', lambda state, **values: statuses.append(dict(values)))
    def sleep(seconds):
      now[0] += seconds
      while True:
        try:
          msg = peer.recv(.001)
        except LinkTimeout:
          break
        if msg.msg_type == Msg.HUD:
          last_hud[0] = msg.seq
        elif msg.msg_type == Msg.STATE_REQ:
          delay = .40 if not replies and msg.seq == 1 else .02
          replies.append((clock() + delay, msg.seq, last_hud[0]))
      while replies and clock() >= replies[0][0]:
        _, seq, hud_seq = replies.pop(0)
        peer.send_json(Msg.STATE_RESP, seq, {'hud_rx_seq': hud_seq, 'hud_rx_age': .01 if hud_seq is not None else None})
    ncm_display.send_session(client, publisher, lambda: clock() < 101., clock=clock, sleep=sleep)
    paused = [s for s in statuses if s.get('state_optional_paused')]
    assert paused and all(not s['hud_rx_confirmed'] for s in paused)
    assert all(s['snapshot_file_mono'] is None for s in paused)
    assert not statuses[-1]['state_optional_paused']
    assert statuses[-1]['state_optional_pause_count'] == 1
    assert max(b - a for a, b in zip(calls, calls[1:], strict=False)) > .1
    assert original.sock.fileno() >= 0


def test_ack_refresh_precedes_admission_pause_and_old_receipt_expiry(monkeypatch):
  # Real ordered TCP, deterministic 20/40 ms polling and one older host snapshot.
  from openpilot.tools.jetson.transport import base
  with tcp_pair() as (original, peer):
    tick = 0
    def clock():
      return 100. + tick * .02
    # Frame parsing must see the same simulated time as StatePoll. Otherwise
    # being descheduled between header and body can invent a 20 ms delay.
    # Still use the real socket timeout. End a poll on its first empty read,
    # since the simulated clock only advances between polls.
    monkeypatch.setattr(base, 'time', SimpleNamespace(monotonic=clock))
    read = JetlinkNcmTcpTransport._read_into
    def read_once(transport, dest, timeout):
      n = read(transport, dest, timeout)
      if not n:
        raise base.LinkTimeout('end of simulated poll')
      return n
    monkeypatch.setattr(JetlinkNcmTcpTransport, '_read_into', read_once)
    tx = hud_tx.HudTx(original, clock)
    numbers = iter(range(1, 1000))
    client = SimpleNamespace(t=tx, _next_seq=lambda: next(numbers),
      hello=lambda **kw: {ncm_display.DISPLAY_CAPABILITY: True, ncm_display.CAPABILITY: True,
                          ncm_display.ACK_CAPABILITY: True})
    submitted, frames, statuses, requests = [], [], [], []
    last_hud = pending = None
    def send(sender):
      # A 10 Hz producer keeps the last snapshot available between ticks.
      produced = tick - (tick - 2) % 5
      if produced >= 0 and (not submitted or produced > submitted[-1]):
        raw = json.dumps(dict(json.loads(packet()), sent=100. + produced * .02)).encode()
        sender.t.send(Msg.HUD, sender._next_seq(), [raw])
        submitted.append(produced)
    def sleep(seconds):
      nonlocal tick, last_hud, pending
      while True:
        try:
          msg = peer.recv(.001)
        except base.LinkTimeout:
          break
        if msg.msg_type == Msg.HUD:
          last_hud = msg.seq
          assert json.loads(msg.payload.tobytes())['sent'] == clock()
          frames.append(tick)
        else:
          assert msg.msg_type == Msg.STATE_REQ and pending is None
          requests.append(tick)
          pending = (tick + 1 + len(requests) % 2, msg.seq, last_hud)
      tick += 1
      if pending is not None and tick == pending[0]:
        _, seq, hud_seq = pending
        age = .28 if len(requests) == 4 else .049659904
        peer.send_json(Msg.STATE_RESP, seq, {'hud_rx_seq': hud_seq, 'hud_rx_age': age if hud_seq is not None else None})
        pending = None
    monkeypatch.setattr(ncm_display, 'publish', lambda state, **values: statuses.append(values))
    publisher = SimpleNamespace(status={}, send=send)
    ncm_display.send_session(client, publisher, lambda: tick < 100, clock=clock, sleep=sleep)
    assert submitted == frames == list(range(2, 100, 5))
    assert len(requests) >= 8 and min(b - a for a, b in zip(requests, requests[1:], strict=False)) >= 8
    confirmed = [v['hud_rx_confirmed'] for v in statuses]
    assert all(confirmed[confirmed.index(True):])
    assert not publisher.status.get('state_optional_pause_count')
    assert original.sock.fileno() >= 0


@pytest.mark.parametrize('rtt,age', [(.17, .01), (.04, .48), (.04, .5)])
def test_slow_reply_or_expired_receipt_does_not_accelerate_state(rtt, age):
  with tcp_pair() as (original, peer):
    now = [100.]
    tx = hud_tx.HudTx(original, lambda: now[0])
    tx.last_hud_seq = 7
    poll = ncm_display.StatePoll(SimpleNamespace(t=tx, _next_seq=lambda: 8), lambda: now[0])
    receipt = ncm_display.HudReceipt(tx, True)
    assert poll.poll(receipt) is None
    tx.pump()
    assert peer.recv(.2).seq == 8
    now[0] += rtt
    peer.send_json(Msg.STATE_RESP, 8, {'hud_rx_seq': 7, 'hud_rx_age': age})
    assert poll.poll(receipt) is not None
    assert poll.next_request == 100.25
    assert receipt.fresh_for == pytest.approx(.5 - age)


def test_partial_hud_tail_can_finish_below_tcp_writable_threshold(monkeypatch):
  # Reproduce the byte counts of a partially queued HUD, including the wire header.
  with tcp_pair() as (original, peer):
    now = [100.]
    tx = hud_tx.HudTx(original, lambda: now[0])
    value = dict(json.loads(packet()), sent=99.95, fill='')
    meta = dict(connection_id=tx.connection_id, seq=1333, comma_produced_mono=99.95, comma_tx_mono=100.)
    size = len(json.dumps(dict(value, hud_link=meta), separators=(',', ':')).encode())
    value['fill'] = 'x' * (47954 - hud_tx.P.HEADER_SIZE - size)
    original.sock = DelayedSocket(original.sock, 10, partial=41691)
    # The socket has room for the tail later but poll still reports no POLLOUT.
    def poll(read, write, errors, timeout):
      return [], write if original.sock.partial else [], []
    monkeypatch.setattr(hud_tx, 'select', SimpleNamespace(select=poll))
    tx.send(Msg.HUD, 1333, [json.dumps(value).encode()])
    tx.pump()
    assert tx.last_send['pending_bytes'] == 6263
    assert not tx.idle
    now[0] += .02
    original.sock.until = 0
    tx.pump()
    assert tx.idle
    msg = peer.recv(.2)
    assert msg.seq == 1333 and json.loads(msg.payload.tobytes()) == dict(value, hud_link=meta)
    assert tx.last_send['tail_probe_bytes'] == 6263
    assert tx.last_send['tail_probes'] == 2


@pytest.mark.parametrize('kind,first,blocking', [
  (Msg.HUD, 0, False), (Msg.STATE_REQ, 8, False), (Msg.NAVI_MEDIA, 8, False), (Msg.HUD, 8, True),
])
def test_no_tail_probe_for_unsent_other_messages_or_blocking_socket(monkeypatch, kind, first, blocking):
  with tcp_pair() as (original, peer):
    original.sock = DelayedSocket(original.sock, 0, partial=first)
    original.sock.setblocking(blocking)
    def poll(read, write, errors, timeout):
      return [], write if original.sock.partial else [], []
    monkeypatch.setattr(hud_tx, 'select', SimpleNamespace(select=poll))
    tx = hud_tx.HudTx(original)
    tx.send(kind, 1, [packet()])
    tx.pump()
    assert tx.last_send['bytes_written'] == first
    assert 'tail_probes' not in tx.last_send


@pytest.mark.parametrize('kind', [Msg.HUD, Msg.NAVI_MEDIA, Msg.STATE_REQ])
@pytest.mark.parametrize('first', [0, 8])
@pytest.mark.parametrize('offset', [-1e-9, 0., 1e-9])
def test_writable_poll_does_not_extend_message_deadline(monkeypatch, kind, first, offset):
  with tcp_pair() as (original, peer):
    now = [100.]
    original.sock = DelayedSocket(original.sock, 0, partial=first)
    tx = hud_tx.HudTx(original, lambda: now[0])
    def poll(read, write, errors, timeout):
      if not original.sock.partial and tx.active['seq'] == 1:
        now[0] = tx.active['deadline'] + offset
      return [], write, []
    monkeypatch.setattr(hud_tx, 'select', SimpleNamespace(select=poll))
    tx.send(kind, 1, [json.dumps(dict(json.loads(packet()), sent=100.)).encode()])
    if offset >= 0 and first:
      with pytest.raises(LinkError):
        tx.pump(budget=2.)
      assert tx.last_send['error_reason'] == 'partial_send_expired'
      assert tx.last_send['bytes_written'] == first and original.sock.fileno() == -1
      peer.sock.settimeout(.2)
      assert len(peer.sock.recv(256)) == first and peer.sock.recv(1) == b''
    else:
      tx.pump(budget=2.)
      assert tx.idle and original.sock.fileno() >= 0
      if offset < 0:
        assert peer.recv(.2).seq == 1
        assert tx.status['tx_dropped'] == 0
      else:
        assert tx.status['tx_dropped'] == 1 and tx.last_send['bytes_written'] == 0
        assert tx.last_hud_seq is None and not tx.last_send['tx_waiting']
        if kind == Msg.STATE_REQ:
          assert tx.state_wire['state'] == 'dropped'
        tx.send(Msg.STATE_REQ, 2)
        tx.pump()
        assert peer.recv(.2).seq == 2


def test_writable_poll_preserves_unsent_hud_across_pump_slices(monkeypatch):
  with tcp_pair() as (original, peer):
    now = [100.]
    tx = hud_tx.HudTx(original, lambda: now[0])
    def poll(read, write, errors, timeout):
      now[0] = 100.012
      return [], write, []
    monkeypatch.setattr(hud_tx, 'select', SimpleNamespace(select=poll))
    tx.send(Msg.HUD, 1, [json.dumps(dict(json.loads(packet()), sent=100.)).encode()])
    tx.pump()
    assert tx.last_send['bytes_written'] == 0 and not tx.idle
    tx.pump()
    assert tx.idle and tx.status['tx_dropped'] == 0 and peer.recv(.2).seq == 1


def test_bounded_tail_probe_cannot_extend_freshness_deadline(monkeypatch):
  with tcp_pair() as (original, peer):
    now = [100.]
    tx = hud_tx.HudTx(original, lambda: now[0])
    original.sock = DelayedSocket(original.sock, 0, partial=8)
    ready = [True]
    def poll(read, write, errors, timeout):
      if ready and ready.pop():
        return [], write, []
      original.sock.partial = 1
      return [], [], []
    monkeypatch.setattr(hud_tx, 'select', SimpleNamespace(select=poll))
    tx.send(Msg.HUD, 1, [json.dumps(dict(json.loads(packet()), sent=99.95)).encode()])
    tx.pump()
    assert tx.last_send['bytes_written'] == 9
    assert tx.last_send['tail_probes'] == 1
    now[0] += .25388
    with pytest.raises(LinkError, match='partial message'):
      tx.pump()
    assert tx.last_send['bytes_written'] == 9
    assert tx.last_send['error_reason'] == 'partial_send_expired'
    assert original.sock.fileno() == -1


@pytest.mark.parametrize('source', ['neutral', 'offline', 'mismatched_layout', 'untrusted'])
def test_only_same_layout_neutral_pixels_can_prime_the_next_vehicle_output(source):
  from openpilot.tools.jetson.hud_encoder import pipeline_class, waiting_frame
  inputs, outputs = [], []
  timing = dict(capture_mono=10., display_mode='waiting_data')

  class Encoder:
    chunk_size = 1024
    def check_error(self):
      pass
    def submit_rgba(self, pixels, width, height):
      inputs.append(pixels)
    def _packetize_h264_for_usb(self, raw, size):
      return [raw]
    def _write_dump(self, raw):
      pass
    def _record_h264_unit(self, *args):
      pass
    def _send_h264_chunk(self, raw, *args, **kwargs):
      outputs.append((raw, timing['output_marks'][0] if timing['output_marks'] else None))

  pipeline = pipeline_class(Encoder, timing)()
  pixels = waiting_frame(80, 320, False, False, offline=source == 'offline')
  if source == 'untrusted':
    pixels = b'untrusted'
  pipeline.submit_rgba(pixels, 80, 320)
  timing.update(display_mode='vehicle', capture_mono=10.1, frame_expires_mono=0.,
                flip_x=source == 'mismatched_layout')
  pipeline.submit_rgba(b'stale', 80, 320)
  # The next capture can already be pending when the earlier picture is returned.
  assert len(inputs) == (2 if source == 'neutral' else 3)
  pipeline._hud_access_unit(b'waiting')
  if source != 'neutral':
    pipeline._hud_access_unit(b'prime')
  pipeline._hud_access_unit(b'stale')
  assert outputs == [(b'waiting', 10.), (b'waiting' if source == 'neutral' else b'prime', None)]
  assert pipeline.hud_expired_frames == 1
