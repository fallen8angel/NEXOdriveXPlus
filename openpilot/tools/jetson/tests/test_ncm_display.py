"""Real stream/session tests; GPU, USB topology and renderer are not hardware tested."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.modeld.jetlink.client import JetlinkClient
from openpilot.selfdrive.modeld.jetlink.display import snapshot_packet
from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport
from openpilot.selfdrive.modeld.jetlink.protocol import Msg
from openpilot.tools.jetson import ncm_display as display
from openpilot.tools.jetson.hud import run_owned_session
from openpilot.tools.jetson.protected_probe import ProbeReport


def snapshot():
  return {'version': 1, 'sent': 1., 'events': {}, 'params': {}, 'mono': {}, 'received': {},
          'valid': {}, 'alive': {}, 'cameras': {}}


def message(kind, seq=1, value=None):
  return SimpleNamespace(msg_type=kind, seq=seq, payload=json.dumps(value or {}).encode())


@pytest.fixture
def session(tmp_path, monkeypatch):
  monkeypatch.setattr(display, 'SNAPSHOT', tmp_path / 'hud.json')
  monkeypatch.setattr(display, 'RUNTIME', tmp_path)
  sent = []
  transport = SimpleNamespace(send_json=lambda *a: sent.append(a), close=lambda: None)
  navi = SimpleNamespace(send=lambda raw: sent.append(raw), close=lambda: None)
  return display.DisplaySession(transport, navi), sent


@pytest.mark.parametrize('kind', [Msg.ENGINE_REQ, Msg.INFER_REQ, Msg.UPLOAD_CHUNK, Msg.SHUTDOWN_REQ, 0x4002])
def test_display_host_rejects_every_model_and_management_operation(session, kind):
  host, sent = session
  host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}}))
  with pytest.raises(ValueError, match='forbidden'):
    host.handle(message(kind, 2))
  assert len(sent) == 1 and sent[0][2][display.DISPLAY_CAPABILITY]


def test_inference_client_and_no_handshake_are_refused(session):
  host, _ = session
  with pytest.raises(ValueError, match='inference clients'):
    host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-jetlink'}}))
  with pytest.raises(ValueError, match='HELLO required'):
    host.handle(message(Msg.HUD, 2))


def test_fresh_hud_and_panel_transmission_are_distinct(session):
  host, sent = session
  host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}}))
  value = {**snapshot(), 'session': 'a' * 32, 'wall_time_unix': 1793930400.25}
  host.handle(message(Msg.HUD, 2, value))
  host.handle(message(Msg.STATE_REQ, 3))
  assert sent[-1][2]['telemetry'] == {'carrot_hud_connected': False, 'hud_data_received': True}
  assert json.loads(display.SNAPSHOT.read_text())['session'] == 'a' * 32
  assert json.loads(display.SNAPSHOT.read_text())['wall_time_unix'] == 1793930400.25
  with pytest.raises(ValueError, match='sequence'):
    host.handle(message(Msg.HUD, 2, value))
  host.close()
  assert not display.SNAPSHOT.exists()


def test_display_opt_in_never_enables_inference(tmp_path, monkeypatch):
  marker = tmp_path / 'opt-in'
  monkeypatch.setattr(display, 'OPT_IN', marker)
  monkeypatch.setattr(display, 'enabled', lambda: False)
  params = SimpleNamespace(get_bool=lambda name: False)
  assert not display.requested(params)
  marker.touch()
  assert display.requested(params)
  assert not display.requested(SimpleNamespace(get_bool=lambda name: True))
  monkeypatch.setattr(display, 'enabled', lambda: True)
  assert not display.requested(params)


@pytest.mark.parametrize('fails', [False, True])
def test_boot_display_lock_is_released_on_data_loss(fails):
  calls = []
  @contextmanager
  def owner(hud):
    assert hud is True
    calls.append('acquire')
    try:
      yield True
    finally:
      calls.append('release')
  def run():
    calls.append('render')
    if fails:
      raise ConnectionError('snapshot expired')
  if fails:
    with pytest.raises(ConnectionError):
      run_owned_session(run, owner)
  else:
    run_owned_session(run, owner)
  assert calls == ['acquire', 'render', 'release']


def test_probe_failure_preserves_specific_phase(tmp_path):
  report = ProbeReport(tmp_path / 'probe.json')
  report.record('engine_build_or_load')
  report.record(state='failed', error='No implementation for Conv + GELU')
  result = json.loads(report.path.read_text())
  assert result['phase'] == 'engine_build_or_load' and not result['physical_hud_verified']
  assert result['state'] == 'failed' and not result['synthetic_inference']


@pytest.mark.parametrize('cycles', [2, 500])
def test_real_tcp_display_reconnect_without_engine(tmp_path, monkeypatch, cycles):
  vendor = Path(os.environ['CARROT_JETSON'])
  monkeypatch.syspath_prepend(str(vendor / 'third_party/jetlink'))
  from openpilot.tools.jetson.ncm_server import transport_class
  monkeypatch.setattr(display, 'SNAPSHOT', tmp_path / 'hud.json')
  monkeypatch.setattr(display, 'STATUS', tmp_path / 'status.json')
  for _ in range(cycles):  # New stream after comma or Jetson restart.
    listener = socket.socket()
    listener.bind(('127.0.0.1', 0))
    listener.listen(1)
    sock = socket.create_connection(listener.getsockname())
    peer, _ = listener.accept()
    listener.close()
    client = JetlinkClient(JetlinkNcmTcpTransport(sock), name='nexo-ncm-display')
    server = display.DisplaySession(transport_class()(peer), SimpleNamespace(send=lambda raw: None, close=lambda: None))
    errors = []
    def serve(server=server, errors=errors):
      try:
        for _ in range(4):  # HELLO, HUD, STATE, STATE.
          server.handle(server.t.recv(1))
      except BaseException as error:
        errors.append(error)
    thread = threading.Thread(target=serve)
    thread.start()
    try:
      hello = client.hello()
      assert hello[display.DISPLAY_CAPABILITY] and hello[display.ACK_CAPABILITY]
      receipt = display.HudReceipt(client.t, supported=True)
      receipt.send(Msg.HUD, client._next_seq(), [snapshot_packet(json.dumps(snapshot()).encode(), 'a' * 32)])
      state = client.state()
      assert state['telemetry']['hud_data_received'] and receipt.check(state)
      assert client.state()['engine'] is None
      thread.join(2)
      assert not thread.is_alive() and not errors
    except Exception as error:
      # Keep the strict single-poll test. A server-side 100 ms poll
      # failure can otherwise surface only as a later client timeout.
      if errors:
        raise error from errors[0]
      raise
    finally:
      client.close()
      server.close()
      thread.join(2)
    assert not display.SNAPSHOT.exists()


def test_client_refuses_normal_inference_host_before_sending_hud(monkeypatch):
  client = SimpleNamespace(hello=lambda **kw: {display.CAPABILITY: True})
  with pytest.raises(ValueError, match='display-only host'):
    display.send_session(client, None, lambda: True)


def test_real_tcp_signal_faults_keep_base_hud_and_ack(tmp_path, monkeypatch):
  from openpilot.tools.jetson.hud_signals import RemoteSignals
  from openpilot.tools.jetson.tests.test_hud_signals import packet
  monkeypatch.syspath_prepend(str(Path(os.environ['CARROT_JETSON']) / 'third_party/jetlink'))
  from openpilot.tools.jetson.ncm_server import transport_class
  monkeypatch.setattr(display, 'SNAPSHOT', tmp_path / 'hud.json')
  listener = socket.socket()
  listener.bind(('127.0.0.1', 0))
  listener.listen(1)
  sock = socket.create_connection(listener.getsockname())
  peer, _ = listener.accept()
  listener.close()
  client = JetlinkClient(JetlinkNcmTcpTransport(sock), name='nexo-ncm-display')
  server = display.DisplaySession(transport_class()(peer), SimpleNamespace(send=lambda raw: None, close=lambda: None))
  cases = ('red', 'green', 'invalid', 'mismatch', 'no-camera', 'expired', 'restart', 'unknown')
  errors = []
  def serve():
    try:
      for _ in range(1 + len(cases) * 2):
        server.handle(server.t.recv(2))
    except Exception as error:
      errors.append(error)
  worker = threading.Thread(target=serve)
  worker.start()
  try:
    client.hello()
    receipt, reader = display.HudReceipt(client.t, True), RemoteSignals()
    for index, case in enumerate(cases):
      value = packet(stamp=100 + index, sent=100.1 + index, fid=index,
                     raw=case if case in ('red', 'green') else 'unknown')
      if case == 'invalid':
        value['signal_display'] = {'version': 2, 'record': []}
      elif case == 'mismatch':
        value['cameras']['road']['frame'] += 1
      elif case == 'no-camera':
        value['cameras'] = {}
      elif case == 'expired':
        value['sent'] += 1
      elif case == 'restart':
        value['signal_display']['record'].update(session='restarted-observer', frame_id=0)
        value['cameras']['road']['frame'] = 0
      receipt.send(Msg.HUD, client._next_seq(), [snapshot_packet(json.dumps(value).encode(), 'a' * 32)])
      state = client.state()
      assert receipt.check(state) and state['telemetry']['hud_data_received'] and state['engine'] is None
      received = json.loads(display.SNAPSHOT.read_text())
      assert received['params']['IsOnroad'] == 'MQ=='
      lights = reader.read(received, time.monotonic())
      assert bool(lights) == (case in ('red', 'green', 'restart', 'unknown'))
      if lights:
        assert lights[0]['kind'] == (case if case in ('red', 'green') else 'unknown')
    worker.join(3)
    assert not worker.is_alive() and not errors
  finally:
    client.close()
    server.close()
    worker.join(3)
  assert not display.SNAPSHOT.exists()


def test_host_dispatch_does_not_import_gpu(monkeypatch):
  from openpilot.tools.jetson import native_host
  monkeypatch.setenv('NEXO_JETLINK_DISPLAY_ONLY', '1')
  monkeypatch.setattr(native_host.Path, 'is_file', lambda self: True)
  calls = []
  monkeypatch.setattr(display, 'host_main', lambda: calls.append('display'))
  monkeypatch.setitem(sys.modules, 'tensorrt', None)
  native_host.main()
  assert calls == ['display']


def test_status_reports_display_connection_without_inference(tmp_path, monkeypatch):
  from openpilot.selfdrive.carrot.server.services import jetson
  monkeypatch.setattr(jetson, 'NCM_DISPLAY_STATUS', tmp_path / 'ncm.json')
  monkeypatch.setattr(jetson, 'DISPLAY_STATUS', tmp_path / 'old.json')
  monkeypatch.setattr(jetson, 'LINK_STATUS', ())
  monkeypatch.setattr(jetson, 'MODEL_STATUS', ())
  monkeypatch.setattr(jetson, 'UDC_ROOT', tmp_path / 'udc')
  jetson.NCM_DISPLAY_STATUS.write_text(json.dumps({'updated': 100., 'state': 'connected',
    'peer': {'telemetry': {'carrot_hud_connected': True}}, 'last_hud_tx_mono': 100.,
    'hud_enabled': True, 'capability_negotiated': True}))
  result = jetson.snapshot({}, now=100.1)
  assert result['connected'] and result['status']['usb_connected'] and result['hud_tx_recent']
  assert result['status']['model_active'] is False and result['status']['model_ready'] is False
  assert not jetson.snapshot({}, now=102.)['connected']


def test_display_candidate_probe_never_imports_tensorrt(tmp_path, monkeypatch):
  from openpilot.tools.jetson import protected_probe, hud
  vendor = Path(os.environ['CARROT_JETSON'])
  monkeypatch.setenv('CARROT_JETSON', str(vendor))  # Probe changes its own child environment.
  monkeypatch.setattr(sys, 'path', list(sys.path))
  monkeypatch.syspath_prepend(str(vendor / 'tools/jetlink'))
  monkeypatch.syspath_prepend(str(vendor / 'third_party/jetlink'))
  monkeypatch.setitem(sys.modules, 'tensorrt', None)
  monkeypatch.setitem(sys.modules, 'main', SimpleNamespace(main=lambda: None))
  monkeypatch.setattr(hud, 'install_adapters', lambda **kw: None)  # Linux renderer imports separately required on Jetson.
  report = ProbeReport(tmp_path / 'probe.json', display_only=True)
  protected_probe.run_probe(report)
  assert report.value['state'] == 'passed' and not report.value['synthetic_inference']
  assert report.value['phase'] == 'display_software_checked' and not report.value['physical_hud_verified']


@pytest.mark.parametrize('phase', ['hud_imports', 'engine_build_or_load', 'engine_output_contract'])
def test_probe_main_keeps_failure_stage_for_installer(tmp_path, monkeypatch, phase):
  from openpilot.tools.jetson import protected_probe
  monkeypatch.setattr(sys, 'argv', ['probe', str(tmp_path)])
  def fail(report):
    report.record(phase)
    raise RuntimeError('candidate failed')
  monkeypatch.setattr(protected_probe, 'run_probe', fail)
  with pytest.raises(RuntimeError, match='candidate failed'):
    protected_probe.main()
  record = json.loads((tmp_path / 'nexo-probe.json').read_text())
  assert record['state'] == 'failed' and record['phase'] == phase


@pytest.mark.parametrize('handshake', [False, True])
def test_session_deadline_rejects_late_or_partial_peer(session, handshake):
  host, _ = session
  now = [100.]
  host.clock, host.last_activity = lambda: now[0], now[0]
  if handshake:
    host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}}))
  limit = display.IDLE_TIMEOUT if handshake else display.HELLO_TIMEOUT
  now[0] += limit - .01
  host.check_alive()
  # Partial bytes must not extend the complete-message activity deadline.
  now[0] += .02
  with pytest.raises(TimeoutError, match='idle' if handshake else 'HELLO'):
    host.check_alive()
  with pytest.raises(TimeoutError):
    host.handle(message(Msg.STATE_REQ, 2))


def test_idle_deadline_moves_on_valid_state_and_repeated_hello_is_refused(session):
  host, _ = session
  now = [100.]
  host.clock, host.last_activity = lambda: now[0], now[0]
  host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}}))
  for seq in range(2, 10):
    now[0] += display.IDLE_TIMEOUT - .1
    host.handle(message(Msg.STATE_REQ, seq))
  with pytest.raises(ValueError, match='already completed'):
    host.handle(message(Msg.HELLO_REQ, 10, {'client': {'name': 'nexo-ncm-display'}}))


def test_host_receipt_only_advances_after_successful_snapshot_write(session, monkeypatch):
  host, sent = session
  host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}}))
  host.handle(message(Msg.STATE_REQ, 2))
  assert sent[-1][2]['hud_rx_seq'] is None and sent[-1][2]['hud_rx_age'] is None
  def fail(*args):
    raise OSError('snapshot storage failed')
  monkeypatch.setattr(display, 'atomic_json', fail)
  with pytest.raises(OSError):
    host.handle(message(Msg.HUD, 3, {**snapshot(), 'session': 'a' * 32}))
  assert host.last_hud is None and host.last_hud_seq is None


@pytest.mark.parametrize('fault', ['once', 'twice', 'expired', 'late', 'other', 'directory'])
def test_atomic_hud_publish_lost_staging_file(session, monkeypatch, fault):
  host, sent = session
  now = [224.]
  host.clock, host.last_activity = lambda: now[0], now[0]
  host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}}))
  frame = {**snapshot(), 'session': 'a' * 32,
           'hud_link': {'connection_id': 'b' * 32, 'seq': 2, 'comma_produced_mono': 9.75, 'comma_tx_mono': 10.}}
  replace = os.replace
  writes = []

  def lose_stage(src, dst):
    if dst == display.SNAPSHOT:
      writes.append(json.loads(src.read_bytes()))
      if fault == 'other':
        raise FileNotFoundError(2, 'unrelated file', 'other')
      if len(writes) == 1 or fault == 'twice':
        src.unlink()
        if fault == 'directory':
          src.parent.rmdir()
        now[0] += .25 if fault == 'expired' else .01
      elif fault == 'late':
        now[0] += .25
    replace(src, dst)

  monkeypatch.setattr(os, 'replace', lose_stage)
  if fault != 'once':
    with pytest.raises(FileNotFoundError):
      host.handle(message(Msg.HUD, 2, frame))
    assert len(writes) == (2 if fault in ('twice', 'late') else 1)
    assert host.last_hud_seq is None and host.last_hud is None
    assert not display.SNAPSHOT.exists()
    return
  host.handle(message(Msg.HUD, 2, frame))
  assert len(writes) == 2 and writes[0] == writes[1] == json.loads(display.SNAPSHOT.read_bytes())
  assert writes[1]['updated'] == 223.75
  host.handle(message(Msg.STATE_REQ, 3))
  assert sent[-1][2]['hud_rx_seq'] == 2 and sent[-1][2]['hud_store_recoveries'] == 1
  host.handle(message(Msg.HUD, 4, {**snapshot(), 'session': 'a' * 32}))
  host.handle(message(Msg.STATE_REQ, 5))
  assert len(writes) == 3 and sent[-1][2]['hud_rx_seq'] == 4 and sent[-1][2]['hud_store_recoveries'] == 1
  assert not list(display.RUNTIME.glob('*.tmp'))


def test_receipt_age_uses_host_clock_without_comparing_comma_clock(session):
  host, sent = session
  now = [9000.]
  host.clock, host.last_activity = lambda: now[0], now[0]
  host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}}))
  host.handle(message(Msg.HUD, 2, {**snapshot(), 'session': 'a' * 32}))
  now[0] += .75
  host.handle(message(Msg.STATE_REQ, 3))
  state = sent[-1][2]
  assert state['hud_rx_seq'] == 2 and state['hud_rx_age'] == .75
  assert not state['telemetry']['hud_data_received']


@pytest.mark.parametrize('seq,age', [(None, None), (1, .1), (3, .1), (True, .1), (2., .1),
                                   (2, -1), (2, float('nan')), (2, float('inf')), (2, True), (2, None)])
def test_missing_old_future_or_invalid_acknowledgement_invalidates_session(seq, age):
  receipt = display.HudReceipt(SimpleNamespace(send=lambda *a, **kw: None), True)
  receipt.send(Msg.HUD, 2, [b'snapshot'])
  with pytest.raises(ValueError, match='acknowledgement|receipt age'):
    receipt.check({'hud_rx_seq': seq, 'hud_rx_age': age})


def test_receipt_does_not_confuse_media_or_stale_receipt_with_fresh_hud():
  receipt = display.HudReceipt(SimpleNamespace(send=lambda *a, **kw: None), True)
  assert not receipt.check({'hud_rx_seq': None, 'hud_rx_age': None})
  receipt.send(Msg.HUD, 2, [b'snapshot'])
  receipt.send(Msg.NAVI_MEDIA, 3, [b'media'])
  assert receipt.check({'hud_rx_seq': 2, 'hud_rx_age': .4})
  assert receipt.fresh_for == pytest.approx(.1)
  assert not receipt.check({'hud_rx_seq': 2, 'hud_rx_age': .5})
  with pytest.raises(ValueError, match='different session'):
    display.HudReceipt(receipt.transport, True).check({'hud_rx_seq': 2, 'hud_rx_age': .1})


def test_failed_write_is_not_marked_as_sent():
  def fail(*a, **kw):
    raise ConnectionError('USB disconnected')
  receipt = display.HudReceipt(SimpleNamespace(send=fail), True)
  with pytest.raises(ConnectionError):
    receipt.send(Msg.HUD, 2, [b'snapshot'])
  assert receipt.last_seq is None


@pytest.mark.parametrize('acknowledgement', [True, False])
@pytest.mark.parametrize('discard_hud', [True, False])
def test_client_ack_negotiation_legacy_compatibility_and_stalled_receiver(monkeypatch, acknowledgement, discard_hud):
  now, seq, received_seq, records = [100.], [0], [None], []
  replies = []
  def next_seq():
    seq[0] += 1
    return seq[0]
  def send(kind, number, payload, **kw):
    assert kind in (Msg.HUD, Msg.STATE_REQ)  # Never prepare or run a model.
    if kind == Msg.STATE_REQ:
      replies.append(message(Msg.STATE_RESP, number, state()))
    elif not discard_hud:
      received_seq[0] = number
  def state(**kw):
    return {'hud_rx_seq': received_seq[0], 'hud_rx_age': None if received_seq[0] is None else .01}
  client = SimpleNamespace(t=SimpleNamespace(send=send, recv=lambda **kw: replies.pop(0)), _next_seq=next_seq,
    hello=lambda **kw: {display.DISPLAY_CAPABILITY: True, display.CAPABILITY: True, display.ACK_CAPABILITY: acknowledgement})
  publisher = SimpleNamespace(process=SimpleNamespace(poll=lambda: None), status={},
    send=lambda sender: sender.t.send(Msg.HUD, sender._next_seq(), [b'snapshot']))
  monkeypatch.setattr(display, 'publish', lambda status, **values: records.append(values))
  def sleep(seconds):
    now[0] += .1
  def run():
    display.send_session(client, publisher, lambda: now[0] < 101., clock=lambda: now[0], sleep=sleep)
  if acknowledgement and discard_hud:
    with pytest.raises(ValueError, match='acknowledgement mismatch'):
      run()  # main() closes the stream/producer and retries after this error.
  else:
    run()
  assert records and records[-1]['hud_ack_supported'] is acknowledgement
  assert any(r['hud_rx_confirmed'] for r in records) is (acknowledgement and not discard_hud)


def test_cleanup_releases_navi_and_snapshot_even_if_transport_close_fails(session):
  host, _ = session
  calls = []
  display.SNAPSHOT.write_text('stale')
  def fail():
    raise OSError('transport close failed')
  host.t.close, host.navi.close = fail, lambda: calls.append('closed')
  with pytest.raises(OSError):
    host.close()
  assert calls == ['closed'] and not display.SNAPSHOT.exists()


@pytest.mark.parametrize('split', [31, 32, 33, -1])
@pytest.mark.parametrize('expiry', [False, True])
def test_hud_partial_poll_preserves_message_and_idle_deadline(session, monkeypatch, split, expiry):
  # A single 100 ms poll ended with just the 32 byte header on loopback.
  # Exercise the pinned stream parser and the actual display receive loop.
  monkeypatch.syspath_prepend(str(Path(os.environ['CARROT_JETSON']) / 'third_party/jetlink'))
  from jetlink.transport import base
  from openpilot.tools.jetson import ncm_server
  from openpilot.selfdrive.modeld.jetlink.protocol import pack_header

  host, _ = session
  now = 0.
  host.clock, host.last_activity = lambda: now, now
  host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}}))
  body = snapshot_packet(json.dumps(snapshot()).encode(), 'a' * 32)
  packet = pack_header(Msg.HUD, 2, len(body)) + body
  boundary = len(packet[:split])
  position = 0
  accepted = []
  clock = SimpleNamespace(monotonic=host.clock)
  monkeypatch.setattr(base, 'time', clock)
  monkeypatch.setattr(ncm_server, 'time', clock)
  monkeypatch.setattr(display, 'publish', lambda state, **kw: accepted.append(state))

  def read(dest, timeout):
    nonlocal now, position
    if accepted:
      raise EOFError
    assert host.last_seq == 1 and host.last_activity == 0. and not display.SNAPSHOT.exists()
    if position == boundary:
      assert now == .1 and host.t.rx.available == boundary
      now = display.IDLE_TIMEOUT if expiry else .125
    stop = boundary if position < boundary else len(packet)
    part = packet[position:min(stop, position + len(dest))]
    assert part
    dest[:len(part)] = part
    position += len(part)
    if position == boundary:
      now += timeout
    return len(part)

  with socket.socket() as sock:
    host.t = ncm_server.transport_class()(sock)
    host.t._read_into = read
    with pytest.raises(TimeoutError if expiry else EOFError):
      display.receive_session(host, base.LinkTimeout)
    if expiry:
      assert not accepted and host.last_seq == 1 and host.last_activity == 0. and not display.SNAPSHOT.exists()
    else:
      assert accepted == ['connected'] and host.last_hud_seq == 2 and host.last_activity == .125
      assert json.loads(display.SNAPSHOT.read_text())['session'] == 'a' * 32
      assert host.t.rx.available == 0


@pytest.mark.parametrize('handshake', [False, True])
@pytest.mark.parametrize('arrival', ['next_poll', 'just_before', 'deadline'])
def test_display_message_after_idle_poll_obeys_original_deadline(session, monkeypatch, handshake, arrival):
  host, sent = session
  now = 0.
  host.clock, host.last_activity = lambda: now, now
  hello = message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}})
  if handshake:
    host.handle(hello)
    sent.clear()
  limit = display.IDLE_TIMEOUT if handshake else display.HELLO_TIMEOUT
  published = []
  monkeypatch.setattr(display, 'publish', lambda state, **kw: published.append(state))

  def recv(timeout):
    nonlocal now
    assert timeout == .1
    if now == 0.:
      now = timeout
      raise display.LinkTimeout('idle poll')
    if now == timeout:
      now = {'next_poll': .125, 'just_before': limit - .001, 'deadline': limit}[arrival]
      return message(Msg.STATE_REQ, 2) if handshake else hello
    raise EOFError

  host.t.recv = recv
  with pytest.raises(TimeoutError if arrival == 'deadline' else EOFError):
    display.receive_session(host, display.LinkTimeout)
  if arrival == 'deadline':
    assert not sent and not published and host.last_activity == 0.
  else:
    assert published == ['connected'] and len(sent) == 1
    assert sent[0][0] == (Msg.STATE_RESP if handshake else Msg.HELLO_RESP)
    assert host.last_activity == now


@pytest.mark.parametrize('handshake', [False, True])
def test_receive_loop_releases_silent_or_partial_stream(session, handshake):
  host, _ = session
  now = [0.]
  host.clock, host.last_activity = lambda: now[0], now[0]
  if handshake:
    host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}}))
  class IncompleteMessage(Exception):
    pass
  def recv(timeout):
    now[0] += timeout
    raise IncompleteMessage()
  host.t.recv = recv
  with pytest.raises(TimeoutError, match='idle' if handshake else 'HELLO'):
    display.receive_session(host, IncompleteMessage)
  assert now[0] <= (display.IDLE_TIMEOUT if handshake else display.HELLO_TIMEOUT) + .1


@pytest.mark.parametrize('failures,seconds', [(0, .5), (1, 1), (2, 2), (3, 2), (5, 2), (50, 2)])
def test_hud_only_ncm_reconnect_remains_bounded(failures, seconds):
  assert display.hud_reconnect_delay(failures) == seconds
  assert display.MAX_HUD_RECONNECT_DELAY == 2


def test_display_retry_closes_previous_session_and_preserves_disabled_inference(monkeypatch):
  from openpilot.selfdrive.modeld.jetlink import client as client_module
  calls, attempts = [], []
  monkeypatch.setitem(sys.modules, 'openpilot.common.params', SimpleNamespace(Params=lambda: None))
  monkeypatch.setattr(display, 'requested', lambda params: len(attempts) < 2)
  monkeypatch.setattr(display, 'connect_display_ncm', lambda: object())
  def client(transport, name):
    assert name == 'nexo-ncm-display'
    return SimpleNamespace(t=SimpleNamespace(), close=lambda: calls.append('client closed'))
  monkeypatch.setattr(client_module, 'JetlinkClient', client)
  monkeypatch.setattr(display, 'DisplayPublisher', lambda **kw: SimpleNamespace(status={}, close=lambda: calls.append('publisher closed')))
  def send(*args):
    attempts.append(True)
    if len(attempts) == 1:
      raise ValueError('NCM display acknowledgement mismatch')
  monkeypatch.setattr(display, 'send_session', send)
  monkeypatch.setattr(display.time, 'sleep', lambda delay: calls.append(('retry delay', delay)))
  monkeypatch.setattr(display, 'publish', lambda state, **values: calls.append(state))
  display.main()
  assert len(attempts) == 2 and calls.count('client closed') == 2
  assert calls.count('publisher closed') == 1  # Producer survives TCP retry.
  assert 'retrying' in calls and calls[-1] == 'disabled'
  assert ('retry delay', 1) in calls


def test_slow_state_roundtrip_is_included_in_receipt_freshness(monkeypatch):
  now, seq, received, records = [100.], [0], [None], []
  replies, hud_times = [], []
  def next_seq():
    seq[0] += 1
    return seq[0]
  def send(kind, number, payload, **kw):
    if kind == Msg.HUD:
      received[0] = number
      hud_times.append(now[0])
    else:
      replies.append((now[0] + .4, message(Msg.STATE_RESP, number,
        {'hud_rx_seq': received[0], 'hud_rx_age': .2 if received[0] is not None else None})))
  def recv(**kw):
    if not replies or now[0] < replies[0][0]:
      raise display.LinkTimeout('reply pending')
    return replies.pop(0)[1]
  client = SimpleNamespace(t=SimpleNamespace(send=send, recv=recv), _next_seq=next_seq,
    hello=lambda **kw: {display.DISPLAY_CAPABILITY: True, display.CAPABILITY: True, display.ACK_CAPABILITY: True})
  publisher = SimpleNamespace(process=SimpleNamespace(poll=lambda: None), status={},
    send=lambda sender: sender.t.send(Msg.HUD, sender._next_seq(), [b'snapshot']))
  monkeypatch.setattr(display, 'publish', lambda status, **values: records.append(values))
  display.send_session(client, publisher, lambda: now[0] < 101., clock=lambda: now[0],
                       sleep=lambda seconds: now.__setitem__(0, now[0] + .02))
  assert len(records) >= 50 and not any(r['hud_rx_confirmed'] for r in records)
  assert max(b - a for a, b in zip(hud_times, hud_times[1:], strict=False)) < .03


def test_hud_state_reports_fresh_panel_and_bounded_recovery(session):
  from openpilot.tools.jetson.state import atomic_json
  host, sent = session
  now = time.monotonic()
  atomic_json(display.RUNTIME / 'hud-status.json', {'updated': now, 'pid': 321,
                                                     'last_panel_send_mono': now})
  atomic_json(display.RUNTIME / 'hud-recovery.json',
              {'updated': now, 'renderer_pid': 321, 'attempts': 4, 'failures': 2, 'cooldown_s': 8,
               'last_error': 'panel reset failed', 'password': 'never-include'})
  host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}}))
  host.handle(message(Msg.HUD, 2, {**snapshot(), 'session': 'a' * 32}))
  host.handle(message(Msg.STATE_REQ, 3))
  state = sent[-1][2]
  assert state['telemetry']['carrot_hud_connected'] is True
  assert state['hud_pipeline']['panel_write_recent'] is True
  assert state['hud_pipeline']['renderer_pid'] == 321
  assert 0 <= state['hud_pipeline']['last_panel_send_age_s'] < 2
  assert state['hud_pipeline']['physical_hud_verified'] is False
  recovery = state['telemetry']['nexo_hud_recovery']
  assert recovery['attempts'] == 4 and recovery['failures'] == 2
  assert recovery['cooldown_s'] == 8 and recovery['last_error'] == 'panel reset failed'
  assert 'never-include' not in json.dumps(state)
  host.close()


@pytest.mark.parametrize('age,status,telemetry', [
  (0., 'fresh', True), (1.999, 'fresh', True), (2., 'stale', True), (3599.999, 'stale', True),
  (3600., 'stale', False), (-.001, 'missing', False), (None, 'missing', False),
])
def test_hud_state_one_supervisor_read_at_atomic_replacement(session, monkeypatch, age, status, telemetry):
  from openpilot.tools.jetson import state
  host, sent = session
  now = [5000.]
  # Use one epoch for HELLO and STATE even on a freshly booted runner.
  host.clock, host.last_activity = lambda: now[0], now[0]
  monkeypatch.setattr(state, 'time', SimpleNamespace(monotonic=host.clock))
  host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}}))
  path = display.RUNTIME / 'hud-recovery.json'
  state.atomic_json(display.RUNTIME / 'hud-status.json', dict(updated=now[0], pid=321, last_panel_send_mono=now[0]))
  state.atomic_json(path, dict(updated=now[0], renderer_pid=111))
  reads = []
  original = Path.open

  def replace_before_open(file, mode='r', *args, **kwargs):
    if file == path and mode == 'rb':
      reads.append(mode)
      # Simulate a replace after the request starts but before the fd opens.
      now[0] = 5000.001
      if age is None:
        file.unlink(missing_ok=True)
      else:
        state.atomic_json(path, dict(updated=now[0]-age, renderer_pid=321, state='running', token='never-include'))
    return original(file, mode, *args, **kwargs)

  monkeypatch.setattr(Path, 'open', replace_before_open)
  host.handle(message(Msg.STATE_REQ, 2))
  reply = sent[-1][2]
  assert reply['hud_diagnostics']['recovery']['report_status'] == status
  assert reply['hud_pipeline']['renderer_running'] is (True if status == 'fresh' else None)
  assert ('nexo_hud_recovery' in reply['telemetry']) is telemetry
  if telemetry:
    assert reply['telemetry']['nexo_hud_recovery']['renderer_pid'] == 321
  assert 'never-include' not in json.dumps(reply)
  assert reply['hud_pipeline']['physical_hud_verified'] is False
  assert reads == ['rb']


def test_hud_state_expires_stale_renderer_and_recovery(session):
  from openpilot.tools.jetson.state import atomic_json
  host, sent = session
  now = time.monotonic()
  atomic_json(display.RUNTIME / 'hud-status.json',
              {'updated': now - 5, 'pid': 200, 'last_panel_send_mono': now - 5})
  atomic_json(display.RUNTIME / 'hud-recovery.json',
              {'updated': now - 3601, 'last_error': 'outdated'})
  host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}}))
  host.handle(message(Msg.STATE_REQ, 2))
  state = sent[-1][2]
  assert state['telemetry']['carrot_hud_connected'] is False
  assert 'nexo_hud_recovery' not in state['telemetry']
  assert state['hud_pipeline']['renderer_pid'] is None
  assert state['hud_pipeline']['last_panel_send_age_s'] is None
  assert not state['hud_pipeline']['panel_write_recent']
  host.close()


@pytest.mark.parametrize('panel,state', [(False, 'ERROR'), (True, 'OK'), (None, 'WAITING')])
def test_7000_hud_stage_separates_tx_from_jetson_panel_report(tmp_path, monkeypatch, panel, state):
  from openpilot.selfdrive.carrot.server.services import jetson
  monkeypatch.setattr(jetson, 'NCM_DISPLAY_STATUS', tmp_path / 'ncm.json')
  monkeypatch.setattr(jetson, 'DISPLAY_STATUS', tmp_path / 'legacy.json')
  monkeypatch.setattr(jetson, 'LINK_STATUS', ())
  monkeypatch.setattr(jetson, 'MODEL_STATUS', ())
  monkeypatch.setattr(jetson, 'UDC_ROOT', tmp_path / 'udc')
  peer = {'hud_pipeline': {'renderer_pid': 88, 'panel_write_recent': panel is True,
                           'last_panel_send_age_s': .1, 'physical_hud_verified': False},
          'telemetry': {} if panel is None else {'carrot_hud_connected': panel}}
  jetson.NCM_DISPLAY_STATUS.write_text(json.dumps({
    'updated': 100., 'state': 'connected', 'peer': peer,
    'last_hud_tx_mono': 100., 'hud_enabled': True, 'capability_negotiated': True}))
  result = jetson.snapshot({}, now=100.1)
  hud = next(item for item in result['stages'] if item['id'] == 'hud')
  assert result['hud_tx_recent'] is True and hud['state'] == state
  assert result['hud_output_reported'] is panel
  assert result['hud_pipeline']['physical_hud_verified'] is False if panel is not None else not result['hud_pipeline']

def test_panel_commands_and_suspected_gap_reach_comma_diagnostics(session, tmp_path, monkeypatch):
  from openpilot.tools.jetson import health, panel_events
  from openpilot.tools.jetson.state import atomic_json
  monkeypatch.setattr(panel_events, 'RUNTIME', tmp_path)
  monkeypatch.setattr(health, 'RUNTIME', tmp_path)
  class Panel:
    dev_pid = 42
    dev = SimpleNamespace(bus=3, address=7)
    def _connect_device(self): pass
    def _initialize_device(self): pass
    def _reset_and_reconnect(self): pass
    def _mark_disconnected(self): pass
    def _send_command(self, command_id, name, fields, **kwargs): return name
    def start_h264_stream(self, size): return size
  panel = panel_events.observed_panel(Panel, 'vehicle')()
  panel._connect_device()
  panel._initialize_device()
  assert panel.start_h264_stream(65536) == 65536
  assert panel._send_command(14, 'brightness-off', {8: 0}) == 'brightness-off'
  panel._send_command(50, 'stop-stream')
  panel._reset_and_reconnect()
  panel._mark_disconnected()
  host, replies = session
  now = time.monotonic()
  gap = dict(start_mono=now - .32, end_mono=now - .01, physical_hud_verified=False)
  atomic_json(tmp_path / 'hud-status.json', dict(updated=now, pid=321, last_panel_send_mono=now,
              hud_pipeline_trace=dict(last_vehicle_write_mono=now, last_gap=gap)))
  atomic_json(tmp_path / 'hud-recovery.json', dict(updated=now, renderer_pid=321, state='running'))
  host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}}))
  host.handle(message(Msg.STATE_REQ, 2))
  atomic_json(tmp_path / 'ncm-display.json', dict(updated=now, last_peer_rx_mono=now, state='connected',
                                                peer=replies[-1][2]))
  result = health.diagnostic_evidence()
  assert result['last_vehicle_write_jetson_mono'] == now
  assert abs(result['last_gap']['estimated_comma_unix'] - (time.time_ns() / 1e9 - .32)) < .2
  assert not result['last_gap']['physical_hud_verified']
  events = result['panel_events']
  assert [e['kind'] for e in events] == ['usb_opened', 'panel_init_requested', 'h264_start_requested',
      'usb_command_requested', 'usb_command_requested', 'usb_reset_requested', 'usb_io_disconnect']
  assert events[0]['address'] == 7 and events[3]['command'] == 'brightness-off' and events[3]['value'] == 0
  assert all(e['at_mono'] > 0 and e['jetson_unix'] > 0 and e['pid'] > 0 for e in events)


def test_close_evidence_preserves_local_role_and_wrapped_errno():
  try:
    try:
      raise ConnectionResetError(104, 'reset')
    except OSError as cause:
      raise RuntimeError('receive failed') from cause
  except RuntimeError as error:
    sock = SimpleNamespace(getsockname=lambda: ('192.168.100.250', 5599),
                           getpeername=lambda: ('192.168.100.127', 32000))
    result = display.close_evidence(SimpleNamespace(sock=sock), error, 'jetson_receiver')
  assert result['role'] == 'jetson_receiver'
  assert result['local_port'] == 5599 and result['peer_port'] == 32000
  assert result['exceptions'][-1] == {'type': 'ConnectionResetError', 'errno': 104}
  assert result['local_close_pending'] is True


def test_invalid_clock_frame_is_negative_receipt_and_recovers_on_same_stream(session):
  host, sent = session
  host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}}))
  base = {**snapshot(), 'session': 'a' * 32}
  host.handle(message(Msg.HUD, 2, base))
  assert display.SNAPSHOT.exists()
  def frame(seq, floor):
    return {**base, 'hud_link': {'connection_id': 'b' * 32, 'seq': seq,
      'comma_produced_mono': 1., 'comma_tx_mono': 1.01, 'jetson_clock_floor': floor}}
  host.handle(message(Msg.HUD, 3, frame(3, host.clock() + 10)))
  assert not display.SNAPSHOT.exists()
  host.handle(message(Msg.STATE_REQ, 4))
  state = sent[-1][2]
  assert state['hud_clock_reject_seq'] == 3 and state['hud_clock_recovery_pending']
  assert state['hud_rx_seq'] is None and not state['telemetry']['hud_data_received']
  receipt = display.HudReceipt(host.t, True)
  assert receipt.check(state, 3) is False
  with pytest.raises(ValueError, match='acknowledgement mismatch'):
    receipt.check(state, 5)
  host.handle(message(Msg.HUD, 5, frame(5, None)))
  assert not display.SNAPSHOT.exists()
  host.handle(message(Msg.HUD, 6, frame(6, host.clock() - 1.1)))
  assert display.SNAPSHOT.exists()
  host.handle(message(Msg.STATE_REQ, 7))
  assert receipt.check(sent[-1][2], 6)
  assert sent[-1][2]['hud_clock_reject_count'] == 2
  assert not sent[-1][2]['hud_clock_recovery_pending']
  host.close()


def test_negative_clock_receipt_replaces_sender_samples():
  from collections import deque
  samples = deque([(99., 10.)], maxlen=5)
  t = SimpleNamespace(
    state_wire={'seq': 4, 'state': 'sent', 'at': 99.9, 'hud_seq': 3},
    recv=lambda **kw: message(Msg.STATE_RESP, 4, {'hud_rx_seq': None,
      'hud_rx_age': None, 'hud_clock_reject_seq': 3, 'hud_clock_recovery_pending': True,
      'jetson_state_mono': 20.}),
    clock_samples=samples,
    observe_reply_clock=lambda stamp, received: samples.append((received, stamp - received)),
    pump=lambda: None)
  client = SimpleNamespace(t=t, hud_source_status={})
  poll = display.StatePoll(client, lambda: 100.)
  poll.pending = (4, 3, 99.8)
  assert poll.poll(display.HudReceipt(t, True))[0] is False
  assert list(samples) == [(100., -80.)]


def test_7000_delayed_state_keeps_tx_separate_from_stale_panel_receipt(tmp_path, monkeypatch):
  from openpilot.selfdrive.carrot.server.services import jetson
  monkeypatch.setattr(jetson, 'NCM_DISPLAY_STATUS', tmp_path / 'ncm.json')
  monkeypatch.setattr(jetson, 'DISPLAY_STATUS', tmp_path / 'legacy.json')
  monkeypatch.setattr(jetson, 'LINK_STATUS', ())
  monkeypatch.setattr(jetson, 'MODEL_STATUS', ())
  monkeypatch.setattr(jetson, 'UDC_ROOT', tmp_path / 'udc')
  jetson.NCM_DISPLAY_STATUS.write_text(json.dumps({
    'updated': 100., 'state': 'connected', 'last_hud_tx_mono': 100.,
    'last_peer_rx_mono': 99., 'hello_complete': True, 'hud_enabled': True,
    'state_health': 'delayed_unconfirmed', 'hud_rx_confirmed': True,
    'peer': {'telemetry': {'carrot_hud_connected': True}}}))
  value = jetson.snapshot({}, now=100.1)
  assert value['hud_tx_recent']
  assert value['hud_state_health'] == 'delayed_unconfirmed'
  assert value['hud_state_receipt_confirmed'] is False
  assert value['hud_output_reported'] is None


def test_startup_requires_local_completed_hello(session):
  host, _ = session
  value = dict(snapshot(), session='a'*32, hud_ncm_session='b'*32,
               hud_startup=dict(on=None, cycle=None, age=None, safe=True))
  host.handle(message(Msg.HELLO_REQ, value={'client': {'name': 'nexo-ncm-display'}}))
  wire = snapshot_packet(json.dumps(value).encode(), 'a'*32)
  host.handle(message(Msg.HUD, 2, json.loads(wire)))
  saved = json.loads(display.SNAPSHOT.read_text())
  assert saved['hud_ncm_session'] == host.startup_session != 'b'*32
  assert saved['hud_startup']['safe'] is True
