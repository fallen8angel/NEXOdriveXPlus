"""Integration with the actual pinned Carrot Session/queues, fake GPU only.

Set CARROT_JETSON to a checkout of d0dc96fa32410403dfb2fefff3e2909c11ec109b.
Linux interface enforcement is separately tested on target hardware.
"""
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.modeld.jetlink import protocol as P
from openpilot.selfdrive.modeld.jetlink.client import JetlinkClient
from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport
from openpilot.selfdrive.modeld.jetlink.spec import ModelSpec, NATIVE_MODEL
from openpilot.tools.jetson import native_host, ncm_server


@pytest.fixture(scope='module')
def pinned():
  root = Path(os.environ.get('CARROT_JETSON', '/missing'))
  source = root / 'tools/jetlink/server.py'
  if not source.is_file():
    pytest.skip('set CARROT_JETSON to the pinned checkout for integration')
  spec = importlib.util.spec_from_file_location('nexo_ncm_pinned_server_test', source)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


@pytest.fixture(scope='module')
def contract(pinned):
  pytest.importorskip('onnx')
  from jetlink.spec import spec_from_onnx
  return spec_from_onnx(str(NATIVE_MODEL))


def test_real_native_onnx_contract_matches_vehicle_and_wire(contract):
  assert contract.sha256 == 'f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'
  local = ModelSpec.from_dict(contract.to_dict())
  assert local.to_dict() == contract.to_dict()
  assert local.output_slices['pad'] == slice(-2, None)
  # Reproduce the old allocation failure, then exercise the corrected contract.
  with pytest.raises(TypeError):
    max(int(v.stop) for v in local.output_slices.values())
  assert local.output_nelem == contract.output_nelem == 2576
  assert local.output_nbytes == 10304
  assert local.warped_nbytes + local.packed_nbytes + P.INFER_REQ_SIZE == contract.infer_req_nbytes == 395320


def test_pinned_protocol_values_and_padding_match(pinned):
  from jetlink import protocol as upstream
  assert P.HEADER_SIZE == upstream.HEADER_SIZE == 32
  assert P.VERSION == upstream.VERSION == 2
  for name in ('HELLO_REQ', 'ENGINE_REQ', 'INFER_REQ', 'INFER_RESP', 'STATE_REQ', 'PING', 'SHUTDOWN_REQ'):
    assert int(getattr(P.Msg, name)) == int(getattr(upstream.Msg, name))
  assert P.pack_header(P.Msg.INFER_REQ, 42, 395320, P.Flag.RESET_QUEUES) == upstream.pack_header(
    upstream.Msg.INFER_REQ, 42, 395320, upstream.Flag.RESET_QUEUES)


@pytest.mark.parametrize('kind', [P.Msg.UPLOAD_CHUNK, P.Msg.UPLOAD_DONE, P.Msg.SHUTDOWN_REQ, 0x4002])
def test_ncm_forbids_upload_poweroff_and_wifi(pinned, contract, kind):
  from jetlink.transport.base import LinkError, Message
  class Base:
    def handle(self, msg):
      pytest.fail('disallowed command reached upstream')
  owner = ncm_server.session_class(Base, contract)()
  with pytest.raises(LinkError, match='unsupported'):
    owner.handle(Message(kind, 1, 0, memoryview(b'{}')))


@pytest.mark.parametrize('field,value', [('sha256', 'a' * 64), ('nbytes', 1), ('frame_skip', 1)])
def test_server_rejects_wrong_model_request(pinned, contract, field, value):
  from jetlink.transport.base import LinkError, Message
  class Base:
    def handle(self, msg):
      pytest.fail('mismatched engine request reached upstream')
  request = {k: getattr(contract, k) for k in ('sha256', 'nbytes', 'frame_skip')}
  request[field] = value
  owner = ncm_server.session_class(Base, contract)()
  with pytest.raises(LinkError, match='model'):
    owner.handle(Message(P.Msg.ENGINE_REQ, 1, 0, memoryview(json.dumps(request).encode())))


def test_server_rejects_idle_and_oversize_without_buffer_growth(pinned):
  from jetlink.transport.base import LinkError
  for oversized in (False, True):
    left, right = socket.socketpair()
    transport = ncm_server.transport_class()(right)
    try:
      if oversized:
        left.sendall(P.pack_header(P.Msg.PING, 1, (1 << 20) + 2))
      else:
        transport.last_message = time.monotonic() - 61
      with pytest.raises(LinkError):
        transport.recv(.1)
      assert len(transport.rx.buf) == 1 << 20
    finally:
      left.close()
      transport.close()


@contextmanager
def inference_session(pinned, contract, monkeypatch, tmp_path, loaded, *, compress=None, server_compress=None, deadline=2):
  from jetlink.transport.base import LinkError
  from host_reader import ReadAheadTransport
  monkeypatch.setattr(native_host, 'SNAPSHOT', tmp_path / 'hud.json')
  monkeypatch.setattr(native_host, 'RUNTIME', tmp_path)
  host = SimpleNamespace(telemetry=SimpleNamespace(read=dict), lock=threading.RLock(), session=None,
                         loaded=loaded, backend=SimpleNamespace(describe=lambda: {'backend': 'numpy-test'}),
                         cache=SimpleNamespace(inventory=list), sleep_after=0., loaded_sha=lambda: contract.sha256,
                         status=lambda *a: {'state': 'ready'}, frame_stats=SimpleNamespace(record=lambda *a: None),
                         request=lambda *a: {'state': 'ready', 'spec': contract.to_dict()})
  listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
  listener.bind(('127.0.0.1', 0))
  listener.listen(1)
  peer = socket.create_connection(listener.getsockname(), timeout=2)
  accepted, _ = listener.accept()
  listener.close()
  server_transport = ncm_server.transport_class()(accepted)
  session = ncm_server.session_class(native_host.session_class(pinned.CarrotSession), contract, input_codec=server_compress)
  owner = session(server_transport, host)
  # Exercise the same simultaneous read-ahead/send path even on Windows.
  if not isinstance(owner.t, ReadAheadTransport):
    owner.t = ReadAheadTransport(server_transport)
  errors = []
  def serve():
    try:
      owner.serve_forever()
    except LinkError:
      pass
    except Exception as exc:
      errors.append(exc)
    finally:
      owner.close()
      server_transport.close()
  worker = threading.Thread(target=serve)
  worker.start()
  client = JetlinkClient(JetlinkNcmTcpTransport(peer), deadline=deadline, input_codec=compress)
  try:
    yield client, owner
  finally:
    client.close()
    worker.join(3)
    server_transport.close()
  assert not worker.is_alive() and not errors
  assert not native_host.SNAPSHOT.exists()


@pytest.mark.parametrize('attempt', range(3))
def test_real_tcp_pinned_server_inference_hud_reconnect(pinned, contract, monkeypatch, tmp_path, attempt):
  from jetlink.queues import PolicyQueues
  local = ModelSpec.from_dict(contract.to_dict())
  inputs = {key: np.zeros(shape, np.float32) for key, shape in contract.input_shapes.items()}
  output = np.arange(contract.output_nelem, dtype=np.float32)
  loaded = SimpleNamespace(sha256=contract.sha256, spec=contract, queues=PolicyQueues(contract, np.float32),
                           host_inputs=inputs, engine=SimpleNamespace(run=lambda: {'outputs': output}, last_gpu_us=1))
  with inference_session(pinned, contract, monkeypatch, tmp_path, loaded) as (client, owner):
    received_images = []
    original_infer = owner._infer
    def inspect_images(loaded, msg):
      received_images.append(bytes(msg.payload[P.INFER_REQ_SIZE:P.INFER_REQ_SIZE + local.warped_nbytes]))
      return original_infer(loaded, msg)
    owner._infer = inspect_images
    from openpilot.selfdrive.modeld.jetlink.check_ncm import inspect_peer
    observation = inspect_peer(client, contract.sha256)
    assert observation['model_sha_matches'] and not observation['inference_verified']
    assert not observation['eligible']  # The test uses a numpy backend, not real TensorRT.
    assert client.hello()['nexo_hud_v1'] is True
    client.ensure_engine(local)
    images = np.arange(local.warped_nbytes, dtype=np.uint8).reshape(local.warped_shape)
    packed = np.zeros(local.packed_nelem, np.float32)
    seq = client.infer_begin(images, packed, 1, reset=True)
    np.testing.assert_array_equal(client.infer_end(seq), output)
    snapshot = {'version': 1, 'sent': time.monotonic(), 'events': {}, 'params': {}, 'cameras': {},
                'mono': {}, 'received': {}, 'valid': {}, 'alive': {}, 'session': 'a' * 32}
    client.t.send_json(P.Msg.HUD, client._next_seq(), snapshot)
    np.testing.assert_array_equal(client.infer(images, packed, 2, reset=True, want_state=True), output)
    assert received_images == [images.tobytes(), images.tobytes()]
    assert native_host.SNAPSHOT.is_file()
    # A rejected model never leaves the client ready to infer.
    bad = ModelSpec.from_dict({**local.to_dict(), 'sha256': 'b' * 64})
    with pytest.raises((OSError, RuntimeError)):
      client.ensure_engine(bad, timeout=.5)
    assert client.spec is None


def test_ncm_listener_rejects_other_peer_and_reuses_listener(pinned, monkeypatch):
  from openpilot.selfdrive.modeld.jetlink import ncm_transport as ncm
  bound, checks = [], []
  class Connection:
    closed = False
    def close(self):
      self.closed = True
  rejected, first, second = Connection(), Connection(), Connection()
  arrivals = iter([(rejected, ('192.168.100.99', 1)),
                   (first, (ncm.COMMA_ADDR, 2)), (second, (ncm.COMMA_ADDR, 3))])
  class Listener:
    def setsockopt(self, *args):
      pass
    def bind(self, address):
      assert address == (ncm.JETSON_ADDR, ncm.PORT)
    def listen(self, backlog):
      assert backlog == 1
    def settimeout(self, timeout):
      assert timeout == 1
    def accept(self):
      return next(arrivals)
    def close(self):
      pass
  monkeypatch.setattr(ncm.socket, 'socket', lambda *a: Listener())
  monkeypatch.setattr(ncm.socket, 'if_nametoindex', lambda iface: 7)
  monkeypatch.setattr(ncm, 'require_usb_route', lambda *a, **kw: checks.append((a, kw)))
  monkeypatch.setattr(ncm, 'bind_device', lambda sock, iface: bound.append(iface))
  monkeypatch.setattr(ncm_server, 'transport_class', lambda: lambda conn: SimpleNamespace(conn=conn))
  opener = ncm_server.tcp_opener('enxVerified')(SimpleNamespace(host=ncm.JETSON_ADDR, port=ncm.PORT))
  assert opener() is None and rejected.closed
  assert opener().conn is first
  assert opener().conn is second
  assert bound == ['enxVerified'] * 3 and len(checks) == 3
  opener.close()


@pytest.mark.parametrize('initially_ready', [False, True])
def test_listener_recovers_missing_address_and_recreated_usb_interface(monkeypatch, caplog, initially_ready):
  from openpilot.selfdrive.modeld.jetlink import ncm_transport as ncm
  index, provisioned = [7], [initially_ready]
  listeners, checks, pinned_devices = [], [], []
  def route(*args, **kwargs):
    checks.append(provisioned[0])
    if not provisioned[0]:
      raise ncm.LinkError('USB address not ready')
  def ifindex(iface):
    assert iface == 'enxVerified'
    if index[0] is None:
      raise OSError('No such device')
    return index[0]
  class Listener:
    def __init__(self):
      self.closed = False
      self.arrival = None
      listeners.append(self)
    def setsockopt(self, *args):
      pass
    def bind(self, address):
      assert address == (ncm.JETSON_ADDR, ncm.PORT)
    def listen(self, backlog):
      pass
    def settimeout(self, timeout):
      pass
    def accept(self):
      if self.arrival is not None:
        return self.arrival, (ncm.COMMA_ADDR, 1)
      raise TimeoutError
    def close(self):
      self.closed = True
  monkeypatch.setattr(ncm, 'require_usb_route', route)
  monkeypatch.setattr(ncm, 'bind_device', lambda sock, iface: pinned_devices.append(sock))
  monkeypatch.setattr(ncm.socket, 'if_nametoindex', ifindex)
  monkeypatch.setattr(ncm.socket, 'socket', lambda *a: Listener())
  monkeypatch.setattr(ncm_server, 'transport_class', lambda: lambda conn: SimpleNamespace(conn=conn))
  opener = ncm_server.tcp_opener('enxVerified')(SimpleNamespace(host=ncm.JETSON_ADDR, port=ncm.PORT))
  if not initially_ready:
    assert opener() is None and not listeners
    assert opener() is None and len(caplog.records) == 1  # no duplicate warning storm
  provisioned[0] = True
  assert opener() is None and len(listeners) == 1
  index[0] = None
  assert opener() is None and listeners[0].closed
  index[0] = 8
  assert opener() is None and len(listeners) == 2
  index[0] = 9  # detach/replug completely between polls, same interface name
  assert opener() is None and len(listeners) == 3 and listeners[1].closed
  connection = SimpleNamespace(close=lambda: pytest.fail('healthy connection closed'))
  listeners[-1].arrival = connection
  assert opener().conn is connection
  assert pinned_devices == [*listeners, connection]
  assert checks == ([] if initially_ready else [False, False]) + [True] * 4
  opener.close()
  assert all(listener.closed for listener in listeners)


@pytest.mark.parametrize('replace_interface', [False, True])
def test_listener_rejects_peer_after_route_loss_and_reuses_only_same_interface(monkeypatch, replace_interface):
  from openpilot.selfdrive.modeld.jetlink import ncm_transport as ncm
  calls, closed, listeners = [], [], []
  index = [7]
  def route(*args, **kwargs):
    calls.append(True)
    if len(calls) == 2:
      if replace_interface:
        index[0] = 8
      raise ncm.LinkError('USB route disappeared')
  first = SimpleNamespace(close=lambda: closed.append('peer'))
  second = SimpleNamespace(close=lambda: pytest.fail('healthy peer closed'))
  arrivals = iter([first, second])
  def make_listener(*args):
    listener = SimpleNamespace(setsockopt=lambda *a: None, bind=lambda *a: None, listen=lambda *a: None,
                               settimeout=lambda *a: None,
                               accept=lambda: (next(arrivals), (ncm.COMMA_ADDR, 1)),
                               close=lambda: closed.append('listener'))
    listeners.append(listener)
    return listener
  monkeypatch.setattr(ncm, 'require_usb_route', route)
  monkeypatch.setattr(ncm, 'bind_device', lambda *a: None)
  monkeypatch.setattr(ncm.socket, 'if_nametoindex', lambda iface: index[0])
  monkeypatch.setattr(ncm.socket, 'socket', make_listener)
  monkeypatch.setattr(ncm_server, 'transport_class', lambda: lambda conn: SimpleNamespace(conn=conn))
  opener = ncm_server.tcp_opener('enxVerified')(SimpleNamespace(host=ncm.JETSON_ADDR, port=ncm.PORT))
  assert opener() is None
  assert closed == (['peer', 'listener'] if replace_interface else ['peer'])
  assert opener().conn is second
  assert len(listeners) == (2 if replace_interface else 1)
  opener.close()


def test_same_opener_recovers_renamed_host_interface_without_engine_restart(monkeypatch):
  from openpilot.selfdrive.modeld.jetlink import ncm_transport as ncm
  names, indices, listeners, bound = ['enxOld'], {'enxOld': 7}, [], []
  monkeypatch.setattr(ncm, 'host_interface', lambda preferred: names[0])
  def index(name):
    if name not in indices:
      raise OSError('USB removed')
    return indices[name]
  class Listener:
    def __init__(self):
      self.closed, self.arrival = False, None
      listeners.append(self)
    def setsockopt(self, *a):
      pass
    def bind(self, *a):
      pass
    def listen(self, *a):
      pass
    def settimeout(self, *a):
      pass
    def accept(self):
      if self.arrival is not None:
        return self.arrival, (ncm.COMMA_ADDR, 1)
      raise TimeoutError
    def close(self):
      self.closed = True
  monkeypatch.setattr(ncm.socket, 'if_nametoindex', index)
  monkeypatch.setattr(ncm.socket, 'socket', lambda *a: Listener())
  monkeypatch.setattr(ncm, 'require_usb_route', lambda *a, **kw: None)
  monkeypatch.setattr(ncm, 'bind_device', lambda sock, iface: bound.append(iface))
  monkeypatch.setattr(ncm_server, 'transport_class', lambda: lambda conn: SimpleNamespace(conn=conn))
  opener = ncm_server.tcp_opener('enxOld')(SimpleNamespace(host=ncm.JETSON_ADDR, port=ncm.PORT))
  assert opener() is None
  indices.clear()
  assert opener() is None and listeners[0].closed
  names[0], indices['enxNew'] = 'enxNew', 8
  assert opener() is None and len(listeners) == 2
  connection = SimpleNamespace(close=lambda: None)
  listeners[-1].arrival = connection
  assert opener().peer == f'ncm:enxNew:{ncm.COMMA_ADDR}'
  assert bound == ['enxOld', 'enxNew', 'enxNew']
  opener.close()


def test_invalid_tcp_header_closes_instead_of_bulk_drain(pinned):
  from jetlink.transport.base import LinkError
  left, right = socket.socketpair()
  transport = ncm_server.transport_class()(right)
  try:
    left.sendall(b'bad!' + P.pack_header(P.Msg.PING, 1, 0)[4:])
    with pytest.raises(LinkError):
      transport.recv(.5)
    assert transport._desynced
    transport.drain(5)
    assert right.fileno() == -1
  finally:
    left.close()
    transport.close()


def test_native_lossless_onnx_replay(pinned, contract, monkeypatch, tmp_path):
  """Independent recurrent passes through actual TCP, queues and native ONNX. No Jetson or vehicle access."""
  pytest.importorskip('onnxruntime')
  pytest.importorskip('PIL.Image')
  from openpilot.tools.nexo_usb.inference import photo_planes, photo_frame
  from jetlink.queues import PolicyQueues
  from openpilot.selfdrive.modeld.jetlink import block_codec as codec
  from openpilot.tools.jetson.model_accuracy import CPUReference, input_digest
  if codec.library() is None:
    pytest.skip('requires system LZ4')
  assert contract.sha256 == 'f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'
  spec = ModelSpec.from_dict(contract.to_dict())
  photo = Path(__file__).resolve().parents[4] / 'tinygrad_repo/test/models/efficientnet/car.jpg'
  if not photo.is_file():
    pytest.skip('requires tinygrad test photo')
  planes = photo_planes(photo)
  # The test photo is not a road capture. Exercise both camera slots, motion,
  # near-flat data, hard-to-compress noise, recurrent feedback and reconnects.
  reference = CPUReference(NATIVE_MODEL)
  traces = {}
  try:
    for mode_name in (None, 'lz4', 'delta_zstd'):
      if mode_name == 'delta_zstd':
        pytest.importorskip('zstandard')
      inputs = {k: np.zeros(shape, np.uint8 if k in ('img', 'big_img') else np.float16) for k, shape in contract.input_shapes.items()}
      loaded = SimpleNamespace(sha256=contract.sha256, spec=contract, queues=PolicyQueues(contract), host_inputs=inputs,
                               engine=SimpleNamespace(run=lambda feeds=inputs: reference.run(feeds), last_gpu_us=0))
      rng = np.random.default_rng(2019)
      packed = np.zeros(spec.packed_nelem, np.float32)
      trace = []
      # CPU-only replay may exceed the vehicle deadline. Do not change FRAME_TIMEOUT.
      with inference_session(pinned, contract, monkeypatch, tmp_path, loaded, compress=mode_name,
                             server_compress=mode_name, deadline=5) as (client, _):
        peer = client.hello()
        if mode_name:
          assert peer[codec.select(mode_name).capability] is True
        client.ensure_engine(spec, resident_only=True)
        for i in range(140):
          mode = i % 10
          if mode == 0:
            warped = rng.integers(0, 256, spec.warped_shape, dtype=np.uint8)
          elif mode == 1:
            warped = np.full(spec.warped_shape, i, dtype=np.uint8)
          else:
            warped = photo_frame(planes, i)
          packed[:8] = 0
          packed[i % 8] = 1
          packed[8:12] = [1, 0, i / 140, -.125]
          out = client.infer(warped, packed, i + 1, reset=i == 0, want_state=i == 139)
          assert out.shape == (2576,) and np.all(np.isfinite(out))
          packed[-spec.feat_dim:] = out[spec.output_slices['hidden_state']]
          trace.append((input_digest(inputs), out, client.t.last_send['bytes_written']))
      traces[mode_name] = trace
  finally:
    reference.close()
  raw = traces.pop(None)
  for name, compact in traces.items():
    for (digest, expected, size), (actual_digest, actual, written) in zip(raw, compact, strict=True):
      assert digest == actual_digest and actual.tobytes() == expected.tobytes()
      assert written <= size == 395352
    sizes = [item[2] for item in compact]
    photos = [n for i, n in enumerate(sizes) if i % 10 >= 2]
    assert min(sizes) < 395352 and max(sizes) == 395352
    print(json.dumps(dict(codec=name, frames=len(sizes), model=spec.sha256, backend=reference.evidence,
                          raw_bytes=395352, compressed_frames=sum(n < 395352 for n in sizes),
                          mean_bytes=np.mean(sizes), photo_median_bytes=np.median(photos), photo_p95_bytes=np.percentile(photos, 95),
                          p95_bytes=np.percentile(sizes, 95), absolute_error_max=0)))


@pytest.mark.parametrize('mode', ['lz4', 'delta_zstd'])
def test_native_corruption_never_reaches_model(pinned, contract, mode):
  from jetlink.transport.base import LinkError, Message
  from openpilot.selfdrive.modeld.jetlink import block_codec
  codec = block_codec.select(mode)
  if codec is None:
    pytest.skip('optional codec unavailable')

  class Base:
    def on_hello(self, msg):
      pass

    def _infer(self, loaded, msg):
      pytest.fail('invalid frame reached queues')

  session = ncm_server.session_class(Base, contract, input_codec=mode)()
  prefix = P.pack_infer_req(5, P.Flag.RESET_QUEUES)
  raw = bytes(contract.warped_nbytes), bytes(contract.packed_nbytes)
  encoded = b''.join(codec.encode(prefix, raw))
  loaded = SimpleNamespace(spec=contract)

  def submit(payload):
    session._infer(loaded, Message(P.Msg.INFER_REQ, 3, 0, memoryview(payload)))

  with pytest.raises(LinkError, match='unnegotiated'):
    submit(encoded)
  session.on_hello(Message(P.Msg.HELLO_REQ, 1, 0, memoryview(json.dumps({codec.capability: True}).encode())))
  assert codec.decode(memoryview(encoded), block_codec.MAX_BYTES) == prefix + b''.join(raw)
  for index in (0, 8, len(encoded) - 1):
    damaged = bytearray(encoded)
    damaged[index] ^= 1
    with pytest.raises(LinkError, match='invalid native'):
      submit(damaged)
  for invalid in (encoded[:12], encoded[:-5], encoded + bytes(block_codec.MAX_BYTES)):
    with pytest.raises(LinkError, match='invalid native'):
      submit(invalid)
  session.on_hello(Message(P.Msg.HELLO_REQ, 1, 0, memoryview(b'{}')))
  with pytest.raises(LinkError, match='unnegotiated'):
    submit(encoded)


def test_parked_native_bench_guards_and_recurrent_reset(pinned, contract, monkeypatch, tmp_path):
  from jetlink.queues import PolicyQueues
  from openpilot.tools.nexo_usb import inference
  from openpilot.selfdrive.modeld.jetlink import block_codec
  pytest.importorskip('zstandard')
  spec = inference.native_contract()
  assert spec.to_dict() == contract.to_dict()
  inputs = {k: np.zeros(shape, np.float32) for k, shape in contract.input_shapes.items()}
  output = np.arange(spec.output_nelem, dtype=np.float32)
  loaded = SimpleNamespace(sha256=contract.sha256, spec=contract, queues=PolicyQueues(contract, np.float32),
                           host_inputs=inputs, engine=SimpleNamespace(run=lambda: {'outputs': output}, last_gpu_us=1))
  cap = block_codec.select('delta_zstd').capability
  with inference_session(pinned, contract, monkeypatch, tmp_path, loaded, compress='delta_zstd', server_compress='delta_zstd') as (client, owner):
    planes = np.zeros(spec.warped_shape[1:], np.uint8)
    report = {'status': 'aborted', 'frames': []}
    with pytest.raises(RuntimeError, match='resident TensorRT'):
      inference.trial(client, spec, cap, planes, lambda: None, report)
    assert not owner.frames
    # Fake backend only, to exercise the parked harness over the pinned session.
    owner.host.backend.describe = lambda: {'backend': 'trt', 'runtime_version': 'test-only'}

    def check():
      if owner.frames >= 3:
        raise RuntimeError('onroad')

    with pytest.raises(RuntimeError, match='onroad'):
      inference.trial(client, spec, cap, planes, check, report)
    assert owner.frames == 3 and report['status'] == 'aborted'
    inference.trial(client, spec, cap, planes, lambda: None, report)
    assert owner.frames == 22 and len(report['frames']) == 20 and report['status'] == 'complete'
    assert all(r['request_bytes'] < 395352 for r in report['frames'])


@pytest.mark.parametrize('fault', ['foreign', 'unloaded', 'broken', 'array', 'unexpected', 'late', 'projection', 'valid', 'absent', 'missing'])
def test_fe_does_not_publish_late_or_unbound_reply(monkeypatch, fault):
  from openpilot.selfdrive.modeld.jetlink import client as module
  from openpilot.tools.jetson.transport.base import LinkError, Message
  now = [1.]
  monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: now[0]))
  spec = SimpleNamespace(sha256='a' * 64, warped_nbytes=1, packed_nbytes=4, output_nbytes=4, output_nelem=1)
  state = {'loaded': spec.sha256, 'temperature': 42}
  tail = {'broken': b'{', 'array': b'[]', 'foreign': b'{"loaded":"other"}', 'unloaded': b'{"loaded":null}',
          'missing': b'', 'absent': b'{}'}.get(fault, json.dumps(state).encode())
  def receive(timeout):
    if fault == 'late':
      now[0] += timeout + .001
    header = np.array([7, 0, 5, 7, 10], '<u4').tobytes()
    payload = header + np.array([-0.], '<f4').tobytes() + tail
    return Message(P.Msg.INFER_RESP, 1, 4 if fault == 'projection' else 0, memoryview(payload))
  client = JetlinkClient(SimpleNamespace(send=lambda *a, **kw: None, recv=receive))
  client.spec = spec
  client.last_state = {'loaded': spec.sha256}
  def call():
    return client.infer(bytes(1), bytes(4), frame_id=7, want_state=fault != 'unexpected')
  if fault in ('valid', 'absent'):
    assert np.signbit(call()[0]) and client.last_state == (state if fault == 'valid' else {})
  else:
    with pytest.raises(LinkError):
      call()
    assert client.dead and client.last_state == {'loaded': spec.sha256}
    with pytest.raises(LinkError):
      call()


@pytest.mark.parametrize('action', ['wrong_seq', 'model', 'second_frame', 'state', 'timeout'])
def test_split_inference_owns_one_deadline_and_one_sequence(monkeypatch, action):
  from openpilot.selfdrive.modeld.jetlink import client as module
  from openpilot.tools.jetson.transport.base import LinkError
  now, sent = [1.], []
  monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: now[0]))
  transport = SimpleNamespace(send=lambda *a, **k: sent.append(a), recv=lambda **k: pytest.fail('invalid request waited for reply'))
  client = JetlinkClient(transport)
  client.spec = SimpleNamespace(warped_nbytes=1, packed_nbytes=4)
  seq = client.infer_begin(bytes(1), bytes(4), 23)
  with pytest.raises(LinkError):
    if action == 'second_frame':
      client.infer_begin(bytes(1), bytes(4), 24)
    elif action == 'state':
      client.state()
    else:
      if action == 'model':
        client.spec = SimpleNamespace(warped_nbytes=1, packed_nbytes=4)
      if action == 'timeout':
        now[0] += client.deadline + .001
        client.deadline *= 2
      client.infer_end(seq + int(action == 'wrong_seq'))
  assert len(sent) == 1 and client.dead
