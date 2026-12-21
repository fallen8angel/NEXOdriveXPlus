from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.modeld.jetlink import block_codec as codec, client, protocol as P


def test_retry_excludes_interrupted_samples_and_stale_summary(monkeypatch):
  from openpilot.tools.nexo_usb import inference
  spec = SimpleNamespace(sha256='fixture', packed_nelem=10, warped_shape=(2, 1, 1, 1),
                         feat_dim=1, output_slices={'hidden_state': slice(0, 1)})
  peer = {inference.RESIDENT_CAPABILITY: True, 'test_codec': True, 'backend': 'trt', 'loaded': spec.sha256}
  fake = SimpleNamespace(hello=lambda **kw: peer, state=lambda **kw: peer, ensure_engine=lambda *a, **kw: None,
                         infer=lambda *a, **kw: np.zeros(1), last_timings=(1, 2, 3),
                         t=SimpleNamespace(last_send={'bytes_written': 42}))
  monkeypatch.setattr(inference, 'time', SimpleNamespace(monotonic=lambda: 0., sleep=lambda _: None))
  report = dict(status='aborted', frames=[], codec='test_codec', driving_approved=False)
  def interrupt():
    if report['frames']:
      raise RuntimeError('onroad')
  def attempt(check):
    inference.trial(fake, spec, 'test_codec', np.zeros((1, 1, 1), np.uint8), check, report)
  with pytest.raises(RuntimeError, match='onroad'):
    attempt(interrupt)
  previous = report['frames']
  assert len(previous) == 1
  previous[0]['roundtrip_ms'] = 999
  attempt(lambda: None)
  assert report['status'] == 'complete' and len(report['frames']) == 20 and report['over_50ms'] == 0
  assert previous[0]['roundtrip_ms'] == 999
  with pytest.raises(RuntimeError, match='onroad'):
    attempt(interrupt)
  assert report['status'] == 'aborted' and len(report['frames']) == 1
  assert report['codec'] == 'test_codec' and report['driving_approved'] is False
  assert not {'p95_ms', 'over_50ms', 'model_sha256'} & report.keys()


def test_codec_unavailable_and_no_shrink(monkeypatch):
  monkeypatch.setattr(codec, 'library', lambda: None)
  assert codec.select('lz4') is None
  assert codec.select(None) is None
  with pytest.raises(ValueError):
    codec.select('other')
  pytest.importorskip('zstandard')
  rng = np.random.default_rng(22)
  parts = rng.bytes(codec.IMAGE_BYTES), rng.bytes(2096)
  packer = codec.select('delta_zstd')
  assert packer.encode(P.pack_infer_req(1), parts) is None
  assert packer.encode(P.pack_infer_req(1), (b'wrong', parts[1])) is None


def test_codec_deadline_and_legacy_hello(monkeypatch):
  clock = [0.]
  monkeypatch.setattr(client, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
  peer = {'protocol': 2, 'carrot_lz4_v1': True}
  sends = []

  def send(kind, seq, parts, timeout):
    sends.append(b''.join(parts))
    raise client.LinkError('stop')

  def encode(*_):
    clock[0] += .151
    return None

  monkeypatch.setattr(codec, 'select', lambda _: SimpleNamespace(capability='test_codec', encode=encode))
  transport = SimpleNamespace(send=send, send_json=lambda *args: None)
  c = client.JetlinkClient(transport, input_codec='lz4')
  monkeypatch.setattr(c, '_expect', lambda *_: SimpleNamespace(payload=client.json.dumps(peer).encode()))
  c.hello()
  c.spec = SimpleNamespace(warped_nbytes=1, packed_nbytes=1)
  with pytest.raises(client.LinkError, match='stop'):
    c.infer(b'a', b'b')
  assert sends == [P.pack_infer_req(0) + b'ab']
  peer['test_codec'] = True
  c = client.JetlinkClient(transport, input_codec='lz4')
  monkeypatch.setattr(c, '_expect', lambda *_: SimpleNamespace(payload=client.json.dumps(peer).encode()))
  c.hello()
  c.spec = SimpleNamespace(warped_nbytes=1, packed_nbytes=1)
  with pytest.raises(client.LinkTimeout, match='encoding'):
    c.infer(b'a', b'b')
  assert c.dead and len(sends) == 1
