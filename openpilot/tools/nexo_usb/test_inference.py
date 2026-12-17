from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.modeld.jetlink import block_codec as codec, client, protocol as P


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
