import hashlib

import pytest

from openpilot.tools.jetson import comma_onnx_audit as audit


def test_pinned_download_destination():
  audit.check_url(audit.MODEL_URL)
  assert audit.COMMA_COMMIT in audit.MODEL_URL
  for url in ('http://media.githubusercontent.com/test', 'https://example.org/model',
              'https://user@media.githubusercontent.com/model', 'https://media.githubusercontent.com:444/model'):
    with pytest.raises(ValueError):
      audit.check_url(url)


def test_exact_identity(tmp_path, monkeypatch):
  raw = b'fixture'
  monkeypatch.setattr(audit, 'COMMA_BYTES', len(raw))
  monkeypatch.setattr(audit, 'COMMA_SHA', hashlib.sha256(raw).hexdigest())
  p = tmp_path / 'candidate.onnx'
  p.write_bytes(raw)
  audit.hash_file(p, lambda: None)
  p.write_bytes(b'invalid')
  with pytest.raises(ValueError, match='SHA256'):
    audit.hash_file(p, lambda: None)
  link = tmp_path / 'link'
  link.symlink_to(p)
  with pytest.raises(ValueError):
    audit.hash_file(link, lambda: None)


def test_registry_evidence_and_gate():
  op = dict(domain='ai.onnx', op='Conv', version=17, count=2)
  contract = dict(operators=[op], node_count=2)
  assert audit.validate_registry(contract, [dict(op, registered=True)]) == []
  assert audit.validate_registry(contract, [dict(op, registered=False)])[0]['op'] == 'Conv'
  with pytest.raises(ValueError):
    audit.validate_registry(contract, [dict(op, count=1, registered=True)])
  with pytest.raises(ValueError):
    audit.validate_registry(contract, [dict(op, registered='yes')])
  assert not audit.neural_ready({}, {})


def test_workers_syntax():
  compile(audit.INSPECT, '<inspect>', 'exec')
  compile(audit.REGISTRY, '<registry>', 'exec')
