import hashlib
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson.tests import bench_hud_cadence as bench


def test_cadence_uses_complete_pictures_and_hashes_all_chunks(monkeypatch):
  timing, sent, packets = {}, [], []
  send = bench.picture_sink(timing, sent, packets)
  times = iter([10., 10.16, 10.26])
  monkeypatch.setattr(bench, 'time', SimpleNamespace(monotonic=lambda: next(times)))
  for parts in ((b'a', b'b', b'c'), (b'd', b'e', b'f'), (b'ghi',)):
    for i, chunk in enumerate(parts):
      timing['output_final_chunk'] = i == len(parts) - 1
      send(chunk, is_last=False)  # Carrot's is_last refers to the stream.
  timing['output_final_chunk'] = False
  send(b'partial')
  assert sent == [10., 10.16, 10.26]
  assert packets == [hashlib.sha256(frame).hexdigest() for frame in (b'abc', b'def', b'ghi')]


@pytest.mark.parametrize('field,value', [('first', 500.), ('first', 911.42), ('first', float('nan')),
                                         ('over_150_ms', 1), ('expired', 1), ('skip', 1)])
def test_first_frame_and_cadence_are_independent_gates(field, value):
  report = dict(first=499.99, over_150_ms=0, expired=0, skip=0)
  assert bench.cadence_passed(report)
  report[field] = value
  assert not bench.cadence_passed(report)
