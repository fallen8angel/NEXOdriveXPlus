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


@pytest.mark.parametrize('waits,expected', [
  ((1, 7, 7, 10), (6, 0, 3)),
  ((None, 7, 7, 10), (None, 0, 3)),
  ((1, 7, None, 10), (6, None, None)),
  ((1, 7, 4, 10), (6, None, 6)),
])
def test_thread_costs_do_not_bridge_missing_or_restarted_scheduler(waits, expected):
  points = [(cpu * 10**6, wait * 10**6 if wait is not None else None) for cpu, wait in zip((3, 6, 8, 17), waits, strict=True)]
  row = bench.thread_costs(points)
  assert tuple(row) == ('draw', 'digest', 'submit')
  assert tuple(v['cpu_ms'] for v in row.values()) == (3., 2., 9.)
  assert tuple(v['runqueue_ms'] for v in row.values()) == expected
  with pytest.raises(ValueError):
    bench.thread_costs(points[:-1])
