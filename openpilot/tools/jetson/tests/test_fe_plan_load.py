"""Temporary FE plan bytes and lifetime, using the pinned Jetlink class with simulated CUDA."""
import hashlib
import mmap
import os
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson.tests.test_trt_observation import runtime  # noqa: F401


@pytest.mark.parametrize('case', ('valid', 'empty', 'fifo', 'symlink', 'alias', 'wrong_hash', 'swapped', 'changed', 'error', 'null'))
def test_fe_plan_buffer(runtime, case):  # noqa: F811
  r, seen = runtime, []
  path = r.plan
  data = path.read_bytes()
  if case == 'empty':
    data = b''
    path.write_bytes(data)
  elif case == 'fifo':
    path.unlink()
    os.mkfifo(path)
  elif case in ('symlink', 'alias'):
    original = path.rename(path.with_suffix('.orig'))
    if case == 'symlink':
      path.symlink_to(original)
    else:
      os.link(original, path)
  expected = hashlib.sha256(data).hexdigest()
  if case == 'wrong_hash':
    path.write_bytes(data[::-1])
  native = r.vendor.trt.Runtime(None)

  def deserialize(raw):
    seen.append(raw)
    assert isinstance(raw, mmap.mmap)
    with memoryview(raw) as view:
      assert view.readonly and view.c_contiguous and view == data
    if case == 'swapped':
      path.rename(path.with_suffix('.old'))
      path.write_bytes(data)
    if case == 'changed':
      path.chmod(0o400)
    if case == 'error':
      raise RuntimeError('injected load failure')
    return None if case == 'null' else native.deserialize_cuda_engine(raw)

  r.vendor.trt.Runtime = lambda logger: SimpleNamespace(deserialize_cuda_engine=deserialize)
  if case == 'valid':
    engine = r.checked(path, expected_plan_sha256=expected)
    assert seen[0].closed
    engine.close()
  else:
    with pytest.raises((OSError, ValueError, RuntimeError)):
      r.checked(path, expected_plan_sha256=expected)
    assert not r.events
  assert len(seen) == int(case in ('valid', 'swapped', 'changed', 'error', 'null'))
  assert all(raw.closed for raw in seen) and not r.live


@pytest.mark.parametrize('blocked', ('plan', 'deserialized', 'context', None))
def test_fe_load_checkpoints_before_next_allocation(runtime, blocked):  # noqa: F811
  r = runtime
  native = r.vendor.trt.Runtime(None)
  mappings = []

  def deserialize(raw):
    r.events.append('deserialize')
    mappings.append(raw)
    return native.deserialize_cuda_engine(raw)

  def observe(step):
    if mappings:
      assert mappings[-1].closed is (step == 'context')
    r.events.append('sample_' + step)
    if step == blocked:
      raise MemoryError('injected low RAM')

  r.vendor.trt.Runtime = lambda logger: SimpleNamespace(deserialize_cuda_engine=deserialize)
  expected = hashlib.sha256(r.plan.read_bytes()).hexdigest()
  order = ['sample_plan', 'deserialize', 'sample_deserialized', 'context', 'sample_context', 'stream_create']
  if blocked:
    with pytest.raises(MemoryError, match='injected'):
      r.checked(r.plan, expected_plan_sha256=expected, on_fe_load=observe)
    assert r.events == order[:order.index('sample_' + blocked)+1]
  else:
    engine = r.checked(r.plan, expected_plan_sha256=expected, on_fe_load=observe)
    assert r.events[:len(order)] == order
    engine.close()
  assert all(raw.closed for raw in mappings) and not r.live
