from openpilot.tools.jetson import snapshot


def sample(updated):
  return {'version': 1, 'updated': updated, 'sent': updated,
          'events': {}, 'params': {}, 'mono': {}, 'received': {},
          'valid': {}, 'alive': {}, 'cameras': {}}


def test_large_snapshot_read_follows_open_file_size_and_rejects_changes(tmp_path, monkeypatch):
  from openpilot.tools.jetson import state

  path = tmp_path / 'hud.json'
  state.atomic_json(path, sample(100.))
  size = path.stat().st_size
  limit = snapshot.MAX_SNAPSHOT + 1024
  assert state.read_fresh(path, now=100., limit=limit) == sample(100.)
  fstat = state.os.fstat

  def change_file(fd):
    stat = fstat(fd)
    path.write_bytes(path.read_bytes() + b' ')
    return stat

  # The extra byte is valid whitespace. JSON parsing alone would accept it.
  with monkeypatch.context() as scoped:
    scoped.setattr(state.os, 'fstat', change_file)
    assert state.read_fresh(path, now=100., limit=limit) is None

  path.write_bytes(path.read_bytes()[:size].ljust(limit))
  assert state.read_fresh(path, now=100., limit=limit) == sample(100.)
  with path.open('ab') as output:
    output.write(b' ')
  assert state.read_fresh(path, now=100., limit=limit) is None


def test_late_read_cannot_reuse_a_superseding_snapshot_beyond_its_cache_window(monkeypatch):
  reader = snapshot.CachedSnapshotReader()
  now = [100.]
  calls = []

  def load(*args, **kwargs):
    calls.append(now[0])
    if len(calls) == 1:
      now[0] = 100.01
      assert reader.read() == sample(100.01)
      now[0] = 100.16
      return sample(100.)
    return sample(now[0]) if len(calls) == 2 else None

  monkeypatch.setattr(snapshot.time, 'monotonic', lambda: now[0])
  monkeypatch.setattr(snapshot, 'read_fresh', load)
  assert reader.read() is None
  assert calls == [100., 100.01, 100.16]


def test_reader_does_not_spin_if_both_reads_are_overtaken(monkeypatch):
  reader = snapshot.CachedSnapshotReader()
  now = [100.]
  calls = []

  def load(*args, **kwargs):
    calls.append(now[0])
    if len(calls) in (1, 3):
      now[0] += .01
      assert reader.read() == sample(now[0])
      now[0] += .05
    return sample(now[0])

  monkeypatch.setattr(snapshot.time, 'monotonic', lambda: now[0])
  monkeypatch.setattr(snapshot, 'read_fresh', load)
  assert reader.read() is None
  assert len(calls) == 4
  assert reader.read() == sample(now[0])
