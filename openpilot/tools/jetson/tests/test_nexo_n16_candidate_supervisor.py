import multiprocessing
import os
import time

import pytest

from openpilot.tools.jetson import nexo_n16_candidate_supervisor as supervisor


class Child:
  def __init__(self, alive_checks=2, exitcode=0):
    self.pid = None
    self.remaining = alive_checks
    self.exitcode = exitcode
    self.started = False
    self.stopped = False

  def start(self):
    self.pid = 123
    self.started = True

  def is_alive(self):
    self.remaining -= 1
    return self.remaining >= 0

  def join(self, timeout=None):
    pass


@pytest.fixture
def fake_monitor(monkeypatch):
  monkeypatch.setattr(supervisor, 'stop_child', lambda child: setattr(child, 'stopped', True))
  now = [0.0]
  def sleep(seconds):
    now[0] += seconds
  return {'clock': lambda: now[0], 'sleep': sleep}


def test_supervisor_samples_outside_worker(fake_monitor):
  child = Child()
  start = supervisor.START_MIN
  readings = iter([start, start - 10, start - 100, start - 20])
  out = supervisor.supervise(child, lambda: True, lambda: next(readings),
      lambda: True, {'test': True}, 'cold', **fake_monitor)
  assert child.started and child.stopped
  assert out['minimum_available_bytes'] == start - 100
  assert out['samples'] == 4
  assert out['complete'] and out['guard_passed']


@pytest.mark.parametrize('failure,match', [('memory', '2 GiB'), ('guard', 'guard lost'),
  ('disk', 'guard lost'), ('timeout', 'deadline'), ('exit', 'worker failed')])
def test_supervisor_aborts_and_cleans(fake_monitor, failure, match):
  child = Child(alive_checks=0 if failure == 'exit' else 10, exitcode=1 if failure == 'exit' else 0)
  start = supervisor.START_MIN
  samples = iter([start, supervisor.RUNTIME_FLOOR - 1] if failure == 'memory' else [start] * 20)
  guard = iter([True, False] if failure == 'guard' else [True] * 20)
  disk = iter([True, False] if failure == 'disk' else [True] * 20)
  with pytest.raises((RuntimeError, TimeoutError), match=match):
    supervisor.supervise(child, lambda: next(guard), lambda: next(samples), lambda: next(disk),
      {}, 'cold', timeout=0.1 if failure == 'timeout' else 10, **fake_monitor)
  assert child.started and child.stopped


def test_no_worker_on_low_entry_or_unmatched_warm_baseline(fake_monitor):
  for initial, baseline, match in ((supervisor.START_MIN - 1, None, '6.5 GiB'),
      (supervisor.START_MIN, supervisor.START_MIN + (33 << 20), '32 MiB')):
    child = Child()
    with pytest.raises(RuntimeError, match=match):
      supervisor.supervise(child, lambda: True, lambda: initial, lambda: True, {},
        'warm', baseline=baseline, **fake_monitor)
    assert not child.started


def test_guard_lease_expires_and_never_recovers(monkeypatch):
  now = [100.]
  monkeypatch.setattr(supervisor.time, 'monotonic', lambda: now[0])
  lease = supervisor.GuardLease(lambda: True)
  lease.deadline = now[0] + supervisor.GUARD_LEASE_S
  assert lease.allowed()
  now[0] += supervisor.GUARD_LEASE_S
  assert not lease.allowed()
  lease.failure = True
  lease.deadline = now[0] + 10
  assert not lease.allowed()


def test_private_path_permissions_and_symlinks(tmp_path):
  data = tmp_path / 'data'
  root = data / 'runtime'
  root.mkdir(parents=True)
  base = data / 'nexo-n16-candidate-research'
  base.mkdir(mode=0o700)
  folder = base / 'input-test'
  folder.mkdir(mode=0o700)
  assert supervisor.research_paths(data, root, folder.name) == (base, folder)
  folder.chmod(0o755)
  with pytest.raises(ValueError, match='Private candidate'):
    supervisor.research_paths(data, root, folder.name)
  folder.chmod(0o700)
  alias = base / 'input-alias'
  alias.symlink_to(folder)
  with pytest.raises(ValueError, match='Private candidate'):
    supervisor.research_paths(data, root, alias.name)


def test_disconnected_confirmation_required(tmp_path):
  with pytest.raises(ValueError, match='physically disconnected'):
    supervisor.run_pair(lambda: pytest.fail('guard should not run'), tmp_path, tmp_path,
                        'input-test', 'a' * 64, 1)


def wait_child(parent):
  supervisor.child_session(parent)
  time.sleep(60)


def test_real_spawn_is_terminated_after_guard_loss():
  ctx = multiprocessing.get_context('spawn')
  child = ctx.Process(target=wait_child, args=(os.getpid(),))
  checks = iter([True, False])
  with pytest.raises(RuntimeError, match='guard lost'):
    supervisor.supervise(child, lambda: next(checks), lambda: supervisor.START_MIN,
                         lambda: True, {}, 'cold')
  assert child.pid is not None
  assert not child.is_alive()
  assert child.exitcode != 0
  child.close()
