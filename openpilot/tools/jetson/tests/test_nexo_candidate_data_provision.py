"""CPU-only filesystem tests for the root protected installer helper."""
import os
import stat
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import protected_install as installer
from openpilot.tools.jetson import nexo_n16_candidate_supervisor as supervisor

NAME = 'nexo-n16-candidate-research'


@pytest.fixture
def layout(tmp_path):
  data = tmp_path / 'data'
  data.mkdir(mode=0o755)
  root = data / 'runtime'
  root.mkdir()
  (root / 'model').write_bytes(b'untouched')
  return data, root


def provision(data, root):
  # Unprivileged hosted test: simulate the trusted parent UID with the
  # current user, and use the real descriptor-relative filesystem calls.
  return installer.ensure_candidate_research(data, root, os.getuid(), os.getgid(),
                                              parent_uid=os.getuid())


def test_new_private_sibling_and_idempotence(layout):
  data, root = layout
  parent_before = data.stat()
  runtime_before = root.stat()
  first = provision(data, root)
  base = data / NAME
  assert first == {'state': 'ready', 'created': True, 'uid': os.getuid(),
                   'gid': os.getgid(), 'mode': '0700'}
  assert stat.S_IMODE(base.stat().st_mode) == 0o700
  assert base.stat().st_uid == os.getuid() and base.stat().st_gid == os.getgid()
  sentinel = base / 'existing'
  sentinel.write_bytes(b'keep research')
  before = base.stat()
  assert provision(data, root)['created'] is False
  assert base.stat().st_ino == before.st_ino
  assert base.stat().st_ctime_ns == before.st_ctime_ns
  assert sentinel.read_bytes() == b'keep research'
  for old, path in ((parent_before, data), (runtime_before, root)):
    new = path.stat()
    assert (old.st_uid, old.st_gid, old.st_mode, old.st_ino) == (
      new.st_uid, new.st_gid, new.st_mode, new.st_ino)
  assert (root / 'model').read_bytes() == b'untouched'


@pytest.mark.parametrize('kind', ['link', 'file', 'world', 'wrong-owner', 'wrong-group'])
def test_refuse_existing_and_never_repair(layout, kind):
  data, root = layout
  base = data / NAME
  target = data / 'other'
  target.mkdir(mode=0o755)
  if kind == 'link':
    base.symlink_to(target, target_is_directory=True)
  elif kind == 'file':
    base.write_bytes(b'untouched')
  else:
    base.mkdir(mode=0o700)
    if kind == 'world':
      # mkdir is filtered by the test runner's umask, including restrictive 0077.
      base.chmod(0o755)
      assert stat.S_IMODE(base.stat().st_mode) == 0o755
  before = base.lstat()
  target_before = target.stat()
  uid = os.getuid() + 1 if kind == 'wrong-owner' else os.getuid()
  gid = os.getgid() + 1 if kind == 'wrong-group' else os.getgid()
  with pytest.raises((ValueError, OSError)):
    installer.ensure_candidate_research(data, root, uid, gid, parent_uid=os.getuid())
  after = base.lstat()
  assert (before.st_uid, before.st_gid, before.st_mode, before.st_ino, before.st_ctime_ns) == (
      after.st_uid, after.st_gid, after.st_mode, after.st_ino, after.st_ctime_ns)
  assert target.stat().st_mode == target_before.st_mode


def test_reject_untrusted_parent(layout):
  data, root = layout
  data.chmod(0o777)
  with pytest.raises(ValueError, match='parent'):
    provision(data, root)
  assert not (data / NAME).exists()


def test_optional_failure_does_not_modify_parent(layout, monkeypatch, capsys):
  data, root = layout
  monkeypatch.setattr(installer, 'DATA', data)
  monkeypatch.setattr(installer, 'ROOT', root)
  monkeypatch.setattr(installer.pwd, 'getpwnam', lambda _: SimpleNamespace(pw_uid=os.getuid(), pw_gid=os.getgid()))
  def denied(*args, **kwargs):
    raise PermissionError('unsafe fixture')
  monkeypatch.setattr(installer, 'ensure_candidate_research', denied)
  result = installer.provision_candidate_research()
  assert result['state'] == 'unavailable'
  assert 'NEXO_CANDIDATE_RESEARCH' in capsys.readouterr().out
  assert not (data / NAME).exists()


def test_supervisor_requires_provisioned_directory(layout):
  data, root = layout
  with pytest.raises(RuntimeError, match='not provisioned'):
    supervisor.research_paths(data, root, 'input-test')
  assert not (data / NAME).exists()
  provision(data, root)
  base = data / NAME
  folder = base / 'input-test'
  folder.mkdir(mode=0o700)
  assert supervisor.research_paths(data, root, folder.name) == (base, folder)
