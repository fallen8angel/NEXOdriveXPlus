"""Protected Jetson DATA SSH public-key persistence, no real SSH/root mounts."""
import base64
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import protected_install as protected


def key():
  # Structurally valid synthetic Ed25519 public key, never an operator secret.
  blob = b'\x00\x00\x00\x0bssh-ed25519' + b'\x00\x00\x00\x20' + b'x' * 32
  return ('ssh-ed25519 ' + base64.b64encode(blob).decode() + ' comma4-to-jetson\n').encode('ascii')


@pytest.fixture
def fixture(tmp_path, monkeypatch):
  root = tmp_path / 'persistent'
  (root / 'updater').mkdir(parents=True)
  home = tmp_path / 'home/jetlink'
  home.mkdir(parents=True)
  monkeypatch.setattr(protected.pwd, 'getpwnam',
                      lambda name: SimpleNamespace(pw_uid=os.getuid(), pw_gid=os.getgid()))
  monkeypatch.setattr(protected.os, 'chown', lambda *_: None)
  seed = root / 'updater/nexo-comma-authorized-key.pub'
  seed.write_bytes(key())
  seed.chmod(0o600)
  return root, home, seed


def check(root, home):
  return protected.restore_boot_ssh_key(root, home, expected_seed_owner=os.getuid())


def test_restore_key_preserves_factory_windows_key_and_is_idempotent(fixture):
  root, home, seed = fixture
  folder = home / '.ssh'
  folder.mkdir()
  authorized = folder / 'authorized_keys'
  original = b'ssh-ed25519 AAAAFactoryWindowKey human@desktop\n'
  authorized.write_bytes(original)
  assert check(root, home) is True
  value = authorized.read_bytes()
  assert value.startswith(original)
  assert value.endswith(key())
  assert check(root, home) is False
  assert authorized.read_bytes() == value
  assert authorized.stat().st_mode & 0o777 == 0o600
  assert folder.stat().st_mode & 0o777 == 0o700


def test_recreates_missing_volatile_ssh_directory_on_boot(fixture):
  root, home, seed = fixture
  assert check(root, home) is True
  assert (home / '.ssh/authorized_keys').read_bytes() == key()


@pytest.mark.parametrize('invalid', [
  b'', b'ssh-rsa AAAA obsolete\n', b'command="evil" ssh-ed25519 AAAA unwanted\n',
  b'ssh-ed25519 invalid comma4-to-jetson\n', b'ssh-ed25519 AAAA another-user\n',
  b'\xff\xfe\n',
])
def test_bad_persisted_key_never_touches_authorized_keys(fixture, invalid):
  root, home, seed = fixture
  seed.write_bytes(invalid)
  with pytest.raises(ValueError):
    check(root, home)
  assert not (home / '.ssh/authorized_keys').exists()


def test_world_writable_seed_rejected(fixture):
  root, home, seed = fixture
  seed.chmod(0o666)
  with pytest.raises(ValueError, match='root-owned regular file'):
    check(root, home)


def test_seed_symlink_rejected(fixture):
  root, home, seed = fixture
  original = root / 'safe'
  original.write_bytes(key())
  seed.unlink()
  seed.symlink_to(original)
  with pytest.raises(ValueError):
    check(root, home)


def test_home_symlink_rejected(fixture):
  root, home, seed = fixture
  original = home.parent / 'actual'
  original.mkdir()
  home.rmdir()
  home.symlink_to(original)
  with pytest.raises(ValueError, match='home'):
    check(root, home)


def test_authorized_keys_symlink_rejected(fixture):
  root, home, seed = fixture
  folder = home / '.ssh'
  folder.mkdir()
  (folder / 'authorized_keys').symlink_to(seed)
  with pytest.raises(ValueError, match='authorized_keys'):
    check(root, home)
  assert seed.read_bytes() == key()


def test_seed_missing_keeps_factory_keys_without_writes(fixture):
  root, home, seed = fixture
  seed.unlink()
  assert check(root, home) is False
  assert not (home / '.ssh').exists()


def test_updater_activate_restores_key_before_boot_services(tmp_path, monkeypatch):
  called = []
  root = tmp_path / 'persistent'
  (root / 'updates').mkdir(parents=True)
  (root / 'NEXO_RUNTIME.json').write_text('{}')
  monkeypatch.setattr(protected, 'ROOT', root)
  monkeypatch.setattr(protected, 'storage_guard', lambda: None)
  monkeypatch.setattr(protected, 'selected_release', lambda: root)
  monkeypatch.setattr(protected, 'validate_marker', lambda *_: None)
  monkeypatch.setattr(protected, 'restore_boot_ssh_key', lambda: called.append('restore') or False)
  protected.updater('activate')
  assert called == ['restore']


def host_seed(root):
  seed = root / 'updater/nexo-comma-host-key.pub'
  seed.write_bytes(b'192.168.100.127 ' + b' '.join(key().split()[:2]) + b'\n')
  seed.chmod(0o644)
  return seed


def test_restore_host_key_after_volatile_home_loss(fixture):
  root, home, _ = fixture
  seed = host_seed(root)
  restore = lambda: protected.restore_comma_host_key(root, home, expected_seed_owner=os.getuid())
  assert restore()
  known = home / '.ssh/known_hosts'
  assert known.read_bytes() == seed.read_bytes()
  assert known.stat().st_mode & 0o777 == 0o600
  assert not restore()
  known.unlink()
  assert restore()
  assert known.read_bytes() == seed.read_bytes()


@pytest.mark.parametrize('marker', [b'', b'@revoked '])
def test_host_key_restore_refuses_existing_conflicts(fixture, marker):
  root, home, _ = fixture
  seed = host_seed(root)
  folder = home / '.ssh'
  folder.mkdir(mode=0o700)
  known = folder / 'known_hosts'
  other = seed.read_bytes() if marker else seed.read_bytes().replace(base64.b64encode(b'x'*30), b'other')
  if not marker:
    blob = b'\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20' + b'y'*32
    other = b'192.168.100.127 ssh-ed25519 ' + base64.b64encode(blob) + b'\n'
  known.write_bytes(marker + other)
  before = known.read_bytes()
  with pytest.raises(ValueError, match='conflicts'):
    protected.restore_comma_host_key(root, home, expected_seed_owner=os.getuid())
  assert known.read_bytes() == before


def test_host_key_restore_rejects_unsafe_seed(fixture):
  root, home, _ = fixture
  seed = host_seed(root)
  seed.chmod(0o666)
  with pytest.raises(ValueError, match='Unsafe persistent'):
    protected.restore_comma_host_key(root, home, expected_seed_owner=os.getuid())
  assert not (home / '.ssh').exists()


def test_only_matching_previously_approved_host_can_be_persisted():
  import hashlib
  from openpilot.tools.jetson.preserve_network import approved_host_line
  raw = key().split()[1]
  fp = 'SHA256:' + base64.b64encode(hashlib.sha256(base64.b64decode(raw)).digest()).decode().rstrip('=')
  record = '192.168.100.127 ssh-ed25519 ' + raw.decode()
  assert approved_host_line('# existing peer\n' + record, fp) == (record + '\n').encode()
  for lines, requested in [('', fp), (record, fp + 'a'), ('@revoked ' + record, fp)]:
    with pytest.raises(ValueError):
      approved_host_line(lines, requested)


def test_wifi_persists_one_profile_in_factory_slots_and_survives_restore(tmp_path, monkeypatch):
  from contextlib import nullcontext
  from openpilot.tools.jetson import preserve_network as network
  monkeypatch.syspath_prepend(str(Path(os.environ['CARROT_JETSON']) / 'tools/jetlink'))
  import persistent_state as factory
  data, setup = tmp_path / 'data/identity', tmp_path / 'setup/identity'
  monkeypatch.setattr(network, 'DATA', data.parent)
  entries = {'etc/hostname': base64.b64encode(b'jetson').decode()}
  factory.save([data, setup], entries)
  native = SimpleNamespace(locked=nullcontext, setup_mount=lambda writable: nullcontext(setup),
                           data_identity=lambda: [data], latest=factory.latest, save=factory.save)
  name = 'selected.nmconnection'
  profile = tmp_path / name
  content = b'[connection]\ntype=wifi\n[wifi]\nssid=fixture\n'
  profile.write_bytes(content)
  profile.chmod(0o600)
  network.preserve_wifi(name, native, tmp_path, owner=os.getuid())
  for directory in (setup, data):
    record = factory.latest([directory])
    assert record['files']['etc/hostname'] == entries['etc/hostname']
    factory.restore(tmp_path / 'reboot', record)
    restored = tmp_path / 'reboot/etc/NetworkManager/system-connections' / name
    assert restored.read_bytes() == content and restored.stat().st_mode & 0o777 == 0o600
  profile.chmod(0o644)
  with pytest.raises(ValueError, match='private'):
    network.preserve_wifi(name, native, tmp_path, owner=os.getuid())
  with pytest.raises(ValueError, match='filename'):
    network.preserve_wifi('../' + name, native, tmp_path, owner=os.getuid())
