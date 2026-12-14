import subprocess

import pytest

from tools.ci import n16_p0_private_workflow as p0
from openpilot.tools.jetson import nexo_n16_candidate_transfer as transfer


@pytest.fixture
def receipt():
  return {'inventory_sha256': transfer.REVIEWED_PIN, 'bundle_sha256': 'a' * 64,
          'bundle_bytes': 24289925, 'candidate_count': 12, 'total_artifact_bytes': transfer.REVIEWED_BYTES}


def test_remote_command_is_bounded_and_guarded(receipt):
  cmd = p0.remote_command('input-n16-reviewed', receipt, 'b' * 40)
  subprocess.run(['bash', '-n'], input=cmd, text=True, check=True)
  assert 'head -c 24289926' in cmd
  assert 'receive ' in cmd and '--expected-bundle-sha256 ' + 'a' * 64 in cmd
  assert '--comma-ssh comma@192.168.100.127' in cmd
  assert 'test ! -e "$base/input-n16-reviewed"' in cmd
  assert cmd.count('SOURCE_COMMIT') == 3
  assert 'pack ' in cmd
  assert 'sudo' not in cmd and 'rm -rf' not in cmd
  assert not any('&&' in line for line in cmd.splitlines() if line.startswith('test '))


@pytest.mark.parametrize('folder,commit', [('input-a;bad', 'b' * 40), ('../input-a', 'b' * 40),
                                          ('input-a', 'bad'), ('input-a', 'b' * 39)])
def test_invalid_remote_arguments_fail(receipt, folder, commit):
  with pytest.raises(ValueError):
    p0.remote_command(folder, receipt, commit)


def test_invalid_receipt_fails(receipt):
  with pytest.raises(ValueError):
    p0.remote_command('input-a', dict(receipt, bundle_bytes=transfer.MAX_BUNDLE + 1), 'b' * 40)
  with pytest.raises(ValueError):
    p0.remote_command('input-a', dict(receipt, bundle_sha256='bad'), 'b' * 40)


def test_strict_ssh_and_no_agent_forwarding(tmp_path, receipt, monkeypatch):
  source, output = tmp_path / 'source', tmp_path / 'output'
  source.write_bytes(b'fixture')
  calls = []
  def run(args, **kwargs):
    calls.append(args)
    assert kwargs['check'] is True
    assert kwargs['timeout'] == 300
    assert kwargs['stdin'].read() == b'fixture'
    kwargs['stdout'].write(b'fixture')
  monkeypatch.setattr(p0.subprocess, 'run', run)
  p0.ssh_roundtrip(source, output, receipt, 'jetlink@trusted-host', 'input-a', 'b' * 40)
  assert output.read_bytes() == b'fixture'
  assert 'StrictHostKeyChecking=yes' in calls[0]
  assert 'BatchMode=yes' in calls[0]
  assert 'ForwardAgent=no' in calls[0]
  with pytest.raises(ValueError):
    p0.ssh_roundtrip(source, tmp_path / 'bad', receipt, '-oProxyCommand=bad', 'input-a', 'b' * 40)


@pytest.mark.parametrize('key,value', [('bundle_sha256', 'b' * 64), ('bundle_bytes', 1),
                                      ('inventory_sha256', 'b' * 64), ('candidate_count', 11),
                                      ('total_artifact_bytes', 1)])
def test_readback_mismatch_fails(receipt, key, value):
  p0.validate_receipts(receipt, receipt)
  with pytest.raises(ValueError, match='differs'):
    p0.validate_receipts(receipt, dict(receipt, **{key: value}))


def test_workspace_is_private_and_exclusive(tmp_path):
  path = p0.private_workspace(tmp_path / 'new')
  assert path.stat().st_mode & 0o777 == 0o700
  with pytest.raises(FileExistsError):
    p0.private_workspace(path)
  with pytest.raises(ValueError):
    p0.private_workspace(transfer.candidates.LIVE_ROOT / 'no-write')
