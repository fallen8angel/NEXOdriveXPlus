"""Regression tests for the fail-closed read-only audit PR classifier."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from nexo_pr_scope import AUDIT_ONLY, allowed_diff, fast_pr


def entry(path, status=b'M', old=b'100644', new=b'100644'):
  return b':' + old + b' ' + new + b' aaaaaaa bbbbbbb ' + status + b'\0' + path + b'\0'


class ScopeTests(unittest.TestCase):
  def test_exact_allowlist(self):
    self.assertTrue(all(allowed_diff(entry(path)) for path in AUDIT_ONLY))
    self.assertTrue(allowed_diff(b''.join(entry(path) for path in sorted(AUDIT_ONLY))))

  def test_unlisted_and_mixed_paths(self):
    for path in (b'openpilot/selfdrive/car/card.py', b'openpilot/tools/jetson/manage.py',
                 b'openpilot/selfdrive/controls/controlsd.py', b'opendbc_repo',
                 b'.github/workflows/tests.yaml', b'tools/ci/nexo_pr_scope.py'):
      self.assertFalse(allowed_diff(entry(path)))
      self.assertFalse(allowed_diff(entry(next(iter(AUDIT_ONLY))) + entry(path)))

  def test_changes_other_than_regular_file_edits(self):
    path = next(iter(AUDIT_ONLY))
    for status in (b'A', b'D', b'R100', b'T'):
      self.assertFalse(allowed_diff(entry(path, status=status)))
    self.assertFalse(allowed_diff(entry(path, new=b'120000')))
    self.assertFalse(allowed_diff(entry(path, new=b'100755')))
    self.assertFalse(allowed_diff(entry(path) * 2))
    self.assertFalse(allowed_diff(entry(path)[:-1]))
    self.assertFalse(allowed_diff(b''))
    self.assertFalse(allowed_diff(b'junk\0'))

  def test_unknown_events_or_git_errors(self):
    sha = 'a' * 40
    for event in ('push', 'workflow_dispatch', 'workflow_call', ''):
      self.assertFalse(fast_pr('.', event, sha, sha))
    self.assertFalse(fast_pr('.', 'pull_request', 'invalid', sha))
    with tempfile.TemporaryDirectory() as root:
      self.assertFalse(fast_pr(root, 'pull_request', sha, sha))

  def test_real_merge_commit_and_unlisted_change(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)

      def git(*args):
        return subprocess.run(['git', *args], cwd=root, check=True,
                              capture_output=True, text=True).stdout.strip()

      git('init', '-b', 'base')
      git('config', 'user.name', 'CI scope test')
      git('config', 'user.email', 'ci@example.invalid')
      path = root / sorted(AUDIT_ONLY)[0].decode()
      path.parent.mkdir(parents=True)
      path.write_text('original\n')
      git('add', '.')
      git('commit', '-m', 'base')
      base = git('rev-parse', 'HEAD')
      git('checkout', '-b', 'feature')
      path.write_text('changed\n')
      git('add', '.')
      git('commit', '-m', 'audit edit')
      head = git('rev-parse', 'HEAD')
      self.assertFalse(fast_pr(root, 'pull_request', base, head))
      git('checkout', 'base')
      git('merge', '--no-ff', '--no-edit', 'feature')
      self.assertTrue(fast_pr(root, 'pull_request', base, head))
      self.assertFalse(fast_pr(root, 'pull_request', head, base))
      git('checkout', 'feature')
      (root / 'unlisted.py').write_text('unlisted\n')
      git('add', '.')
      git('commit', '-m', 'unlisted edit')
      head = git('rev-parse', 'HEAD')
      git('checkout', 'base')
      git('reset', '--hard', base)
      git('merge', '--no-ff', '--no-edit', 'feature')
      self.assertFalse(fast_pr(root, 'pull_request', base, head))


if __name__ == '__main__':
  unittest.main()
