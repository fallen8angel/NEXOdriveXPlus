"""Conservative PR-only CI scope classifier for the standalone N16 audit.

Every unknown event, path, file type, add/delete/rename, or Git error requires
the original full build. The workflow runs this policy from the PR base.
"""
from __future__ import annotations

import argparse
import re
import subprocess

AUDIT_ONLY = frozenset((
  b'openpilot/tools/jetson/nexo_n16_upstream_audit.py',
  b'openpilot/tools/jetson/tests/test_nexo_n16_upstream_audit.py',
))
SHA = re.compile(r'[0-9a-f]{40}')


def allowed_diff(raw: bytes) -> bool:
  # git diff --raw --no-renames -z: header NUL path NUL, repeated.
  if not raw or not raw.endswith(b'\0'):
    return False
  fields = raw[:-1].split(b'\0')
  if len(fields) % 2:
    return False
  seen = set()
  for header, path in zip(fields[::2], fields[1::2], strict=True):
    if (path not in AUDIT_ONLY or path in seen
        or re.fullmatch(rb':100644 100644 [0-9a-f]+ [0-9a-f]+ M', header) is None):
      return False
    seen.add(path)
  return bool(seen)


def git(repo, *args):
  return subprocess.run(['git', *args], cwd=repo, check=True, stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE, timeout=30).stdout


def fast_pr(repo, event, base, head):
  if event != 'pull_request' or not SHA.fullmatch(base) or not SHA.fullmatch(head):
    return False
  try:
    # GitHub's tested PR merge commit must include the exact event base and
    # head in this order. A direct-head checkout or stale merge fails closed.
    parents = git(repo, 'rev-list', '--parents', '-n', '1', 'HEAD').decode().split()
    if len(parents) != 3 or parents[1:] != [base, head]:
      return False
    # Check both the PR changes and the actual merged candidate. A conflict
    # resolution or unexpected merged-tree change is not a fast-path case.
    raw_head = git(repo, 'diff', '--raw', '--no-renames', '-z', base, head, '--')
    raw_merge = git(repo, 'diff', '--raw', '--no-renames', '-z', base, 'HEAD', '--')
    return allowed_diff(raw_head) and allowed_diff(raw_merge)
  except (OSError, UnicodeError, subprocess.SubprocessError):
    return False


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--event', default='')
  parser.add_argument('--base', default='')
  parser.add_argument('--head', default='')
  args = parser.parse_args()
  print('true' if fast_pr('.', args.event, args.base, args.head) else 'false')


if __name__ == '__main__':
  main()
