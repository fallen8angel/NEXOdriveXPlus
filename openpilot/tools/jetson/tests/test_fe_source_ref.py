"""Real local Git objects, no GitHub, vehicle, or SSH."""
import os
from pathlib import Path
import subprocess

import pytest

from openpilot.tools.jetson.tests.test_fe_study import sources
from openpilot.tools.nexo_usb import fe_bench as cli


def git(*args):
  return subprocess.check_output(['git', *args], stderr=subprocess.PIPE, text=True).strip()


@pytest.fixture
def repository(tmp_path, monkeypatch):
  for key in tuple(os.environ):
    if key.startswith('GIT_'):
      monkeypatch.delenv(key)
  monkeypatch.setenv('GIT_CONFIG_NOSYSTEM', '1')
  monkeypatch.setenv('GIT_CONFIG_GLOBAL', os.devnull)
  monkeypatch.chdir(tmp_path)
  git('init', '--quiet')
  git('config', 'user.name', 'FE fixture')
  git('config', 'user.email', 'fixture@example.invalid')
  git('commit', '--allow-empty', '-m', 'base')
  base = git('rev-parse', 'HEAD')
  for name, data in sources().items():
    path = tmp_path/'openpilot/tools'/name
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(data)
  git('add', 'openpilot')
  git('commit', '-m', 'pinned payload')
  rev = git('rev-parse', 'HEAD')
  git('branch', 'research/nexo-fe-hud-ai-parity', rev)
  git('branch', 'NEXO', base)
  git('remote', 'add', 'origin', str(tmp_path))
  return base, rev


def fetch_research():
  git('-c', 'gc.auto=0', 'fetch', '--no-tags', '--no-write-fetch-head', '--no-recurse-submodules',
      'origin', 'refs/heads/research/nexo-fe-hud-ai-parity:' + cli.RESEARCH_REF)


@pytest.mark.parametrize('event', ['absent', 'empty', 'other_branch'])
def test_other_fetch_does_not_control_parked_sources(repository, event):
  base, rev = repository
  marker = Path('.git/FETCH_HEAD')
  marker.write_text('preserve this\n')
  fetch_research()
  assert marker.read_text() == 'preserve this\n'
  if event == 'absent':
    marker.unlink()
  elif event == 'empty':
    marker.write_text('')
  else:
    git('fetch', '--quiet', 'origin', 'NEXO')
    assert git('rev-parse', 'FETCH_HEAD') == base
  check, bundle = cli.sources(rev)
  assert callable(check.bulk) and bundle


@pytest.mark.parametrize('fault,stage', [('absent', '연구 브랜치'), ('other', '검사 버전 이력'), ('missing', '검사 파일 읽기')])
def test_fetch_head_cannot_authorize_unverified_inputs(repository, fault, stage):
  base, rev = repository
  Path('.git/FETCH_HEAD').write_text(rev + '\n')
  if fault != 'absent':
    git('update-ref', cli.RESEARCH_REF, base if fault == 'other' else rev)
  with pytest.raises(cli.Stop, match=f'Git {stage}.*SSH'):
    cli.sources(base if fault == 'missing' else rev)


def test_later_tip_keeps_earlier_pin_and_checks_blobs(repository):
  _, rev = repository
  path = Path('openpilot/tools')/cli.FILES[0]
  path.write_bytes(path.read_bytes() + b'\n')
  git('commit', '-am', 'later revision with different blob')
  later = git('rev-parse', 'HEAD')
  git('update-ref', cli.RESEARCH_REF, later)
  assert cli.sources(rev)[1]
  with pytest.raises(cli.Stop, match='지문'):
    cli.sources(later)


def test_git_timeout_is_not_reported_as_a_vehicle_problem(monkeypatch):
  def timeout(*args, **kwargs):
    raise subprocess.TimeoutExpired('git', 15)
  monkeypatch.setattr(subprocess, 'check_output', timeout)
  with pytest.raises(cli.Stop, match='Git .*시간 초과.*SSH'):
    cli.sources('a'*40)
