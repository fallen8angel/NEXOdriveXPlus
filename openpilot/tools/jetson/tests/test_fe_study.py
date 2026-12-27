"""Bounded, local-only FE transport and shutdown checks. No SSH or GPU."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import pytest

from openpilot.tools.jetson import fe_study as study, nexo_n16_candidate_supervisor as supervisor
from openpilot.tools.jetson.tests.test_fe_parity import evidence
from openpilot.tools.nexo_usb import fe_bench as cli


def sources():
  tools = Path(__file__).resolve().parents[2]
  return {name: (tools/name).read_bytes() for name in cli.FILES}


def test_payload_is_bound_to_complete_sources(monkeypatch):
  files = sources()
  check, archive = cli.bundle(files)
  assert callable(check.link_identity)
  assert len(archive) < 190000 and cli.MODEL == study.MODEL_SHA
  with zipfile.ZipFile(io.BytesIO(archive)) as z:
    assert set(z.namelist()) == {'LICENSE.jetlink', *(name+'.py' for name in cli.MODULES)}
    assert z.read('fe_study.py') == files['jetson/fe_study.py']
  files['jetson/fe_gelu.py'] += b'\n'
  with pytest.raises(cli.Stop):
    cli.bundle(files)
  monkeypatch.setattr(subprocess, 'check_output', lambda *a: pytest.fail('invalid revision passed to git'))
  with pytest.raises(cli.Stop):
    cli.sources('HEAD')


@pytest.mark.parametrize('options', [[], ['--run-fe-synthetic'], ['--inspect-fe', '--disconnected-bench'],
                                    ['--run-fe', '--disconnected-bench']])
def test_no_default_or_implicit_build(options, monkeypatch):
  monkeypatch.setattr(sys, 'argv', ['bench', 'a'*40, *options])
  with pytest.raises(SystemExit) as caught:
    cli.main()
  assert caught.value.code == 2


@pytest.mark.parametrize('flags', [('0', '1', '없음'), ('1', '0', '있음'), ('1', '미확인', '없음')])
def test_non_offroad_never_reaches_ssh(flags):
  with pytest.raises(cli.Stop, match='Offroad'):
    cli.inspect_peer(None, SimpleNamespace(ai_flags=lambda: flags), b'', False)


def test_control_pipe_remains_open_and_stalled_peer_is_abortable():
  code = ("import sys,select,base64,json; data=base64.b64decode(sys.stdin.buffer.readline()); " +
          "assert not select.select([0],[],[],0)[0]; print(json.dumps(len(data)))")
  with subprocess.Popen([sys.executable, '-ISB', '-c', code], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
    assert cli.exchange(proc, b'x'*170000, lambda: None, 4) == 170000
  with subprocess.Popen([sys.executable, '-ISB', '-c', 'import time; time.sleep(5)'],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
    calls = []
    def lost():
      if calls:
        raise cli.Stop('lost')
      calls.append(1)
    try:
      with pytest.raises(cli.Stop, match='lost'):
        cli.exchange(proc, b'x'*160000, lost, 2)
    finally:
      proc.kill()


def test_hud_change_revokes_check_before_ssh(monkeypatch):
  from openpilot.selfdrive.modeld.jetlink import spec
  monkeypatch.setattr(spec, 'sha256_file', lambda _: (cli.MODEL, 1))
  sessions = iter(['one', 'two'])
  check = SimpleNamespace(ai_flags=lambda: ('1', '0', '없음'), link_identity=lambda: next(sessions))
  probe = SimpleNamespace(guard=lambda: None, require_usb_route=lambda _: None, ssh_command=lambda _: [])
  with pytest.raises(cli.Stop, match='HUD'):
    cli.inspect_peer(probe, check, b'payload', False)


def proof():
  row = dict(name=study.fe_gelu.TRIAL, state='fe_replay_passed', sha256=study.fe_gelu.CANDIDATE,
             gpu_replay=evidence(), production_cache_published=False, vehicle_approved=False)
  return dict(state='passed', model_sha256=cli.MODEL, trt_version='10.3.0', current_trial=study.fe_gelu.TRIAL,
              production_cache_published=False, driving_activation_performed=False, vehicle_inference_verified=False,
              trials=[row], cpu_replay=evidence())


@pytest.mark.parametrize('failure', ['missing', 'published', 'activation', 'cleanup', 'sha', 'different', 'raw', 'slow', 'cpu'])
def test_verdict_rejects_incomplete_or_inexact_claims(failure):
  result = proof()
  assert study.verdict(result)['synthetic_passed']
  row = result['trials'][0]
  if failure == 'missing':
    result['trials'] = []
  elif failure == 'published':
    result['production_cache_published'] = True
  elif failure == 'activation':
    result['driving_activation_performed'] = True
  elif failure == 'cleanup':
    row['cleanup_error'] = 'secret'
  elif failure == 'sha':
    row['sha256'] = cli.MODEL
  elif failure == 'different':
    row['gpu_replay']['recurrent']['different_values'] = 1
  elif failure == 'raw':
    row['gpu_replay']['raw_vs_replay']['frames'] = 147
  elif failure == 'slow':
    row['gpu_replay']['candidate_call_ms']['maximum'] = 50.
  else:
    result['cpu_replay']['static']['different_values'] = 1
  report = study.verdict(result)
  assert report['synthetic_passed'] is False and 'secret' not in str(report)


@pytest.fixture
def runtime(tmp_path, monkeypatch):
  root = tmp_path
  for name in ('releases/one', 'cache', 'updates'):
    (root/name).mkdir(parents=True)
  (root/'current').symlink_to('releases/one')
  (root/'updates/nexo-ncm.json').write_text('{}')
  monkeypatch.setattr(study, 'ROOT', root)
  monkeypatch.setattr(study, 'sys', SimpleNamespace(flags=SimpleNamespace(isolated=True)))
  monkeypatch.setattr(study, 'os', SimpleNamespace(geteuid=lambda: 1000, **{k: getattr(os, k) for k in
                       ('access', 'W_OK', 'X_OK', 'path', 'stat', 'fstat', 'open', 'O_NOFOLLOW', 'O_NONBLOCK', 'O_CREAT')}))
  original = Path.read_text
  monkeypatch.setattr(Path, 'read_text', lambda p: '# R36 (release), REVISION: 4.7,' if str(p) == '/etc/nv_tegra_release' else original(p))
  monkeypatch.setattr(study, 'check_runtime', lambda *_: None)
  monkeypatch.setattr(study, 'reverse', lambda: 22)
  monkeypatch.setattr(study, 'select', SimpleNamespace(select=lambda *_: ([], [], [])))
  monkeypatch.setattr(study, 'importlib', SimpleNamespace(util=SimpleNamespace(find_spec=lambda _: True)))
  monkeypatch.setattr(supervisor, 'available', lambda: supervisor.START_MIN)
  monkeypatch.setattr(study, 'shutil', SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=supervisor.DISK_MIN)))
  monkeypatch.setattr(study, 'supervise', lambda *_: pytest.fail('unexpected worker'))
  return root


def test_inspection_cannot_publish_or_start_worker(runtime):
  report = {}
  study.study(runtime, False, report)
  assert report['phase'] == 'preflight_only' and report['reverse_offroad'] is True
  assert not list((runtime/'cache').iterdir())
  (runtime/'cache/nexo-engine-preparation.lock').write_bytes(b'')
  study.study(runtime, False, report)
  assert report['lock_present'] and report['phase'] == 'preflight_only'


@pytest.mark.parametrize('reason', ['INSTALL_OR_LINK', 'RAM_RESERVE', 'DATA_SPACE', 'MISSING_PACKAGES', 'LOCK_INVALID'])
def test_admission_guards_never_reach_worker(runtime, monkeypatch, reason):
  if reason == 'INSTALL_OR_LINK':
    (runtime/'updates/nexo-install-transaction.json').touch()
  elif reason == 'RAM_RESERVE':
    monkeypatch.setattr(supervisor, 'available', lambda: supervisor.START_MIN-1)
  elif reason == 'DATA_SPACE':
    monkeypatch.setattr(study.shutil, 'disk_usage', lambda *_: SimpleNamespace(free=supervisor.DISK_MIN-1))
  elif reason == 'MISSING_PACKAGES':
    monkeypatch.setattr(study.importlib.util, 'find_spec', lambda _: None)
  else:
    os.link(runtime/'updates/nexo-ncm.json', runtime/'cache/nexo-engine-preparation.lock')
  with pytest.raises(study.Blocked, match=reason):
    study.study(runtime, True, {})


def test_control_disconnect_and_config_changes_abort(runtime, monkeypatch):
  args = (runtime, runtime/'releases/one', b'{}')
  assert study.still_current(*args)
  assert not study.still_current(*args[:2], b'changed')
  monkeypatch.setattr(study.select, 'select', lambda *_: ([0], [], []))
  assert not study.still_current(*args)


def test_failed_reverse_guard_discloses_no_details(tmp_path, monkeypatch):
  monkeypatch.setattr(study, 'ROOT', tmp_path)
  with pytest.raises(study.Blocked, match='REVERSE_IDENTITY_MISSING'):
    study.reverse()
  path = tmp_path/'cache/nexo-ai-ssh/id_ed25519'
  path.parent.mkdir(parents=True)
  path.touch()
  monkeypatch.setattr(study.ssh_preflight, 'probe', lambda *_a, **_kw: dict(ok=False, code='secret'))
  with pytest.raises(study.Blocked, match='REVERSE_SSH_FAILED'):
    study.reverse()


def test_incomplete_response_or_run_flag_is_not_a_pass(capsys):
  valid = dict(model_verified=True, display_only=True, reverse_offroad=True, missing=[], synthetic_passed=False,
               ram_mib=6656, required_mib=6656, free_mib=4096, required_free_mib=4096,
               phase='preflight_only', driving_approved=False, production_cache_published=False)
  cli.summarize(valid, False)
  for altered in (dict(model_verified=None), dict(production_cache_published=True), dict(reason='path/secret')):
    with pytest.raises(cli.Stop):
      cli.summarize({**valid, **altered}, False)
  with pytest.raises(cli.Stop):
    cli.summarize(valid, True)
  assert 'secret' not in capsys.readouterr().out


@pytest.mark.parametrize('loss', ['before', 'after', 'none'])
def test_one_shot_supervision_and_stage_cleanup(tmp_path, monkeypatch, loss):
  stage = []
  observed = []
  def current(*_):
    observed.append(True)
    return loss == 'none' or (loss == 'after' and len(observed) == 1)
  def child(*, target, args):
    assert target is study.worker
    stage.append(args[-1])
    return SimpleNamespace(pid=None)
  def monitor(proc, check, *_a, **_kw):
    if not check():
      raise study.Blocked('entry')
    proc.pid = 42
    (stage[0]/'result.json').write_text(json.dumps(proof()))
    (stage[0]/'experiment.plan').write_bytes(b'private')
    return dict(guard_passed=True, minimum_available_bytes=3 << 30)
  monkeypatch.setattr(study, 'still_current', current)
  monkeypatch.setattr(study, 'reverse', lambda *args: 22)
  monkeypatch.setattr(study, 'check_runtime', lambda *_: None)
  monkeypatch.setattr(study, 'os', SimpleNamespace(listdir=lambda *_: ['1'], getpid=os.getpid))
  monkeypatch.setattr(study, 'sys', SimpleNamespace(modules={}))
  monkeypatch.setattr(study, 'multiprocessing', SimpleNamespace(get_context=lambda _: SimpleNamespace(Process=child)))
  monkeypatch.setattr(supervisor, 'supervise', monitor)
  args = (tmp_path, tmp_path, b'{}', tmp_path, None, supervisor)
  if loss == 'none':
    report = study.supervise(*args)
    assert report['synthetic_passed'] and report['min_ram_mib'] == 3072
  else:
    with pytest.raises(study.Blocked):
      study.supervise(*args)
  assert stage and not stage[0].exists() and not list(tmp_path.iterdir())
