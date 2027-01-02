"""Local, synthetic evidence only. No connection or device access."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import pytest

from openpilot.tools.jetson.tests.test_fe_profile import paced_reply
from openpilot.tools.jetson.tests.test_fe_study import sources
from openpilot.tools.nexo_usb import fe_bench as cli


def continuous_reply():
  reply = paced_reply()
  reference, output = '1'*64, '2'*64
  reply.update(watchdog_elapsed_ns=915_000_000_000, continuous_reference_sha256=reference, continuous_output_sha256=output)
  reply['phase_elapsed_ns'] = {k: n * 10**9 for k, n in
                               dict(prepare=300, build=149, load=2, warm=1, benchmark=1, replay=6, paced=452, cleanup=2).items()}
  binding = hashlib.sha256(b'FE-continuous-v1' + bytes.fromhex(reference + reply['plan_sha256'] + output)).hexdigest()
  reply['paced'].update(jetlink_frames=9001, jetlink_resets=1, continuous_reference_sha256=reference,
                        continuous_output_sha256=output, continuous_sha256=binding)
  return json.loads(json.dumps(reply))


def test_continuous_module_in_flat_archive(tmp_path):
  files = sources()
  archive = tmp_path / 'study.zip'
  archive.write_bytes(cli.bundle(files)[1])
  with zipfile.ZipFile(archive) as z:
    assert z.namelist().count('fe_continuous.py') == 1
    assert z.read('fe_continuous.py') == files['nexo_usb/fe_continuous.py']
  # Exercise the detached import layout in a fresh interpreter, with the
  # on-disk nexo_usb package still present as a possible wrong fallback.
  script = '''import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import openpilot.tools.jetson as package
package.__path__.insert(0, sys.argv[2])
from openpilot.tools.jetson import fe_study
driver = fe_study.fe_gelu.continuous_module()
assert Path(driver.__file__).parent == Path(sys.argv[2])
assert driver.fe is fe_study.fe_gelu
assert callable(driver.ContinuousHistory)
'''
  subprocess.run([sys.executable, '-IB', '-c', script, str(Path(__file__).resolve().parents[4]), str(archive)], check=True, timeout=30)
  files['nexo_usb/fe_continuous.py'] += b'\n'
  with pytest.raises(cli.Stop, match='지문'):
    cli.bundle(files)


@pytest.mark.parametrize('args', [
  ['--inspect-fe'], ['--inspect-parked'], ['--run-fe-synthetic'],
  ['--run-fe-synthetic', '--disconnected-bench', '--paced-9001'],
  ['--run-fe-synthetic', '--disconnected-bench', '--wait-memory'],
  ['--run-fe-synthetic', '--disconnected-bench', '--wait-offroad'],
])
def test_continuous_requires_explicit_detached_trial(monkeypatch, args):
  monkeypatch.setattr(sys, 'argv', ['bench', 'a'*40, '--continuous-9001', *args])
  monkeypatch.setattr(cli, 'sources', lambda _: pytest.fail('must reject before fetching sources'))
  with pytest.raises(SystemExit) as exc:
    cli.main()
  assert exc.value.code == 2


@pytest.mark.parametrize('flag,mode', [('--continuous-9001', 'continuous'), ('--paced-9001', True), ('', False)])
def test_detached_trial_dispatch(monkeypatch, flag, mode, capsys):
  args = ['bench', 'a'*40, '--run-fe-synthetic', '--disconnected-bench']
  monkeypatch.setattr(sys, 'argv', args + ([flag] if flag else []))
  monkeypatch.setattr(cli.os, 'geteuid', lambda: 1000)
  monkeypatch.setattr(Path, 'cwd', lambda: Path('/data/openpilot'))
  monkeypatch.setattr(cli, 'sources', lambda _: (None, b'lab'))
  seen = []
  def inspect(probe, check, data, run, **kw):
    seen.append((run, kw['paced']))
    return {}
  def summarize(reply, run, *, paced, wait_memory):
    assert not wait_memory
    seen.append((run, paced))
  monkeypatch.setattr(cli, 'inspect_peer', inspect)
  monkeypatch.setattr(cli, 'summarize', summarize)
  assert cli.main() == 0
  assert seen == [(True, mode)] * 2 and all(type(item[1]) is type(mode) for item in seen)
  assert ('450.05초' in capsys.readouterr().out) == (mode == 'continuous')


def test_continuous_dispatch_uses_existing_guard_and_timeout(monkeypatch):
  from openpilot.selfdrive.modeld.jetlink import spec
  monkeypatch.setattr(spec, 'sha256_file', lambda _: (cli.MODEL, 1))
  monkeypatch.setattr(cli, 'local_state', lambda _: ('lab', None, None))
  commands = []
  def child(cmd):
    commands.append(shlex.split(cmd[-1])[-1])
    return nullcontext(None)
  probe = SimpleNamespace(guard=lambda: None, require_usb_route=lambda _: None, ssh_command=lambda _: [], child=child)
  def exchange(_, data, guard, timeout):
    assert data == b'lab' and timeout == 1020
    guard()
    return 'lab'
  monkeypatch.setattr(cli, 'exchange', exchange)
  assert cli.inspect_peer(probe, SimpleNamespace(link_identity=lambda: 'same'), b'lab', True, paced='continuous') == 'lab'
  assert len(commands) == 1 and commands[0].endswith(", True, False, 'continuous')")
  compile(commands[0], 'bootstrap', 'exec')


@pytest.mark.parametrize('mode', [0, 1, None, 'false', 'continuous-9001', [], {}])
def test_reject_other_modes_before_any_remote_action(mode, capsys):
  with pytest.raises(cli.Stop):
    cli.inspect_peer(None, None, b'', True, paced=mode)
  with pytest.raises(cli.Stop):
    cli.summarize({}, True, paced=mode)
  cli.bootstrap('lab', True, False, mode)
  assert json.loads(capsys.readouterr().out)['reason'] == 'ValueError'


def test_continuous_does_not_claim_control_or_usb(capsys):
  reply = continuous_reply()
  cli.summarize(reply, True, paced='continuous')
  text = capsys.readouterr().out
  assert '9,001회 통과' in text and '중간 초기화 0회' in text and '실제 USB 왕복은 미검증' in text
  assert '61회' not in text and '148개 입력 반복' not in text
  with pytest.raises(cli.Stop):
    cli.summarize(reply, True, paced=True)
  with pytest.raises(cli.Stop):
    cli.summarize(reply, True)
  with pytest.raises(cli.Stop):
    cli.summarize(paced_reply(), True, paced='continuous')
  reply['paced'].update(jetlink_frames=8513, jetlink_resets=61)
  with pytest.raises(cli.Stop, match='섞였'):
    cli.summarize(reply, True, paced=True)
  assert '9,001회 통과' not in capsys.readouterr().out


@pytest.mark.parametrize('section,key,value', [
  ('paced', 'jetlink_frames', 9000), ('paced', 'jetlink_resets', True), ('paced', 'jetlink_resets', 61),
  ('paced', 'max_work_ns', 50_000_000), ('paced', 'io_readbacks', 9000), ('paced', 'different_values', 1),
  ('paced', 'continuous_reference_sha256', None), ('paced', 'continuous_output_sha256', '3'*64),
  ('paced', 'continuous_sha256', '4'*64), ('paced', 'replay_sha256', '5'*64),
  ('phase_elapsed_ns', 'benchmark', False), ('phase_elapsed_ns', 'foreign', 0),
  ('phase_elapsed_ns', 'prepare', 302_000_000_000), ('phase_elapsed_ns', 'paced', 451_000_000_000),
  ('phase_elapsed_ns', 'cleanup', -1), ('phase_elapsed_ns', 'cleanup', 4_000_000_001),
  (None, 'watchdog_elapsed_ns', 0), (None, 'watchdog_elapsed_ns', 960_000_000_000), (None, 'watchdog_elapsed_ns', None),
  (None, 'continuous_reference_sha256', '6'*64), (None, 'continuous_output_sha256', '7'*64),
  (None, 'paced_remaining_ns', 501_000_000_001), (None, 'phase_elapsed_ns', None),
])
def test_reject_inconsistent_continuous_results(section, key, value, capsys):
  reply = continuous_reply()
  target = reply if section is None else reply[section]
  if value is None:
    del target[key]
  else:
    target[key] = value
  with pytest.raises(cli.Stop):
    cli.summarize(reply, True, paced='continuous')
  assert '9,001회 통과' not in capsys.readouterr().out


@pytest.mark.parametrize('key', ['continuous_reference_sha256', 'continuous_output_sha256'])
def test_matching_foreign_digest_still_must_bind_to_plan(key):
  reply = continuous_reply()
  reply[key] = reply['paced'][key] = 'c'*64
  with pytest.raises(cli.Stop, match='지문'):
    cli.validate_paced(reply, paced='continuous')


def test_last_slot_cannot_start_at_cleanup():
  reply = continuous_reply()
  reply['phase_elapsed_ns']['paced'] = 451_000_000_001
  cli.validate_paced(reply, paced='continuous')
  reply['phase_elapsed_ns']['paced'] -= 1
  with pytest.raises(cli.Stop, match='감시'):
    cli.validate_paced(reply, paced='continuous')


def test_insufficient_time_including_cpu_preparation(capsys):
  reply = dict(phase='complete', reason='GPU_9001_BUDGET', synthetic_passed=False)
  with pytest.raises(cli.Stop, match='GPU_9001_BUDGET'):
    cli.summarize(reply, True, paced='continuous')
  text = capsys.readouterr().out
  assert '감시 잔여 시간' in text and '통과' not in text
