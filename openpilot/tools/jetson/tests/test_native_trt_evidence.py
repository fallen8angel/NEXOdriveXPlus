"""Run the parked diagnostic with real pipes and temporary, synthetic Jetson records."""
import json
import shlex
import sys

import pytest

from openpilot.tools.nexo_usb import trt_evidence as audit


def save(path, obj):
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(obj))
  return path


REJECT = 'Error Code 10: Could not find any implementation for vision/node_conv2d_1 + vision/node_gelu_1'


def test_full_sha_and_old_models(tmp_path):
  sha = audit.MODEL_SHA
  def failed(name, model):
    save(tmp_path / 'engines' / (name + '.build.json'), {
      'state': 'failed', 'model': {'model_sha256': model}, 'error': REJECT,
      'workspace_bytes': 512 << 20, 'warning_error_tail': [{'message': 'private path /secret insufficient workspace'}]})
  failed(sha[:16] + '.trt', sha)
  failed(sha[:16] + '.old', 'a'*64)
  failed(sha[:16] + '.legacy', None)
  failed('other', 'b'*64)
  failed('wrong', sha)
  result = audit.history(tmp_path)
  assert 'secret' not in json.dumps(result)
  assert result['unmatched'] == 1 and not result['root_cause_confirmed']
  assert sorted(b['match'] for b in result['builds']) == ['filename_conflict', 'full_sha', 'prefix_only', 'sha_conflict']
  for build in result['builds']:
    assert build['category'] == 'conv_gelu_tactic_unavailable' and build['reported_code_10']
    assert build['workspace_warning_observed'] and not build['memory_failure_observed']
    assert build['pair_rejection_same_line'] and build['workspace_bytes'] == 512 << 20


@pytest.mark.parametrize('msg', ['Error Code 10', REJECT.replace('gelu_1', 'gelu_12'), REJECT.replace(' for ', '\n')])
def test_unrelated_messages_do_not_establish_rejection(msg):
  assert not audit.summarize_build({'error': msg})['pair_rejection_same_line']


def test_no_follow_and_bounded_history(tmp_path):
  engines = tmp_path / 'engines'
  engines.mkdir()
  bad = save(tmp_path / 'private', {'state': 'failed'})
  (engines / 'old.build.json').symlink_to(bad)
  (tmp_path / 'nexo-experiment-link').symlink_to(engines)
  (engines / 'bad.build.json').write_text('{')
  for i in range(18):
    save(tmp_path / f'nexo-experiment-{i}' / 'result.json', {'model_sha256': 'f'*64})
  report = audit.history(tmp_path)
  assert report['limited'] and report['unreadable'] == 3 and report['unmatched'] == 16
  assert not report['builds'] and not report['trials']


def test_parked_ssh_replay(tmp_path, monkeypatch):
  cache = tmp_path / 'cache'
  (cache / 'engines').mkdir(parents=True)
  (tmp_path / 'nv_tegra_release').touch()
  save(cache / 'nexo-engine-1234' / 'result.json', dict(model_sha256=audit.MODEL_SHA, state='failed',
       phase='engine_build_or_load', builder_diagnostics=[{'failure_diagnosis': {'category': 'tactic_unavailable'}}]))
  for name in ('native_fp16', 'region_conv', 'region_gelu'):
    save(cache / ('nexo-experiment-' + name) / 'result.json',
         dict(phase='experiment_matrix', state='passed', model_sha256=audit.MODEL_SHA,
              trials=[dict(name=name, state='failed', error='not exported',
                           build_memory={'host_memavailable_min_bytes': 123})]))
  before = {p: p.read_bytes() for p in cache.rglob('*') if p.is_file()}
  real_child = audit.probe.child
  def child(command):
    assert command[0] == 'fake-ssh'
    args = shlex.split(command[1])
    assert args[:-1] == ['python3', '-I', '-B', '-S', '-c']
    args[-1] = args[-1].replace('/etc/nv_tegra_release', str(tmp_path / 'nv_tegra_release')).replace('/opt/carrot-jetlink/cache', str(cache))
    return real_child([sys.executable, *args[1:]])
  checks = []
  monkeypatch.setattr(audit.probe, 'guard', lambda: checks.append(True))
  monkeypatch.setattr(audit.probe, 'require_usb_route', lambda _: None)
  monkeypatch.setattr(audit.probe, 'ssh_command', lambda _: ['fake-ssh'])
  monkeypatch.setattr(audit.probe, 'child', child)
  result = audit.collect()
  assert len(checks) >= 3
  assert result['status'] == 'collected' and not result['driving_approved'] and not result['inference_performed']
  assert result['preparations'][0]['builds'][0]['category'] == 'tactic_unavailable'
  assert {r['name'] for r in result['trials']} == {'native_fp16', 'region_conv', 'region_gelu'}
  assert all(r['host_memavailable_min_bytes'] == 123 and r['state'] == 'failed' for r in result['trials'])
  assert 'not exported' not in json.dumps(result)
  assert before == {p: p.read_bytes() for p in cache.rglob('*') if p.is_file()}


@pytest.mark.parametrize('offroad', [True, False])
def test_wrong_sha_or_onroad_stops_before_ssh(monkeypatch, offroad):
  def guard():
    if not offroad:
      raise RuntimeError('Offroad required')
  monkeypatch.setattr(audit.probe, 'guard', guard)
  monkeypatch.setattr(audit.probe, 'require_usb_route', lambda _: None)
  monkeypatch.setattr(audit, 'sha256_file', lambda _: ('b'*64, 0))
  monkeypatch.setattr(audit.probe, 'ssh_command', lambda _: pytest.fail('unexpected SSH'))
  with pytest.raises(ValueError if offroad else RuntimeError):
    audit.collect()


def test_missing_identity_is_not_another_model(tmp_path):
  (tmp_path / 'engines').mkdir()
  save(tmp_path / 'nexo-experiment-missing' / 'result.json', {'state': 'running'})
  save(tmp_path / 'nexo-engine-missing' / 'result.json', {'state': 'failed', 'model_sha256': 'invalid'})
  result = audit.history(tmp_path)
  assert result['unreadable'] == 2 and result['unmatched'] == 0


def test_interrupted_matrix_preserves_completed_trials(tmp_path):
  (tmp_path / 'engines').mkdir()
  save(tmp_path / 'nexo-experiment-prior' / 'result.json', dict(
    phase='experiment_matrix', state='running', model_sha256=audit.MODEL_SHA,
    current_trial='region_conv_gelu', trials=[dict(name='native_fp16', state='failed')]))
  result = audit.history(tmp_path)
  assert result['experiment_runs'][0]['state'] == 'running'
  assert result['experiment_runs'][0]['current_trial'] == 'region_conv_gelu'
  assert [row['name'] for row in result['trials']] == ['native_fp16']
