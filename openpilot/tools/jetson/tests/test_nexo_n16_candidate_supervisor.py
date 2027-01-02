import multiprocessing
import os
import time
from types import SimpleNamespace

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
      supervisor.supervise(child, lambda: True, lambda initial=initial: initial, lambda: True, {},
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


@pytest.mark.parametrize('scenario', ['exiting', 'unrelated', 'stuck', 'unreadable', 'empty', 'alive', 'spent', 'invalid_tid'])
def test_guard_lease_checks_exiting_linux_task(monkeypatch, scenario):
  now = [0.]
  polls = []

  def join(timeout):
    assert timeout == supervisor.GUARD_LEASE_S
    if scenario == 'spent':
      now[0] += timeout

  def sleep(delay):
    assert 0 < delay <= .001
    now[0] += delay

  def tasks(path):
    assert path == '/proc/self/task'
    polls.append(now[0])
    if scenario == 'unreadable':
      raise OSError
    if scenario == 'empty':
      return []
    # The pre-fork guard must still decide whether other tasks are safe.
    return ['10', '11'] + ([] if scenario == 'unrelated' or (scenario == 'exiting' and len(polls) > 2) else ['12'])

  lease = supervisor.GuardLease(lambda: True)
  lease.thread = SimpleNamespace(join=join, is_alive=lambda: scenario == 'alive', native_id=None if scenario == 'invalid_tid' else 12)
  monkeypatch.setattr(supervisor, 'os', SimpleNamespace(listdir=tasks))
  monkeypatch.setattr(supervisor, 'time', SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))
  assert lease.close() is (scenario in ('exiting', 'unrelated'))
  assert lease.stop.is_set()
  if scenario == 'exiting':
    assert len(polls) == 3 and 0 < now[0] <= .05
  if scenario == 'unrelated':
    assert len(polls) == 1 and now[0] == 0
  if scenario == 'stuck':
    assert 0 < now[0] <= .05
  if scenario == 'spent':
    assert now[0] == supervisor.GUARD_LEASE_S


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


def memory_sample(available):
  return {'MemAvailable_bytes': available, 'MemTotal_bytes': 8 << 30,
          'Cached_bytes': 100 << 20}


def test_warm_recovery_waits_for_stable_matching_samples(fake_monitor):
  baseline = supervisor.START_MIN + (128 << 20)
  readings = iter([baseline - (64 << 20), baseline, baseline + (33 << 20),
                   baseline, baseline + 1, baseline - 1])
  out = supervisor.wait_for_warm_headroom(lambda: True, lambda: True, lambda: True,
      baseline, read=lambda: memory_sample(next(readings)), **fake_monitor)
  assert out['status'] == 'warm_headroom_observed'
  assert out['samples'] == 6
  assert out['longest_stable_samples'] == 3
  assert out['minimum_available_bytes'] == baseline - (64 << 20)
  assert out['last_delta_bytes'] == -1
  assert not out['retry_automatically']


@pytest.mark.parametrize('delta,status', [
  (-(160 << 20), 'blocked_memory_start_reserve'),
  (33 << 20, 'blocked_memory_baseline_mismatch'),
  (-(33 << 20), 'blocked_memory_baseline_mismatch')])
def test_warm_recovery_timeout_does_not_relax_thresholds(fake_monitor, delta, status):
  baseline = supervisor.START_MIN + (128 << 20)
  out = supervisor.wait_for_warm_headroom(lambda: True, lambda: True, lambda: True,
      baseline, read=lambda: memory_sample(baseline + delta), **fake_monitor)
  assert out['status'] == status
  assert out['elapsed_s'] == supervisor.MAX_WAIT_S
  assert out['maximum_baseline_difference_bytes'] == 32 << 20
  assert out['start_reserve_bytes'] == supervisor.START_MIN
  assert out['runtime_floor_bytes'] == supervisor.RUNTIME_FLOOR
  assert not out['cache_dropped'] and not out['swap_changed'] and not out['services_changed']


@pytest.mark.parametrize('failure,status', [
  (0, 'blocked_offroad_guard'), (1, 'blocked_installation_changed'),
  (2, 'blocked_disk_reserve')])
def test_warm_recovery_checks_each_guard_before_sampling(fake_monitor, failure, status):
  checks = [lambda: True, lambda: True, lambda: True]
  checks[failure] = lambda: False
  out = supervisor.wait_for_warm_headroom(*checks, supervisor.START_MIN,
      read=lambda: pytest.fail('must not sample after guard denial'), **fake_monitor)
  assert out['status'] == status and out['samples'] == 0


@pytest.mark.parametrize('sample,status', [
  ({}, 'blocked_memory_sample_invalid'),
  (memory_sample(supervisor.RUNTIME_FLOOR - 1), 'blocked_memory_runtime_floor')])
def test_warm_recovery_stops_on_invalid_or_unsafe_memory(fake_monitor, sample, status):
  out = supervisor.wait_for_warm_headroom(lambda: True, lambda: True, lambda: True,
      supervisor.START_MIN, read=lambda: sample, **fake_monitor)
  assert out['status'] == status


def test_cold_metadata_survives_warm_recovery_failure(tmp_path, monkeypatch):
  import json
  from types import SimpleNamespace
  from openpilot.tools.jetson import carrot_external_stage, nexo_n16_trt_trial
  root = tmp_path / 'runtime'
  (root / 'current').mkdir(parents=True)
  (root / 'cache').mkdir()
  (root / 'updates').mkdir()
  (root / 'updates/nexo-ncm.json').write_text('{"display_only": true, "transport": "ncm-tcp"}')
  base = tmp_path / 'nexo-n16-candidate-research'
  base.mkdir(mode=0o700)
  (base / 'input-test').mkdir(mode=0o700)
  monkeypatch.setattr(carrot_external_stage, 'protected_data', lambda root: None)
  monkeypatch.setattr(nexo_n16_trt_trial, 'verify_whole_vendor', lambda release: None)
  monkeypatch.setattr(supervisor.shutil, 'disk_usage', lambda path: SimpleNamespace(free=8 << 30))
  monkeypatch.setattr(supervisor, 'available', lambda: supervisor.START_MIN)
  monkeypatch.setattr(supervisor.study_cache, 'read_inventory', lambda *args: ({'candidates': [{'index': 114}]}, {}))
  study = {'runtime': {'test': True}}
  binding = {'test': True}
  cold = {'binding': binding, 'mode': 'cold', 'accepted': True,
          'candidate_build_completed': True, 'production_activation_allowed': False,
          'output_seed': {'sha256': 'a' * 64}}
  monkeypatch.setattr(supervisor.study_cache, 'prepare', lambda *args: study)
  monkeypatch.setattr(supervisor.study_cache, 'binding', lambda *args: binding)
  monkeypatch.setattr(supervisor.study_cache, 'validate_seed', lambda *args: None)
  monkeypatch.setattr(supervisor, 'read_private_report', lambda path: {'study': study, 'result': cold})
  event = SimpleNamespace(set=lambda: None, clear=lambda: None)
  monkeypatch.setattr(supervisor.multiprocessing, 'get_context',
      lambda *args: SimpleNamespace(Event=lambda: event, Process=lambda **kwargs: object()))
  monitor = {'initial_available_bytes': supervisor.START_MIN, 'minimum_available_bytes': supervisor.RUNTIME_FLOOR,
             'samples': 4, 'elapsed_ms': 20, 'complete': True, 'guard_passed': True}
  calls = []
  def supervise(*args, **kwargs):
    calls.append(args[5])
    return dict(monitor)
  monkeypatch.setattr(supervisor, 'supervise', supervise)
  def recover(*args, **kwargs):
    saved = json.loads((base / supervisor.PAIR_REPORT).read_text())
    assert saved['state'] == 'in_progress'
    assert saved['cold'] == cold
    assert saved['monitors']['cold']['minimum_available_bytes'] == supervisor.RUNTIME_FLOOR
    return {'status': 'blocked_memory_baseline_mismatch', 'samples': 600}
  monkeypatch.setattr(supervisor, 'wait_for_warm_headroom', recover)
  out = supervisor.run_pair(lambda: True, root, tmp_path, 'input-test', 'a' * 64, 114,
                            confirm_disconnected=True)
  assert calls == ['cold']
  assert out['state'] == 'failed' and out['phase'] == 'warm_recovery'
  assert out['failure_code'] == 'blocked_memory_baseline_mismatch'
  assert out['cold'] == cold and 'warm' not in out and 'comparison' not in out
  assert out['warm_recovery']['samples'] == 600
  assert json.loads((base / supervisor.PAIR_REPORT).read_text()) == out
  assert not list(base.glob('pair-*'))
  assert not out['production_activation_allowed'] and not out['gpu_parity_verified']


@pytest.fixture
def cold_checkpoint(tmp_path, monkeypatch):
  import hashlib
  study = {'runtime': {'test': True}}
  binding = {'test': True}
  monkeypatch.setattr(supervisor.study_cache, 'binding', lambda value: binding)
  monkeypatch.setattr(supervisor.study_cache, 'prepare', lambda *args: study)
  monkeypatch.setattr(supervisor.study_cache, 'validate_seed', lambda *args: None)
  monkeypatch.setattr(supervisor, 'boot_id', lambda: 'test-boot')
  source = tmp_path / 'source.cache'
  payload = b'private timing seed'
  source.write_bytes(payload)
  cold = {'binding': binding, 'mode': 'cold', 'accepted': True, 'candidate_build_completed': True,
          'production_activation_allowed': False, 'input_seed_sha256': None,
          'output_seed': {'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload)}}
  monitor = {'binding': binding, 'mode': 'cold', 'complete': True, 'guard_passed': True,
             'samples': 4, 'initial_available_bytes': supervisor.START_MIN,
             'minimum_available_bytes': supervisor.RUNTIME_FLOOR, 'elapsed_ms': 20}
  install = {'source_commit': 'a' * 40, 'config_sha256': 'b' * 64, 'kernel_release': 'test'}
  digest = supervisor.save_cold_checkpoint(tmp_path, source, study, cold, monitor, install, 'input-test')
  return {'base': tmp_path, 'source': source, 'study': study, 'cold': cold, 'monitor': monitor,
          'install': install, 'digest': digest, 'payload': payload}


def load_checkpoint(value, **changes):
  args = dict(base=value['base'], directory=value['base'], pin='c' * 64, index=114,
              installation=value['install'], folder='input-test', receipt_sha=value['digest'],
              scratch=value['base'] / 'scratch.cache')
  args.update(changes)
  return supervisor.load_cold_checkpoint(**args)


def test_checkpoint_roundtrip_and_no_cold_overwrite(cold_checkpoint):
  value = cold_checkpoint
  target = value['base'] / supervisor.COLD_CHECKPOINT
  assert set(p.name for p in target.iterdir()) == {supervisor.CHECKPOINT_META, supervisor.study_cache.NAME}
  receipt = load_checkpoint(value)
  assert receipt['cold'] == value['cold'] and receipt['monitor'] == value['monitor']
  assert (value['base'] / 'scratch.cache').read_bytes() == value['payload']
  assert receipt['production_activation_allowed'] is False
  with pytest.raises(FileExistsError, match='do not repeat cold'):
    supervisor.save_cold_checkpoint(value['base'], value['source'], value['study'], value['cold'],
                                    value['monitor'], value['install'], 'input-test')


@pytest.mark.parametrize('case', ['receipt_hash', 'cache_hash', 'installation', 'symlink', 'permissions', 'input'])
def test_checkpoint_rejects_changed_or_unsafe_seed(cold_checkpoint, case):
  value = cold_checkpoint
  target = value['base'] / supervisor.COLD_CHECKPOINT
  cache = target / supervisor.study_cache.NAME
  changes = {}
  if case == 'receipt_hash':
    changes['receipt_sha'] = 'f' * 64
  elif case == 'cache_hash':
    cache.write_bytes(b'x' * len(value['payload']))
  elif case == 'installation':
    changes['installation'] = dict(value['install'], source_commit='d' * 40)
  elif case == 'symlink':
    cache.unlink()
    cache.symlink_to(value['source'])
  elif case == 'permissions':
    cache.chmod(0o644)
  else:
    changes['folder'] = 'input-other'
  with pytest.raises((OSError, ValueError)):
    load_checkpoint(value, **changes)
  assert not (value['base'] / 'scratch.cache').exists()


def test_checkpoint_rejects_incomplete_monitor(cold_checkpoint):
  value = cold_checkpoint
  with pytest.raises(ValueError, match='independent monitor'):
    supervisor.validate_cold(value['study'], value['cold'], dict(value['monitor'], guard_passed=False))
  with pytest.raises(ValueError, match='independent monitor'):
    supervisor.validate_cold(value['study'], value['cold'],
        dict(value['monitor'], minimum_available_bytes=supervisor.RUNTIME_FLOOR - 1))


def test_split_flags_are_mutually_exclusive(tmp_path):
  with pytest.raises(ValueError, match='exactly one'):
    supervisor.run_pair(lambda: pytest.fail('no guard or build'), tmp_path, tmp_path,
        'input-test', 'a' * 64, 114, confirm_disconnected=True, save_cold_only=True, resume_cold='b' * 64)


def test_split_session_runs_cold_then_only_warm(cold_checkpoint, monkeypatch):
  import json
  from types import SimpleNamespace
  from openpilot.tools.jetson import carrot_external_stage, nexo_n16_trt_trial
  value = cold_checkpoint
  from openpilot.tools.jetson import nexo_n16_candidate_gpu_equivalence as parity
  value['study'].update(inventory_sha256=parity.INVENTORY_SHA,
      candidate={'index': 114, 'sha256': parity.CANDIDATE_SHA},
      runtime={'device': 'Orin-sm87', 'trt_version': '10.3.0',
               'device_model': supervisor.study_cache.ORIN_NANO_MODEL, 'l4t_package': '36.4.7-test',
               'multiprocessors': 8, 'device_memory_bytes': 7990009856,
               'cuda_runtime': 12060, 'cuda_driver': 12060})
  monkeypatch.setattr(supervisor, 'snapshot', lambda: memory_sample(supervisor.START_MIN))
  data = value['base']
  root = data / 'runtime'
  (root / 'current').mkdir(parents=True)
  (root / 'cache').mkdir()
  (root / 'updates').mkdir()
  (root / 'updates/nexo-ncm.json').write_text('{"display_only": true, "transport": "ncm-tcp"}')
  base = data / 'nexo-n16-candidate-research'
  base.mkdir(mode=0o700)
  (base / 'input-test').mkdir(mode=0o700)
  monkeypatch.setattr(carrot_external_stage, 'protected_data', lambda root: None)
  monkeypatch.setattr(nexo_n16_trt_trial, 'verify_whole_vendor', lambda release: None)
  (root / 'current/SOURCE_COMMIT').write_text(value['install']['source_commit'])
  monkeypatch.setattr(supervisor, 'install_identity', lambda *args: value['install'])
  monkeypatch.setattr(supervisor.shutil, 'disk_usage', lambda path: SimpleNamespace(free=8 << 30))
  monkeypatch.setattr(supervisor, 'available', lambda: supervisor.START_MIN)
  monkeypatch.setattr(supervisor, 'memory_attribution', lambda: {'MemAvailable_bytes': supervisor.START_MIN})
  monkeypatch.setattr(supervisor.study_cache, 'read_inventory', lambda *args: ({'candidates': [{'index': 114}]}, {}))
  event = SimpleNamespace(set=lambda: None, clear=lambda: None)
  monkeypatch.setattr(supervisor.multiprocessing, 'get_context',
      lambda *args: SimpleNamespace(Event=lambda: event, Process=lambda **kwargs: kwargs['args']))
  calls = []
  def supervise(child, check, sample, disk_ok, expected, mode, **kwargs):
    calls.append(mode)
    stage = child[5]
    stage.mkdir()
    if mode == 'cold':
      (stage / supervisor.study_cache.NAME).write_bytes(value['payload'])
      record = value['cold']
    else:
      assert child[9].read_bytes() == value['payload']
      assert child[10] == value['cold']['output_seed']
      record = dict(value['cold'], mode='warm', input_seed_sha256=child[10]['sha256'])
    supervisor.save_private_report(child[6], {'study': value['study'], 'result': record})
    return dict(value['monitor'], mode=mode)
  monkeypatch.setattr(supervisor, 'supervise', supervise)
  monkeypatch.setattr(supervisor, 'wait_for_warm_headroom', lambda *args, **kwargs:
      {'status': 'warm_headroom_observed'})
  kwargs = dict(confirm_disconnected=True)
  out = supervisor.run_pair(lambda: True, root, data, 'input-test', 'c' * 64, 114,
                            save_cold_only=True, **kwargs)
  assert out['state'] == 'candidate_cold_checkpoint_saved'
  assert calls == ['cold']
  assert out['warm_build_attempted'] is False
  assert not list(base.glob('pair-*'))
  digest = out['checkpoint_receipt_sha256']
  out = supervisor.run_pair(lambda: True, root, data, 'input-test', 'c' * 64, 114,
                            resume_cold=digest, **kwargs)
  assert calls == ['cold', 'warm']
  assert out['state'] == 'candidate_cache_pair_complete' and out['cold_rebuilt'] is False
  assert out['cold_checkpoint_host_memory']['before']['MemAvailable_bytes'] == supervisor.START_MIN
  assert out['comparison']['same_session'] is False
  assert out['comparison']['controlled_performance_comparison'] is False
  assert not out['production_activation_allowed'] and not out['gpu_parity_verified']
  assert not list(base.glob('pair-*'))

  # Warm parity has its own report, never overwrites the successful pair or seed.
  pair_bytes = (base / supervisor.PAIR_REPORT).read_bytes()
  checkpoint_bytes = (base / supervisor.COLD_CHECKPOINT / supervisor.CHECKPOINT_META).read_bytes()
  seed_bytes = (base / supervisor.COLD_CHECKPOINT / supervisor.study_cache.NAME).read_bytes()
  from openpilot.tools.jetson import nexo_n16_candidate_precision as precision
  from openpilot.tools.jetson import nexo_n16_candidate_strong_precision as strong
  for fail, probe in ((False, False), (True, False), (False, True), (True, True),
                      (False, strong.MODE), (True, strong.MODE)):
    parity_before = (base / supervisor.PARITY_REPORT).read_bytes() if probe else None
    weak_before = (base / supervisor.PRECISION_REPORT).read_bytes() if probe == strong.MODE else None
    def parity_worker(child, check, sample, disk_ok, expected, mode, probe=probe, fail=fail, **kwargs):
      assert mode == 'warm' and child[-1] == (probe if probe else True)
      assert child[9].read_bytes() == seed_bytes
      rows = {}
      for i, name in enumerate(parity.CASES):
        error = .01 if fail and i == 0 else 0.0
        rows[name] = {'input_sha256': str(i + 1) * 64,
                      'max_abs_errors': {'cpu_vs_oracle': 0.0, 'gpu_vs_oracle': error, 'gpu_vs_cpu': error},
                      'passed': error == 0}
      mock = {'scope': 'isolated_candidate_114_output_comparison',
              'inventory_sha256': parity.INVENTORY_SHA, 'candidate_sha256': parity.CANDIDATE_SHA,
              'plan_sha256': 'e' * 64, 'absolute_tolerance': parity.ATOL, 'relative_tolerance': 0.0,
              'device_input_readback_verified': True, 'synchronized_run_us': dict.fromkeys(parity.CASES, 13),
              'case_count': len(rows), 'cases': rows, 'failed_cases': ['zeros'] if fail else [],
              'numerical_comparison_passed': not fail, 'gpu_execution_provenance_verified': True,
              'gpu_inference_verified': True, 'gpu_parity_verified': not fail, 'synthetic_only': True,
              'full_model_equivalence_verified': False, 'production_activation_allowed': False,
              'vehicle_control_enabled': False}
      record = dict(value['cold'], mode='warm', input_seed_sha256=child[10]['sha256'], parity=mock)
      if probe:
        assert child[-2:] == (True, probe)
        record.update(mode='precision_probe', input_seed_sha256=None, output_seed=None,
                      baseline_seed_sha256=child[10]['sha256'], baseline_seed_used=False,
                      initial_cache='empty', fresh_cache_retained=False, precision_evidence=dict(precision.EVIDENCE))
        if probe == strong.MODE:
          record.update(precision_evidence=dict(strong.EVIDENCE), derived_graph_sha256='a' * 64)
          mock['strong_diagnostics'] = {'derived_graph_sha256': 'a' * 64, 'native_accumulation_measured': False,
              'engine': {'io': {'x': {}}, 'inspector': {'Layers': [{}]}},
              'cases': {name: {'worst_index': [0, 0, 0, 0], 'device_input_readback_verified': True,
                               'output_element_count': 524288, 'over_tolerance_count': int(not row['passed']),
                               'max_abs_error': row['max_abs_errors']['gpu_vs_oracle'], 'derived_cpu_vs_oracle': 0.0,
                               'gpu_output_sha256': 'b' * 64, 'cpu_output_sha256': 'c' * 64,
                               'oracle_output_sha256': 'd' * 64}
                        for name, row in rows.items()}}
      supervisor.save_private_report(child[6], {'study': value['study'], 'result': record})
      return dict(value['monitor'], mode=mode)
    monkeypatch.setattr(supervisor, 'supervise', parity_worker)
    out = supervisor.run_pair(lambda: True, root, data, 'input-test', parity.INVENTORY_SHA, 114,
                              resume_cold=digest, verify_parity=True, precision_probe=probe, **kwargs)
    success = 'candidate_precision_probe_complete' if probe else 'candidate_parity_complete'
    assert out['state'] == ('failed' if fail else success), (probe, out.get('error'))
    assert out['gpu_parity_verified'] is (not fail)
    assert not out['production_activation_allowed'] and not out['vehicle_control_enabled']
    assert not out['cold_rebuilt']
    assert (base / supervisor.PAIR_REPORT).read_bytes() == pair_bytes
    assert (base / supervisor.COLD_CHECKPOINT / supervisor.CHECKPOINT_META).read_bytes() == checkpoint_bytes
    assert (base / supervisor.COLD_CHECKPOINT / supervisor.study_cache.NAME).read_bytes() == seed_bytes
    path = base / (supervisor.STRONG_REPORT if probe == strong.MODE else
                   (supervisor.PRECISION_REPORT if probe else supervisor.PARITY_REPORT))
    assert json.loads(path.read_text())['state'] == out['state']
    if probe:
      assert (base / supervisor.PARITY_REPORT).read_bytes() == parity_before
      assert out['precision_probe_completed'] is (not fail)
      assert out['baseline_fp16_parity_verified'] is False
      assert out['precision_probe']['baseline_seed_used'] is False
      assert out['monitors']['precision_probe']['mode'] == 'precision_probe'
    if probe == strong.MODE:
      assert (base / supervisor.PRECISION_REPORT).read_bytes() == weak_before
      assert out['precision_profile'] == strong.PROFILE_ID
    assert not list(base.glob('pair-*'))

    if probe == strong.MODE and not fail:
      # The operator already observed all four cases from the previous release.
      # Revalidate that specific report with no second GPU worker, even on rejection.
      old_suite = 'b' * 24
      prior_path = base / f'suite-{old_suite}-114.json'
      old_commit = '14b618c1838daca7234c9e9a0b325b3d3a9c16f4'
      out.update(private_report=str(prior_path), current_source_commit=old_commit)
      runtime = value['study']['runtime']
      admission = supervisor.study_cache.runtime_compatibility(runtime, runtime)
      out['precision_probe_runtime_admission'] = out['precision_probe']['runtime_admission'] = admission
      prior_path.write_text(json.dumps(out))
      prior_path.chmod(0o644)
      observed = prior_path.read_bytes()
      pin = supervisor.strong_digest(old_suite, old_commit, digest, out['candidate_parity'])
      monkeypatch.setattr(supervisor, 'supervise', lambda *a, **k: pytest.fail('unexpected rebuild'))
      def recheck(n, proof=pin, old_suite=old_suite):
        return supervisor.run_pair(lambda: True, root, data, 'input-test', parity.INVENTORY_SHA, 114,
             resume_cold=digest, verify_parity=True, precision_probe=strong.MODE, **kwargs,
             suite=(f'{n:024x}', value['install']), resume_strong=(old_suite, proof))
      reused = recheck(1)
      assert reused['state'] == 'candidate_precision_probe_complete', reused.get('error')
      assert reused['reused_strong_suite'] == old_suite and not reused['fresh_precision_build_requested']
      assert reused['monitor_scope'] == 'historical_strong_probe_no_new_inference'
      assert prior_path.read_bytes() == observed
      assert recheck(2, '0' * 64)['state'] == 'failed'
      for n, field in enumerate(('status', 'guard', 'readback', 'runtime', 'timing', 'cold'), 3):
        changed = json.loads(observed)
        if field == 'status':
          changed['state'] = 'failed'
        elif field == 'guard':
          changed['monitors']['precision_probe']['minimum_available_bytes'] = supervisor.RUNTIME_FLOOR - 1
        elif field == 'readback':
          for proof in (changed['candidate_parity'], changed['precision_probe']['parity']):
            proof['strong_diagnostics']['cases']['zeros']['device_input_readback_verified'] = False
        elif field == 'runtime':
          changed['precision_probe_runtime_admission']['actual_runtime']['cuda_runtime'] += 1
        elif field == 'timing':
          changed['candidate_parity']['synchronized_run_us']['random'] += 1
        else:
          changed['checkpoint_receipt_sha256'] = 'a' * 64
        prior_path.write_text(json.dumps(changed))
        denied = recheck(n)
        assert denied['state'] == 'failed' and not denied['gpu_parity_verified']
      prior_path.unlink()
      prior_path.symlink_to(path)
      assert recheck(9)['state'] == 'failed'

  # Exercise the batch path through the real supervisor and temporary-directory cleanup.
  row = {'index': 111, 'sha256': '4' * 64, 'op': 'MatMul',
         'inputs': [[10, [1, 2], False], [10, [2, 2], True]], 'outputs': [[10, [1, 2], False]]}
  sibling = dict(value['study'], candidate=row)
  monkeypatch.setattr(supervisor.study_cache, 'prepare', lambda *args: sibling)
  monkeypatch.setattr(supervisor.study_cache, 'read_inventory', lambda *args: ({'candidates': [row]}, {}))
  worker_calls = []
  success = False
  def paired_worker(child, check, sample, disk_ok, expected, mode, **options):
    worker_calls.append(mode)
    monitor = supervise(child, check, sample, disk_ok, expected, mode, **options)
    raw = json.loads(child[6].read_text())
    raw['study'] = sibling
    admission = supervisor.study_cache.runtime_compatibility(sibling['runtime'], sibling['runtime'])
    raw['result']['runtime_admission'] = admission
    supervisor.save_private_report(child[6].with_suffix('.runtime.json'), admission)
    if mode == 'warm':
      assert child[12:] == (True, False, True)
      receipt = json.loads((base / supervisor.PARITY_REPORT).read_text())['candidate_parity']
      receipt.update(scope='isolated_candidate_111_output_comparison', candidate_sha256=row['sha256'])
      if success:
        receipt.update(failed_cases=[], numerical_comparison_passed=True, gpu_parity_verified=True)
        receipt['cases']['zeros'].update(passed=True, max_abs_errors=dict.fromkeys(('cpu_vs_oracle','gpu_vs_oracle','gpu_vs_cpu'), 0.0))
      raw['result']['parity'] = receipt
    else:
      assert len(child) == 12
    supervisor.save_private_report(child[6], raw)
    return monitor
  monkeypatch.setattr(supervisor, 'supervise', paired_worker)
  out = supervisor.run_pair(lambda: True, root, data, 'input-test', parity.INVENTORY_SHA, 111,
                            suite=('a' * 24, value['install']), **kwargs)
  assert worker_calls == ['cold', 'warm']
  assert out['state'] == 'failed' and out['phase'] == 'parity_comparison'
  assert out['candidate_parity']['failed_cases'] == ['zeros']
  assert not out['gpu_parity_verified'] and not list(base.glob('pair-*'))
  assert (base / supervisor.COLD_CHECKPOINT / supervisor.CHECKPOINT_META).read_bytes() == checkpoint_bytes
  assert (base / supervisor.COLD_CHECKPOINT / supervisor.study_cache.NAME).read_bytes() == seed_bytes
  success = True
  def run_pair(n, proof=None):
    return supervisor.run_pair(lambda: True, root, data, 'input-test', parity.INVENTORY_SHA, 111,
        suite=(f'{n:024x}', value['install']), strong_pin='e'*64, progress=([114], [114]),
        prior_pair=proof, expected_runtime=sibling['runtime'], **kwargs)
  valid = run_pair(30)
  assert valid['state'] == 'candidate_parity_complete', valid.get('error')
  token = supervisor.pair_pin(f'{30:024x}', valid)
  again = run_pair(31, token)
  assert again['state'] == 'candidate_parity_complete', again.get('error')
  assert again['monitor_scope'] == 'historical_pair_no_new_inference'
  from openpilot.tools.jetson.manage import recorded_operator_suite
  projection = recorded_operator_suite(root)
  assert projection['passed_indices'] == projection['reused_indices'] == [114, 111]
  assert projection['last_max_abs_errors'] == {'gpu_vs_cpu': 0, 'gpu_vs_oracle': 0, 'cpu_vs_oracle': 0}
  assert projection['matches_installation'] and not projection['full_model_equivalence_verified']
  valid['monitors']['warm']['guard_passed'] = False
  supervisor.save_private_report(base / f'suite-{30:024x}-111.json', valid)
  for n, proof in enumerate((token, supervisor.pair_pin(f'{30:024x}', valid)), 32):
    refused = run_pair(n, proof)
    assert refused['state'] == 'failed' and not refused['gpu_parity_verified']
  assert worker_calls == ['cold', 'warm'] * 2
  worker_calls.clear()
  with pytest.raises(RuntimeError, match='Installation changed'):
    supervisor.run_pair(lambda: True, root, data, 'input-test', parity.INVENTORY_SHA, 111,
                        suite=('b' * 24, {}), **kwargs)
  assert not worker_calls

  # Reproduce the old 111 entry exception and require a persisted, specific refusal.
  monkeypatch.setattr(supervisor.shutil, 'disk_usage', lambda path: SimpleNamespace(free=supervisor.DISK_MIN - 1))
  blocked = supervisor.run_pair(lambda: True, root, data, 'input-test', parity.INVENTORY_SHA, 111,
                                suite=('c' * 24, value['install']), **kwargs)
  assert blocked['state'] == 'failed' and blocked['failure_code'] == 'blocked_disk_reserve'
  assert blocked['phase'] == 'entry_reserve' and not blocked['gpu_parity_verified']
  assert json.loads((base / ('suite-' + 'c' * 24 + '-111.json')).read_text()) == blocked
  assert not worker_calls


def test_reviewed_predecessor_checkpoint_reuses_original_receipt_and_seed(cold_checkpoint, monkeypatch):
  value = cold_checkpoint
  import hashlib
  import json
  target = value['base'] / supervisor.COLD_CHECKPOINT
  receipt_path = target / supervisor.CHECKPOINT_META
  receipt = json.loads(receipt_path.read_text())
  receipt['installation']['source_commit'] = supervisor.CHECKPOINT_PREDECESSOR
  raw = json.dumps(receipt, sort_keys=True, separators=(',', ':')).encode()
  receipt_path.write_bytes(raw)
  digest = hashlib.sha256(raw).hexdigest()
  current = dict(value['install'], source_commit='e' * 40)
  out = load_checkpoint(value, installation=current, receipt_sha=digest)
  assert out['installation']['source_commit'] == supervisor.CHECKPOINT_PREDECESSOR
  assert receipt_path.read_bytes() == raw
  assert (value['base'] / 'scratch.cache').read_bytes() == value['payload']
  assert not supervisor.checkpoint_installation_compatible(receipt['installation'],
      dict(current, config_sha256='f' * 64))
  assert not supervisor.checkpoint_installation_compatible(receipt['installation'],
      dict(current, kernel_release='changed'))
  assert not supervisor.checkpoint_installation_compatible(
      dict(receipt['installation'], source_commit='d' * 40), current)


def test_board_fingerprint_is_local_and_rejects_unavailable_or_invalid(tmp_path, monkeypatch):
  serial = tmp_path / 'serial-number'
  assert supervisor.board_fingerprint(serial) is None
  serial.write_bytes(b'000000000000\x00')
  assert supervisor.board_fingerprint(serial) is None
  serial.write_bytes(b'test-board-123456\x00')
  fingerprint = supervisor.board_fingerprint(serial)
  assert supervisor.study_cache.valid_sha(fingerprint) and 'test-board' not in fingerprint
  monkeypatch.setattr(supervisor, 'board_fingerprint', lambda: fingerprint)
  assert supervisor.checkpoint_board_status({'board_fingerprint_sha256': fingerprint}) == 'matched'
  assert supervisor.checkpoint_board_status({}) == 'legacy_unrecorded'
  assert supervisor.checkpoint_board_status({'board_fingerprint_sha256': None}) == 'unavailable_at_cold'
  with pytest.raises(ValueError, match='board fingerprint mismatch'):
    supervisor.checkpoint_board_status({'board_fingerprint_sha256': 'f' * 64})
  monkeypatch.setattr(supervisor, 'board_fingerprint', lambda: None)
  with pytest.raises(ValueError, match='board fingerprint mismatch'):
    supervisor.checkpoint_board_status({'board_fingerprint_sha256': fingerprint})


def test_cross_boot_memory_requires_independent_saved_and_live_totals():
  total, current = 7990009856, 7989985280
  receipt = {'installation': {'source_commit': supervisor.CHECKPOINT_PREDECESSOR},
             'study': {'runtime': {'device_memory_bytes': total}},
             'host_memory': {'before': {'MemTotal_bytes': total},
                             'after_worker_exit': {'MemTotal_bytes': total}}}
  assert supervisor.checkpoint_reboot_memtotal(receipt, 'legacy_unrecorded') == total
  assert supervisor.checkpoint_reboot_memtotal(receipt, 'matched') == total
  assert supervisor.checkpoint_reboot_memtotal(receipt, 'unavailable_at_cold') is None
  assert supervisor.checkpoint_reboot_memtotal(
      dict(receipt, installation={'source_commit': 'a' * 40}), 'legacy_unrecorded') is None
  assert supervisor.checkpoint_reboot_memtotal(
      dict(receipt, host_memory={'before': {'MemTotal_bytes': total}}), 'matched') is None
  sample = {'MemTotal_bytes': current}
  recovery = {'first_sample': sample, 'last_sample': sample}
  assert supervisor.supervisor_reboot_totals(total, sample, recovery) == (total, current)
  with pytest.raises(ValueError, match='Inconsistent supervisor'):
    supervisor.supervisor_reboot_totals(total, sample, dict(recovery, last_sample={'MemTotal_bytes': total}))
  assert supervisor.supervisor_reboot_totals(None, sample, {}) is None


def test_reviewed_checkpoint_from_second_predecessor_is_admitted(cold_checkpoint):
  saved = dict(cold_checkpoint['install'], source_commit='ae529666135676f84e5d6f060516acbd864aaf29')
  assert supervisor.checkpoint_installation_compatible(saved, cold_checkpoint['install'])


def test_parity_requires_pinned_warm_resume_before_guard(tmp_path):
  guard = lambda: pytest.fail('no hardware guard or worker should run')
  with pytest.raises(ValueError, match='warm-only resume'):
    supervisor.run_pair(guard, tmp_path, tmp_path, 'input-test', 'c' * 64, 114,
                        confirm_disconnected=True, verify_parity=True)
  with pytest.raises(ValueError, match='reviewed candidate 114'):
    supervisor.run_pair(guard, tmp_path, tmp_path, 'input-test', 'c' * 64, 114,
                        confirm_disconnected=True, verify_parity=True, resume_cold='d' * 64)


def test_precision_probe_requires_explicit_parity(tmp_path):
  guard = lambda: pytest.fail('no hardware guard or worker should run')
  with pytest.raises(ValueError, match='explicit private parity'):
    supervisor.run_pair(guard, tmp_path, tmp_path, 'input-test', 'c' * 64, 114,
                        confirm_disconnected=True, resume_cold='d' * 64, precision_probe=True)


@pytest.mark.parametrize('fail_at', [114, 111, 724, None])
def test_suite_uses_strong_first_and_stops_at_first_failure(tmp_path, monkeypatch, fail_at):
  from openpilot.tools.jetson import nexo_n16_candidate_gpu_equivalence as parity
  from openpilot.tools.jetson import nexo_n16_candidate_strong_precision as strong
  from openpilot.tools.jetson.nexo_n16_candidate_transfer import REVIEWED_INDICES, REVIEWED_PIN
  root = tmp_path / 'runtime'
  (root / 'current').mkdir(parents=True)
  (root / 'current/SOURCE_COMMIT').write_text('a' * 40)
  (root / 'updates').mkdir()
  (root / 'updates/nexo-ncm.json').write_text('{}')
  calls = []
  receipt = 'c' * 64
  def fake_pair(guard, root, data, folder, pin, index, **kw):
    calls.append((index, kw['suite']))
    assert pin == REVIEWED_PIN and kw['confirm_disconnected'] is True
    assert kw['resume_cold'] == (receipt if index == 114 else None)
    assert kw['precision_probe'] == (strong.MODE if index == 114 else False)
    if index == fail_at:
      return {'state': 'failed', 'private_report': 'report', 'phase': 'final_guard'}
    evidence = {'cases': {}, 'device_input_readback_verified': True, 'synchronized_run_us': {}}
    return {'state': 'candidate_precision_probe_complete' if index == 114 else 'candidate_parity_complete',
            'private_report': 'report', 'phase': 'complete', 'candidate_index': index, 'gpu_parity_verified': True,
            'inventory_sha256': pin, 'vehicle_control_enabled': False, 'production_activation_allowed': False,
            'study': {'candidate': {'index': index}}, 'candidate_parity': evidence, 'precision_probe_completed': True,
            'precision_probe_runtime_admission': {'actual_runtime': {}},
            'precision_profile': strong.PROFILE_ID, 'checkpoint_receipt_sha256': receipt,
            'precision_probe': {'parity': evidence}, 'cold': {'output_seed': {}}}
  monkeypatch.setattr(supervisor, 'run_pair', fake_pair)
  monkeypatch.setattr(parity, 'validate_receipt', lambda *a, **k: True)
  monkeypatch.setattr(strong, 'validate_probe_record', lambda *a: None)
  def run(confirmed):
    return supervisor.run_reviewed_suite(lambda: True, root, tmp_path, 'input-test', receipt,
                                         confirm_disconnected=confirmed)
  with pytest.raises(ValueError, match='Disconnected'):
    run(False)
  for bad in ('', '114:'+'a'*24+':'+'b'*64, '111:../x:'+'e'*64):
    with pytest.raises(ValueError, match='contiguous'):
      supervisor.run_reviewed_suite(lambda: True, root, tmp_path, 'input-test', receipt,
          confirm_disconnected=True, resume_strong=('b'*24,'c'*64), resume_passed=bad)
  assert not calls
  out = run(True)
  order = [114] + [i for i in REVIEWED_INDICES if i != 114]
  count = order.index(fail_at) if fail_at else 12
  assert [i for i, _ in calls] == order[:count+1]
  assert all(key == calls[0][1] for _, key in calls)
  assert out['passed_indices'] == order[:count]
  assert ('strong_evidence_sha256' in out) == (fail_at != 114)
  if fail_at != 114:
    assert supervisor.study_cache.valid_sha(out['strong_evidence_sha256'])
  assert (out['state'] == 'isolated_operator_suite_complete') == (fail_at is None)
  assert not out['production_activation_allowed'] and not out['full_model_equivalence_verified']


def test_entry_natural_recovery_resets_streak_and_keeps_warm_gate(fake_monitor):
  start = supervisor.START_MIN
  sequence = iter([start - 1, start, start, start - 1, start, start + (70 << 20), start])
  recovery = supervisor.wait_for_headroom(lambda: True, lambda: True, lambda: True,
      read=lambda: memory_sample(next(sequence)), **fake_monitor)
  assert recovery['status'] == 'entry_headroom_observed'
  assert recovery['samples'] == 7 and recovery['last_delta_bytes'] is None
  assert recovery['longest_stable_samples'] == 3
  with pytest.raises(ValueError, match='baseline'):
    supervisor.wait_for_warm_headroom(lambda: True, lambda: True, lambda: True, None)


@pytest.mark.parametrize('reason', ['disk_reserve', 'memory_runtime_floor', 'memory_start_reserve',
                                    'offroad_guard', 'installation_changed', 'memory_sample_invalid'])
def test_entry_failure_reports_both_reserves_and_stops(monkeypatch, tmp_path, fake_monitor, reason):
  from types import SimpleNamespace
  free = supervisor.DISK_MIN - int(reason == 'disk_reserve')
  ram = supervisor.RUNTIME_FLOOR - 1 if reason == 'memory_runtime_floor' else supervisor.START_MIN - 1
  monkeypatch.setattr(supervisor, 'available', lambda: ram)
  monkeypatch.setattr(supervisor.shutil, 'disk_usage', lambda path: SimpleNamespace(free=free))
  monkeypatch.setattr(supervisor, 'snapshot', lambda: {} if reason == 'memory_sample_invalid' else memory_sample(ram))
  poll = supervisor.wait_for_headroom
  monkeypatch.setattr(supervisor, 'wait_for_headroom', lambda *a, **k: poll(*a, **k, **fake_monitor))
  result = {}
  with pytest.raises(RuntimeError, match='MemAvailable=.*disk_free='):
    supervisor.entry_reserve(tmp_path, result, lambda: reason != 'offroad_guard',
                             lambda: reason != 'installation_changed', wait=True)
  assert result['failure_code'] == 'blocked_' + reason
  assert result['entry_reserve']['initial_available_bytes'] == ram
  assert result['entry_reserve']['disk_free_bytes'] == free
  assert fake_monitor['clock']() == (supervisor.MAX_WAIT_S if reason == 'memory_start_reserve' else 0)


@pytest.mark.parametrize('mask', [0, 0o002, 0o022, 0o077])
def test_private_report_roundtrip_under_ssh_umasks(tmp_path, mask):
  import stat
  from openpilot.tools.jetson.nexo_n16_diagnostics import save_json
  previous = tmp_path / 'legacy.json'
  report = tmp_path / 'new.json'
  original = os.umask(mask)
  try:
    save_json(previous, {'state': 'old'})
    supervisor.save_private_report(report, {'state': 'new'})
  finally:
    os.umask(original)
  assert stat.S_IMODE(report.stat().st_mode) == 0o600
  assert supervisor.read_private_report(report) == {'state': 'new'}
  mode = stat.S_IMODE(previous.stat().st_mode)
  assert mode == (0o666 & ~mask)
  if mode & 0o022:
    with pytest.raises(ValueError, match=f'group_or_other_writable mode={mode:04o}'):
      supervisor.read_private_report(previous)
  else:
    assert supervisor.read_private_report(previous) == {'state': 'old'}
  assert stat.S_IMODE(previous.stat().st_mode) == mode


@pytest.mark.parametrize('reason', ['links', 'not_regular', 'size', 'owner_mismatch', 'different_device'])
def test_report_diagnoses_unsafe_metadata(tmp_path, reason):
  path = tmp_path / 'report'
  path.write_bytes(b'{}')
  path.chmod(0o600)
  if reason == 'links':
    os.link(path, tmp_path / 'second')
  elif reason == 'not_regular':
    path.unlink()
    os.mkfifo(path)
  elif reason == 'size':
    path.write_bytes(b' ' * (supervisor.REPORT_LIMIT + 1))
  with pytest.raises(ValueError, match=reason):
    if reason in ('owner_mismatch', 'different_device'):
      st = list(path.stat())
      st[4 if reason == 'owner_mismatch' else 2] += 1
      supervisor.check_report_stat(os.stat_result(st), tmp_path.stat().st_dev)
    else:
      supervisor.read_private_report(path)


def test_private_report_interruption_preserves_old_file_and_does_not_follow_links(tmp_path, monkeypatch):
  path = tmp_path / 'evidence'
  supervisor.save_private_report(path, {'original': True})
  link = tmp_path / 'alias'
  link.symlink_to(path)
  with pytest.raises(ValueError, match='not_regular'):
    supervisor.read_private_report(link)
  with pytest.raises(ValueError, match='symlinked'):
    supervisor.save_private_report(link, {'bad': True})
  def interrupt(*args):
    raise OSError('test interruption')
  monkeypatch.setattr(supervisor.os, 'replace', interrupt)
  with pytest.raises(OSError, match='test interruption'):
    supervisor.save_private_report(path, {'bad': True})
  assert supervisor.read_private_report(path) == {'original': True}
  assert not list(tmp_path.glob('.n16-report-*'))
