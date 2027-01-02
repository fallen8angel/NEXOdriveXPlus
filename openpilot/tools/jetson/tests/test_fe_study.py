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


@pytest.mark.parametrize('fault', [None, 'commit', 'build.py', 'onnx_patch.py', 'engine.py'])
def test_runtime_checks_builder_without_loading_trial(tmp_path, monkeypatch, fault):
  from openpilot.tools.jetson import carrot_external_stage as staging, nexo_n16_upstream_audit as audit
  release = tmp_path/'releases/test'
  release.mkdir(parents=True)
  marker = dict(carrot_commit='other' if fault == 'commit' else audit.PINNED_CARROT_COMMIT,
                model=dict(sha256=study.MODEL_SHA), runtime=dict(l4t='36.4.7', tensorrt='10.3.0'))
  manifest = release/'NEXO_RUNTIME.json'
  manifest.write_text(json.dumps(marker))
  for name, blob in audit.BLOBS.items():
    path = release/audit.VENDOR/name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'changed' if path.name == fault else blob.encode())
  reads = []
  read = study._runtime_bytes
  def counted(path):
    reads.append(path)
    return read(path)
  monkeypatch.setitem(sys.modules, 'openpilot.tools.jetson.nexo_n16_trt_trial', None)
  monkeypatch.setattr(staging, 'protected_data', lambda _: None)
  monkeypatch.setattr(study, '_runtime_bytes', counted)
  monkeypatch.setattr(audit, 'blob_id', bytes.decode)
  with pytest.raises(study.Blocked if fault else ValueError) as error:
    study.check_runtime(tmp_path, release, {})
  if fault:
    assert str(error.value) == 'JETLINK_CONTRACT'
  else:
    # The FE-only checks still follow the builder pins, starting with queues.py.
    assert reads[-1] == release/audit.VENDOR/'queues.py'
    assert reads[1:-1] == [release/audit.VENDOR/name for name in audit.BLOBS]
  assert reads.count(manifest) == 1


@pytest.mark.parametrize('case', ['valid', 'maximum', 'oversized', 'symlink', 'changed', 'truncated'])
def test_runtime_reads_only_file_size_and_eof_probe(tmp_path, monkeypatch, case):
  from openpilot.tools.jetson.nexo_n16_upstream_audit import MAX_BYTES
  path = tmp_path/'NEXO_RUNTIME.json'
  size = dict(maximum=MAX_BYTES, oversized=MAX_BYTES + 1).get(case, 127)
  data = b'{}' + b' ' * (size - 2)
  path.write_bytes(data)
  if case == 'symlink':
    path.rename(tmp_path/'target')
    path.symlink_to(tmp_path/'target')
  prefix = study._prefix
  def read(path, requested, before):
    assert requested == before.st_size + 1
    assert case != 'oversized'
    content = prefix(path, requested, before)
    if case == 'changed':
      path.rename(tmp_path/'old')
      path.write_bytes(content)
    return content[:-1] if case == 'truncated' else content
  monkeypatch.setattr(study, '_prefix', read)
  if case in ('valid', 'maximum'):
    assert study._runtime_bytes(path) == data
  else:
    with pytest.raises(ValueError):
      study._runtime_bytes(path)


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
  mark = dict(rss_before_kib=261120, rss_after_kib=155000, available_before_kib=3300000, available_after_kib=3400000)
  verified = dict(evidence(), reference_outputs_sha256='a'*64, candidate_outputs_sha256='a'*64)
  verified['replay_sha256'] = study.fe_gelu.paced_binding(verified['reference'], verified['reference_outputs_sha256'], 'f'*64)
  row = dict(full_model=True, arithmetic_rewrite=False, reference_status='original_cpu_replay_compared',
             validated_outputs={'outputs': dict(shape=[1, 2576], dtype='float16', finite=True)},
             name=study.fe_gelu.TRIAL, parser_heap=mark, strict_fp32=True, fp16_flag=False, optimization_level=1,
             build_memory=dict(samples=2, host_memavailable_min_bytes=3 << 30,
                               builder_before_create_bytes=3 << 30, parser_before_parse_bytes=3 << 30,
                               parser_before_release_bytes=3 << 30, plan_before_hash_bytes=3 << 30,
                               plan_before_write_bytes=3 << 30, plan_after_write_bytes=3 << 30),
             load_memory=dict(samples=2, host_memavailable_min_bytes=3 << 30),
             load_checkpoints=dict(plan=3 << 30, deserialized=3 << 30, context=3 << 30),
             inference_checkpoints=dict(warm_entry=3 << 30, warm=2 << 30, benchmark=3 << 30, replay=3 << 30),
             memory_before=dict(MemAvailable_bytes=4 << 30), memory_after_build=dict(MemAvailable_bytes=3 << 30),
             memory_after=dict(MemAvailable_bytes=4 << 30),
             state='fe_replay_passed', sha256=study.fe_gelu.CANDIDATE, plan_sha256='f'*64, serialized_plan_sha256='f'*64,
             workspace_bytes=256<<20, parser_link_released=True, fe_bindings_verified=True, fe_warm_verified=True,
             preload_heap=mark.copy(), postload_available_bytes=2 << 30, cuda_graph_active=True, fe_device_inputs_verified=True,
             fe_benchmark_repeats=24, warmup_runs=3, measured_runs=20,
             gpu_replay=dict(verified, jetlink_frames=140, jetlink_resets=1), production_cache_published=False, vehicle_approved=False)
  cpu = {k: v for k, v in evidence().items() if k not in ('io_readbacks', 'cuda_graph_captured', 'raw_vs_replay', 'repeat_vs_replay',
                                                         'input_setup_ms', 'engine_sync_ms', 'readback_check_ms')}
  cpu.update(jetlink_frames=140, jetlink_resets=1)
  return dict(state='passed', model_sha256=cli.MODEL, trt_version='10.3.0', current_trial=study.fe_gelu.TRIAL,
              builder_available_bytes=[3 << 30] * 3,
              runtime_checkpoints=dict.fromkeys(('trt', 'jetlink', 'device', 'model', 'trial'), 3 << 30),
              device='Orin-sm87', l4t_release='# R36 (release), REVISION: 4.7, GCID: test',
              production_cache_published=False, driving_activation_performed=False, vehicle_inference_verified=False,
              trials=[row], cpu_replay=cpu, heap={name: dict(mark) for name in ('export', 'reference', 'cpu', 'handoff')})


@pytest.mark.parametrize('terminal', [False, True], ids=['worker', 'terminal'])
@pytest.mark.parametrize(('stage', 'changes'), [
  ('engine_sync_ms', dict(p95=19.)),
  ('engine_sync_ms', dict(maximum=45.)),
  ('input_setup_ms', dict(maximum=45.)),
  ('readback_check_ms', dict(maximum=45.)),
  ('backend_call_ms', dict(p95=0., maximum=0.)),
  ('engine_sync_ms', dict(p95=0., maximum=0.)),
])
def test_gpu_stages_must_fit_backend_call(terminal, stage, changes):
  # The same 148 backend calls have p95 18 ms and max 43 ms. A longer
  # outer call cannot cover impossible inner timings or a stalled clock.
  data = proof()
  if terminal:
    reply = study.verdict(data)
    cli.validate_replay(reply)
    reply['gpu_' + stage].update(changes)
    with pytest.raises(cli.Stop):
      cli.validate_replay(reply)
  else:
    data['trials'][0]['gpu_replay'][stage].update(changes)
    result = study.verdict(data)
    assert result['gpu_bit_exact'] and not result['synthetic_passed'] and result['reason'] == 'GPU_TIMING'


@pytest.mark.parametrize('key', ['run_id', 'machine', 'interface_sha256', 'inputs_sha256', 'intra_op_threads'])
def test_matching_outputs_with_unrelated_cpu_history_are_rejected(key):
  result = proof()
  gpu = result['trials'][0]['gpu_replay']
  gpu['reference'][key] = dict(run_id='7'*32, machine='x86_64', interface_sha256='1'*64,
                               inputs_sha256='8'*64, intra_op_threads=True)[key]
  gpu['inputs_sha256'] = gpu['reference']['inputs_sha256']
  report = study.verdict(result)
  assert report['same_outputs'] and not report['same_inputs'] and not report['synthetic_passed']
  assert not report['gpu_bit_exact'] and 'output_sha256' not in report


@pytest.mark.parametrize('fault', ['x86', 'unknown_cpu', 'same_record', 'mode', 'missing_mode', 'numeric', 'fallback'])
def test_verdict_keeps_cpu_and_consistent_gpu_paths_separate(fault):
  result = proof()
  row = result['trials'][0]
  if fault == 'x86':
    result['cpu_replay']['machine'] = 'x86_64'
  elif fault == 'unknown_cpu':
    del result['cpu_replay']['machine']
  elif fault == 'same_record':
    result['cpu_replay'] = dict(row['gpu_replay'])
  elif fault == 'mode':
    row['cuda_graph_active'] = False
  elif fault == 'missing_mode':
    del row['cuda_graph_active']
  elif fault == 'numeric':
    row['cuda_graph_active'] = 1
  else:
    row['cuda_graph_active'] = row['gpu_replay']['cuda_graph_captured'] = False
  report = study.verdict(result)
  assert report['gpu_bit_exact'] is (fault == 'fallback')
  assert report['synthetic_passed'] is (fault == 'fallback')


@pytest.mark.parametrize('remaining', [None, (2 << 30) - 1024, True, 2.0 * (1 << 30), (16 << 30) + 1024])
def test_verdict_rejects_missed_or_low_postload_sample(remaining):
  result = proof()
  row = result['trials'][0]
  if remaining is None:
    del row['postload_available_bytes']
  else:
    row['postload_available_bytes'] = remaining
  report = study.verdict(result)
  assert not report['gpu_bit_exact'] and not report['synthetic_passed']
  assert not report['memory_profile_verified'] and report['reason'] == 'RAM_FLOOR'


@pytest.mark.parametrize('flag', [None, False, 1])
@pytest.mark.parametrize('key', ['fe_bindings_verified', 'fe_warm_verified', 'fe_device_inputs_verified'])
def test_verdict_requires_verified_fe_bindings(flag, key):
  result = proof()
  row = result['trials'][0]
  if flag is None:
    del row[key]
  else:
    row[key] = flag
  report = study.verdict(result)
  assert not report['gpu_bit_exact'] and not report['synthetic_passed']


@pytest.mark.parametrize('key,value', [
  ('fe_benchmark_repeats', None), ('fe_benchmark_repeats', 23), ('fe_benchmark_repeats', 24.),
  ('warmup_runs', 2), ('measured_runs', 19),
])
def test_verdict_requires_complete_fe_benchmark(key, value):
  result = proof()
  result['trials'][0][key] = value
  report = study.verdict(result)
  assert not report['gpu_bit_exact'] and not report['synthetic_passed']


@pytest.mark.parametrize('fault', ['worker_error', 'trial_error', 'failed_phase', 'build_failure',
                                  'worker_failed', 'trial_failed', 'loading_failed', 'ambiguous_replay', 'missing_state'])
def test_success_cannot_coexist_with_failure_evidence(fault):
  result = proof()
  row = result['trials'][0]
  if fault == 'worker_failed':
    result['state'] = 'failed'
  elif fault == 'trial_failed':
    row.update(state='failed', failed_phase='fe_replay')
  elif fault in ('loading_failed', 'ambiguous_replay'):
    result['state'] = 'failed'
    row.update(state='failed', failed_phase='loading' if fault == 'loading_failed' else 'fe_replay')
  elif fault == 'missing_state':
    row.pop('state')
  elif fault == 'worker_error':
    result['error'] = 'private/path'
  elif fault == 'trial_error':
    row['error'] = 'private/path'
  elif fault == 'failed_phase':
    row['failed_phase'] = 'loading'
  else:
    row['failure_diagnosis'] = dict(category='memory_allocation_failed', text='private/path')
  report = study.verdict(result)
  assert not report['synthetic_passed'] and not report['gpu_bit_exact']
  assert 'output_sha256' not in report and 'private/path' not in str(report)


def test_failed_long_replay_preserves_only_the_completed_short_comparison():
  result = proof()
  result['state'] = 'failed'
  row = result['trials'][0]
  row.update(state='failed', failed_phase='fe_paced', paced={'late': 1})
  row['inference_checkpoints']['paced'] = 3 << 30
  report = study.verdict(result, paced=True)
  assert report['gpu_bit_exact'] and not report['synthetic_passed'] and report['reason'] == 'GPU_9001'
  row['gpu_replay']['candidate_call_ms'].update(maximum=50., at_least_50_ms=1)
  assert not study.verdict(result, paced=True)['gpu_bit_exact']


@pytest.mark.parametrize('elapsed_ns,setup_ns', [
  (510_000_000_000, 0), (509_950_000_001, 0), (509_950_000_000, 1), (509_950_000_000, 0),
])
def test_paced_watchdog_charges_all_slots_including_setup(monkeypatch, elapsed_ns, setup_ns):
  from openpilot.tools.jetson import engine_experiments
  now = 10**12 + elapsed_ns
  monkeypatch.setattr(engine_experiments, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  result = proof()
  row = result['trials'][0]
  row.update(state='fe_paced', fe_deadline_ns=10**12 + 960_000_000_000)
  if elapsed_ns + setup_ns == 509_950_000_000:
    clock = engine_experiments._fe_paced_clock(row)
    assert clock() == now and row['paced_remaining_ns'] == 450_050_000_000
    now += 450_000_000_000
    assert clock() == now  # Do not reserve a second 9,001-frame run.
    return
  with pytest.raises(TimeoutError, match='watchdog'):
    clock = engine_experiments._fe_paced_clock(row)
    assert setup_ns  # No session setup if already too late.
    now += setup_ns
    clock()
  row.update(failed_phase=row['state'], state='failed')
  result['state'] = 'failed'
  answer = study.verdict(result, paced=True)
  assert answer['reason'] == 'GPU_9001_BUDGET' and not answer['synthetic_passed']
  assert answer['paced_remaining_ns'] == 960_000_000_000 - elapsed_ns - setup_ns
  assert 'paced' not in answer and 'paced' not in answer['inference_checkpoints_mib']
  row['cleanup_error'] = 'private/path'
  assert study.verdict(result, paced=True)['reason'] == 'ENGINE_CLEANUP'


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


@pytest.mark.parametrize('fault', ['larger', 'oversized', 'symlink', 'same_size', 'replaced'])
def test_changed_config_cannot_consume_prelaunch_reserve(runtime, monkeypatch, fault):
  from openpilot.tools.jetson.nexo_n16_upstream_audit import MAX_BYTES
  config = runtime/'updates/nexo-ncm.json'
  if fault == 'symlink':
    config.rename(runtime/'moved')
    config.symlink_to(runtime/'moved')
  elif fault == 'same_size':
    config.write_bytes(b'[]')
  elif fault == 'replaced':
    prefix = study._prefix
    def replace(*args):
      data = prefix(*args)
      config.rename(runtime/'old')
      config.write_bytes(data)
      return data
    monkeypatch.setattr(study, '_prefix', replace)
  else:
    with config.open('r+b') as source:
      source.truncate(MAX_BYTES + 1 if fault == 'oversized' else MAX_BYTES)
    monkeypatch.setattr(study, '_prefix', lambda *_: pytest.fail('allocated a changed configuration'))
  assert not study.still_current(runtime, runtime/'releases/one', b'{}')
  if fault in ('oversized', 'symlink'):
    with pytest.raises(study.Blocked, match='INSTALL_OR_LINK'):
      study.study(runtime, True, {})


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
  for n, stable in ((0, 0), (1, 1), (3, 2), (2, 3), (True, True), (-1, -1), (4, 4), (3, None)):
    with pytest.raises(cli.Stop, match='연속'):
      cli.summarize(dict(valid, memory_samples=n, stable_samples=stable), False)
  with pytest.raises(cli.Stop, match='연속'):
    cli.summarize(valid, False, wait_memory=True)
  cli.summarize(dict(valid, memory_samples=7, stable_samples=3), False, wait_memory=True)
  for altered in (dict(model_verified=None), dict(production_cache_published=True), dict(reason='path/secret')):
    with pytest.raises(cli.Stop):
      cli.summarize({**valid, **altered}, False)
  with pytest.raises(cli.Stop):
    cli.summarize(valid, True)
  assert 'secret' not in capsys.readouterr().out


def test_entry_failure_replaces_earlier_sidecar_measurement(tmp_path, monkeypatch, capsys):
  events = []
  def environment(*_):
    return supervisor, tmp_path, b'{}', tmp_path, ['onnxruntime']
  monkeypatch.setattr(study, '_environment', environment)
  monkeypatch.setattr(study, 'reverse', lambda *_: events.append('offroad') or 22)
  monkeypatch.setattr(study, 'verify_ort', lambda *_: events.append('ort') or True)
  monkeypatch.setattr(study.fe_gelu, 'release_unused', lambda: events.append('trim') or {})
  monkeypatch.setattr(supervisor, 'available', lambda: 7100 << 20)
  monkeypatch.setattr(study, 'still_current', lambda *_: True)
  monkeypatch.setattr(study, 'shutil', SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=supervisor.DISK_MIN)))
  monkeypatch.setattr(study, 'os', SimpleNamespace(listdir=lambda _: ['1'], getpid=os.getpid, **{k: getattr(os, k) for k in
                      ('path', 'fstat', 'open', 'O_NOFOLLOW', 'O_NONBLOCK', 'O_CREAT')}))
  monkeypatch.setattr(study, 'sys', SimpleNamespace(modules={}))
  monkeypatch.setattr(study, 'multiprocessing', SimpleNamespace(get_context=lambda _: SimpleNamespace(Process=lambda **_: SimpleNamespace(pid=None))))
  monkeypatch.setattr('openpilot.tools.jetson.engine_experiments._host_memory',
                      lambda: dict(MemTotal_bytes=8 << 30, MemAvailable_bytes=(6536 << 20) - 4096))
  study.main(True)
  report = json.loads(capsys.readouterr().out)
  assert report['reason'] == 'RAM_RESERVE' and report['synthetic_passed'] is False
  assert report['ram_mib'] == 6535 and report['entry_ram_kib'] == (6536 << 10) - 4
  assert report['entry_ram_stage'] == 'sample_1'
  assert events == ['offroad', 'ort', 'trim', 'offroad', 'offroad']


@pytest.mark.parametrize('fault', ['none', 'first', 'middle', 'last', 'pre_fork_low', 'malformed', 'stale', 'disk', 'lost', 'deadline', 'slow_final', 'units',
                                   'pre_fork_units', 'pre_fork_duplicate', 'running_units', 'running_duplicate',
                                   'middle_total', 'pre_fork_total', 'running_total', 'stalled', 'early', 'short_second', 'backwards'])
def test_fe_entry_requires_fresh_consecutive_headroom(tmp_path, monkeypatch, fault):
  # The existing supervisor accepts >=2 GiB after fork. A transient dip
  # during admission must instead stop the trial before the worker starts.
  now, samples, starts = [0], [], []
  def read():
    i = len(samples)
    value = supervisor.START_MIN
    if (fault, i) in (('first', 0), ('middle', 1), ('last', 2), ('pre_fork_low', 3)):
      value -= 1024
    if fault == 'none' and i == 3:
      value += 1031 << 10
    if fault == 'malformed' and i == 1:
      value = True
    samples.append((now[0], value))
    if fault == 'slow_final' and i == 3:
      now[0] += 2.
    # Each sample is valid in isolation, but the device capacity must not
    # change within a single supervised experiment.
    changed = i == {'middle_total': 1, 'pre_fork_total': 3, 'running_total': 4}.get(fault)
    return dict(MemTotal_bytes=(7 if changed else 8) << 30, MemAvailable_bytes=value)

  def advance(seconds):
    intervals = {'stalled': (0, 0), 'early': (.1, .3), 'short_second': (.3, .1), 'backwards': (.3, -.1)}
    if fault in intervals:
      now[0] += intervals[fault][len(samples)-1]
    else:
      now[0] += {'stale': 2, 'deadline': 960}.get(fault, seconds)

  def child(*, target, args):
    def start():
      starts.append(len(samples))
      proc.pid = 42
      (args[2]/'result.json').write_text(json.dumps(proof()))
    proc = SimpleNamespace(pid=None, start=start, is_alive=lambda: False, join=lambda **_: None, exitcode=0)
    return proc

  monkeypatch.setattr(study, 'os', SimpleNamespace(listdir=lambda _: ['1'], getpid=os.getpid))
  monkeypatch.setattr(study, 'sys', SimpleNamespace(modules={}))
  monkeypatch.setattr(study, 'time', SimpleNamespace(monotonic=lambda: now[0], monotonic_ns=lambda: int(now[0]*1e9), sleep=advance))
  monkeypatch.setattr(study, 'reverse', lambda *args: 22)
  monkeypatch.setattr(study, 'still_current', lambda *_: fault != 'lost' or not samples)
  def usage(_):
    return SimpleNamespace(free=supervisor.DISK_MIN - int(fault == 'disk' and bool(samples)))
  monkeypatch.setattr(study, 'shutil', SimpleNamespace(disk_usage=usage))
  monkeypatch.setattr(study, 'check_runtime', lambda *_: None)
  monkeypatch.setattr(study, 'multiprocessing', SimpleNamespace(get_context=lambda _: SimpleNamespace(Process=child)))
  corrupt_read = 5 if fault.startswith('running_') else 4 if fault.startswith('pre_fork_') else 1
  if fault.endswith(('units', 'duplicate')):
    original = Path.read_text
    def bad_units(path):
      if str(path) == '/proc/meminfo':
        samples.append(now[0])
        data = 'MemTotal: 8388608 kB\nMemAvailable: 6815744 kB'
        if len(samples) == corrupt_read:
          if fault.endswith('duplicate'):
            return 'MemAvailable: 1024 kB\n' + data
          return data.removesuffix('kB') + 'bytes'
        return data
      return original(path)
    monkeypatch.setattr(Path, 'read_text', bad_units)
  else:
    monkeypatch.setattr('openpilot.tools.jetson.engine_experiments._host_memory', read)
  report = {'ram_mib': 7100}
  args = (tmp_path, tmp_path, b'{}', tmp_path, None, supervisor, report)
  if fault == 'none':
    result = study.supervise(*args)
    assert starts == [4] and result['synthetic_passed']
    assert result['stable_samples'] == result['memory_samples'] == 3
    assert result['entry_min_mib'] == 6656 and result['entry_available_bytes'] == [6656 << 20]*3
    assert result['watchdog_elapsed_ns'] == 400_000_000
    assert samples[:3] == [(i * .2, 6656 << 20) for i in range(3)]
    assert report == dict(entry_ram_stage='pre_fork', ram_mib=6657, entry_ram_kib=(6656 << 10) + 1031)
  else:
    reason = dict(stale='blocked_offroad_guard', disk='blocked_disk_reserve', lost='blocked_installation_changed',
                  slow_final='WATCHDOG_LOST', deadline='watchdog')
    with pytest.raises(TimeoutError if fault == 'deadline' else study.Blocked, match=reason.get(fault, 'RAM_RESERVE')):
      study.supervise(*args)
    assert starts == ([4] if corrupt_read == 5 else [])
    assert len(samples) == dict(slow_final=4, last=3, middle=2, middle_total=2, malformed=2,
                                short_second=2, backwards=2).get(fault, corrupt_read)
    if fault in ('first', 'middle', 'last', 'pre_fork_low', 'units', 'malformed', 'pre_fork_units', 'pre_fork_duplicate'):
      index = len(samples)
      assert report['entry_ram_stage'] == ('pre_fork' if index == 4 else f'sample_{index}')
      if fault in ('first', 'middle', 'last', 'pre_fork_low'):
        assert report['entry_ram_kib'] == (6656 << 10) - 1 and report['ram_mib'] == 6655
      else:
        assert 'ram_mib' not in report and 'entry_ram_kib' not in report
  assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('loss', ['before', 'after', 'none', 'timeout', 'cleanup_timeout', 'cleanup_near', 'teardown_reverse', 'cleanup_reverse',
                                  'history_budget', 'sidecar_low',
                                  'repeat_ok', 'repeat_edge', 'repeat_missing', 'repeat_reversed', 'repeat_origin', 'repeat_last', 'repeat_deadline',
                                  'repeat_future', 'validation_low', 'proof_low', 'cleanup_low', 'cleanup_edge', 'final_timeout'])
def test_one_shot_supervision_and_stage_cleanup(tmp_path, monkeypatch, loss):
  stage = []
  observed = []
  start = now = 3_000_000_000
  repeat = loss.startswith('repeat_')
  def current(*_):
    observed.append(True)
    return (repeat or loss in ('none', 'cleanup_timeout', 'cleanup_near', 'teardown_reverse', 'cleanup_reverse', 'history_budget', 'sidecar_low',
                                'validation_low', 'proof_low', 'cleanup_low', 'cleanup_edge', 'final_timeout')
            or (loss == 'after' and len(observed) <= supervisor.WARM_STABLE_SAMPLES + 1))
  def child(*, target, args):
    nonlocal now
    assert target is study.worker
    assert args[3] == ('continuous' if loss == 'history_budget' else repeat)
    assert args[5] == now + 960_000_000_000
    if loss == 'timeout':
      now = args[5]
    stage.append(args[2])
    return SimpleNamespace(pid=None)
  def monitor(proc, check, *_a, **_kw):
    nonlocal now
    assert _kw['timeout'] == 960
    if not check():
      raise study.Blocked('entry')
    proc.pid = 42
    record = {'continuous_budget_lost': True, 'state': 'failed'} if loss == 'history_budget' else proof()
    if repeat:
      assert check()  # First post-fork poll starts the independent Offroad lease.
      # A complete 9,001-slot report. Its clock starts after Jetlink setup at
      # 460 s. The final slot starts at 910 s, before the first cleanup call.
      row = record['trials'][0]
      row['inference_checkpoints']['paced'] = 3 << 30
      row['paced'] = dict(io_readbacks=9001, jetlink_frames=8513, jetlink_resets=61, physical_hud_verified=False,
                          vehicle_fallback_verified=False, replay_sha256=row['gpu_replay']['replay_sha256'], late=0,
                          max_slot_ns=12_000_000, max_gap_ns=50_000_000, max_work_ns=15_000_000,
                          outputs=dict(frames=9001, elements=9001*2576, different_values=0, max_abs_error=0., first_difference=None))
      row.update(fe_deadline_ns=start + 960 * 10**9 + int(loss == 'repeat_deadline'), paced_remaining_ns=500 * 10**9)
      marks = row['fe_stage_ns'] = {k: start + t * 10**9 for k, t in dict(build=300, load=449, warm=451, benchmark=452, replay=453,
                                                                     paced=460, cleanup=910, closed=912).items()}
      marks['paced'] += int(loss == 'repeat_origin')
      marks['cleanup'] += {'repeat_last': 0, 'repeat_edge': 1}.get(loss, 12_000_000)
      now = marks['closed']
      if loss == 'repeat_missing':
        del marks['paced']
      elif loss == 'repeat_reversed':
        marks['closed'] = marks['cleanup'] - 1
      elif loss == 'repeat_future':
        marks['closed'] += 1
    if loss == 'sidecar_low':
      mark = dict(proof()['heap']['export'], available_before_kib=(2 << 20) - 1)
      record = dict(heap={'export': mark}, state='failed')
    (stage[0]/'result.json').write_text(json.dumps(record))
    (stage[0]/'experiment.plan').write_bytes(b'private')
    return dict(guard_passed=True, minimum_available_bytes=3 << 30)
  monkeypatch.setattr(study, 'still_current', current)
  original = study.tempfile.TemporaryDirectory
  class Scratch(original):
    def cleanup(self):
      nonlocal now
      super().cleanup()
      now = {'cleanup_timeout': start + 960_000_000_000, 'cleanup_near': start + 959_999_999_999,
             'teardown_reverse': start - 1, 'cleanup_reverse': now - 1}.get(loss, now)
  def advance(seconds):
    nonlocal now
    now += round(seconds * 1e9)
  monkeypatch.setattr(study.tempfile, 'TemporaryDirectory', Scratch)
  monkeypatch.setattr(study, 'time', SimpleNamespace(monotonic=lambda: now / 1e9, monotonic_ns=lambda: now, sleep=advance))
  monkeypatch.setattr(study, 'reverse', lambda *args: 22)
  monkeypatch.setattr(study, 'check_runtime', lambda *_: None)
  monkeypatch.setattr(study, 'os', SimpleNamespace(listdir=lambda *_: ['1'], getpid=os.getpid))
  monkeypatch.setattr(study, 'sys', SimpleNamespace(modules={}))
  monkeypatch.setattr(study, 'multiprocessing', SimpleNamespace(get_context=lambda _: SimpleNamespace(Process=child)))
  after_worker = []
  def read_ram():
    nonlocal now
    available = supervisor.START_MIN
    if stage and not stage[0].exists():
      if loss in ('cleanup_low', 'cleanup_edge'):
        available = supervisor.RUNTIME_FLOOR - (1024 if loss == 'cleanup_low' else 0)
      elif loss == 'final_timeout':
        now += 960 * 10**9
    elif stage and (stage[0]/'result.json').exists():
      after_worker.append(True)
      if len(after_worker) == {'validation_low': 1, 'proof_low': 2}.get(loss):
        available = supervisor.RUNTIME_FLOOR - 1024
    return dict(MemTotal_bytes=8 << 30, MemAvailable_bytes=available)
  monkeypatch.setattr('openpilot.tools.jetson.engine_experiments._host_memory', read_ram)
  monkeypatch.setattr(study, 'shutil', SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=supervisor.DISK_MIN)))
  monkeypatch.setattr(supervisor, 'supervise', monitor)
  args = (tmp_path, tmp_path, b'{}', tmp_path, None, supervisor)
  if repeat:
    monkeypatch.setattr(study, '_GpuHistory', lambda: None)
    if loss in ('repeat_ok', 'repeat_edge'):
      report = study.supervise(*args, paced=True)
      assert report['synthetic_passed'] and report['watchdog_elapsed_ns'] == 912 * 10**9
    else:
      with pytest.raises(study.Blocked, match='PACED_WATCHDOG'):
        assert not study.supervise(*args, paced=True)['synthetic_passed']
  elif loss == 'history_budget':
    report = study.supervise(*args, paced='continuous', sidecar=True)
    assert not report['synthetic_passed'] and report['reason'] == 'GPU_9001_BUDGET'
  elif loss == 'sidecar_low':
    report = study.supervise(*args, sidecar=True)
    assert not report['synthetic_passed'] and report['reason'] == 'RAM_FLOOR'
    assert report['ort_sidecar_loaded'] is False
  elif loss in ('validation_low', 'proof_low', 'cleanup_low'):
    with pytest.raises(study.Blocked, match='RAM_FLOOR'):
      study.supervise(*args)
  elif loss == 'cleanup_edge':
    report = study.supervise(*args)
    assert report['synthetic_passed'] and report['min_ram_mib'] == 2048
  elif loss in ('none', 'cleanup_near'):
    report = study.supervise(*args)
    assert report['watchdog_elapsed_ns'] == (400_000_000 if loss == 'none' else 959_999_999_999)
    assert report['synthetic_passed'] and report['min_ram_mib'] == 3072
  elif loss in ('timeout', 'cleanup_timeout', 'teardown_reverse', 'cleanup_reverse', 'final_timeout'):
    with pytest.raises(TimeoutError, match='watchdog'):
      study.supervise(*args)
  else:
    with pytest.raises(study.Blocked):
      study.supervise(*args)
  assert stage and not stage[0].exists() and not list(tmp_path.iterdir())


@pytest.mark.parametrize(('flags', 'cause'), [
  (('0', '1', '없음'), '아직 Onroad'), (('0', '0', '없음'), '전환 중'), (('1', '1', '없음'), '전환 중'),
  (('미확인', '0', '없음'), '상태 파일'), (('1', '0', '있음'), '파일이 있습니다'),
  (('1', '0', '미확인'), '파일 유무'),
])
def test_offroad_reports_exact_flags_and_does_not_connect(flags, cause, capsys):
  with pytest.raises(cli.Stop, match=cause):
    cli.inspect_peer(None, SimpleNamespace(ai_flags=lambda: flags), b'', False)
  line = capsys.readouterr().out
  assert f'IsOffroad={flags[0]}' in line and f'IsOnroad={flags[1]}' in line and f'활성화 파일={flags[2]}' in line


def test_only_fresh_live_ignition_can_veto_and_never_grants_offroad(tmp_path, monkeypatch):
  import time
  from openpilot.tools.jetson import hud_ignition
  path = tmp_path/'ignition.json'
  monkeypatch.setattr(hud_ignition, 'LIVE', path)
  check = SimpleNamespace(ai_flags=lambda: ('1', '0', '없음'))
  path.write_text(json.dumps({'updated': time.monotonic(), 'on': True, 'cycle': 'secret'}))
  with pytest.raises(cli.Stop, match='점화 신호'):
    cli.inspect_peer(None, check, b'', False)
  path.write_text(json.dumps({'updated': time.monotonic()-2, 'on': True}))
  state, error, _ = cli.local_state(check)
  assert '점화 신호=미확인' in state and not error
  path.write_text(json.dumps({'updated': time.monotonic(), 'on': False}))
  check.ai_flags = lambda: ('0', '1', '없음')
  with pytest.raises(cli.Stop, match='아직 Onroad'):
    cli.inspect_peer(None, check, b'', False)


class Clock:
  now = 0.

  def sleep(self, duration):
    self.now += duration


def test_wait_requires_stable_flags_same_hud_and_no_sampling_gap(monkeypatch, capsys):
  from openpilot.tools.jetson import state
  monkeypatch.setattr(state, 'read_fresh', lambda *_a, **_kw: None)
  monkeypatch.setattr(cli, 'power_subscriber', lambda: None)
  clock = Clock()
  def flags():
    return ('0', '1', '없음') if clock.now in (0, 1.5) else ('1', '0', '없음')
  def link():
    if clock.now == 4:
      clock.now += 1
    return 'old' if clock.now < 3 else 'same'
  check = SimpleNamespace(ai_flags=flags, link_identity=link)
  assert cli.wait_offroad(check, clock=lambda: clock.now, sleep=clock.sleep) == 'same'
  assert clock.now == 7
  output = capsys.readouterr().out
  assert 'IsOffroad=0' in output and 'IsOffroad=1' in output


@pytest.mark.parametrize('cause', ['onroad', 'no_hud', 'enabled', 'unknown'])
def test_wait_bound_no_ssh_no_retry_on_marker(cause, monkeypatch):
  from openpilot.tools.jetson import state
  monkeypatch.setattr(state, 'read_fresh', lambda *_a, **_kw: None)
  monkeypatch.setattr(cli, 'power_subscriber', lambda: None)
  clock = Clock()
  monkeypatch.setattr(cli, 'link_observation', lambda _: '연결 미확인')
  marker = {'enabled': '있음', 'unknown': '미확인'}.get(cause, '없음')
  flags = ('0', '1', marker) if cause == 'onroad' else ('1', '0', marker)
  def link():
    assert cause == 'no_hud'
  check = SimpleNamespace(ai_flags=lambda: flags, link_identity=link)
  with pytest.raises(cli.Stop, match='SSH를 시작하지 않았습니다'):
    cli.wait_offroad(check, clock=lambda: clock.now, sleep=clock.sleep)
  assert clock.now == (0 if marker != '없음' else 60)


def test_wait_rechecks_before_ssh_and_rejects_build(monkeypatch):
  monkeypatch.setattr(cli, 'wait_offroad', lambda _: 'original')
  check = SimpleNamespace(ai_flags=lambda: ('1', '0', '없음'), link_identity=lambda: 'new')
  probe = SimpleNamespace(guard=lambda: None, require_usb_route=lambda _: None)
  with pytest.raises(cli.Stop, match='대기 직후'):
    cli.inspect_peer(probe, check, b'', False, wait=True)
  with pytest.raises(cli.Stop, match='GPU 시험'):
    cli.inspect_peer(None, None, b'', True, wait=True)
  monkeypatch.setattr(sys, 'argv', ['bench', 'a'*40, '--run-fe-synthetic', '--disconnected-bench', '--wait-offroad'])
  with pytest.raises(SystemExit) as caught:
    cli.main()
  assert caught.value.code == 2


def test_diagnostics_only_reveal_boolean_link_observations():
  from openpilot.tools.nexo_usb import fe_check
  check = SimpleNamespace(status=lambda: dict(updated=0., peer={'display_only': True, 'token': 'secret'}, hud_rx_confirmed=False),
                          number=fe_check.number, as_dict=fe_check.as_dict, listeners=lambda: {'private'}, usb=lambda: ('11', '1', '4'))
  output = cli.link_observation(check)
  assert '7000 리스너=True' in output and '표시 전용=True' in output and 'HUD 수신 확인=False' in output
  assert 'secret' not in output and 'private' not in output


def test_wait_then_exactly_one_inspection(monkeypatch):
  from contextlib import nullcontext
  from openpilot.selfdrive.modeld.jetlink import spec
  from openpilot.tools.jetson import state
  clock = Clock()
  monkeypatch.setattr(state, 'read_fresh', lambda *_a, **_kw: None)
  monkeypatch.setattr(cli, 'power_subscriber', lambda: None)
  wait = cli.wait_offroad
  monkeypatch.setattr(cli, 'wait_offroad', lambda check: wait(check, clock=lambda: clock.now, sleep=clock.sleep))
  monkeypatch.setattr(spec, 'sha256_file', lambda _: (cli.MODEL, 1))
  calls = []
  def peer(cmd):
    assert clock.now == 3. and ', False)' in cmd[-1]
    calls.append(clock.now)
    return nullcontext('test')
  def exchange(proc, data, guard, timeout):
    assert proc == 'test' and data == b'archive' and timeout == 50
    guard()
    return {'phase': 'preflight_only'}
  monkeypatch.setattr(cli, 'exchange', exchange)
  check = SimpleNamespace(ai_flags=lambda: ('0', '1', '없음') if clock.now < 1 else ('1', '0', '없음'), link_identity=lambda: 'same')
  probe = SimpleNamespace(guard=lambda: None, require_usb_route=lambda _: None, ssh_command=lambda _: [], child=peer)
  assert cli.inspect_peer(probe, check, b'archive', False, wait=True) == {'phase': 'preflight_only'}
  assert calls == [3.]


class LocalPower(dict):
  def __init__(self, line, can, started):
    import time
    super().__init__(pandaStates=[SimpleNamespace(pandaType='cuatro', ignitionLine=line, ignitionCan=can),
                                  SimpleNamespace(pandaType='unknown', ignitionLine=True, ignitionCan=True)],
                     deviceState=SimpleNamespace(started=started))
    self.logMonoTime = dict.fromkeys(self, time.monotonic_ns())
    self.valid = dict.fromkeys(self, True)
    self.alive = dict.fromkeys(self, True)

  def update(self, timeout):
    assert timeout == 0


@pytest.mark.parametrize('sample', [(True, False, True), (False, True, True), (True, True, True),
                                    (False, False, True), (False, False, False)])
def test_power_source_breakdown(sample):
  sm = LocalPower(*sample)
  assert cli.power_sample(sm) == sample
  sm['pandaStates'].append(SimpleNamespace(pandaType='tres', ignitionLine=True, ignitionCan=False))
  assert cli.power_sample(sm) == (True, sample[1], sample[2])


@pytest.mark.parametrize('invalid', ['stale', 'future', 'invalid', 'unavailable', 'unknown', 'empty'])
def test_power_stale_or_unseen_is_never_off(invalid):
  sm = LocalPower(False, False, False)
  if invalid in ('stale', 'future'):
    for key in sm:
      sm.logMonoTime[key] += (2 if invalid == 'future' else -2) * 10**9
  elif invalid == 'invalid':
    sm.valid = dict.fromkeys(sm, False)
  elif invalid == 'unavailable':
    sm.alive = dict.fromkeys(sm, False)
  else:
    sm['pandaStates'] = sm['pandaStates'][1:] if invalid == 'unknown' else []
  assert cli.power_sample(sm) == (None, None, False if invalid in ('unknown', 'empty') else None)
  assert cli.power_sample(None) == (None, None, None)


@pytest.mark.parametrize('channel', ['ignitionLine', 'ignitionCan', 'deviceState.started'])
def test_positive_source_needs_fresh_off_before_admission(monkeypatch, capsys, channel):
  from openpilot.tools.jetson import state
  monkeypatch.setattr(state, 'read_fresh', lambda *_a, **_kw: None)
  clock = Clock()
  index = ['ignitionLine', 'ignitionCan', 'deviceState.started'].index(channel)
  def sample(_):
    values = [False, False, False]
    values[index] = True if not clock.now else None if clock.now < 4 else False
    return tuple(values)
  def link():
    assert clock.now >= 4
    return 'stable'
  monkeypatch.setattr(cli, 'power_subscriber', lambda: object())
  monkeypatch.setattr(cli, 'power_sample', sample)
  check = SimpleNamespace(ai_flags=lambda: ('1', '0', '없음'), link_identity=link)
  assert cli.wait_offroad(check, clock=lambda: clock.now, sleep=clock.sleep) == 'stable'
  assert clock.now == 6
  log = capsys.readouterr().out
  assert all(channel+'='+value in log for value in ('1', '미확인', '0'))


@pytest.mark.parametrize('bad', [None, '0' * 64, False, ''])
def test_first_disk_digest_must_match_native_build(bad):
  result = proof()
  row = result['trials'][0]
  if bad is None:
    row.pop('serialized_plan_sha256', None)
  else:
    row['serialized_plan_sha256'] = bad
  reply = study.verdict(result)
  assert not reply['synthetic_passed'] and not reply['gpu_bit_exact']
  assert 'plan_sha256' not in reply and 'output_sha256' not in reply


@pytest.mark.parametrize('key,bad', [('jetlink_frames', 139), ('jetlink_frames', 140.), ('jetlink_resets', True), ('jetlink_resets', 2)])
def test_short_replay_needs_jetlink_proof_at_both_boundaries(key, bad):
  result = proof()
  reply = study.verdict(result)
  assert reply['synthetic_passed']
  reply['gpu_' + key] = bad
  with pytest.raises(cli.Stop, match='Jetlink'):
    cli.validate_replay(reply)
  result['trials'][0]['gpu_replay'][key] = bad
  report = study.verdict(result)
  assert not report['synthetic_passed'] and not report['gpu_bit_exact']


def test_fork_cannot_reuse_a_foreign_jetlink_tree(tmp_path, monkeypatch):
  vendor = tmp_path/'jetlink'
  (vendor/'server').mkdir(parents=True)
  names = {'jetlink': '__init__.py', 'jetlink.server': 'server/__init__.py', 'jetlink.server.session': 'server/session.py'}
  for name in names.values():
    (vendor/name).touch()
  modules = {key: SimpleNamespace(__file__=str(vendor/name)) for key, name in names.items()}
  monkeypatch.setattr(study, 'sys', SimpleNamespace(modules=modules))
  study.check_vendor_imports(vendor)
  (tmp_path/'session.py').touch()
  study.sys.modules['jetlink.server.session'].__file__ = str(tmp_path/'session.py')
  with pytest.raises(study.Blocked, match='JETLINK_IMPORT'):
    study.check_vendor_imports(vendor)


@pytest.mark.parametrize('key,bad', [('jetlink_frames', 139), ('jetlink_frames', 140.), ('jetlink_resets', True), ('jetlink_resets', 2)])
def test_no_gpu_evidence_without_cpu_jetlink_history(key, bad):
  result = proof()
  reply = study.verdict(result)
  reply['cpu_' + key] = bad
  with pytest.raises(cli.Stop, match='Jetlink'):
    cli.validate_replay(reply)
  result['cpu_replay'][key] = bad
  report = study.verdict(result)
  assert not report['synthetic_passed'] and not report['cpu_passed'] and not report['gpu_bit_exact']


def test_worker_stage_costs_do_not_overlap_or_override_the_watchdog():
  data = proof()
  row = data['trials'][0]
  start = 10**12
  row['fe_deadline_ns'] = start + 960 * 10**9
  offsets = dict(build=61, load=151, warm=152, benchmark=155, replay=157, paced=177, cleanup=628, closed=630)
  row['fe_stage_ns'] = {k: start + v * 10**9 for k, v in offsets.items()}
  phases = study.verdict(data)['phase_elapsed_ns']
  assert phases == {k: v * 10**9 for k, v in
                    dict(prepare=61, build=90, load=1, warm=3, benchmark=2, replay=20, paced=451, cleanup=2).items()}
  assert sum(phases.values()) == 630 * 10**9
  for bad in ({'load': start}, {'load': False}, {'secret': start}, {'closed': row['fe_deadline_ns']}):
    invalid = dict(data, trials=[dict(row, fe_stage_ns={**row['fe_stage_ns'], **bad})])
    assert 'phase_elapsed_ns' not in study.verdict(invalid)
