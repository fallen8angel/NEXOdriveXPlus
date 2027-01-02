"""FE trial provenance and low memory failures. No physical CUDA or USB."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import engine_experiments as experiments, fe_gelu as fe, fe_study, prepare_engine, trt_observation
from openpilot.tools.jetson.tests.test_fe_study import proof


RELEASE = '# R36 (release), REVISION: 4.7, GCID: test\n'


@pytest.mark.parametrize('key,bad', [
  ('device', None), ('device', 'unknown'), ('device', 'NVIDIA-A100-sm80'), ('device', 'Orin-sm87 '),
  ('l4t_release', None), ('l4t_release', True), ('l4t_release', '# R36 (release), REVISION: 4.70,'),
  ('l4t_release', '# R36 (release), REVISION: 4.6,'),
])
def test_matching_outputs_cannot_certify_foreign_runtime(key, bad):
  result = dict(proof(), device='Orin-sm87', l4t_release=RELEASE)
  assert fe_study.verdict(result)['synthetic_passed']
  if bad is None:
    del result[key]
  else:
    result[key] = bad
  report = fe_study.verdict(result)
  assert not report['synthetic_passed'] and not report['gpu_bit_exact']
  assert report['cpu_passed'] and 'output_sha256' not in report
  assert report['reason'] == 'FE_RUNTIME'


@pytest.mark.parametrize('device,l4t,dip', [
  ('Orin-sm87', RELEASE, None), ('unknown', RELEASE, None), ('Orin-sm87', RELEASE.replace('4.7,', '4.70,'), None),
  ('Orin-sm87', RELEASE, 0), ('Orin-sm87', RELEASE, 1), ('Orin-sm87', RELEASE, 2),
])
def test_wrong_gpu_stops_before_builder(monkeypatch, tmp_path, device, l4t, dip):
  allowed = device == 'Orin-sm87' and l4t == RELEASE and dip is None
  reads = []
  def available():
    reads.append((2 << 30) - 1024 * (dip == len(reads)))
    return reads[-1]
  seen = []
  def fake_comparison(source, directory, result, **settings):
    sample = proof()
    result.update(cpu_replay=sample['cpu_replay'], heap=sample['heap'])
    return {'name': fe.TRIAL}, (None, object())

  def run(*args, **kwargs):
    build.available_bytes()  # FE diagnostics
    build.available_bytes()  # Jetlink build log
    seen.append('build')
    return {'state': 'fe_replay_passed'}, None

  monkeypatch.setattr(fe, 'isolated_comparison', fake_comparison)
  monkeypatch.setattr(experiments, 'run_trial', run)
  monkeypatch.setattr(experiments, 'fe_host_memory', lambda: dict(MemAvailable_bytes=3 << 30, MemTotal_bytes=8 << 30))
  monkeypatch.setattr(trt_observation, 'engine_class', lambda *a, **kw: object)
  monkeypatch.setattr(os, 'getsid', lambda _: os.getpid())
  monkeypatch.setattr(sys, 'path', sys.path.copy())
  monkeypatch.setattr(prepare_engine, 'runtime_preflight', lambda *a: None)
  monkeypatch.setattr(prepare_engine, 'digest', lambda _: fe_study.MODEL_SHA)
  monkeypatch.setitem(sys.modules, 'tensorrt', SimpleNamespace(__version__='10.3.0'))
  build = SimpleNamespace(device_tag=lambda: device, available_bytes=available)
  build.workspace_bytes = lambda: max(256 << 20, int(build.available_bytes() * .4))
  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt', SimpleNamespace(build=build, engine=object()))
  (tmp_path/'NEXO_RUNTIME.json').write_text('{}')
  read = Path.read_text
  monkeypatch.setattr(Path, 'read_text', lambda p: l4t if str(p) == '/etc/nv_tegra_release' else read(p))
  experiments.worker(tmp_path, tmp_path, tmp_path, selected_trial=fe.TRIAL)
  result = json.loads((tmp_path/'result.json').read_text())
  assert seen == (['build'] if allowed else [])
  assert (result['state'] == 'passed') == allowed
  assert build.available_bytes is available
  if dip is not None:
    assert result['builder_available_bytes'] == reads and len(reads) == dip + 1
    report = fe_study.verdict(result)
    assert report['reason'] == 'RAM_FLOOR' and report['sampled_build_min_mib'] == 2047
  elif not allowed:
    assert fe_study.verdict(result)['reason'] == 'FE_RUNTIME'
  else:
    assert result['builder_available_bytes'] == [2 << 30] * 3


RUNTIME_STEPS = ('trt', 'jetlink', 'device', 'model', 'trial')


@pytest.mark.parametrize(('boundary', 'fault'), [(step, fault) for step in RUNTIME_STEPS for fault in ('low', 'missing', 'late')]
                         + [('trial', 'exact'), ('device', 'expired'), ('model', 'short'), ('trt', 'missing_total')]
                         + [(step, 'changed_total') for step in (*RUNTIME_STEPS[1:], 'workspace', 'diagnostic', 'log')])
def test_runtime_startup_stops_at_first_bad_boundary(monkeypatch, tmp_path, boundary, fault):
  import builtins
  events = []
  steps = ['trt', 'jetlink', 'device', 'model', 'workspace', 'trial', 'diagnostic', 'log']
  index = steps.index(boundary)
  floor, slots = 2 << 30, fe.PACED_FRAMES * fe.PERIOD_NS
  deadline = 960 * 10**9

  def read():
    # A one-read change in total RAM can leave available RAM at the exact floor.
    sample = dict(MemAvailable_bytes=floor, MemTotal_bytes=8 << 30)
    if len(events) == index:
      if fault == 'missing':
        return {}
      if fault == 'low':
        sample['MemAvailable_bytes'] -= 1
        return sample
      if fault == 'missing_total':
        del sample['MemTotal_bytes']
      if fault == 'changed_total':
        sample['MemTotal_bytes'] = 7 << 30
    if len(events) == steps.index('model'):
      sample['MemAvailable_bytes'] += prepare_engine.DIGEST_BLOCK_BYTES - 1024 * (fault == 'short')
    return sample

  def compare(source, directory, result, **settings):
    sample = proof()
    result.update(cpu_replay=sample['cpu_replay'], heap=sample['heap'])
    return {'name': fe.TRIAL}, (None, object())

  def run(*a, **kw):
    events.append('trial')
    build.available_bytes()
    events.append('diagnostic')
    build.available_bytes()
    events.append('log')
    return {'state': 'fe_replay_passed'}, None

  def workspace():
    build.available_bytes()
    events.append('workspace')
    return 256 << 20

  # Imports are in-process stubs. Observe first access without initializing CUDA.
  original = builtins.__import__
  def watch(name, *args, **kwargs):
    if name in ('tensorrt', 'jetlink.server.backends.trt'):
      events.append('trt' if name == 'tensorrt' else 'jetlink')
    return original(name, *args, **kwargs)

  build = SimpleNamespace(device_tag=lambda: events.append('device') or 'Orin-sm87',
                          workspace_bytes=workspace, available_bytes=lambda: floor)
  (tmp_path/'NEXO_RUNTIME.json').write_text('{}')
  read_text = Path.read_text
  monkeypatch.setattr(Path, 'read_text', lambda p: RELEASE if str(p) == '/etc/nv_tegra_release' else read_text(p))
  monkeypatch.setattr(fe, 'isolated_comparison', compare)
  monkeypatch.setattr(experiments, 'run_trial', run)
  monkeypatch.setattr(experiments, 'fe_host_memory', read)
  monkeypatch.setattr(trt_observation, 'engine_class', lambda *a, **kw: object)
  monkeypatch.setattr(os, 'getsid', lambda _: os.getpid())
  monkeypatch.setattr(sys, 'path', sys.path.copy())
  monkeypatch.setattr(prepare_engine, 'runtime_preflight', lambda *a: None)
  monkeypatch.setattr(prepare_engine, 'digest', lambda _: events.append('model') or fe_study.MODEL_SHA)
  monkeypatch.setitem(sys.modules, 'tensorrt', SimpleNamespace(__version__='10.3.0'))
  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt', SimpleNamespace(build=build, engine=object()))

  def clock():
    if fault == 'expired' and len(events) >= index:
      return deadline
    return deadline - slots + int(fault == 'late' and len(events) >= index)

  monkeypatch.setattr(experiments, 'time', SimpleNamespace(monotonic_ns=clock))
  with monkeypatch.context() as imports:
    imports.setattr(builtins, '__import__', watch)
    experiments.worker(tmp_path, tmp_path, tmp_path, selected_trial=fe.TRIAL, paced=fault != 'expired', fe_deadline_ns=deadline)
  result = json.loads((tmp_path/'result.json').read_text())
  assert events == (steps if fault == 'exact' else steps[:index])
  if fault == 'exact':
    assert result['state'] == 'passed'
    assert result['runtime_checkpoints'] == dict(dict.fromkeys(RUNTIME_STEPS, floor), model=floor+prepare_engine.DIGEST_BLOCK_BYTES)
  else:
    assert not result['trials'] and result['state'] == 'failed'
    if fault.endswith('_total'):
      assert result['error'].startswith('MemoryError:')
      if boundary in RUNTIME_STEPS:
        assert result['runtime_checkpoints'][boundary] is None
      else:
        assert result['builder_available_bytes'][-1] is None
    if fault == 'expired':
      assert result['error'].startswith('TimeoutError:')
      return
    report = fe_study.verdict(result, paced=True)
    assert report['reason'] == ('GPU_9001_BUDGET' if fault == 'late' else 'RAM_FLOOR')
    if fault == 'late':
      assert report['paced_remaining_ns'] == slots - 1
    if fault == 'low':
      assert report['sampled_build_min_mib'] == 2047


@pytest.mark.parametrize('before', [7, 9])
def test_trial_handoff_total(monkeypatch, tmp_path, before):
  from openpilot.tools.jetson import trt_diagnostics

  calls = []
  sample = dict(MemTotal_bytes=before << 30, MemAvailable_bytes=3 << 30)
  monkeypatch.setattr(experiments, 'memory_snapshot', lambda: sample)
  monkeypatch.setattr(experiments, 'build_memory', lambda *a, **kw: calls.append('build'))
  monkeypatch.setattr(trt_diagnostics, 'instrument_builder', lambda *a, **kw: None)
  trial = dict(name=fe.TRIAL, onnx='unused', sha256=fe.CANDIDATE, full_model=True, strict_fp32=True, fp16_flag=False,
               runtime_total_bytes=8 << 30)
  row, output = experiments.run_trial(trial, tmp_path/'stage', 1, builder=object(), engine_type=None, trt=None,
                                      workspace=256 << 20, fe_reference=[object()])
  assert not calls and output is None and row['state'] == 'failed'
  assert row['failed_phase'] == 'building' and row['error'].startswith('MemoryError:')


@pytest.mark.parametrize(('boundary', 'offset'), [
  ('build', 0), ('builder', 0), ('parse', 0), ('hash', 0), ('trim', 0), ('deserialize', 0), ('context', 0),
  ('context', 1), ('context', -1), ('context', -3), ('paced_hash', 0), ('paced_trim', 0),
])
def test_trial_keeps_parent_deadline(monkeypatch, tmp_path, boundary, offset):
  from contextlib import nullcontext
  from openpilot.tools.jetson import nexo_n16_trt_memory, trt_diagnostics

  events = []
  steps = ['build', 'builder', 'parse', 'saved', 'hash', 'trim', 'load', 'deserialize', 'context']
  paced = boundary.startswith('paced_')
  index = steps.index(boundary.removeprefix('paced_'))
  deadline = fe_study.WATCHDOG_S * 10**9
  slots = fe.PACED_FRAMES * fe.PERIOD_NS

  def clock():
    if paced:
      return deadline - slots + int(len(events) >= index)
    # Start two nanoseconds before expiry. A backward clock is also invalid.
    return deadline + (offset if len(events) >= index else -2)

  def build(source, path, *, report, **kwargs):
    events.append('build')
    report('patch', 1., '')
    events.append('builder')
    report('parse', 0., '')
    events.append('parse')
    report('parse', 1., '')
    report('fe_plan', 1., '')
    report('fe_plan_digest', 1., trt_diagnostics._serialized_plan_sha256(b'test'))
    path.write_bytes(b'test')
    report('build', 1., '')
    events.append('saved')

  def load(path, *, on_fe_load, **kwargs):
    events.append('load')
    on_fe_load('plan')
    events.append('deserialize')
    on_fe_load('deserialized')
    events.append('context')
    raise RuntimeError('simulated context creation')

  sample = dict(MemAvailable_bytes=3 << 30, MemTotal_bytes=8 << 30)
  monkeypatch.setattr(experiments, 'time', SimpleNamespace(monotonic_ns=clock, monotonic=lambda: clock() / 1e9))
  monkeypatch.setattr(experiments, 'memory_snapshot', lambda: sample)
  monkeypatch.setattr(experiments, '_host_memory', lambda: sample)
  monkeypatch.setattr(experiments, 'build_memory', lambda _, **kw: nullcontext(dict(samples=2, host_memavailable_min_bytes=3 << 30)))
  monkeypatch.setattr(experiments, 'checked_parser_input', lambda _, **kw: nullcontext(lambda: True))
  monkeypatch.setattr(trt_diagnostics, 'instrument_builder', lambda *a, **kw: None)
  monkeypatch.setattr(nexo_n16_trt_memory, 'bounded_vendor_builder', lambda *a, **kw: nullcontext())
  digest = prepare_engine.digest
  def trim():
    if 'hash' in events:
      events.append('trim')
    return dict(available_before_kib=3 << 20, available_after_kib=3 << 20)
  monkeypatch.setattr(prepare_engine, 'digest', lambda path: events.append('hash') or digest(path))
  monkeypatch.setattr(fe, 'release_unused', trim)
  trial = dict(name=fe.TRIAL, onnx='unused', sha256=fe.CANDIDATE, full_model=True, strict_fp32=True, fp16_flag=False,
               paced=paced, fe_deadline_ns=deadline)
  row, output = experiments.run_trial(trial, tmp_path/'stage', 1, builder=SimpleNamespace(build_engine=build), engine_type=load,
                                      trt=None, workspace=256 << 20, fe_reference=[object()])
  assert output is None and row['state'] == 'failed'
  assert events == (steps if offset == -1 else steps[:index])
  assert row['error'].startswith('RuntimeError: simulated context' if offset == -1 else 'TimeoutError:')
  if paced:
    assert row['failed_phase'] == 'fe_paced_budget' and row['paced_remaining_ns'] == slots - 1
  else:
    assert 'paced_remaining_ns' not in row
    assert row['failed_phase'] == ('building' if index <= steps.index('trim') else 'loading')


@pytest.mark.parametrize('step', RUNTIME_STEPS)
@pytest.mark.parametrize('value', [None, True, (2 << 30) - 1, 2 << 30])
def test_runtime_dip_not_hidden_by_later_build_samples(step, value):
  result = proof()
  if value is None:
    del result['runtime_checkpoints'][step]
  else:
    result['runtime_checkpoints'][step] = value
  checked = fe_study.verdict(result)
  if value == 2 << 30 and step != 'model':
    assert checked['synthetic_passed'] and checked['build_min_mib'] == 2048
  else:
    assert not checked['synthetic_passed'] and not checked['gpu_bit_exact'] and checked['reason'] == 'RAM_FLOOR'


@pytest.mark.parametrize('margin', [-1024, -1, 0])
def test_model_digest_needs_scratch_above_runtime_floor(margin):
  result = proof()
  result['runtime_checkpoints']['model'] = (2 << 30) + prepare_engine.DIGEST_BLOCK_BYTES + margin
  checked = fe_study.verdict(result)
  assert checked['synthetic_passed'] is (margin == 0)
  if margin < 0:
    assert not checked['gpu_bit_exact'] and checked['reason'] == 'RAM_FLOOR'


@pytest.mark.parametrize('line', ['MemTotal: 8388608 kB\nMemAvailable: 2097152 kB\nMemAvailable: 1 kB',
                                  'MemAvailable: 2097152 kB\nMemTotal: 2097151 kB', 'MemAvailable: 2097152 kB',
                                  'MemTotal: 8388608 kB\nMemAvailable: 2097152 bytes',
                                  'MemTotal: 8388608 kB\nMemAvailable: 2097152 kB\nSwapFree: x kB'])
def test_malformed_headroom_blocks_both_fe_readers(monkeypatch, line):
  read = Path.read_text
  monkeypatch.setattr(Path, 'read_text', lambda p: line if str(p) == '/proc/meminfo' else read(p))
  with pytest.raises(MemoryError):
    fe.require_reserve()
  with pytest.raises(RuntimeError, match='Missing FE memory'):
    fe.release_unused()


@pytest.mark.parametrize('fault', ['input_setup_ms', 'engine_sync_ms', 'readback_check_ms', 'replay_sha256',
                                   'full_model', 'arithmetic_rewrite', 'reference_status', 'plan_sha256', 'plan_missing',
                                   'interface', 'blank_version', 'finite', 'bool_shape', 'short_shape', 'dtype', 'extra', 'missing'])
def test_fe_replay_contract_mismatch(fault):
  result = proof()
  assert fe_study.verdict(result)['synthetic_passed']
  row = result['trials'][0]
  gpu, cpu = row['gpu_replay'], result['cpu_replay']
  out = row['validated_outputs']['outputs']
  if fault in ('input_setup_ms', 'engine_sync_ms', 'readback_check_ms', 'replay_sha256'):
    cpu[fault] = gpu[fault]
  elif fault in ('full_model', 'arithmetic_rewrite'):
    row[fault] = not row[fault]
  elif fault == 'reference_status':
    row[fault] = 'unavailable'
  elif fault == 'plan_sha256':
    row[fault] = '7'*64
  elif fault == 'plan_missing':
    del gpu['replay_sha256']
  elif fault in ('interface', 'blank_version'):
    for report in (cpu, gpu):
      if fault == 'interface':
        report['reference']['interface_sha256'] = '7'*64
      else:
        report['reference']['version'] = ' '
    gpu['replay_sha256'] = fe.paced_binding(gpu['reference'], gpu['candidate_outputs_sha256'], row['plan_sha256'])
  elif fault == 'finite':
    out['finite'] = 1
  elif fault == 'dtype':
    out['dtype'] = 'float32'
  elif fault == 'extra':
    row['validated_outputs']['duplicate'] = out
  elif fault == 'missing':
    del row['validated_outputs']
  else:
    out['shape'] = [True, 2576] if fault == 'bool_shape' else [1, 2575]
  answer = fe_study.verdict(result)
  assert not answer['synthetic_passed'] and not answer['gpu_bit_exact']


@pytest.mark.parametrize('paced', [False, True])
@pytest.mark.parametrize('fault', ['plan_sha256', 'output_sha256', 'reference_sha256', 'matching_swapped_keys'])
def test_cli_recomputes_fe_identity(paced, fault, capsys):
  from openpilot.tools.jetson.tests.test_fe_profile import paced_reply, fe_bench
  reply = paced_reply()
  if fault == 'matching_swapped_keys':
    reply['replay_sha256'] = reply['paced']['replay_sha256'] = '7'*64
  else:
    reply[fault] = '7'*64
  with pytest.raises(fe_bench.Stop):
    fe_bench.summarize(reply, True, paced=paced)
  assert '통과' not in capsys.readouterr().out


@pytest.mark.parametrize('index', range(3))
@pytest.mark.parametrize('available', ['2097152 bytes', '4194304 kB\nMemAvailable: 1024 kB', '2097151 kB', '2097152 kB'])
def test_builder_keeps_stricter_of_jetlink_and_current_fe_reserve(monkeypatch, index, available):
  # The pinned Jetlink Linux helper consumes the first integer and ignores
  # the unit. A separate FE sample can be malformed or already below floor.
  result = {}
  samples = ['4194304 kB'] * 3
  samples[index] = available
  build = SimpleNamespace(available_bytes=lambda: 3 << 30)
  original = build.available_bytes
  read = Path.read_text
  def memory(path, *args, **kwargs):
    if str(path) == '/proc/meminfo':
      return f'MemTotal: 8388608 kB\nMemAvailable: {samples.pop(0)}\n'
    return read(path, *args, **kwargs)

  monkeypatch.setattr(Path, 'read_text', memory)
  if available == '2097152 kB':
    with experiments._fe_builder_reads(build, result):
      assert [build.available_bytes() for _ in range(3)][index] == 2 << 30
    assert result['builder_available_bytes'][index] == 2 << 30
  else:
    with pytest.raises(MemoryError), experiments._fe_builder_reads(build, result):
      for _ in range(3):
        build.available_bytes()
    assert len(result['builder_available_bytes']) == index + 1
    assert result['builder_available_bytes'][-1] == ((2 << 30) - 1024 if available == '2097151 kB' else None)
  assert build.available_bytes is original


@pytest.mark.parametrize('paced', [False, True])
@pytest.mark.parametrize('edge', ['expired', 'short', 'exact', 'limit', 'extended', 'reversed'])
def test_watchdog_before_cpu_and_runtime(monkeypatch, tmp_path, paced, edge):
  # The CPU child can spend tens of seconds before the first TensorRT
  # import. Reject a bad inherited deadline before starting that child.
  origin = 10**12
  limit = fe_study.WATCHDOG_S * 10**9
  minimum = fe.PACED_FRAMES * fe.PERIOD_NS if paced else 1
  remaining = dict(expired=-1, short=minimum-1, exact=minimum, limit=limit,
                   extended=limit+1, reversed=minimum+1)[edge]
  seen = []

  def compare(*args, **kwargs):
    seen.append('cpu')
    sample = proof()
    args[2].update(cpu_replay=sample['cpu_replay'], heap=sample['heap'])
    return {'name': fe.TRIAL}, (None, object())

  def clock():
    return origin - int(edge == 'reversed' and 'cpu' in seen)

  def imported(name, *args, **kwargs):
    if name == 'tensorrt':
      seen.append('trt')
      raise RuntimeError('simulated import')
    return original(name, *args, **kwargs)

  import builtins
  original = builtins.__import__
  monkeypatch.setattr(os, 'getsid', lambda _: os.getpid())
  monkeypatch.setattr(sys, 'path', sys.path.copy())
  monkeypatch.setattr(fe, 'isolated_comparison', compare)
  monkeypatch.setattr(experiments, 'time', SimpleNamespace(monotonic_ns=clock))
  monkeypatch.setattr(experiments, 'fe_host_memory', lambda: dict(MemAvailable_bytes=3 << 30, MemTotal_bytes=8 << 30))
  with monkeypatch.context() as imports:
    imports.setattr(builtins, '__import__', imported)
    experiments.worker(tmp_path, tmp_path, tmp_path, selected_trial=fe.TRIAL, paced=paced, fe_deadline_ns=origin+remaining)
  result = json.loads((tmp_path/'result.json').read_text())
  assert result['state'] == 'failed' and not result['trials']
  if edge in ('exact', 'limit'):
    assert seen == ['cpu', 'trt'] and 'simulated import' in result['error']
  else:
    assert seen == (['cpu'] if edge == 'reversed' else [])
    assert result['error'].startswith('TimeoutError:')
    if paced:
      assert fe_study.verdict(result, paced=True)['reason'] == 'GPU_9001_BUDGET'
