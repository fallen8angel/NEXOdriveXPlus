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


@pytest.mark.parametrize('line', ['MemAvailable: 2097152 kB\nMemAvailable: 1 kB',
                                  'MemAvailable: 2097152 kB\nMemTotal: 2097151 kB',
                                  'MemAvailable: 2097152 bytes', 'MemAvailable: 2097152 kB\nSwapFree: x kB'])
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
