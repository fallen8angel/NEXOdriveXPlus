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


@pytest.mark.parametrize('device,l4t,allowed', [('Orin-sm87', RELEASE, True), ('unknown', RELEASE, False),
                                                ('Orin-sm87', RELEASE.replace('4.7,', '4.70,'), False)])
def test_wrong_gpu_stops_before_builder(monkeypatch, tmp_path, device, l4t, allowed):
  seen = []
  def fake_comparison(source, directory, result, **settings):
    sample = proof()
    result.update(cpu_replay=sample['cpu_replay'], heap=sample['heap'])
    return {'name': fe.TRIAL}, object()

  def run(*args, **kwargs):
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
  build = SimpleNamespace(device_tag=lambda: device, workspace_bytes=lambda: 256 << 20)
  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt', SimpleNamespace(build=build, engine=object()))
  (tmp_path/'NEXO_RUNTIME.json').write_text('{}')
  read = Path.read_text
  monkeypatch.setattr(Path, 'read_text', lambda p: l4t if str(p) == '/etc/nv_tegra_release' else read(p))
  experiments.worker(tmp_path, tmp_path, tmp_path, selected_trial=fe.TRIAL)
  result = json.loads((tmp_path/'result.json').read_text())
  assert seen == (['build'] if allowed else [])
  assert (result['state'] == 'passed') == allowed
  if not allowed:
    assert fe_study.verdict(result)['reason'] == 'FE_RUNTIME'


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
