import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import carrot_external_plan as plan, carrot_external_trial as runner, nexo_n16_trt_trial as trial
from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json


def sha(data):
  return hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize('fault', [None, 'source_only', 'pin', 'symlink', 'parent_link', 'model', 'prepatch',
                                   'bytes', 'engine', 'metadata', 'spec', 'abi', 'actual_spec', 'fp16', 'native_digest'])
def test_independent_plan_provenance(tmp_path, monkeypatch, fault):
  folder = tmp_path / 'cache/engines'
  folder.mkdir(parents=True)
  stage = tmp_path / 'trial'
  stage.mkdir()
  engine = folder / 'fixture.plan'
  engine.write_bytes(b'research plan')
  spec = runner.trial_spec()[1]
  host = {'device': 'Orin-sm87', 'trt_version': '10.3.0', 'cuda_runtime': 12060}
  meta = {'backend': 'trt', 'source_sha256': spec['sha256'], 'fp16': True, 'strongly_typed': False, **host}
  if fault != 'source_only':
    meta['spec'] = spec if fault != 'spec' else {}
  if fault == 'fp16':
    meta['fp16'] = False
  if fault == 'native_digest':
    meta['imported_plan_sha256'] = '0' * 64
  native = json.dumps(meta).encode()
  engine.with_suffix('.json').write_bytes(native)
  manifest = dict(model_sha256=spec['sha256'], patched_sha256=plan.PATCHED_SHA, producer_commit='4'*40,
                  runtime=host, plan_sha256=sha(engine.read_bytes()), plan_bytes=engine.stat().st_size, metadata_sha256=sha(native))
  for key, case in [('model_sha256', 'model'), ('patched_sha256', 'prepatch'), ('plan_sha256', 'engine'), ('metadata_sha256', 'metadata')]:
    if fault == case:
      manifest[key] = '0'*64
  if fault == 'abi':
    manifest['runtime'] = {**host, 'cuda_runtime': 12020}
  if fault == 'bytes':
    manifest['plan_bytes'] += 1
  proof = json.dumps(manifest).encode()
  engine.with_suffix('.provenance.json').write_bytes(proof)
  approved = '0'*64 if fault == 'pin' else sha(proof)
  rel = engine.relative_to(tmp_path)
  if fault == 'symlink':
    engine.rename(folder / 'alternate')
    engine.symlink_to(folder / 'alternate')
  if fault == 'parent_link':
    (folder / 'link').symlink_to(folder)
    rel = rel.parent / 'link' / rel.name
  source = tmp_path / 'fixture.onnx'
  monkeypatch.setattr(plan, 'runtime_identity', lambda: host)
  monkeypatch.setitem(sys.modules, 'jetlink.spec', SimpleNamespace(spec_from_onnx=lambda *_:
                      SimpleNamespace(to_dict=lambda: spec if fault != 'actual_spec' else {})))
  inventory = plan.inventory(tmp_path)
  assert inventory['deserialized'] is False
  assert inventory['compatibility_verified'] is False
  assert inventory['production_activation_allowed'] is False
  if fault == 'symlink':
    assert inventory['plans'] == []
    assert inventory['claimed_model_matches'] == 0
  else:
    assert inventory['plans'] == [{'path': 'cache/engines/fixture.plan', 'model_identity': 'claimed_match',
                                   'bytes': len(b'research plan'), 'load_authorized': False}]
    assert inventory['claimed_model_matches'] == 1
  cached = {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}
  if not fault or fault == 'source_only':
    result = plan.import_reviewed(tmp_path, stage, source, spec, rel, approved)
    assert result['sha256'] == sha((stage / 'research.plan').read_bytes()) == manifest['plan_sha256']
  else:
    with pytest.raises((ValueError, OSError)):
      plan.import_reviewed(tmp_path, stage, source, spec, rel, approved)
  assert cached == {p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()}


@pytest.mark.parametrize('path', ['/etc/foo.plan', 'cache/engines/../../etc/foo.plan', 'cache/foo.plan', 'cache/models/bad.so'])
def test_plan_path_restrictions(path):
  with pytest.raises(ValueError):
    plan.plan_path(path)


@pytest.mark.parametrize('route', ['reviewed', 'workspace', 'native'])
@pytest.mark.parametrize('short_fail', [True, False])
def test_same_private_engine_and_staged_full_replay(tmp_path, monkeypatch, route, short_fail):
  imported = route == 'reviewed'
  from openpilot.tools.jetson import manage
  for fn in ('setsid', 'nice'):
    monkeypatch.setattr(runner.os, fn, lambda *_: None)
  monkeypatch.setenv('CUDA_MODULE_LOADING', '')
  monkeypatch.setattr(runner, 'source_path', lambda *_: tmp_path / 'source')
  monkeypatch.setattr(trial, 'verify_whole_vendor', lambda *_: 'fixture')
  monkeypatch.setattr(trial, 'mem_available', lambda: 7 << 30)
  reviewed = ('cache/engines/test.plan', '1'*64) if imported else None
  roles = []
  class Job:
    pid = 1000
    exitcode = 0

    def __init__(self, target, args):
      self.role = args[0]
      self.frames = args[5]
      assert args[4] == tmp_path
      if imported and self.role in ('verify_plan', 'short_gpu', 'gpu_replay'):
        assert args[-1] == reviewed

    def start(self):
      roles.append(self.role)

    def join(self):
      assert self.frames == (3 if self.role.startswith('short_') else 140)
      save_json(tmp_path / (self.role + '.json'), {'frames': self.frames, 'outside_tolerance': int(short_fail),
                'numerical_parity_verified': self.frames == 140 and not short_fail})
  monkeypatch.setattr(runner.multiprocessing, 'get_context', lambda *_: SimpleNamespace(Process=Job))
  mode = None if imported else route
  runner.worker(tmp_path, tmp_path, tmp_path, 140, 256, mode, reviewed)
  preparation = {'reviewed': ['verify_plan'], 'workspace': ['onnx_prepatch', 'trt_build'], 'native': ['trt_build']}
  assert roles == preparation[route] + ['short_cpu', 'short_gpu'] + (
    [] if short_fail else ['cpu_reference', 'gpu_replay'])
  receipt = read_report(tmp_path / 'result.json')
  assert receipt['gpu_inference_verified'] and receipt['gpu_parity_verified'] == (not short_fail)
  assert not receipt['production_engine_published']
  assert manage.offline_stage(dict(receipt, existing_plan=imported, cache_mode=mode), 140, True, '', 0) == (
    'parity_failed' if short_fail else 'offline_parity_verified')


def test_workspace_study_checks_effective_limit_before_serialization(tmp_path):
  from openpilot.tools.jetson import carrot_external_timing as timing
  config = SimpleNamespace(builder_optimization_level=3, get_memory_pool_limit=lambda _: 256 << 20)
  vendor = SimpleNamespace(timing_cache_path=lambda base: base / timing.NAME, _load_timing_cache=None,
                           trt=SimpleNamespace(MemoryPoolType=SimpleNamespace(WORKSPACE=1)))
  def build(source, plan_file, timing_cache, **options):
    vendor._load_timing_cache(config, timing_cache)
    pytest.fail('must stop before serialization')
  vendor.build_engine = build
  with pytest.raises(ValueError, match='workspace'):
    timing.build_cached(vendor, None, tmp_path / 'trial.plan', None, dict, workspace=2 << 30, optimization_level=3,
                        verify_workspace=True)
  assert vendor._load_timing_cache is None


def test_vendor_subphase_observer_limits_writes(tmp_path, monkeypatch):
  class Monitor:
    def phase_start(self, *_):
      pass
  vendor = SimpleNamespace(_Monitor=Monitor)
  runner.enable_phase_observation(vendor, tmp_path)
  monitor = vendor._Monitor()
  ticks = iter([1, 1.5, 2.5])
  monkeypatch.setattr(runner.time, 'monotonic', lambda: next(ticks))
  for name, observed in [('build', 'build'), ('inner', 'build'), ('other', 'other')]:
    monitor.phase_start(name, None, 5)
    assert read_report(tmp_path / 'trt-subphase.json')['name'] == observed
