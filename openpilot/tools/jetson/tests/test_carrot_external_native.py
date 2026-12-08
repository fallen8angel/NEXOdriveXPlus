import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import carrot_external_native as native, carrot_external_plan as plan, carrot_external_trial as external
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import POLICY


def test_native_source_digest_and_clean_interpreter(tmp_path, monkeypatch):
  assert native.source_digest(native.SOURCES) == native.SOURCE_DIGEST
  monkeypatch.setitem(native.sys.modules, 'jetlink', object())
  with pytest.raises(ValueError, match='clean worker'):
    native.native_backend()


@pytest.mark.parametrize('fault', [None, 'patch', 'sidecar', 'short', 'full', 'threshold', 'failed', 'linked_candidate_dir'])
def test_guarded_native_build_retention_and_reimport(tmp_path, monkeypatch, fault):
  from openpilot.tools.jetson import nexo_n16_parser_memory as memory
  spec = external.trial_spec()[1]
  cache = tmp_path / 'cache'
  stage = cache / 'test'
  stage.mkdir(parents=True)
  (tmp_path / 'SOURCE_COMMIT').write_text('2'*40)
  (cache / 'last-loaded.json').write_bytes(b'unchanged')
  source = stage / 'fixture.onnx'
  source.write_bytes(b'synthetic')
  host = {'device': 'Orin-sm87', 'trt_version': '10.3.0'}
  class Backend:
    def build(self, src, path, *, report, meta_extra):
      assert src == source and meta_extra['spec'] == spec
      inner = path.parent / 'upstream-temp'
      inner.mkdir()
      (inner / 'patched.onnx').write_bytes(b'wrong' if fault == 'patch' else b'patch')
      report('patch', 1., 'patched')
      (inner / 'patched.onnx').unlink()
      inner.rmdir()
      path.write_bytes(b'plan')
      path.with_suffix('.json').write_text(json.dumps(dict(**meta_extra, **host, fp16=True, strongly_typed=False,
          optimization_level=3, backend='other' if fault == 'sidecar' else 'trt')))
  class Cache:
    def __init__(self, path, backend):
      self.engines = path / 'engines'
      self.engines.mkdir(parents=True)
    def entry(self, sha):
      path = self.engines / (sha[:16] + '.trt10.3.0.Orin-sm87.plan')
      meta = path.with_suffix('.json')
      return SimpleNamespace(path=path, meta_path=meta, meta=lambda: json.loads(meta.read_bytes()))
  monkeypatch.setattr(native, 'native_backend', lambda: (Backend(), Cache))
  monkeypatch.setattr(memory, 'host_fingerprint', lambda: {'python_packages': {}})
  monkeypatch.setattr(plan, 'runtime_identity', lambda: host)
  patched = hashlib.sha256(b'patch').hexdigest()
  monkeypatch.setattr(native, 'PATCHED_SHA', patched)
  monkeypatch.setattr(plan, 'PATCHED_SHA', patched)
  if fault in ('patch', 'sidecar'):
    with pytest.raises(ValueError):
      native.build(tmp_path, source, spec, stage)
    assert not (cache / 'engine-candidates').exists()
    return
  build = native.build(tmp_path, source, spec, stage)
  trial = {'state': 'failed' if fault == 'failed' else 'candidate_parity_passed', 'model_sha256': spec['sha256'],
           'gpu_inference_verified': True, 'gpu_parity_verified': True, 'trt_build': build,
           'short_gpu': {'frames': 3, 'policy': POLICY, 'outside_tolerance': int(fault == 'short')},
           'gpu_replay': {'frames': 140, 'policy': {} if fault == 'threshold' else POLICY, 'outside_tolerance': int(fault == 'full')}}
  if fault == 'linked_candidate_dir':
    (cache / 'engine-candidates').symlink_to(tmp_path)
  if fault in ('short', 'full', 'threshold', 'linked_candidate_dir'):
    with pytest.raises((ValueError, OSError)):
      native.retain(cache, stage, trial)
  else:
    native.retain(cache, stage, trial)
  assert not (cache / 'engines').exists()
  assert (cache / 'last-loaded.json').read_bytes() == b'unchanged'
  if fault:
    assert 'research_candidate' not in trial
    return
  ref = trial['research_candidate']
  evidence = json.loads((tmp_path / ref['path']).with_name('validation.json').read_bytes())
  assert evidence['gpu_replay']['frames'] == 140 and evidence['plan_sha256'] == build['sha256']
  dest = tmp_path / 'import'
  dest.mkdir()
  monkeypatch.setitem(native.sys.modules, 'jetlink.spec', SimpleNamespace(spec_from_onnx=lambda *_: SimpleNamespace(to_dict=lambda: spec)))
  copied = plan.import_reviewed(tmp_path, dest, source, spec, Path(ref['path']), ref['provenance_sha256'])
  assert copied['sha256'] == build['sha256']
  assert (dest / 'research.plan').read_bytes() == b'plan'


@pytest.mark.parametrize('fault', [None, 'bad_receipt', 'changed_input', 'symlink', 'other_source', 'skip_check', 'unused', 'repeat'])
def test_native_split_uses_only_verified_child_output(tmp_path, monkeypatch, fault):
  source = tmp_path / 'source.onnx'
  source.write_bytes(b'original')
  patched = tmp_path / 'patched.onnx'
  patched.write_bytes(b'patch')
  sha = hashlib.sha256(b'patch').hexdigest()
  monkeypatch.setattr(native, 'PATCHED_SHA', sha)
  receipt = {'sha256': sha, 'builder_commit': native.UPSTREAM, 'prepatch_mode': 'separate_child'}
  if fault == 'bad_receipt':
    receipt['prepatch_mode'] = 'same_process'
  (tmp_path / 'onnx_prepatch.json').write_text(json.dumps(receipt))
  if fault == 'changed_input':
    patched.write_bytes(b'changed')
  if fault == 'symlink':
    patched.rename(tmp_path / 'other.onnx')
    patched.symlink_to(tmp_path / 'other.onnx')
  def original(*_args, **_kwargs):
    raise AssertionError('Original patch must not be called in the TRT child')
  patch_module = SimpleNamespace(patch_file=original)
  monkeypatch.setitem(native.sys.modules, 'jetlink', SimpleNamespace(onnx_patch=patch_module))
  target = tmp_path / 'native-cache' / 'patched.onnx'
  target.parent.mkdir()

  def build():
    with native.prepatched_input(source, tmp_path):
      if fault == 'unused':
        return
      src = tmp_path / 'wrong.onnx' if fault == 'other_source' else source
      patch_module.patch_file(str(src), str(target), check=fault != 'skip_check')
      if fault == 'repeat':
        patch_module.patch_file(str(src), str(target.parent / 'again.onnx'))
      assert target.read_bytes() == b'patch'
      assert target.stat().st_ino == patched.stat().st_ino

  if fault:
    with pytest.raises(ValueError):
      build()
  else:
    build()
  assert patch_module.patch_file is original
  assert source.read_bytes() == b'original'


def test_native_split_prepatch_receipt(tmp_path, monkeypatch):
  source = tmp_path / 'source.onnx'
  source.write_bytes(b'original')
  sha = hashlib.sha256(b'patch').hexdigest()
  monkeypatch.setattr(native, 'PATCHED_SHA', sha)
  monkeypatch.setattr(native, 'use_native_sources', lambda: None)
  def patch_file(src, dst):
    assert Path(src) == source
    Path(dst).write_bytes(b'patch')
  monkeypatch.setitem(native.sys.modules, 'jetlink.onnx_patch', SimpleNamespace(patch_file=patch_file))
  proof = native.prepatch(source, tmp_path)
  assert proof == {'sha256': sha, 'builder_commit': native.UPSTREAM, 'prepatch_mode': 'separate_child'}
  assert (tmp_path / 'patched.onnx').stat().st_mode & 0o777 == 0o400
  with pytest.raises(ValueError, match='fresh private'):
    native.prepatch(source, tmp_path)


@pytest.mark.parametrize('fault', [None, 'missing', 'changed', 'rejected'])
def test_native_seeded_build_private_seed_and_upstream_options(tmp_path, monkeypatch, fault):
  from openpilot.tools.jetson import carrot_external_timing as timing
  from openpilot.tools.jetson import nexo_n16_parser_memory as memory
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  import contextlib

  spec = external.trial_spec()[1]
  stage = tmp_path / 'scratch'
  stage.mkdir()
  (tmp_path / 'SOURCE_COMMIT').write_text('2' * 40)
  source = stage / 'model.onnx'
  source.write_bytes(b'fixture')
  engines = tmp_path / 'cache/engines'
  engines.mkdir(parents=True)
  original = b'header-and-tactics'
  (engines / timing.NAME).write_bytes(original)
  if fault != 'missing':
    timing.snapshot_seed(tmp_path, stage)
  if fault == 'changed':
    (stage / timing.NAME).write_bytes(b'x' * len(original))
  runtime = {'device': 'Orin-sm87', 'trt_version': '10.3.0'}
  monkeypatch.setattr(memory, 'host_fingerprint', lambda: {'python_packages': {}})
  monkeypatch.setattr(memory, 'process_snapshot', lambda: {})
  monkeypatch.setattr(plan, 'runtime_identity', lambda: runtime)
  monkeypatch.setattr(native, 'prepatched_input', lambda *args: contextlib.nullcontext())
  patch = hashlib.sha256(b'patch').hexdigest()
  monkeypatch.setattr(native, 'PATCHED_SHA', patch)
  (stage / 'onnx_prepatch.json').write_text(json.dumps({'sha256': patch}))

  class Cache:
    def __init__(self, path, backend):
      self.engines = path / 'engines'
      self.engines.mkdir(parents=True)
    def entry(self, sha):
      path = self.engines / (sha[:16] + '.trt10.3.0.Orin-sm87.plan')
      meta = path.with_suffix('.json')
      return SimpleNamespace(path=path, meta_path=meta, meta=lambda: json.loads(meta.read_bytes()))

  built = []
  def build(src, target, *, timing_cache, **opts):
    assert src == source and opts['optimization_level'] == 3 and opts['fp16'] is True
    assert opts['workspace'] == 512 << 20 and opts['meta_extra'] == {'spec': spec}
    assert timing_cache.parent == target.parent and timing_cache.read_bytes() == original
    cfg = SimpleNamespace(builder_optimization_level=3, get_memory_pool_limit=lambda _: opts['workspace'],
                          create_timing_cache=lambda blob: SimpleNamespace(serialize=lambda: blob or b'header'),
                          set_timing_cache=lambda cache, **kw: fault != 'rejected')
    vendor._load_timing_cache(cfg, timing_cache)
    built.append(True)
    target.write_bytes(b'candidate-plan')
    target.with_suffix('.json').write_text(json.dumps(dict(spec=spec, **runtime, fp16=True,
        strongly_typed=False, optimization_level=3, backend='trt')))
  vendor = SimpleNamespace(workspace_bytes=lambda: 512 << 20, timing_cache_path=lambda parent: parent / timing.NAME,
                           trt=SimpleNamespace(MemoryPoolType=SimpleNamespace(WORKSPACE=1)),
                           _load_timing_cache=None, build_engine=build)
  monkeypatch.setitem(native.sys.modules, 'jetlink.server.backends.trt', SimpleNamespace(build=vendor))
  monkeypatch.setattr(native, 'native_backend', lambda: (object(), Cache))
  if fault is not None:
    with pytest.raises((ValueError, RuntimeError)):
      native.build(tmp_path, source, spec, stage, split=True, seeded=True)
    assert not built and not (stage / 'research.plan').exists()
  else:
    proof = native.build(tmp_path, source, spec, stage, split=True, seeded=True)
    assert built == [True] and proof['sha256'] == hashlib.sha256(b'candidate-plan').hexdigest()
    assert read_report(stage / 'timing-seed.json')['accepted'] is True
    assert (stage / 'research.plan').read_bytes() == b'candidate-plan'
  assert (engines / timing.NAME).read_bytes() == original
  assert vendor._load_timing_cache is None
  assert not (tmp_path / 'cache/engine-candidates').exists()


@pytest.mark.parametrize('fault', [None, 'workspace', 'cache', 'existing_private_seed', 'reserve'])
def test_cold512_private_empty_cache_and_checked_workspace(tmp_path, monkeypatch, fault):
  from openpilot.tools.jetson import carrot_external_timing as timing
  from openpilot.tools.jetson import nexo_n16_parser_memory as memory, nexo_n16_trt_trial as trial
  from openpilot.tools.jetson.nexo_n16_diagnostics import read_report
  import contextlib

  stage = tmp_path / 'scratch'
  stage.mkdir()
  (tmp_path / 'SOURCE_COMMIT').write_text('2' * 40)
  source = stage / 'model.onnx'
  source.write_bytes(b'model')
  spec = external.trial_spec()[1]
  runtime = {'device': 'Orin-sm87', 'trt_version': '10.3.0'}
  monkeypatch.setattr(memory, 'host_fingerprint', lambda: {'python_packages': {}})
  monkeypatch.setattr(memory, 'process_snapshot', lambda: {})
  monkeypatch.setattr(plan, 'runtime_identity', lambda: runtime)
  monkeypatch.setattr(trial, 'mem_available', lambda: (1 if fault == 'reserve' else 7) << 30)
  monkeypatch.setattr(native, 'prepatched_input', lambda *args: contextlib.nullcontext())
  (stage / 'onnx_prepatch.json').write_text(json.dumps({'sha256': native.PATCHED_SHA}))
  production = tmp_path / 'cache/engines'
  production.mkdir(parents=True)
  (production / 'old.plan').write_bytes(b'keep')
  if fault == 'existing_private_seed':
    (stage / timing.NAME).write_bytes(b'not-empty')

  class Cache:
    def __init__(self, path, backend):
      self.engines = path / 'engines'
      self.engines.mkdir(parents=True)
    def entry(self, sha):
      path = self.engines / (sha[:16] + '.trt10.3.0.Orin-sm87.plan')
      meta = path.with_suffix('.json')
      return SimpleNamespace(path=path, meta_path=meta, meta=lambda: json.loads(meta.read_bytes()))

  built = []
  def build(src, target, *, timing_cache, **opts):
    assert src == source and opts['workspace'] == 512 << 20
    assert opts['optimization_level'] == 3 and opts['fp16'] is True
    assert not timing_cache.exists() and timing_cache.parent == target.parent
    cfg = SimpleNamespace(builder_optimization_level=3,
                          get_memory_pool_limit=lambda _: 256 << 20 if fault == 'workspace' else 512 << 20,
                          create_timing_cache=lambda blob: SimpleNamespace(serialize=lambda: blob or b'header'),
                          set_timing_cache=lambda cache, **kw: fault != 'cache')
    vendor._load_timing_cache(cfg, timing_cache)
    built.append(True)
    target.write_bytes(b'candidate-plan')
    target.with_suffix('.json').write_text(json.dumps(dict(**opts['meta_extra'], **runtime, fp16=True,
        strongly_typed=False, optimization_level=3, backend='trt')))
  vendor = SimpleNamespace(timing_cache_path=lambda parent: parent / timing.NAME,
                           trt=SimpleNamespace(MemoryPoolType=SimpleNamespace(WORKSPACE=1)),
                           _load_timing_cache=None, build_engine=build)
  monkeypatch.setitem(native.sys.modules, 'jetlink.server.backends.trt', SimpleNamespace(build=vendor))
  monkeypatch.setattr(native, 'native_backend', lambda: (object(), Cache))
  if fault is None:
    proof = native.build(tmp_path, source, spec, stage, split=True, cold512=True)
    assert built == [True] and proof['sha256'] == hashlib.sha256(b'candidate-plan').hexdigest()
    receipt = read_report(stage / 'timing-cold.json')
    assert receipt['initial_cache'] == 'empty' and receipt['accepted'] is True
    assert receipt['effective_workspace_bytes'] == 512 << 20
    assert (stage / 'research.plan').read_bytes() == b'candidate-plan'
  else:
    with pytest.raises((ValueError, RuntimeError)):
      native.build(tmp_path, source, spec, stage, split=True, cold512=True)
    assert not built and not (stage / 'research.plan').exists()
  assert vendor._load_timing_cache is None
  assert list(production.iterdir()) == [production / 'old.plan']
  assert (production / 'old.plan').read_bytes() == b'keep'
  assert not (tmp_path / 'cache/engine-candidates').exists()


def test_cold512_rejects_mixed_or_unpatched_profiles(tmp_path):
  for options in ({'cold512': True}, {'cold512': True, 'seeded': True, 'split': True}):
    with pytest.raises(ValueError, match='cannot be combined'):
      native.build(tmp_path, None, None, tmp_path, **options)
