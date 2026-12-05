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
