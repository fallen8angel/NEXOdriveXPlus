import hashlib
import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import nexo_n16_candidate_cache as cache
from openpilot.tools.jetson import nexo_n16_seed_candidates as candidates
from openpilot.tools.jetson import nexo_n16_upstream_audit as audit

RUNTIME = {'device': 'Orin-sm87', 'trt_version': '10.3.0',
           'device_model': cache.ORIN_NANO_MODEL, 'l4t_package': '36.4.7-test',
           'multiprocessors': 8, 'device_memory_bytes': 7990009856,
           'cuda_runtime': 12060, 'cuda_driver': 12060}


@pytest.fixture
def prepared(tmp_path):
  folder = tmp_path / 'inventory'
  folder.mkdir()
  graph = folder / 'tactic-0007.onnx'
  graph.write_bytes(b'fixture graph')
  row = {'index': 7, 'name': graph.name, 'op': 'MatMul', 'bytes': graph.stat().st_size,
         'sha256': candidates.source_digest(graph), 'signature': 'a' * 64, 'matching_nodes': 3}
  report = {'scope': 'offline_tactic_candidate_extraction',
            'source_model_sha256': candidates.SOURCE_SHA, 'patched_model_sha256': candidates.PATCHED_SHA,
            'builder_reference': candidates.BUILDER, 'shape_similarity_only': True,
            'independent_standard_ops': True, 'candidates': [row], 'total_artifact_bytes': row['bytes']}
  for key in ('timing_cache_generated', 'tactic_hits_measured', 'build_memory_fit_proven',
              'gpu_build_authorized', 'production_activation_allowed'):
    report[key] = False
  manifest = folder / 'candidate-inventory.json'
  manifest.write_text(json.dumps(report))
  pin = hashlib.sha256(manifest.read_bytes()).hexdigest()
  study = cache.prepare(folder, pin, 7, RUNTIME)
  return folder, study


def test_prepare_requires_exact_inventory_and_runtime(prepared):
  folder, study = prepared
  assert study['inventory_verified'] is True
  assert study['gpu_build_authorized'] is False
  with pytest.raises(ValueError, match='manifest SHA256'):
    cache.prepare(folder, '0' * 64, 7, RUNTIME)
  with pytest.raises(ValueError, match='runtime'):
    cache.prepare(folder, study['inventory_sha256'], 7, dict(RUNTIME, trt_version='10.4.0'))
  with pytest.raises(ValueError, match='not in'):
    cache.prepare(folder, study['inventory_sha256'], 8, RUNTIME)
  (folder / 'tactic-0007.onnx').write_bytes(b'wrong')
  with pytest.raises(ValueError, match='SHA256 mismatch'):
    cache.prepare(folder, study['inventory_sha256'], 7, RUNTIME)


@pytest.fixture
def fake_worker(monkeypatch, tmp_path):
  # CPU-only fakes: demonstrate dispatch and fail-closed contract, not TRT execution.
  vendor_path = tmp_path / 'build.py'
  vendor_path.write_text('fixture')
  vendor = SimpleNamespace(__file__=str(vendor_path), strongly_typed_only=lambda: False)
  monkeypatch.setattr(audit, 'blob_id', lambda _: candidates.BUILDER)
  events = []
  monkeypatch.delitem(sys.modules, 'jetlink.onnx_patch', raising=False)
  @contextmanager
  def bounded(v, tactic, **kwargs):
    assert v is vendor and tactic == 256 and kwargs['verify_lean_level'] == 3
    assert kwargs['no_compilation_cache'] is True
    kwargs['on_verified']()
    if kwargs.get('on_precision_verified') is not None:
      if kwargs.get('strong_precision'):
        from openpilot.tools.jetson import nexo_n16_candidate_strong_precision as precision
      else:
        from openpilot.tools.jetson import nexo_n16_candidate_precision as precision
      kwargs['on_precision_verified'](dict(precision.EVIDENCE))
    yield
  def build(v, source, plan, receipt, sample, **kwargs):
    assert v is vendor and source.read_bytes() == (b'fixture graph' if kwargs['fp16'] else b'derived graph')
    assert kwargs['workspace'] == cache.WORKSPACE and kwargs['optimization_level'] == 3
    assert kwargs['verify_workspace'] is True
    if not kwargs['fp16']:
      assert receipt is None
    sample()
    mode = 'cold' if receipt is None else 'warm'
    if receipt is not None:
      assert candidates.source_digest(plan.parent / cache.NAME) == receipt['sha256']
    events.append(mode)
    patch_dir = plan.parent / 'parser'
    patch_dir.mkdir()
    patched = patch_dir / 'patched.onnx'
    sys.modules['jetlink.onnx_patch'].patch_file(str(source), str(patched))
    assert patched.read_bytes() == source.read_bytes()
    temporary_cache = plan.parent / 'timing.tmp'
    temporary_cache.write_bytes(b'cache contents ' + mode.encode())
    temporary_cache.replace(plan.parent / cache.NAME)
    (plan.parent / ('timing-cold.json' if receipt is None else 'timing-seed.json')).write_text(
      json.dumps({'accepted': True, 'initial_cache': 'empty' if receipt is None else 'seeded',
                  'empty_cache_bytes': 4, 'effective_workspace_bytes': cache.WORKSPACE}))
    plan.write_bytes(b'private plan')
    plan.with_suffix('.json').write_text('{}')
  monkeypatch.setattr(cache, 'bounded_vendor_builder', bounded)
  monkeypatch.setattr(cache, 'build_cached', build)
  return vendor, events


def run_candidate(prepared, fake_worker, stage, **kwargs):
  folder, study = prepared
  vendor, _ = fake_worker
  options = {'guard': lambda: True, 'sample': lambda: {'MemAvailable_bytes': cache.START_MIN},
             'runtime': lambda: RUNTIME}
  options.update(kwargs)
  return cache.build_private_candidate(vendor, folder, study, stage, **options)


def test_cold_warm_reuses_exact_seed_and_discards_plans(prepared, fake_worker, tmp_path):
  _, study = prepared
  cold_stage, warm_stage = tmp_path / 'cold', tmp_path / 'warm'
  cold = run_candidate(prepared, fake_worker, cold_stage)
  warm = run_candidate(prepared, fake_worker, warm_stage, seed_path=cold_stage / cache.NAME, seed=cold['output_seed'])
  assert fake_worker[1] == ['cold', 'warm']
  assert not list(tmp_path.rglob('*.plan'))
  assert warm['input_seed_sha256'] == cold['output_seed']['sha256']
  assert warm['production_activation_allowed'] is False
  monitor = {'binding': cache.binding(study), 'complete': True, 'guard_passed': True,
             'samples': 10, 'initial_available_bytes': cache.START_MIN,
             'minimum_available_bytes': cache.START_MIN - (100 << 20), 'elapsed_ms': 2000}
  result = cache.compare_pair(study, cold, warm, dict(monitor, mode='cold'),
    dict(monitor, mode='warm', minimum_available_bytes=cache.START_MIN - (50 << 20), elapsed_ms=1000))
  assert result['sampled_drop_reduction_bytes'] == 50 << 20
  assert result['elapsed_reduction_ms'] == 1000
  assert result['full_build_memory_savings_proven'] is False
  assert result['tactic_hits_measured'] is False
  with pytest.raises(ValueError, match='independent guard'):
    cache.compare_pair(study, cold, warm, dict(monitor, mode='cold', guard_passed=False), dict(monitor, mode='warm'))
  with pytest.raises(ValueError, match='exact cold'):
    cache.compare_pair(study, cold, dict(warm, input_seed_sha256='f' * 64),
                       dict(monitor, mode='cold'), dict(monitor, mode='warm'))
  with pytest.raises(ValueError, match='not comparable'):
    cache.compare_pair(study, cold, warm, dict(monitor, mode='cold'),
      dict(monitor, mode='warm', initial_available_bytes=cache.START_MIN + (33 << 20)))


@pytest.mark.parametrize('overrides,match', [
  ({'guard': lambda: False}, 'Offroad'),
  ({'sample': lambda: {'MemAvailable_bytes': cache.START_MIN - 1}}, 'reserve'),
  ({'runtime': lambda: dict(RUNTIME, cuda_driver=12070)}, 'runtime mismatch'),
])
def test_guard_runtime_admission_fail_before_builder(prepared, fake_worker, tmp_path, overrides, match):
  stage = tmp_path / 'blocked'
  with pytest.raises((ValueError, RuntimeError), match=match):
    run_candidate(prepared, fake_worker, stage, **overrides)
  assert not stage.exists() and not fake_worker[1]


def test_wrong_seed_binding_and_bytes(prepared, fake_worker, tmp_path):
  cold_stage = tmp_path / 'cold'
  cold = run_candidate(prepared, fake_worker, cold_stage)
  seed = cold['output_seed']
  path = cold_stage / cache.NAME
  wrong = dict(seed, binding=dict(seed['binding'], candidate_sha256='f' * 64))
  with pytest.raises(ValueError, match='seed identity'):
    run_candidate(prepared, fake_worker, tmp_path / 'wrong', seed_path=path, seed=wrong)
  path.write_bytes(b'x' * seed['bytes'])
  with pytest.raises(ValueError, match='SHA256 mismatch'):
    run_candidate(prepared, fake_worker, tmp_path / 'badbytes', seed_path=path, seed=seed)
  assert fake_worker[1] == ['cold']


def test_reboot_memory_drift_requires_exact_other_fields_and_host_corroboration():
  expected = dict(RUNTIME, device_memory_bytes=7990009856)
  actual = dict(expected, device_memory_bytes=7989993472)
  totals = (7990009856, 7989993472)
  out = cache.runtime_compatibility(expected, actual, reboot_memory_totals=totals)
  assert out['compatible'] and not out['exact_match']
  assert out['reboot_memory_drift_allowed'] and out['native_cache_acceptance_required']
  assert out['device_memory_delta_bytes'] == -16384
  assert out['actual_runtime'] == actual and out['expected_runtime'] == expected
  assert not cache.runtime_compatibility(expected, actual)['compatible']
  assert not cache.runtime_compatibility(expected, actual, reboot_memory_totals=(totals[0], totals[0]))['compatible']
  for key, value in (('cuda_driver', 12070), ('cuda_runtime', 12090), ('multiprocessors', 16),
                     ('device_model', 'another Orin'), ('l4t_package', '36.4.7-other')):
    assert not cache.runtime_compatibility(expected, dict(actual, **{key: value}),
                                           reboot_memory_totals=totals)['compatible']
  for delta in (-(1 << 20) - 4096, (1 << 20) + 4096, -16385, -1, -(1 << 30)):
    changed = dict(expected, device_memory_bytes=totals[0] + delta)
    assert not cache.runtime_compatibility(expected, changed,
        reboot_memory_totals=(totals[0], changed['device_memory_bytes']))['compatible']
  assert cache.runtime_compatibility(expected, expected)['exact_match']


def test_warm_uses_unchanged_provenance_with_measured_reboot_drift(prepared, fake_worker, tmp_path):
  _, study = prepared
  cold_stage = tmp_path / 'cold'
  cold = run_candidate(prepared, fake_worker, cold_stage)
  current = dict(RUNTIME, device_memory_bytes=RUNTIME['device_memory_bytes'] - (16 << 10))
  totals = (RUNTIME['device_memory_bytes'], current['device_memory_bytes'])
  with pytest.raises(ValueError, match='runtime mismatch'):
    run_candidate(prepared, fake_worker, tmp_path / 'blocked', runtime=lambda: current,
                  seed_path=cold_stage / cache.NAME, seed=cold['output_seed'])
  with pytest.raises(ValueError, match='private warm seed'):
    run_candidate(prepared, fake_worker, tmp_path / 'blocked-cold', runtime=lambda: current,
                  reboot_memory_totals=totals)
  warm = run_candidate(prepared, fake_worker, tmp_path / 'warm', runtime=lambda: current,
                       seed_path=cold_stage / cache.NAME, seed=cold['output_seed'], reboot_memory_totals=totals)
  assert fake_worker[1] == ['cold', 'warm']
  assert warm['binding'] == cold['binding']
  assert warm['input_seed_sha256'] == cold['output_seed']['sha256']
  assert warm['runtime_admission']['actual_runtime'] == current
  assert warm['runtime_admission']['reboot_memory_drift_allowed'] is True
  assert warm['production_activation_allowed'] is False


@pytest.mark.parametrize('delta', [-4096, -16384, -24576, -32768, -65536, -131072,
                                  -(1 << 20), 4096, 24576, 1 << 20])
def test_multiple_observed_and_boundary_reboot_deltas(delta):
  current = dict(RUNTIME, device_memory_bytes=RUNTIME['device_memory_bytes'] + delta)
  totals = (RUNTIME['device_memory_bytes'], current['device_memory_bytes'])
  out = cache.runtime_compatibility(RUNTIME, current, reboot_memory_totals=totals)
  assert out['compatible'] and out['reboot_memory_drift_allowed']
  assert out['classification'] == 'corroborated_boot_memory_variation'
  assert out['hardware_descriptors_match'] and out['software_versions_match']
  assert out['memory_class_match'] and out['page_aligned_memory_totals']
  assert out['native_cache_acceptance_required']


@pytest.mark.parametrize('changes', [
  {'device_model': 'Other Orin'}, {'multiprocessors': 16},
  {'device_memory_bytes': 4 << 30}, {'device_memory_bytes': 16 << 30},
  {'device_memory_bytes': 7990009857}])
def test_boot_drift_not_admitted_on_unreviewed_hardware_or_memory_class(changes):
  saved = dict(RUNTIME, **changes)
  actual = dict(saved, device_memory_bytes=saved['device_memory_bytes'] - 4096)
  out = cache.runtime_compatibility(saved, actual,
      reboot_memory_totals=(saved['device_memory_bytes'], actual['device_memory_bytes']))
  assert not out['compatible']
  assert out['classification'] == 'incompatible'


def test_native_cache_rejection_after_reboot_admission_has_no_cold_fallback(prepared, fake_worker, tmp_path, monkeypatch):
  cold_stage = tmp_path / 'cold'
  cold = run_candidate(prepared, fake_worker, cold_stage)
  current = dict(RUNTIME, device_memory_bytes=RUNTIME['device_memory_bytes'] - 24576)
  totals = (RUNTIME['device_memory_bytes'], current['device_memory_bytes'])
  calls = []
  def reject(vendor, source, plan, seed, sample, **kwargs):
    calls.append(seed)
    assert seed == cold['output_seed']
    raise RuntimeError('TensorRT rejected the existing timing cache')
  monkeypatch.setattr(cache, 'build_cached', reject)
  with pytest.raises(RuntimeError, match='TensorRT rejected'):
    run_candidate(prepared, fake_worker, tmp_path / 'warm', runtime=lambda: current,
                  seed_path=cold_stage / cache.NAME, seed=cold['output_seed'], reboot_memory_totals=totals)
  assert calls == [cold['output_seed']]
  assert fake_worker[1] == ['cold']
  assert not list(tmp_path.rglob('*.plan'))


def test_parity_rejects_cold_without_entering_builder(prepared, fake_worker, tmp_path):
  with pytest.raises(ValueError, match='explicit warm seed'):
    run_candidate(prepared, fake_worker, tmp_path / 'parity', verify_parity=True)
  assert not fake_worker[1] and not (tmp_path / 'parity').exists()


@pytest.mark.parametrize('fail', [False, True])
def test_warm_parity_plan_is_disposable(prepared, fake_worker, tmp_path, monkeypatch, fail):
  from openpilot.tools.jetson import nexo_n16_candidate_gpu_equivalence as parity
  cold_stage = tmp_path / 'cold'
  cold = run_candidate(prepared, fake_worker, cold_stage)
  seed = (cold_stage / cache.NAME).read_bytes()
  monkeypatch.setattr(parity, 'require_reviewed', lambda study: None)
  calls = []
  def inspect(study, source, plan, checkpoint):
    assert source.is_file() and plan.is_file()
    checkpoint()
    calls.append(plan)
    if fail:
      raise ValueError('synthetic parity failure')
    return {'synthetic_mock_only': True}
  monkeypatch.setattr(parity, 'execute_private', inspect)
  kwargs = dict(seed_path=cold_stage / cache.NAME, seed=cold['output_seed'], verify_parity=True)
  if fail:
    with pytest.raises(ValueError, match='synthetic parity failure'):
      run_candidate(prepared, fake_worker, tmp_path / 'warm', **kwargs)
  else:
    result = run_candidate(prepared, fake_worker, tmp_path / 'warm', **kwargs)
    assert result['parity'] == {'synthetic_mock_only': True}
  assert fake_worker[1] == ['cold', 'warm']
  assert len(calls) == 1 and not calls[0].exists()
  assert (cold_stage / cache.NAME).read_bytes() == seed


def test_precision_probe_fresh_cache_and_baseline_preserved(prepared, fake_worker, tmp_path, monkeypatch):
  from openpilot.tools.jetson import nexo_n16_candidate_gpu_equivalence as parity
  from openpilot.tools.jetson import nexo_n16_candidate_precision as precision
  cold_stage = tmp_path / 'cold'
  cold = run_candidate(prepared, fake_worker, cold_stage)
  seed_path = cold_stage / cache.NAME
  seed_bytes = seed_path.read_bytes()
  monkeypatch.setattr(parity, 'require_reviewed', lambda study: None)
  calls = []
  def inspect(study, source, plan, checkpoint):
    assert plan.exists() and source.exists()
    assert not (plan.parent / 'baseline-seed.private').exists()
    checkpoint()
    calls.append(plan)
    return {'synthetic_mock_only': True}
  monkeypatch.setattr(parity, 'execute_private', inspect)
  kwargs = dict(seed_path=seed_path, seed=cold['output_seed'], verify_parity=True, precision_probe=True)
  out = run_candidate(prepared, fake_worker, tmp_path / 'precision', **kwargs)
  assert fake_worker[1] == ['cold', 'cold']  # Fresh cache, not a baseline warm reuse.
  assert out['mode'] == 'precision_probe'
  precision.validate_probe_record(out, cold['output_seed'])
  assert out['output_seed'] is None and out['input_seed_sha256'] is None
  assert out['precision_evidence'] == precision.EVIDENCE
  assert out['parity'] == {'synthetic_mock_only': True}
  assert seed_path.read_bytes() == seed_bytes
  assert len(calls) == 1 and not calls[0].exists()
  assert not (tmp_path / 'precision' / cache.NAME).exists()
  with pytest.raises(ValueError, match='precision probe receipt'):
    precision.validate_probe_record(dict(out, baseline_seed_used=True), cold['output_seed'])
  with pytest.raises(ValueError, match='explicit private parity'):
    run_candidate(prepared, fake_worker, tmp_path / 'blocked', precision_probe=True)
  with pytest.raises(ValueError, match='warm seed'):
    run_candidate(prepared, fake_worker, tmp_path / 'blocked2', precision_probe=True, verify_parity=True)


def fake_precision_native():
  from openpilot.tools.jetson.nexo_n16_candidate_gpu_equivalence import INPUT_SHAPE, OUTPUT_SHAPE
  flags = SimpleNamespace(TF32='tf32', PREFER_PRECISION_CONSTRAINTS='prefer', OBEY_PRECISION_CONSTRAINTS='obey')
  types = SimpleNamespace(MATRIX_MULTIPLY='matmul', CONSTANT='const', SHUFFLE='shuffle', IDENTITY='identity')
  trt = SimpleNamespace(BuilderFlag=flags, LayerType=types, float16='half', float32='float')
  class Config:
    def __init__(self):
      self.flags = {'tf32', 'prefer'}
    def clear_flag(self, value):
      self.flags.discard(value)
    def set_flag(self, value):
      self.flags.add(value)
    def get_flag(self, value):
      return value in self.flags
  class Layer:
    type = types.MATRIX_MULTIPLY
    num_inputs = 2
    num_outputs = 1
    precision = None
    output = None
    @property
    def precision_is_set(self):
      return self.precision is not None
    def set_output_type(self, i, dtype):
      self.output = dtype
    def output_type_is_set(self, i):
      return self.output is not None
    def get_output_type(self, i):
      return self.output
  layer = Layer()
  inp = SimpleNamespace(shape=INPUT_SHAPE, dtype=trt.float16)
  out = SimpleNamespace(shape=OUTPUT_SHAPE, dtype=trt.float16)
  network = SimpleNamespace(num_layers=2, num_inputs=1, num_outputs=1,
      get_layer=lambda i: [SimpleNamespace(type=types.CONSTANT), layer][i],
      get_input=lambda i: inp, get_output=lambda i: out)
  return trt, Config(), network, layer


def test_fp32_matmul_constraints_and_flags_read_back():
  from openpilot.tools.jetson import nexo_n16_candidate_precision as precision
  trt, config, network, layer = fake_precision_native()
  precision.configure(trt, config)
  assert config.flags == {'obey'}
  assert precision.constrain(trt, network, config) == precision.EVIDENCE
  assert layer.precision == layer.get_output_type(0) == trt.float32
  assert network.get_output(0).dtype == trt.float16


@pytest.mark.parametrize('failure', ['tf32', 'obey', 'precision', 'output', 'io', 'topology'])
def test_fp32_probe_fails_closed_on_missing_constraints(failure):
  from openpilot.tools.jetson import nexo_n16_candidate_precision as precision
  trt, config, network, layer = fake_precision_native()
  precision.configure(trt, config)
  if failure == 'tf32':
    config.flags.add('tf32')
  elif failure == 'obey':
    config.flags.remove('obey')
  elif failure == 'precision':
    class NoPrecision(type(layer)):
      @property
      def precision_is_set(self):
        return False
    layer.__class__ = NoPrecision
  elif failure == 'output':
    layer.set_output_type = lambda i, dtype: None
  elif failure == 'io':
    network.get_output(0).dtype = trt.float32
  else:
    layer.type = 'unexpected'
  with pytest.raises((RuntimeError, ValueError)):
    precision.constrain(trt, network, config)


def test_strong_probe_uses_derived_graph_and_discards_it(prepared, fake_worker, tmp_path, monkeypatch):
  from openpilot.tools.jetson import nexo_n16_candidate_gpu_equivalence as parity
  from openpilot.tools.jetson import nexo_n16_candidate_strong_precision as strong
  cold_stage = tmp_path / 'cold'
  cold = run_candidate(prepared, fake_worker, cold_stage)
  seed_path = cold_stage / cache.NAME
  seed_bytes = seed_path.read_bytes()
  monkeypatch.setattr(parity, 'require_reviewed', lambda study: None)
  def derive(source, target):
    assert source.read_bytes() == b'fixture graph'
    target.write_bytes(b'derived graph')
    return candidates.source_digest(target)
  monkeypatch.setattr(strong, 'write_derived', derive)
  calls = []
  def inspect(study, source, plan, checkpoint, *, derived, derived_sha):
    assert source.read_bytes() == b'fixture graph'
    assert derived.read_bytes() == b'derived graph'
    assert candidates.source_digest(derived) == derived_sha
    checkpoint()
    calls.append((plan, derived))
    return {'synthetic_mock_only': True}
  monkeypatch.setattr(parity, 'execute_private', inspect)
  validated = []
  monkeypatch.setattr(strong, 'validate_probe_record', lambda record, seed: validated.append((record, seed)))
  out = run_candidate(prepared, fake_worker, tmp_path / 'strong', seed_path=seed_path,
                     seed=cold['output_seed'], verify_parity=True, precision_probe=strong.MODE)
  assert validated == [(out, cold['output_seed'])]
  assert out['precision_evidence'] == strong.EVIDENCE
  assert out['derived_graph_sha256'] == hashlib.sha256(b'derived graph').hexdigest()
  assert out['input_seed_sha256'] is None and out['output_seed'] is None
  assert out['baseline_seed_used'] is False
  assert fake_worker[1] == ['cold', 'cold']
  assert seed_path.read_bytes() == seed_bytes
  assert len(calls) == 1 and not any(path.exists() for path in calls[0])
  assert not (tmp_path / 'strong' / cache.NAME).exists()
