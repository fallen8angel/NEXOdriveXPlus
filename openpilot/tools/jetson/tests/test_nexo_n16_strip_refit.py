"""Offline-only N16 post-refit measurements and exact-weight restoration."""
import json
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import nexo_n16_prepatch_cache as cache
from openpilot.tools.jetson import nexo_n16_strip_refit as strip
from openpilot.tools.jetson import nexo_n16_trt_trial as trial
from openpilot.tools.jetson import nexo_n16_upstream_audit as audit
from openpilot.tools.jetson.tests.test_nexo_n16_upstream_audit import direct_receipt

MIB = 1024 ** 2


def test_post_refit_tail_and_one_shot_admission(tmp_path):
  # Rounded Jetson samples. File RSS is a fixture, not a measurement.
  marker = dict(state='trim_measured', native_return_observed=False, refit_finish_s=397.031602419,
                measurement={'malloc_trim_return': 1})
  rows = [dict(phase='tensorrt_engine_build', observed_monotonic=t, builder_rss_observed=True,
               native_return_observed=False, refit_finish_observed=True, MemAvailable_bytes=int(ram * MIB),
               builder_rss_bytes=int(rss * MIB), builder_RssAnon_bytes=int(anon * MIB), builder_RssFile_bytes=532*MIB)
          for t, ram, rss, anon in [(397.045, 2432.5, 3888.9, 3356), (397.113, 2372.6, 4613.9, 4081.1),
                                    (397.182, 2372.6, 4613.9, 4081.1), (397.251, 2372.6, 4615.7, 4082.9),
                                    (397.319, 2184.6, 4929.7, 4396.9), (397.39, 1950.8, 5087.6, 4555.1)]]
  window = audit.refit_window(rows + [{}], marker)
  assert window['to_peak_ms'] == 345 and window['sample_count'] == 6
  assert window['rss_growth_bytes'] / MIB == pytest.approx(1198.7)
  assert window['anonymous_growth_bytes'] / MIB == pytest.approx(1199.1)
  assert window['memavailable_drop_bytes'] / MIB == pytest.approx(481.7)
  assert not window['allocation_cause_confirmed']
  assert not audit.refit_window(rows, {})
  assert not audit.refit_window(rows[::-1], marker)
  assert not audit.refit_window([rows[0], dict(rows[1], native_return_observed=True), *rows[2:]], marker)

  stem, profile = audit.EXTRA_PROFILES['late_trim']
  minimum, peak = rows[-1]['MemAvailable_bytes'], rows[-1]['builder_rss_bytes']
  worker = dict(checked_prepatch_reused=True, cpu_prepatch_skipped=True, serialization_entry_verified=True,
                lean_builder=True, optimization_level=3, effective_optimization_level=3, late_trim_requested=True,
                tactic_dram_mib=256, workspace_mib=256, compilation_cache_disabled_verified=True,
                builder_input_sha256=cache.PATCHED_SHA)
  phase = {'tensorrt_engine_build': {'samples': 6, 'builder_rss_samples': 6}}
  report = dict(direct_receipt(), whole_carrot_probe=True, builder_profile=profile, lean_builder=True,
                no_compilation_cache=True, compilation_cache_disabled_verified=True, parser_memory_probe=False,
                gpu_parity_verified=False, production_activation_allowed=False, tactic_dram_mib=256,
                late_trim_requested=True, late_trim=marker, optimization_level=3,
                timing_cache_scope='private_scratch_no_reuse', checked_prepatch_reuse_requested=True,
                ssh_guard={'code': 'SSH_VERIFIED', 'offroad_allowed': True}, engine_build_attempted=True,
                error='N16 trial memory reserve below 2 GiB', worker_result=worker,
                whole_memory_observations={'phase_memory': phase, 'maximum_builder_rss_bytes_sampled': peak,
                                           'builder_rss_samples': 6},
                minimum_memory_available_bytes=minimum, memory_timeline_samples=6)
  timeline = dict(samples=rows, samples_taken=6, schema_version=1, scope='read_only_shared_RAM_samples_not_cuda_peak',
                  minimum_memavailable_bytes=minimum, whole_builder_rss_samples=6, group_scan_incomplete_samples=0,
                  maximum_whole_builder_rss_bytes_sampled=peak, whole_phase_memory=phase)
  (tmp_path / (stem + '-memory.json')).write_text(json.dumps(timeline))
  path = tmp_path / (stem + '-result.json')
  for override in (dict(worker_result=dict(worker, builder_input_sha256='0'*64)), dict(ssh_guard={}),
                   dict(late_trim=dict(marker, native_return_observed=True)), dict(memory_timeline_samples=5)):
    path.write_text(json.dumps(report | override))
    with pytest.raises(RuntimeError, match='matching Late Trim'):
      audit.check_strip_refit(tmp_path)
  path.write_text(json.dumps(report))
  audit.check_strip_refit(tmp_path)
  duplicate = tmp_path / (audit.EXTRA_PROFILES['strip_refit'][0] + '-memory.json')
  duplicate.symlink_to('missing')
  with pytest.raises(RuntimeError, match='already exists'):
    audit.check_strip_refit(tmp_path)
  assert json.loads(path.read_text()) == report


@pytest.mark.parametrize('fault', ['ok', 'api', 'version', 'plan', 'sha', 'writable', 'link', 'swap', 'missing',
                                   'empty', 'reserve', 'unknown', 'apply', 'parse', 'errors', 'after'])
def test_refit_exact_weights_before_inference(tmp_path, monkeypatch, fault):
  model = tmp_path / 'model.onnx'
  model.write_bytes(b'checked')
  model.chmod(0o400)
  monkeypatch.setattr(cache, 'PATCHED_BYTES', 7)
  monkeypatch.setattr(cache, 'PATCHED_SHA', trial.digest(model))
  if fault == 'link':
    alias = tmp_path / 'alias'
    alias.symlink_to(model)
    model = alias
  if fault == 'writable':
    model.chmod(0o600)
  calls = []

  class Refitter:
    weights_validation = False

    def __init__(self, engine, logger):
      assert engine.refittable and logger == 'logger'

    def get_all_weights(self):
      return [] if fault == 'empty' else ['a']

    def get_missing_weights(self):
      return ['a'] if fault == 'missing' or (fault == 'after' and 'apply' in calls) else []

    def refit_cuda_engine(self):
      assert self.weights_validation
      calls.append('apply')
      return fault != 'apply'

  class Parser:
    num_errors = int(fault == 'errors')

    def __init__(self, refitter, logger):
      assert refitter.weights_validation

    def refit_from_file(self, path):
      assert path == str(model)
      calls.append('parse')
      if fault == 'swap':
        model.rename(tmp_path / 'saved')
        model.write_bytes(b'checked')
        model.chmod(0o400)
      return fault != 'parse'

  trt = SimpleNamespace(BuilderFlag=SimpleNamespace(REFIT=1, REFIT_IDENTICAL=2, STRIP_PLAN=3),
                        __version__='10.3.0' if fault != 'version' else '10.2.0', Refitter=Refitter,
                        OnnxParserRefitter=None if fault == 'api' else Parser)
  wrapper = SimpleNamespace(engine=SimpleNamespace(refittable=fault != 'plan'), logger='logger')
  receipt = dict(strip_refit_verified=True, builder_input_sha256='0'*64 if fault == 'sha' else cache.PATCHED_SHA)

  def available():
    if fault == 'unknown':
      return None
    return trial.MEMORY_FLOOR - int(fault == 'reserve' and 'parse' in calls)

  def run():
    return strip.restore_weights(trt, wrapper, model, receipt, trial.digest, available, trial.MEMORY_FLOOR)

  if fault == 'ok':
    result = run()
    assert result['completed'] and result['refittable_weights'] == 1 and result['missing_weights'] == 0
    assert calls == ['parse', 'apply']
  else:
    with pytest.raises((RuntimeError, ValueError)):
      run()
    assert ('apply' in calls) == (fault in ('apply', 'after'))


def test_strip_configuration_rejects_generic_or_ignored_flags():
  trt = SimpleNamespace(BuilderFlag=SimpleNamespace(REFIT=1, REFIT_IDENTICAL=2, STRIP_PLAN=3))
  for active in ({1}, {2}, {3}):
    config = SimpleNamespace(set_flag=lambda _: None, get_flag=active.__contains__)
    with pytest.raises(RuntimeError):
      strip.configure_strip(trt, config)
