"""Native builder boundary is simulated. No GPU, driving or panel claims."""
import hashlib
import sys
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import onnx
import pytest

from openpilot.tools.jetson import engine_experiments as experiments, fe_gelu as fe, fe_study as study
from openpilot.tools.jetson.tests.test_fe_study import proof
from openpilot.tools.jetson.tests.test_trt_diagnostics import builder  # noqa: F401
from openpilot.tools.nexo_usb import fe_bench


@pytest.mark.parametrize('fault', ['exact', 'below', 'missing', 'boolean', 'incomplete', 'one', 'before',
                                   'after_build', 'after', 'parser', 'preload', 'missing_preload', 'reference'])
def test_worker_reserve_independent_of_watchdog(fault):
  result = proof()
  row = result['trials'][0]
  monitor = row['build_memory']
  monitor['host_memavailable_min_bytes'] = 2 << 30
  if fault == 'below':
    monitor['host_memavailable_min_bytes'] -= 1024
  elif fault == 'missing':
    del row['build_memory']
  elif fault == 'boolean':
    monitor['host_memavailable_min_bytes'] = True
  elif fault == 'incomplete':
    monitor['incomplete'] = True
  elif fault == 'one':
    monitor['samples'] = 1
  elif fault in ('before', 'after_build', 'after'):
    row['memory_' + fault]['MemAvailable_bytes'] = (2 << 30) - 1024
  elif fault == 'missing_preload':
    del row['preload_heap']
  elif fault in ('parser', 'preload'):
    row[fault + '_heap']['available_after_kib'] = (2 << 20) - 1
  elif fault == 'reference':
    result['heap']['reference']['available_before_kib'] = (2 << 20) - 1
  report = study.verdict(result)
  for flag in ('memory_profile_verified', 'synthetic_passed', 'gpu_bit_exact'):
    assert report[flag] is (fault == 'exact')
  if fault in ('below', 'before', 'after_build'):
    assert report['build_min_mib'] == 2047
  if fault != 'exact':
    assert report['reason'] == 'RAM_FLOOR' and 'output_sha256' not in report


BUILD_MARKS = ['builder_before_create_bytes', 'parser_before_parse_bytes', 'parser_before_release_bytes',
               'plan_before_hash_bytes', 'plan_before_write_bytes', 'plan_after_write_bytes']


@pytest.mark.parametrize('step', BUILD_MARKS)
@pytest.mark.parametrize('available', [None, True, (2 << 30) - 1024, 2 << 30, 17 << 30])
def test_build_checkpoints_survive_later_recovery(step, available):
  result = proof()
  stats = result['trials'][0]['build_memory']
  if available is None:
    del stats[step]
  else:
    stats[step] = available
  report = study.verdict(result)
  assert report['synthetic_passed'] is (available == 2 << 30)
  if available in ((2 << 30) - 1024, 2 << 30):
    assert report['build_min_mib'] == available >> 20


@pytest.mark.parametrize('fault', ['plan', 'deserialized', 'context', 'min', 'missing', 'unreadable', 'short', 'lost', 'later'])
def test_load_low_water_checked_again_after_recovery(fault):
  result = proof()
  row = result['trials'][0]
  row['postload_available_bytes'] = 3 << 30
  low = (2 << 30) - 1024
  if fault in row['load_checkpoints']:
    row['load_checkpoints'][fault] = low
  elif fault == 'min':
    row['load_memory']['host_memavailable_min_bytes'] = low
  elif fault == 'missing':
    del row['load_checkpoints']['deserialized']
  elif fault == 'unreadable':
    row['load_checkpoints']['plan'] = None
  elif fault == 'short':
    row['load_memory']['samples'] = 1
  elif fault == 'lost':
    row['load_memory']['incomplete'] = True
  else:
    del row['load_memory']
  report = study.verdict(result)
  assert report['reason'] == 'RAM_FLOOR' and not report['gpu_bit_exact'] and not report['synthetic_passed']
  assert 'output_sha256' not in report
  if fault in ('plan', 'deserialized', 'context', 'min'):
    assert report['load_min_mib'] == 2047 and report['postload_ram_mib'] == 3072
  else:
    assert 'load_min_mib' not in report


def test_partial_load_guard_is_not_lost_on_constructor_failure(capsys):
  result = proof()
  row = result['trials'][0]
  del row['gpu_replay'], row['postload_available_bytes'], row['load_checkpoints']['context']
  row['load_checkpoints']['deserialized'] = (2 << 30) - 1024
  row.update(state='failed', failed_phase='loading')
  report = study.verdict(result)
  assert 'load_min_mib' not in report and report['sampled_load_min_mib'] == 2047 and report['reason'] == 'RAM_FLOOR'
  with pytest.raises(fe_bench.Stop, match='RAM_FLOOR'):
    fe_bench.summarize(report, True)
  assert '역직렬화 직후 여유 RAM 2047 MiB' in capsys.readouterr().out


@pytest.mark.parametrize('fault', ['none', 'below', 'missing', 'boolean', 'final', 'heap', 'supervisor', 'preload', 'missing_preload',
                                   'missing_postload', 'postload', 'load_low', 'load_missing', 'load_step', 'load_invalid', 'load_partial',
                                   'build_step', 'build_invalid', 'build_partial', 'builder_missing', 'entry_low',
                                   'inference_missing', 'inference_low', 'inference_lost', 'inference_wrong', 'inference_partial'])
def test_terminal_rechecks_reserve(fault, capsys):
  report = dict(study.verdict(proof()), phase='complete', driving_approved=False, production_cache_published=False,
                model_verified=True, display_only=True, reverse_offroad=True, missing=[], ram_mib=6656, required_mib=6656,
                entry_ram_stage='pre_fork', entry_ram_kib=6656 << 10,
                memory_samples=3, stable_samples=3, entry_min_mib=6656, entry_available_bytes=[6656 << 20]*3,
                min_ram_mib=2048, build_min_mib=2048, free_mib=4096, required_free_mib=4096)
  if fault == 'none':
    fe_bench.summarize(report, True)
    text = capsys.readouterr().out
    assert '합성 입력 시험 통과' in text and '임시 엔진 로드 직후 여유 RAM 2048 MiB' in text
    return
  if fault == 'missing':
    del report['build_min_mib']
  elif fault == 'missing_preload':
    del report['heap']['preload']
  elif fault == 'missing_postload':
    del report['postload_ram_mib']
  elif fault == 'inference_missing':
    del report['inference_min_mib']
  elif fault == 'inference_low':
    report['inference_checkpoints_mib']['warm'] = 2047
  elif fault == 'inference_lost':
    del report['inference_checkpoints_mib']['replay']
  elif fault == 'inference_wrong':
    report['inference_min_mib'] = 2049
  elif fault == 'inference_partial':
    report['sampled_inference_min_mib'] = 2048
  elif fault == 'postload':
    report['postload_ram_mib'] = 2047
  elif fault == 'builder_missing':
    del report['build_checkpoints_mib']['builder']
  elif fault == 'entry_low':
    report['build_checkpoints_mib']['parse_entry'] = 2047
  elif fault == 'build_step':
    del report['build_checkpoints_mib']['parser']
  elif fault == 'build_invalid':
    report['build_checkpoints_mib']['plan'] = 2047
  elif fault == 'build_partial':
    report['sampled_build_min_mib'] = 2048
  elif fault == 'load_low':
    report['load_min_mib'] = 2047
  elif fault == 'load_missing':
    del report['load_min_mib']
  elif fault == 'load_step':
    del report['load_checkpoints_mib']['context']
  elif fault == 'load_invalid':
    report['load_checkpoints_mib']['deserialized'] = 2047
  elif fault == 'load_partial':
    report['sampled_load_min_mib'] = 2048
  elif fault in ('heap', 'preload'):
    report['heap']['cpu' if fault == 'heap' else 'preload']['available_after_kib'] = (2 << 20) - 1
  elif fault == 'final':
    report['final_ram_mib'] = 2047
  elif fault == 'supervisor':
    report['min_ram_mib'] = 2047
  else:
    report['build_min_mib'] = True if fault == 'boolean' else 2047
  with pytest.raises(fe_bench.Stop, match='2 GiB'):
    fe_bench.summarize(report, True)
  assert '시험 통과' not in capsys.readouterr().out


@pytest.mark.parametrize('key,value', [
  ('entry_ram_stage', None), ('entry_ram_stage', 'sample_3'), ('entry_ram_kib', True), ('entry_ram_kib', None),
  ('entry_ram_kib', (6656 << 10) - 1), ('entry_ram_kib', (7000 << 10) - 1), ('entry_ram_kib', 17 << 20),
  ('entry_min_mib', None), ('entry_min_mib', 6657), ('stable_samples', True), ('memory_samples', 4),
  ('entry_available_bytes', []), ('entry_available_bytes', [6656 << 20, (6656 << 20) - 1, 6656 << 20]),
  ('entry_available_bytes', [6656 << 20, True, 6656 << 20]), ('entry_available_bytes', [6656 << 20, 17 << 30, 6656 << 20]),
])
def test_terminal_rechecks_consecutive_headroom(key, value, capsys):
  from openpilot.tools.jetson.tests.test_fe_profile import paced_reply
  report = paced_reply()
  if value is None:
    del report[key]
  else:
    report[key] = value
  with pytest.raises(fe_bench.Stop, match='연속'):
    fe_bench.summarize(report, True, paced=True)
  assert '시험 통과' not in capsys.readouterr().out


@pytest.mark.parametrize('stage', ['sample_1', 'sample_2', 'sample_3', 'pre_fork'])
def test_terminal_shows_exact_entry_deficit_and_missing_read(stage, capsys):
  reply = dict(reason='RAM_RESERVE', required_mib=6656, entry_ram_stage=stage, ram_mib=6535,
               entry_ram_kib=(6536 << 10) - 1)
  with pytest.raises(fe_bench.Stop, match='RAM_RESERVE'):
    fe_bench.summarize(reply, True)
  text = capsys.readouterr().out
  assert '122881 KiB' in text and '최소 121 MiB' in text
  assert ('독립' if stage == 'pre_fork' else f'연속 표본 {stage[-1]}') in text
  del reply['entry_ram_kib'], reply['ram_mib']
  with pytest.raises(fe_bench.Stop, match='RAM_RESERVE'):
    fe_bench.summarize(reply, True)
  text = capsys.readouterr().out
  assert '가용 RAM 미확인' in text and '최소' not in text


def test_bad_build_sample_is_not_erased_by_recovery(monkeypatch):
  values = iter(('MemTotal: 8388608 kB\nMemAvailable: 4000000 bytes', 'MemTotal: 8388608 kB\nMemAvailable: 3100000 kB'))
  monkeypatch.setattr(experiments, 'Path', lambda _: SimpleNamespace(read_text=lambda: next(values)))
  with experiments.build_memory() as stats:
    assert stats['incomplete'] is True
  assert stats['incomplete'] is True and stats['host_memavailable_min_bytes'] == 3100000 * 1024


def test_parser_never_admits_the_previous_sample_during_a_stalled_read(monkeypatch):
  entered, release = threading.Event(), threading.Event()

  def read():
    if threading.current_thread().name == 'nexo-build-memory':
      entered.set()
      if not release.wait(5):
        raise OSError('simulated stalled read')
      return 'MemTotal: 8388608 kB\nMemAvailable: 2097151 kB'
    return 'MemTotal: 8388608 kB\nMemAvailable: 3145728 kB'

  monkeypatch.setattr(experiments, 'Path', lambda _: SimpleNamespace(read_text=read))
  with experiments.build_memory() as stats:
    assert entered.wait(3)
    try:
      # The same guard runs just before the vendor's build_serialized_network.
      assert experiments._sampled_minimum(stats, 1) is None
    finally:
      release.set()
  assert stats['host_memavailable_min_bytes'] == (2 << 30) - 1024
  assert stats['incomplete'] is True


@pytest.mark.parametrize('invalid', ['2097152 bytes\nMemTotal: 8388608 kB', '2097152 kB\nMemAvailable: 1 kB\nMemTotal: 8388608 kB',
                                     '16777217 kB\nMemTotal: 16777218 kB', '3145728 kB\nMemTotal: 3145727 kB', '3145728 kB', ''])
def test_inconsistent_memory_read_cannot_hide_behind_valid_minimum(monkeypatch, invalid):
  bad = 'MemAvailable: ' + invalid
  values = iter((bad, 'MemTotal: 8388608 kB\nMemAvailable: 3145728 kB', bad))
  monkeypatch.setattr(experiments, 'Path', lambda _: SimpleNamespace(read_text=lambda: next(values)))
  monkeypatch.setitem(sys.modules, 'jetlink.server.backends.trt', None)
  snapshot = experiments.memory_snapshot()
  with experiments.build_memory() as stats:
    assert experiments._sampled_minimum(stats, 1) == 3 << 30
  assert experiments._sampled_minimum(stats, 2) is None
  baseline = {'MemAvailable_bytes': 3 << 30}
  assert experiments.fe_build_minimum(dict(memory_before=snapshot, memory_after_build=baseline,
                                           build_memory=dict(samples=2, host_memavailable_min_bytes=3 << 30,
                                                             builder_before_create_bytes=3 << 30, parser_before_parse_bytes=3 << 30,
                                                             parser_before_release_bytes=3 << 30, plan_before_hash_bytes=3 << 30,
                                                             plan_before_write_bytes=3 << 30, plan_after_write_bytes=3 << 30))) is None


def test_dead_sampler_does_not_certify_recovered_boundaries(monkeypatch):
  failure = threading.Event()

  def read():
    if threading.current_thread().name == 'nexo-build-memory':
      failure.set()
      raise RuntimeError('simulated observer error')
    return 'MemTotal: 8388608 kB\nMemAvailable: 3145728 kB'

  monkeypatch.setattr(experiments, 'Path', lambda _: SimpleNamespace(read_text=read))
  with experiments.build_memory() as stats:
    assert failure.wait(3)
  assert stats['samples'] == 2
  assert experiments._sampled_minimum(stats, 2) is None


def test_interrupted_build_preserves_diagnostic_only(capsys):
  result = proof()
  row = result['trials'][0]
  del row['gpu_replay'], row['memory_after_build']
  row.update(failed_phase='building', state='failed')
  row['build_memory'].update(host_memavailable_min_bytes=(2 << 30) - 1024)
  report = study.verdict(result)
  assert report['reason'] == 'RAM_FLOOR' and report['sampled_build_min_mib'] == 2047
  assert not report['synthetic_passed'] and 'build_min_mib' not in report
  with pytest.raises(fe_bench.Stop, match='RAM_FLOOR'):
    fe_bench.summarize(report, True)
  assert '2047 MiB · 일부 표본만 확인' in capsys.readouterr().out


@pytest.mark.parametrize('fault', ['reference', 'candidate', 'digest', 'parser', 'rss', 'precision', 'opt'])
def test_require_complete_evidence(fault):
  result = proof()
  row = result['trials'][0]
  if fault == 'reference':
    row['gpu_replay']['reference_outputs_sha256'] = 'b'*64
  elif fault == 'candidate':
    del result['cpu_replay']['candidate_outputs_sha256']
  elif fault == 'digest':
    for run in (row['gpu_replay'], result['cpu_replay']):
      run.update(reference_outputs_sha256='invalid', candidate_outputs_sha256='invalid')
  elif fault == 'parser':
    del row['parser_heap']
  elif fault == 'rss':
    result['heap']['cpu']['rss_after_kib'] = True
  elif fault == 'precision':
    row['fp16_flag'] = True
  else:
    row['optimization_level'] = True
  check = study.verdict(result)
  assert not check['synthetic_passed']
  assert not check['same_outputs'] or not check['memory_profile_verified']


@pytest.mark.parametrize('stage', ['export', 'reference', 'cpu'])
@pytest.mark.parametrize('edge', ['before', 'after'])
def test_cpu_trim_dip_blocks_next_phase_and_survives_failed_continuous_handoff(stage, edge, monkeypatch, tmp_path):
  import io
  phases = ['export', 'reference', 'cpu', 'history']
  events = []
  floor = 2 << 20
  report = proof()['cpu_replay']

  def trim():
    mark = dict(rss_before_kib=64000, rss_after_kib=32000, available_before_kib=floor, available_after_kib=floor)
    if events[-1] == stage:
      mark['available_' + edge + '_kib'] -= 1
    return mark

  monkeypatch.setattr(fe, 'release_unused', trim)
  monkeypatch.setattr(fe, 'require_reserve', lambda: None)  # Immediate recovery after trim.
  monkeypatch.setattr(fe, 'export', lambda *_: events.append('export') or {})
  monkeypatch.setattr(fe, 'reference', lambda *a, **kw: events.append('reference') or ({}, SimpleNamespace(to_dict=dict), {}, ()))
  monkeypatch.setattr(fe, 'cpu_check', lambda *a, **kw: events.append('cpu') or report)
  history = SimpleNamespace(check_budget=lambda: None, write=lambda *_: events.append('history'))
  stream = io.BytesIO()
  fe._cpu_payload(stream, tmp_path, tmp_path, history=history)
  assert events == phases[:phases.index(stage)+1]
  result = {}
  with pytest.raises(MemoryError):
    fe._consume_cpu(stream, tmp_path, tmp_path, result, history=history)
  verdict = study.verdict(result, paced='continuous')
  assert verdict['reason'] == 'RAM_FLOOR' and not verdict['synthetic_passed']
  assert verdict['heap'][stage]['available_' + edge + '_kib'] == floor - 1


def test_reject_before_trt(monkeypatch, tmp_path):
  monkeypatch.setitem(sys.modules, 'tensorrt', None)
  monkeypatch.setattr(fe, 'export', lambda *_: {})
  monkeypatch.setattr(fe, 'reference', lambda *a, **kw: object())
  monkeypatch.setattr(fe, 'cpu_check', lambda *a, **k: {})
  monkeypatch.setattr(fe, 'require_reserve', lambda: None)
  result = {}
  with pytest.raises(ValueError, match='CPU parity'):
    fe.prepare_comparison(tmp_path, tmp_path, result)
  assert set(result['heap']) == {'export', 'reference', 'cpu'}
  assert all(min(mark.values()) > 0 for mark in result['heap'].values())


FE_BUILD_EDGES = ('trim', 'serialize', 'plugins', 'network', 'onnx', 'settings')


@pytest.mark.parametrize('fault', ['none', 'threads', 'tf32', 'workspace', 'ram', 'parse', 'parser_low',
                                   'during_parse', 'lost_sample', 'no_samples', 'at_floor',
                                   'link_before', 'link_after', 'link_replace', 'link_alias',
                                   *(f'{edge}_{condition}' for edge in FE_BUILD_EDGES
                                     for condition in ('dip', 'missing', 'sample', 'lost', 'floor', 'short', 'paced', 'continuous',
                                                       'short_ok', 'paced_ok', 'continuous_ok')),
                                   'plugins_false', 'plugins_void', 'plugins_integer',
                                   *(f'digest_{stage}_{margin}' for stage in range(3) for margin in ('short', 'exact')),
                                   'budget_config', 'budget_config_long', 'plan_budget_load', 'plan_budget_load_long',
                                   'plan_budget_context', 'plan_budget_context_long', 'plan_budget_ok', 'plan_budget_ok_long',
                                   'missing_tf32', 'invalid_fp16', 'missing_timing', 'invalid_compilation',
                                   'invalid_opt', 'invalid_aux', 'invalid_thread', 'invalid_workspace', 'invalid_tactic',
                                   'builder_dip', 'builder_missing', 'entry_dip', 'entry_missing',
                                   'builder_sample', 'entry_sample', 'builder_lost', 'entry_lost',
                                   'parse_dip', 'parse_missing', 'parse_stale', 'parse_lost_live', 'plan_dip', 'plan_missing', 'plan_floor',
                                   'plan_short', 'plan_flip', 'plan_empty', 'plan_strided',
                                   *(f'plan_reload_{stage}_{change}' for stage in ('preload', 'plugins', 'runtime')
                                     for change in ('replace', 'truncate', 'alias', 'removed', 'none')),
                                   'plan_hash_dip', 'plan_hash_missing', 'plan_hash_lost', 'plan_hash_sample',
                                   'plan_written_dip', 'plan_written_missing', 'plan_written_lost', 'plan_written_sample'])
def test_pinned_fe_boundary(builder, monkeypatch, tmp_path, fault):  # noqa: F811
  trt = builder['trt']
  trt.BuilderFlag.DISABLE_COMPILATION_CACHE = 'no_cache'
  trt.BuilderFlag.DISABLE_TIMING_CACHE = 'no_timing'
  trt.MemoryPoolType.TACTIC_DRAM = 'dram'
  events = []
  monitor = dict(samples=1, host_memavailable_min_bytes=3 << 30)

  class Config:
    max_aux_streams = 2

    def __init__(self):
      self.flags = {'TF32', 'FP16'}
      self.pools = {}

    def clear_flag(self, flag):
      nonlocal phase
      # A transient dip at config creation may recover at the first setter.
      if phase == 'settings':
        phase = 'config'
      if fault != 'tf32' or flag != 'TF32':
        self.flags.discard(flag)

    def get_flag(self, flag):
      nonlocal phase
      # Only the final FE precision readback checks TF32. The bounded
      # builder's earlier parser gate has already run by this point.
      if flag == 'TF32' and fault.startswith('serialize_'):
        phase = 'serialize'
        if fault == 'serialize_sample':
          monitor['host_memavailable_min_bytes'] = (2 << 30) - 1024
        if fault == 'serialize_lost':
          monitor['incomplete'] = True
      if (fault, flag) in (('missing_tf32', 'TF32'), ('missing_timing', 'no_timing')):
        return None
      if (fault, flag) in (('invalid_fp16', 'FP16'), ('invalid_compilation', 'no_cache')):
        return int(flag in self.flags)
      return flag in self.flags

    def set_flag(self, flag):
      self.flags.add(flag)

    def set_memory_pool_limit(self, kind, amount):
      if kind == 'workspace' and fault == 'invalid_opt':
        self.builder_optimization_level = True
      if kind == 'workspace' and fault == 'invalid_aux':
        self.max_aux_streams = False
      self.pools[kind] = 0 if fault == 'workspace' and kind == 'workspace' else amount

    def get_memory_pool_limit(self, kind):
      if (fault, kind) in (('invalid_tactic', 'dram'), ('invalid_workspace', 'workspace')):
        return float(self.pools[kind])
      return self.pools[kind]

    def create_timing_cache(self, value):
      return None

  phase = 'builder'
  guarded = fault.partition('_')[0] in FE_BUILD_EDGES
  waited = False
  if guarded or fault in ('parse_stale', 'parse_lost_live'):
    monitor = experiments._BuildSamples()
    monitor.update(samples=1, host_memavailable_min_bytes=3 << 30)
  plugin_calls = []
  if fault.startswith('plugins_'):
    class Logger(trt.Logger):
      def __init__(self, severity):
        nonlocal phase
        super().__init__(severity)
        # Jetlink has already logged available RAM. The next native call
        # initializes plugins before the first patch progress callback.
        phase = 'plugins'

    def initialize(logger, namespace):
      nonlocal phase
      plugin_calls.append(namespace)
      phase = 'builder'
      return {'plugins_false': False, 'plugins_void': None, 'plugins_integer': 1}.get(fault, True)

    trt.Logger = Logger
    trt.init_libnvinfer_plugins = initialize
  if fault in ('parse_stale', 'parse_lost_live'):
    class Inflight:
      def acquire(self, timeout):
        nonlocal waited
        if phase == 'parse':
          # A healthy periodic read ends just before the synchronous check.
          waited = True
          monitor['samples'] += 1
        return True

      def release(self):
        pass

    monitor.read_lock = Inflight()

  def measure():
    if waited:
      return {} if fault == 'parse_lost_live' else dict(MemAvailable_bytes=(2 << 30) - 1024)
    if fault == phase + '_sample':
      monitor['host_memavailable_min_bytes'] = (2 << 30) - 1024
    if fault == phase + '_lost':
      monitor['incomplete'] = True
    if fault == phase + '_missing':
      return {}
    return dict(MemAvailable_bytes=(2 << 30) - 1024 * (fault == phase + '_dip'))
  monkeypatch.setattr(experiments, '_host_memory', measure)
  # The three builder cross-checks are independent of the injected stage observations.
  monkeypatch.setattr(experiments, 'fe_host_memory', lambda: measure() if phase in FE_BUILD_EDGES else dict(MemAvailable_bytes=6 << 30))

  if fault.startswith('digest_'):
    from openpilot.tools.jetson import prepare_engine
    # Candidate analysis, Jetlink input link and parser handoff each read
    # the model with one fixed block. Count actual reads, not just probes.
    hashes = []
    _, index, margin = fault.split('_')
    index = int(index)
    def free():
      if len(hashes) == index:
        return dict(MemAvailable_bytes=(2 << 30) + prepare_engine.DIGEST_BLOCK_BYTES - 1024 * (margin == 'short'))
      return dict(MemAvailable_bytes=3 << 30)
    digest = prepare_engine.digest
    def checked_digest(path):
      hashes.append('model')
      return digest(path)
    def scratch(size):
      assert size == prepare_engine.DIGEST_BLOCK_BYTES
      hashes.append('parser')
      return bytearray(size)
    monkeypatch.setattr(experiments, 'fe_host_memory', free)
    monkeypatch.setattr(prepare_engine, 'digest', checked_digest)
    monkeypatch.setattr(experiments, 'bytearray', scratch, raising=False)

  if fault.startswith('link_'):
    import os
    original_link = os.link

    def change_at_link(source, target, **kwargs):
      if fault == 'link_before':
        path.write_bytes(b'changed')
      elif fault == 'link_replace':
        other = path.with_suffix('.new')
        other.write_bytes(path.read_bytes())
        other.replace(path)
      original_link(source, target, **kwargs)
      if fault == 'link_after':
        Path(target).write_bytes(b'changed')
      elif fault == 'link_alias':
        original_link(source, Path(target).with_suffix('.alias'))

    monkeypatch.setattr(os, 'link', change_at_link)

  class Parser(trt.OnnxParser):
    def __init__(self, *args):
      nonlocal phase
      phase = 'entry'
      super().__init__(*args)

    def parse_from_file(self, path):
      nonlocal phase
      phase = 'parse'
      if fault.startswith('link_'):
        events.append('unsafe_parse')
        raise RuntimeError('unverified input reached TensorRT')
      return super().parse_from_file(path)

  trt.OnnxParser = Parser

  class Native(trt.Builder):
    max_threads = 4

    def __init__(self, logger):
      nonlocal phase
      super().__init__(logger)
      # Short-lived pressure can recover before Jetlink reports parse start.
      phase = 'network'

    def create_network(self, flags):
      nonlocal phase
      network = super().create_network(flags)
      phase = 'onnx'
      return network

    def create_builder_config(self):
      nonlocal phase
      phase = 'settings' if fault.startswith('settings_') else 'config'
      if fault == 'settings_sample':
        monitor['host_memavailable_min_bytes'] = (2 << 30) - 1024
      if fault == 'settings_lost':
        monitor['incomplete'] = True
      assert path.stat().st_nlink == 1
      assert events == ['parser_trim']
      # A dip during parse can recover before either heap snapshot.
      if fault in ('during_parse', 'at_floor'):
        monitor.update(samples=2, host_memavailable_min_bytes=(2 << 30) - 1024 * (fault == 'during_parse'))
      if fault == 'lost_sample':
        monitor['incomplete'] = True
      if fault == 'no_samples':
        monitor['samples'] = 0
      if fault == 'threads':
        self.max_threads = 2
      elif fault == 'invalid_thread':
        self.max_threads = True
      return Config()

    def build_serialized_network(self, network, config):
      nonlocal phase
      phase = 'plan'
      events.append((self.max_threads, config.flags, config.pools, config.max_aux_streams))
      if fault.startswith('plan_'):
        monitor['samples'] = 2
        if fault == 'plan_strided':
          return memoryview(b'fixture-plan')[::2]
        return bytearray() if fault == 'plan_empty' else bytearray(b'fixture-plan')
      raise RuntimeError('simulated native boundary')

  def reserve():
    if fault == 'ram':
      raise RuntimeError('low memory')
    events.append('reserve')

  trt.Builder = Native
  builder['parse_ok'] = fault != 'parse'
  monkeypatch.setattr(fe, 'require_reserve', reserve)

  def change_plan(stage):
    if not fault.startswith(f'plan_reload_{stage}_'):
      return
    plan = tmp_path/'stage/experiment.plan'
    other = plan.with_suffix('.other')
    action = fault.rsplit('_', 1)[1]
    assert plan.read_bytes() == b'fixture-plan'
    if action == 'replace':
      other.write_bytes(plan.read_bytes())  # Same digest, different private file.
      other.replace(plan)
    elif action == 'truncate':
      plan.write_bytes(b'f')
    elif action == 'alias':
      other.hardlink_to(plan)
    elif action == 'removed':
      plan.unlink()

  def release_unused():
    nonlocal phase
    assert (phase.startswith('plan') if events else phase == 'parse') and path.stat().st_nlink == 1
    events.append('parser_trim' if phase == 'parse' else 'preload_trim')
    if phase == 'plan':
      change_plan('preload')
    if fault.startswith('trim_'):
      phase = 'trim'
      # The sampler can record a dip or fail during the link digest and
      # heap trim, even with two healthy heap snapshots.
      if fault == 'trim_sample':
        monitor['host_memavailable_min_bytes'] = (2 << 30) - 1024
      if fault == 'trim_lost':
        monitor['incomplete'] = True
    return dict(rss_after_kib=100, available_before_kib=(2 << 20) - (fault == 'parser_low'), available_after_kib=2 << 20)
  monkeypatch.setattr(fe, 'release_unused', release_unused)
  monkeypatch.setattr(experiments, 'memory_snapshot', lambda: dict(MemTotal_bytes=8 << 30, MemAvailable_bytes=3 << 30))
  monkeypatch.setattr(experiments, 'build_memory', lambda _, **kw: nullcontext(monitor))
  path = tmp_path/'fixture.onnx'
  onnx.save(onnx.ModelProto(), path)
  monkeypatch.setattr(fe, 'CANDIDATE', hashlib.sha256(path.read_bytes()).hexdigest())
  trial = dict(name=fe.TRIAL, onnx=str(path), sha256=fe.CANDIDATE, strict_fp32=True, fp16_flag=False,
               optimization_level=1, arithmetic_rewrite=True, full_model=True)
  vendor, result = builder['vendor'], {}
  history = None
  if guarded and fault.split('_')[1] in ('short', 'paced', 'continuous'):
    paced = {'short': False, 'paced': True, 'continuous': 'continuous'}[fault.split('_')[1]]
    deadline = study.WATCHDOG_S * 10**9
    limit = deadline - (fe.PACED_FRAMES * fe.PERIOD_NS if paced else 1)
    def clock():
      expired = 'parser_trim' in events if fault.startswith('trim_') else phase == fault.split('_')[0]
      if fault.startswith('settings_') and phase in ('config', 'plan'):
        expired = True
      return limit + int(expired and not fault.endswith('_ok'))
    monkeypatch.setattr(experiments, 'time', SimpleNamespace(monotonic_ns=clock, monotonic=lambda: clock() / 1e9))
    trial.update(paced=paced, fe_deadline_ns=deadline)
    if paced == 'continuous':
      history = SimpleNamespace(receipt={}, deadline_ns=deadline, check_budget=lambda: None)
  if 'budget_' in fault:
    deadline = study.WATCHDOG_S * 10**9
    slots = fe.PACED_FRAMES * fe.PERIOD_NS
    def clock():
      # Cross the admission boundary by one nanosecond after a real stage check.
      expired = ('config' in fault and phase == 'config' or 'load' in fault and 'preload_trim' in events
                 or 'context' in fault and 'deserialize' in events)
      return deadline - slots + (1 if expired else -1)
    monkeypatch.setattr(experiments, 'time', SimpleNamespace(monotonic_ns=clock, monotonic=lambda: clock() / 1e9))
    trial.update(paced=True, fe_deadline_ns=deadline)
    if fault.endswith('_long'):
      trial['paced'] = 'continuous'
      history = SimpleNamespace(receipt={}, deadline_ns=deadline, check_budget=lambda: None)

  def load(*args, **kwargs):
    if fault.startswith('plan_reload_'):
      from openpilot.tools.jetson.trt_observation import _reserve_fe_step
      # Mirror ObservationEngine's ordering up to the first mapped-plan check.
      events.append('logger')
      for name in ('plugins', 'runtime'):
        change_plan(name)
        _reserve_fe_step(0, kwargs['on_fe_load'])
        events.append(name)
      kwargs['on_fe_load']('plan')
    if 'budget_' in fault:
      kwargs['on_fe_load']('plan')
      events.append('deserialize')
      kwargs['on_fe_load']('deserialized')
      events.append('context')
    else:
      events.append('deserialize')
    raise RuntimeError('simulated load stop')
  if fault.startswith('plan_hash_'):
    from openpilot.tools.jetson import trt_diagnostics
    original = trt_diagnostics._serialized_plan_sha256

    def digest(plan):
      nonlocal phase
      result = original(plan)
      phase = 'plan_hash'
      return result
    monkeypatch.setattr(trt_diagnostics, '_serialized_plan_sha256', digest)
  if fault.startswith('plan_written_'):
    def committed(source, destination):
      nonlocal phase
      Path(source).rename(destination)
      phase = 'plan_written'
    monkeypatch.setattr(vendor, 'shutil', SimpleNamespace(move=committed))
  if fault in ('plan_flip', 'plan_short'):
    def move(source, destination):
      assert Path(source).read_bytes() == b'fixture-plan'
      Path(destination).write_bytes(b'fixture-plaN' if fault == 'plan_flip' else b'fixture-pla')
    monkeypatch.setattr(vendor, 'shutil', SimpleNamespace(move=move))
  # The diagnostic hash precedes the final Jetlink log read. A failure
  # there also leaves the three-read context incomplete on normal exit.
  guard = pytest.raises(MemoryError, match='Missing FE builder RAM read') if fault == 'digest_0_short' else nullcontext()
  with guard, experiments._fe_builder_reads(vendor, result):
    row, output = experiments.run_trial(trial, tmp_path/'stage', 1, builder=vendor, engine_type=load, trt=trt,
                                        workspace=vendor.workspace_bytes(), fe_reference=[object()], fe_history=history)
  if fault.startswith('digest_'):
    assert hashes == ['model', 'parser', 'parser'][:index if margin == 'short' else 3]
    assert row['state'] == 'failed' and row['failed_phase'] == 'building' and output is None
    assert path.stat().st_nlink == 1 and not row['production_cache_published']
    if margin == 'short':
      assert 'MemoryError' in row['error'] and not events
    else:
      assert 'simulated native boundary' in row['error']
    return
  assert result['builder_available_bytes'] == [int(5.2 * (1 << 30))] * 3
  assert row['state'] == 'failed' and output is None and not row['production_cache_published']
  if guarded:
    edge, condition = fault.split('_', 1)
    assert path.stat().st_nlink == 1 and not (tmp_path/'stage/experiment.plan').exists()
    allowed = condition == 'floor' or condition.endswith('_ok')
    rejected_status = condition in ('false', 'void', 'integer')
    if edge == 'plugins':
      assert plugin_calls == ([''] if allowed or rejected_status else [])
      if not allowed:
        assert 'network_flags' not in builder and not events
    elif edge in ('network', 'onnx') and not allowed:
      assert ('network_flags' in builder) is (edge == 'onnx')
      assert builder['parse_model'] is None and not events
    else:
      assert row['parser_link_released']
    if allowed:
      assert phase == 'plan' and 'simulated native boundary' in row['error']
    elif rejected_status:
      assert row['failed_phase'] == 'building' and 'plugin initialization failed' in row['error']
    else:
      expected = {'plugins': [], 'network': [], 'onnx': [], 'trim': ['parser_trim'],
                  'settings': ['parser_trim'], 'serialize': ['parser_trim', 'reserve']}
      assert phase == edge and events == expected[edge]
      if condition in ('short', 'paced', 'continuous'):
        assert 'TimeoutError' in row['error']
        assert row['failed_phase'] == ('fe_paced_budget' if paced else 'building')
      else:
        assert 'MemoryError' in row['error'] and row['failed_phase'] == 'building'
        if condition in ('lost', 'missing'):
          assert monitor.get('incomplete') is True
        else:
          assert monitor['host_memavailable_min_bytes'] == (2 << 30) - 1024
    return
  if fault.startswith('link_'):
    assert row['failed_phase'] == 'building' and not events
    assert 'ValueError' in row['error'] and 'network_flags' not in builder
    assert path.stat().st_nlink == 1 and not (tmp_path/'stage/experiment.plan').exists()
    return
  if 'budget_' in fault:
    assert any(isinstance(step, tuple) for step in events) is ('config' not in fault)
    assert ('deserialize' in events) is ('context' in fault or 'ok' in fault)
    assert ('context' in events) is ('ok' in fault)
    if 'ok' not in fault:
      assert row['failed_phase'] == 'fe_paced_budget' and row['paced_remaining_ns'] == slots - 1
    else:
      assert row['failed_phase'] == 'loading' and 'simulated load stop' in row['error']
  elif fault.startswith(('builder_', 'entry_', 'parse_', 'plan_')):
    plan = tmp_path/'stage/experiment.plan'
    if fault.startswith('plan_reload_'):
      _, _, stage, action = fault.split('_')
      assert row['failed_phase'] == 'loading' and row['serialized_plan_sha256'] == row['plan_sha256']
      if action == 'none':
        assert events[-4:] == ['logger', 'plugins', 'runtime', 'deserialize']
      else:
        assert events[-1] == {'preload': 'reserve', 'plugins': 'logger', 'runtime': 'plugins'}[stage]
        assert 'deserialize' not in events and ('ValueError' in row['error'] or 'FileNotFoundError' in row['error'])
    elif fault == 'plan_floor':
      assert plan.read_bytes() == b'fixture-plan'
      assert all(monitor[k] == 2 << 30 for k in BUILD_MARKS[3:])
      assert 'deserialize' in events
      assert row['serialized_plan_sha256'] == row['plan_sha256'] == hashlib.sha256(b'fixture-plan').hexdigest()
    elif fault.startswith(('plan_hash_', 'plan_written_')):
      assert 'deserialize' not in events and 'preload_trim' not in events
      assert row['failed_phase'] == 'building' and 'MemoryError' in row['error']
      assert plan.exists() is fault.startswith('plan_written_')
      key = 'plan_after_write_bytes' if plan.exists() else 'plan_before_write_bytes'
      assert key in monitor and monitor[key] == (None if fault.endswith('_missing') else (2 << 30) - 1024 * fault.endswith('_dip'))
    elif fault in ('plan_short', 'plan_flip', 'plan_empty', 'plan_strided'):
      assert 'deserialize' not in events
      assert row['failed_phase'] == 'building' and 'serialized FE plan' in row['error']
      if fault in ('plan_empty', 'plan_strided'):
        assert not plan.exists()
      else:
        assert row['serialized_plan_sha256'] == hashlib.sha256(b'fixture-plan').hexdigest()
    else:
      assert not plan.exists() and 'MemoryError' in row['error']
      assert row['failed_phase'] == 'building'
      assert phase == fault.split('_')[0]
      if fault in ('parse_stale', 'parse_lost_live'):
        assert waited and 'parser_trim' not in events
        assert monitor['parser_before_release_bytes'] == (None if fault == 'parse_lost_live' else (2 << 30) - 1024)
      if fault.startswith(('builder_', 'entry_')):
        assert builder['parse_model'] is None and 'parser_heap' not in row
        assert ('network_flags' in builder) is fault.startswith('entry_')
      assert any(isinstance(step, tuple) for step in events) is fault.startswith('plan_')
    assert path.stat().st_nlink == 1
  elif fault in ('none', 'at_floor'):
    assert 'simulated native boundary' in row['error'], row['error']
    assert events == ['parser_trim', 'reserve', (1, {'no_cache'}, {'dram': 256 << 20, 'workspace': 256 << 20}, 0)]
    assert row['parser_heap']['rss_after_kib'] > 0
  else:
    assert not any(isinstance(step, tuple) for step in events)
    assert ('parser_heap' in row) == (fault != 'parse')
    if fault == 'parser_low':
      assert phase == 'parse' and events == ['parser_trim']
    if fault in ('during_parse', 'lost_sample', 'no_samples'):
      assert row['failed_phase'] == 'building' and 'MemoryError' in row['error']
      assert row['parser_link_released'] and row['build_memory'] == monitor


@pytest.mark.parametrize('remaining', [-94*1024, -1, 0, 1024])
def test_live_memory_ignores_cache_swap_and_history(remaining, capsys):
  from openpilot.tools.nexo_usb import fe_check
  data = {'memtotal_kb': 8 << 20, 'memavailable_kb': 6656*1024 + remaining, 'cached_kb': 512 << 10,
          'swaptotal_kb': 1024*1024, 'swapfree_kb': 650*1024}
  reply = dict(ok=True, performance=dict(read_only=True, memory=data, processes=[]))
  fe_check.memory_detail(reply)
  output = capsys.readouterr().out
  assert ('부족' if remaining < 0 else '여유') + ' ' + str((abs(remaining)+1023)//1024) + ' MiB' in output
  assert '374.0 MiB' in output
  data['memavailable_kb'] = data['memtotal_kb'] + 1
  fe_check.memory_detail(reply)
  assert '가용 RAM 미확인' in capsys.readouterr().out


@pytest.mark.parametrize('stage', ['export', 'reference', 'cpu', 'handoff'])
def test_transient_cpu_shortfall_stops_before_cuda_import(stage, tmp_path, monkeypatch):
  import json
  import os
  def fake_comparison(source, directory, result, **options):
    snapshot = proof()
    snapshot['heap'][stage]['available_before_kib'] = (2 << 20) - 1
    result.update(cpu_replay=snapshot['cpu_replay'], heap=snapshot['heap'])
    return {}, object()

  monkeypatch.setattr(fe, 'isolated_comparison', fake_comparison)
  monkeypatch.setattr(os, 'getsid', lambda _: os.getpid())
  monkeypatch.setattr(sys, 'path', sys.path.copy())
  monkeypatch.setitem(sys.modules, 'tensorrt', None)
  experiments.worker(tmp_path, tmp_path, tmp_path, selected_trial=fe.TRIAL)
  record = json.loads((tmp_path/'result.json').read_text())
  assert record['state'] == 'failed' and record['trials'] == []
  assert record['error'].startswith('MemoryError:')
  assert study.verdict(record)['reason'] == 'RAM_FLOOR'


@pytest.mark.parametrize('key', BUILD_MARKS)
def test_build_abort_preserves_checkpoint_below_sampler(key, capsys):
  result = proof()
  row = result['trials'][0]
  del row['gpu_replay'], row['memory_after_build']
  for later in BUILD_MARKS[BUILD_MARKS.index(key)+1:]:
    del row['build_memory'][later]
  row['build_memory'][key] = (2 << 30) - 1024
  row.update(state='failed', failed_phase='building')
  report = study.verdict(result)
  assert 'build_min_mib' not in report and report['sampled_build_min_mib'] == 2047
  with pytest.raises(fe_bench.Stop, match='RAM_FLOOR'):
    fe_bench.summarize(report, True)
  assert '여유 RAM 2047 MiB' in capsys.readouterr().out


@pytest.mark.parametrize('phase', ['warm_entry', 'warm', 'benchmark', 'replay'])
@pytest.mark.parametrize('value', [None, True, 2.5, (2 << 30) - 1024, (16 << 30) + 1024])
def test_inference_reserve_rechecked_before_returning_gpu_evidence(phase, value):
  result = proof()
  checkpoints = result['trials'][0]['inference_checkpoints']
  if value is None:
    del checkpoints[phase]
  else:
    checkpoints[phase] = value
  report = study.verdict(result)
  assert not report['synthetic_passed'] and not report['gpu_bit_exact']
  assert not report['memory_profile_verified'] and report['reason'] == 'RAM_FLOOR'
  if value == (2 << 30) - 1024:
    assert report['inference_min_mib'] == 2047


def test_inference_dip_survives_teardown(capsys):
  result = proof()
  row = result['trials'][0]
  del row['gpu_replay']
  row.update(state='failed', failed_phase='synthetic_inference',
             inference_checkpoints=dict(warm_entry=3 << 30, warm=(2 << 30) - 1024))
  report = study.verdict(result)
  assert report['reason'] == 'RAM_FLOOR' and report['sampled_inference_min_mib'] == 2047
  assert 'inference_min_mib' not in report and report['final_ram_mib'] == 4096
  with pytest.raises(fe_bench.Stop, match='RAM_FLOOR'):
    fe_bench.summarize(report, True)
  assert '2047 MiB · 일부 표본만 확인' in capsys.readouterr().out


@pytest.mark.parametrize('values', [None, [], [2 << 30] * 2, [2 << 30] * 4,
                                    [3 << 30, (2 << 30) - 1024, 3 << 30], [True, 3 << 30, 3 << 30],
                                    [3 << 30, 3 << 30, 17 << 30], [2 << 30] * 3])
def test_jetlink_workspace_and_log_reads_required(values):
  result = dict(proof(), builder_available_bytes=values)
  report = study.verdict(result)
  assert report['synthetic_passed'] is (values == [2 << 30] * 3)
  if report['synthetic_passed']:
    assert report['build_min_mib'] == 2048
  else:
    assert not report['gpu_bit_exact'] and report['reason'] == 'RAM_FLOOR'


@pytest.mark.parametrize('bad', [0, None, True, 17 << 30])
def test_unreadable_builder_workspace_stops_even_if_vendor_would_use_a_default(builder, monkeypatch, bad):  # noqa: F811
  result = proof()
  vendor = builder['vendor']
  def unknown():
    return bad
  monkeypatch.setattr(vendor, 'available_bytes', unknown)
  with pytest.raises(MemoryError, match='unknown'), experiments._fe_builder_reads(vendor, result):
    vendor.workspace_bytes()
  assert vendor.available_bytes is unknown
  assert result['builder_available_bytes'] == [None] and study.verdict(result)['reason'] == 'RAM_FLOOR'


@pytest.mark.parametrize('field', ['MemAvailable', 'MemTotal', 'SwapFree'])
@pytest.mark.parametrize('bad', ['６８１５７４４ kB', '6815744\u00a0kB', '\u30006815744 kB', '6815744\x1fkB', '6815744 kB\v', '0'*14 + '6815744 kB'])
def test_host_memory_rejects_non_kernel_numbers_and_whitespace(monkeypatch, field, bad):
  rows = dict(MemTotal='8388608 kB', MemAvailable='6815744 kB', SwapFree='0 kB')
  rows[field] = bad
  sample = ''.join(f'{k}: {v}\n' for k, v in rows.items())
  monkeypatch.setattr(experiments, 'Path', lambda _: SimpleNamespace(read_text=lambda: sample))
  assert experiments._host_memory() == {}
  assert experiments.fe_host_memory() == {}


def test_host_memory_accepts_kernel_tabs_and_spaces(monkeypatch):
  sample = 'MemTotal:\t 8388608 kB\nMemAvailable:     6815744\tkB\nSwapFree: 0 kB\n'
  monkeypatch.setattr(experiments, 'Path', lambda _: SimpleNamespace(read_text=lambda: sample))
  assert experiments.fe_host_memory() == dict(MemTotal_bytes=8 << 30, MemAvailable_bytes=6656 << 20, SwapFree_bytes=0)


@pytest.mark.parametrize('recovered', [True, False])
def test_allocation_low_is_saved_even_after_recovery(tmp_path, monkeypatch, recovered):
  import json
  from openpilot.tools.jetson import trt_observation

  path = tmp_path / 'load-memory.json'
  low = (2 << 30) - 1024
  monkeypatch.setattr(experiments, '_host_memory', lambda: {'MemAvailable_bytes': 3 << 30})
  monkeypatch.setattr(experiments, 'fe_host_memory', lambda: {'MemAvailable_bytes': low})
  with experiments.build_memory(path) as stats:
    with pytest.raises(MemoryError, match='2 GiB'):
      trt_observation._reserve_fe_load(0, stats)
    if not recovered:
      monkeypatch.setattr(experiments, '_host_memory', dict)
  assert stats['host_memavailable_min_bytes'] == low
  record = json.loads(path.read_text())
  assert record['host_memavailable_min_bytes'] == low
  assert record.get('incomplete', False) is not recovered


def test_missing_allocation_read_survives_healthy_periodic_samples(tmp_path, monkeypatch):
  import json
  from openpilot.tools.jetson import trt_observation

  path = tmp_path / 'load-memory.json'
  monkeypatch.setattr(experiments, '_host_memory', lambda: {'MemAvailable_bytes': 3 << 30})
  monkeypatch.setattr(experiments, 'fe_host_memory', dict)
  with experiments.build_memory(path) as stats:
    assert experiments._sampled_minimum(stats, 1) == 3 << 30
    with pytest.raises(MemoryError, match='2 GiB'):
      trt_observation._reserve_fe_load(0, stats)
  record = json.loads(path.read_text())
  assert record['host_memavailable_min_bytes'] == 3 << 30
  assert record['incomplete'] is True
  assert experiments._sampled_minimum(record, 2) is None


@pytest.mark.parametrize('where', ('allocation', 'final'))
@pytest.mark.parametrize('other', (7, 9))
def test_fe_total_drift_invalidates_sample_window(monkeypatch, where, other):
  from openpilot.tools.jetson import trt_observation

  sample = dict(MemTotal_bytes=8 << 30, MemAvailable_bytes=4 << 30)
  monkeypatch.setattr(experiments, '_host_memory', lambda: sample)
  changed = dict(sample, MemTotal_bytes=other << 30)
  with experiments.build_memory() as stats:
    assert experiments._sampled_minimum(stats, 1) == 4 << 30
    if where == 'allocation':
      monkeypatch.setattr(experiments, 'fe_host_memory', lambda: changed)
      with pytest.raises(MemoryError, match='2 GiB'):
        trt_observation._reserve_fe_load(0, stats)
    else:
      sample.update(changed)
  assert experiments._sampled_minimum(stats, 2) is None


@pytest.mark.parametrize('total', (7 << 30, 8 << 30, 9 << 30, float(8 << 30)))
def test_fe_total_drift_between_sampling_windows(monkeypatch, total):
  # Two locally consistent windows must still describe the same RAM.
  sample = dict(MemTotal_bytes=total, MemAvailable_bytes=4 << 30)
  monkeypatch.setattr(experiments, '_host_memory', lambda: sample)
  valid = type(total) is int and total == 8 << 30
  with experiments.build_memory(expected_total=8 << 30) as stats:
    assert (experiments._sampled_minimum(stats, 1) is not None) is valid
  assert (experiments._sampled_minimum(stats, 2) is not None) is valid


@pytest.mark.parametrize('initial,total,available', [
  (8 << 30, float(8 << 30), 2 << 30), (float(8 << 30), 8 << 30, 2 << 30),
  (17 << 30, 17 << 30, 2 << 30), (8 << 30, 8 << 30, (8 << 30) + 1024), (8 << 30, 8 << 30, True),
])
def test_fe_trial_rejects_malformed_memory_snapshot(initial, total, available):
  row = dict(memory_before=dict(MemTotal_bytes=initial))
  sample = dict(MemTotal_bytes=total, MemAvailable_bytes=available)
  assert experiments._trial_available(row, sample) is None
