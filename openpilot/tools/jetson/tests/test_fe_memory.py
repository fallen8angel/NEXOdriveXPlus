"""Native builder boundary is simulated. No GPU, driving or panel claims."""
import hashlib
import sys

import onnx
import pytest

from openpilot.tools.jetson import engine_experiments as experiments, fe_gelu as fe, fe_study as study
from openpilot.tools.jetson.tests.test_fe_study import proof
from openpilot.tools.jetson.tests.test_trt_diagnostics import builder  # noqa: F401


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


def test_reject_before_trt(monkeypatch, tmp_path):
  monkeypatch.setitem(sys.modules, 'tensorrt', None)
  monkeypatch.setattr(fe, 'export', lambda *_: {})
  monkeypatch.setattr(fe, 'reference', lambda *_: object())
  monkeypatch.setattr(fe, 'cpu_check', lambda *a, **k: {})
  monkeypatch.setattr(fe, 'require_reserve', lambda: None)
  result = {}
  with pytest.raises(ValueError, match='CPU parity'):
    fe.prepare_comparison(tmp_path, tmp_path, result)
  assert set(result['heap']) == {'export', 'reference', 'cpu'}
  assert all(min(mark.values()) > 0 for mark in result['heap'].values())


@pytest.mark.parametrize('fault', ['none', 'threads', 'tf32', 'workspace', 'ram', 'parse'])
def test_pinned_fe_boundary(builder, monkeypatch, tmp_path, fault):  # noqa: F811
  trt = builder['trt']
  trt.BuilderFlag.DISABLE_COMPILATION_CACHE = 'no_cache'
  trt.BuilderFlag.DISABLE_TIMING_CACHE = 'no_timing'
  trt.MemoryPoolType.TACTIC_DRAM = 'dram'
  events = []

  class Config:
    max_aux_streams = 2

    def __init__(self):
      self.flags = {'TF32', 'FP16'}
      self.pools = {}

    def clear_flag(self, flag):
      if fault != 'tf32' or flag != 'TF32':
        self.flags.discard(flag)

    def get_flag(self, flag):
      return flag in self.flags

    def set_flag(self, flag):
      self.flags.add(flag)

    def set_memory_pool_limit(self, kind, amount):
      self.pools[kind] = 0 if fault == 'workspace' and kind == 'workspace' else amount

    def get_memory_pool_limit(self, kind):
      return self.pools[kind]

    def create_timing_cache(self, value):
      return None

  class Native(trt.Builder):
    max_threads = 4

    def create_builder_config(self):
      if fault == 'threads':
        self.max_threads = 2
      return Config()

    def build_serialized_network(self, network, config):
      events.append((self.max_threads, config.flags, config.pools, config.max_aux_streams))
      raise RuntimeError('simulated native boundary')

  def reserve():
    if fault == 'ram':
      raise RuntimeError('low memory')
    events.append('reserve')

  trt.Builder = Native
  builder['parse_ok'] = fault != 'parse'
  monkeypatch.setattr(fe, 'require_reserve', reserve)
  path = tmp_path/'fixture.onnx'
  onnx.save(onnx.ModelProto(), path)
  monkeypatch.setattr(fe, 'CANDIDATE', hashlib.sha256(path.read_bytes()).hexdigest())
  trial = dict(name=fe.TRIAL, onnx=str(path), sha256=fe.CANDIDATE, strict_fp32=True, fp16_flag=False,
               optimization_level=1, arithmetic_rewrite=True, full_model=True)
  row, output = experiments.run_trial(trial, tmp_path/'stage', 1, builder=builder['vendor'], engine_type=None, trt=trt,
                                      workspace=1 << 30, fe_reference=[object()])
  assert row['state'] == 'failed' and output is None and not row['production_cache_published']
  if fault == 'none':
    assert 'simulated native boundary' in row['error'], row['error']
    assert events == ['reserve', (1, {'no_cache'}, {'dram': 256 << 20, 'workspace': 256 << 20}, 0)]
    assert row['parser_heap']['rss_after_kib'] > 0
  else:
    assert not any(isinstance(step, tuple) for step in events)
    assert ('parser_heap' in row) == (fault != 'parse')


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
