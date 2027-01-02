"""Link the guarded FE worker, anonymous reference, real Jetlink queues and supervisor. No devices."""
from contextlib import closing
import hashlib
import io
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.tools.jetson import engine_experiments as experiments, fe_gelu as fe, fe_study as study
from openpilot.tools.jetson.tests.test_fe_continuous import small_spec  # noqa: F401
from openpilot.tools.jetson.tests.test_fe_paced_guard import simulate_readback, simulate_reset
from openpilot.tools.jetson.tests.test_fe_study import proof
from openpilot.tools.nexo_usb import fe_bench as cli, fe_continuous as history


def evidence():
  result = proof()
  row = result['trials'][0]
  cpu = result['cpu_replay']['reference']
  row['inference_checkpoints']['paced'] = 3 << 30
  row.update(paced_mode='continuous', fe_deadline_ns=960 * 10**9, paced_remaining_ns=500 * 10**9)
  row['fe_stage_ns'] = {k: v * 10**9 for k, v in dict(build=300, load=449, warm=451, benchmark=452, replay=453,
                                                    paced=459, cleanup=911, closed=913).items()}
  result['continuous_cpu'] = dict(worker_pid=11, cpu_pid=12, source_sha256=fe.reference_binding(cpu),
                                  reference_sha256='1'*64, output_sha256='2'*64)
  row['paced'] = dict(io_readbacks=9001, jetlink_frames=9001, jetlink_resets=1, physical_hud_verified=False,
                      vehicle_fallback_verified=False, late=0, max_slot_ns=12_000_000, max_work_ns=15_000_000,
                      max_gap_ns=50_000_000, outputs=dict(frames=9001, elements=9001*2576, different_values=0,
                                                         max_abs_error=0., first_difference=None),
                      native_cast=False, driving_approved=False, gpu_verified=False, continuous_checks_passed=True,
                      synthetic=True, continuous_reference_sha256='1'*64, continuous_output_sha256='2'*64,
                      continuous_sha256=hashlib.sha256(b'FE-continuous-v1' + bytes.fromhex('1'*64 + row['plan_sha256'] + '2'*64)).hexdigest(),
                      paced_remaining_ns=500*10**9)
  return result


def test_supervisor_to_terminal():
  result = evidence()
  reply = study.verdict(result, paced='continuous')
  assert reply['synthetic_passed'] and reply['gpu_bit_exact']
  assert not study.verdict(result, paced=True)['synthetic_passed']
  assert not study.verdict(result)['synthetic_passed']
  reply['watchdog_elapsed_ns'] = 915 * 10**9
  cli.validate_paced(json.loads(json.dumps(reply)), paced='continuous')
  assert not study.verdict(proof(), paced='continuous')['synthetic_passed']
  assert study.verdict({'continuous_budget_lost': True}, paced='continuous')['reason'] == 'GPU_9001_BUDGET'


@pytest.mark.parametrize(('section', 'key', 'value'), [
  ('row', 'paced_mode', True), ('row', 'paced_remaining_ns', 490 * 10**9), ('row', 'fe_deadline_ns', 966 * 10**9),
  ('cpu', 'worker_pid', 12), ('cpu', 'cpu_pid', True), ('cpu', 'source_sha256', '3'*64),
  ('cpu', 'reference_sha256', '3'*64), ('cpu', 'output_sha256', '3'*64),
  ('record', 'continuous_sha256', '4'*64), ('record', 'continuous_output_sha256', '3'*64),
  ('record', 'continuous_reference_sha256', '4'*64), ('record', 'continuous_checks_passed', 1),
  ('record', 'jetlink_resets', 61), ('record', 'jetlink_resets', True), ('record', 'jetlink_frames', 8513),
  ('record', 'max_work_ns', 50_000_000), ('record', 'timing_failure_frame', 9001), ('record', 'io_readbacks', 9000),
  ('record', 'gpu_verified', True), ('record', 'driving_approved', True), ('record', 'replay_sha256', '1'*64),
  ('phase', 'cleanup', 910*10**9), ('phase', 'paced', 461*10**9),
  ('outputs', 'different_values', 1), ('outputs', 'frames', 9000), ('outputs', 'hidden_differences', 1)])
def test_mixed_or_incomplete_result_rejected(section, key, value):
  result = evidence()
  row = result['trials'][0]
  target = dict(row=row, phase=row['fe_stage_ns'], cpu=result['continuous_cpu'], record=row['paced'], outputs=row['paced']['outputs'])
  target[section][key] = value
  assert not study.verdict(result, paced='continuous')['synthetic_passed']


def test_insufficient_budget_prevents_any_engine_import(tmp_path, monkeypatch):
  import sys
  monkeypatch.setattr(os, 'getsid', lambda _: os.getpid())
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: 0))
  monkeypatch.setattr(fe, 'isolated_comparison', lambda *a, **k: pytest.fail('CPU started on an expired budget'))
  monkeypatch.setattr(sys, 'path', sys.path.copy())
  experiments.worker(tmp_path, tmp_path, tmp_path, selected_trial=fe.TRIAL, paced='continuous',
                     fe_deadline_ns=fe.PACED_FRAMES * fe.PERIOD_NS)
  result = json.loads((tmp_path / 'result.json').read_text())
  assert not result['trials'] and result['continuous_budget_lost'] and result['state'] == 'failed'
  assert not result['driving_activation_performed'] and not result['production_cache_published']


@pytest.mark.parametrize('fault', ['none', 'run_id', 'wrong_child', 'swap', 'early_bit', 'late_bit', 'truncated', 'extra',
                                   'low_memory', 'timeout', 'postload_budget', 'plan', 'output_bit', 'missing_readback',
                                   'file_bit', 'file_short', 'file_tail', 'file_delay'])
def test_private_history_handoff(tmp_path, monkeypatch, small_spec, fault):  # noqa: F811
  frames = 9001 if fault == 'none' else 150
  monkeypatch.setattr(fe, 'PACED_FRAMES', frames)
  now = calls = 0
  clock = SimpleNamespace(monotonic_ns=lambda: now)
  monkeypatch.setattr(history, 'time', clock)
  monkeypatch.setattr(experiments, 'time', clock)
  monkeypatch.setattr(fe, 'panel_sample', lambda: None)
  monkeypatch.setattr(fe, 'require_reserve', lambda: None)
  original = history.paced_continuous
  def sleep(seconds):
    nonlocal now
    now += round(seconds * 1e9)
  monkeypatch.setattr(history, 'paced_continuous', lambda *args, **kw: original(*args, **kw, sleep=sleep))
  def predict(inputs):
    out = np.zeros((1, 2576), np.float16)
    out[0, 1064] = inputs['img'].flat[-1] + inputs['features_buffer'].flat[-512] * .5
    return {'outputs': out}
  def engine(inputs, *, expected, before_launch):
    nonlocal calls, now
    simulate_reset(before_launch, inputs)
    before_launch()
    simulate_readback(before_launch.readback_checkpoint, inputs)
    now += 1_000_000
    calls += 1
    if calls == 148 and fault.startswith('file_'):
      if fault == 'file_bit':
        os.pwrite(saved.stream.fileno(), b'\x01', 148 * 5216 + 64 + 2 * 1575)
      elif fault == 'file_short':
        os.ftruncate(saved.stream.fileno(), 148 * 5216 + 10)
      elif fault == 'file_tail':
        os.pwrite(saved.stream.fileno(), b'x', frames * 5216)
    output = predict(inputs)
    if calls == 149 and fault == 'output_bit':
      output['outputs'].view(np.uint16)[0, -1] ^= 1
    return output
  engine.targeted_reset = True
  engine.io_readbacks = lambda: 444 + calls - int(calls == 149 and fault == 'missing_readback')
  deadline = 960 * 10**9
  source = proof()['cpu_replay']['reference']
  baseline = ({}, small_spec, source, ())
  child = os.getpid() + 1
  row = dict(plan_sha256='a'*64, fe_deadline_ns=deadline)
  with closing(history.ContinuousHistory(tmp_path, deadline)) as saved:
    assert not list(tmp_path.iterdir())
    receipt = saved._transfer(small_spec, source, child, history._records(small_spec, frames, predict))
    assert saved.stream.tell() == frames * 5216
    def flip():
      saved.stream.seek(148*5216+65)
      b = saved.stream.read(1)[0]
      saved.stream.seek(-1, 1)
      saved.stream.write(bytes([b ^ 1]))
    if fault == 'early_bit':
      flip()
    if fault == 'truncated':
      saved.stream.truncate(frames * 5216 - 1)
    if fault == 'extra':
      saved.stream.write(b'x')
    if fault == 'run_id':
      source['run_id'] = '1'*32
    if fault == 'wrong_child':
      child += 1
    if fault == 'swap':
      saved.stream.seek(0)
      a, b = saved.stream.read(5216), saved.stream.read(5216)
      saved.stream.seek(0)
      saved.stream.write(b+a)
    if fault == 'low_memory':
      def low():
        raise MemoryError
      monkeypatch.setattr(fe, 'require_reserve', low)
    if fault == 'timeout':
      now = deadline - frames * fe.PERIOD_NS
    if fault in ('early_bit', 'truncated', 'extra', 'run_id', 'wrong_child', 'swap', 'low_memory', 'timeout'):
      with pytest.raises({'low_memory': MemoryError, 'timeout': TimeoutError}.get(fault, ValueError)):
        saved.accept(child, baseline, receipt)
      assert saved.receipt is None
      return
    saved.accept(child, baseline, receipt)
    if fault == 'late_bit':
      flip()
    if fault == 'postload_budget':
      now = deadline - frames * fe.PERIOD_NS
    if fault in ('late_bit', 'postload_budget', 'missing_readback'):
      with pytest.raises(TimeoutError if fault == 'postload_budget' else ValueError):
        saved.replay(baseline, engine, row)
      assert calls == (149 if fault == 'missing_readback' else 0)
      return
    if fault in ('file_bit', 'file_short', 'file_tail'):
      with pytest.raises(ValueError, match='history'):
        saved.replay(baseline, engine, row)
      assert saved.stream.closed and calls == (149 if fault == 'file_tail' else 148)
      return
    if fault == 'file_delay':
      pread = os.pread
      def delayed(fd, length, offset):
        nonlocal now
        if calls == 149 and offset == 149 * 5216:
          now += fe.PERIOD_NS
        return pread(fd, length, offset)
      monkeypatch.setattr(os, 'pread', delayed)
    result = saved.replay(baseline, engine, row)
    assert saved.stream.closed
    if fault == 'file_delay':
      assert calls == 149 and result['timing_failure_frame'] == 150
      assert not result['continuous_checks_passed']
      return
    if fault == 'plan':
      row['plan_sha256'] = 'b'*64
    assert history.continuous_passed(result, receipt, row['plan_sha256']) is (fault == 'none')
    if fault == 'none':
      assert result['outputs']['elements'] == 23186576 and now == 450_001_000_000 and calls == 9001
    elif fault == 'output_bit':
      assert result['outputs']['first_difference'] == 149 and calls == 149


@pytest.mark.parametrize('mode', [True, 'continuous'])
def test_build_failure_before_replay_is_not_a_paced_result(mode):
  result = proof()
  row = result['trials'][0]
  row.update(state='failed', failed_phase='building', paced=mode)
  row.pop('gpu_replay')
  assert study.verdict(result, paced=mode)['reason'] == study.verdict(result)['reason'] == 'TRT_BUILD_OR_LOAD'


@pytest.mark.parametrize('at_call', [False, True])
@pytest.mark.parametrize('images', [set(), {'img', 'big_img'}])
def test_short_ort_calls_reserve_the_long_window(tmp_path, monkeypatch, at_call, images):
  now = 0
  calls = []
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  deadline = fe.PACED_FRAMES * fe.PERIOD_NS + 100
  options = SimpleNamespace(intra_op_num_threads=1, inter_op_num_threads=1, graph_optimization_level=0,
                            enable_cpu_mem_arena=False, enable_mem_pattern=False)
  def execute(_):
    nonlocal now
    calls.append(True)
    now = 100
  session = SimpleNamespace(get_providers=lambda: ['CPUExecutionProvider'], get_session_options=lambda: options)
  cpu = SimpleNamespace(session=session, run=execute, fp16_images=images,
                        evidence=dict(version='1.23.2', graph_optimization='disabled'))
  with closing(history.ContinuousHistory(tmp_path, deadline)) as saved:
    run = fe.checked_cpu_runner(cpu, images, '1.23.2', check_budget=saved.check_budget)
    now = 99 if at_call else 100
    with pytest.raises(fe.ContinuousBudgetError):
      run({})
    assert calls == ([True] if at_call else [])


@pytest.mark.parametrize('error', [fe.ContinuousBudgetError, TimeoutError])
def test_only_history_expiry_is_a_replay_budget_failure(tmp_path, monkeypatch, error):
  def expire():
    raise error()
  monkeypatch.setattr(fe, 'prepare_comparison', lambda *_, check_budget, **kw: check_budget())
  stream = io.BytesIO()
  fe._cpu_payload(stream, tmp_path, tmp_path, history=SimpleNamespace(check_budget=expire))
  data = json.loads(stream.getvalue())
  assert data['failed'] is True
  assert ('continuous_budget_lost' in data) == (error is fe.ContinuousBudgetError)


@pytest.mark.parametrize('phase', ['input', 'cpu', 'output', 'close', 'flush', 'model', 'ram_input', 'ram_cpu',
                                   'ram_output', 'ram_close', 'ram_flush', 'ram_model'])
def test_history_write_stops_at_exact_replay_reserve(tmp_path, small_spec, monkeypatch, phase):  # noqa: F811
  # Keep both probes on one clock, with a 29 ns model interval even at expiry.
  now = 71 if phase == 'cpu' else 29
  calls = []
  output = np.zeros((1, 2576), np.float16)
  def spend(stage):
    nonlocal now
    calls.append(stage)
    if phase == stage:
      now = 100
    elif stage == 'cpu':
      now += 29

  options = SimpleNamespace(intra_op_num_threads=1, inter_op_num_threads=1, graph_optimization_level=0,
                            enable_cpu_mem_arena=False, enable_mem_pattern=False)
  cpu = SimpleNamespace(session=SimpleNamespace(get_providers=lambda: ['CPUExecutionProvider'], get_session_options=lambda: options),
                        run=lambda _: spend('cpu') or {'outputs': output}, fp16_images=set(), close=lambda: spend('close'),
                        evidence=dict(version='1.23.2', graph_optimization='disabled'))
  def records(spec, frames, run, *, check_budget):
    spend('input')
    run({})
    spend('output')
    yield bytes(history._ROW_BYTES)

  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  def available():
    low = phase == 'ram_' + calls[-1]
    return {'MemAvailable_bytes': (2 << 30) - 1024 * low}
  monkeypatch.setattr(experiments, '_host_memory', available)
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(history, 'CPUReference', lambda *args, **kw: cpu)
  monkeypatch.setattr(history, '_records', records)
  monkeypatch.setattr(history, 'digest', lambda _: spend('model' if 'close' in calls else 'source') or history.MODEL_SHA)
  baseline = ({}, small_spec, proof()['cpu_replay']['reference'], ())
  with closing(history.ContinuousHistory(tmp_path, fe.PERIOD_NS + 100)) as saved:
    monkeypatch.setattr(history, 'os', SimpleNamespace(getpid=lambda: saved.owner + 1, getppid=lambda: saved.owner))
    monkeypatch.setattr(saved.stream, 'flush', lambda: spend('flush'))
    monkeypatch.setattr(fe, 'time', history.time)
    with pytest.raises(MemoryError if phase.startswith('ram_') else fe.ContinuousBudgetError):
      saved.write(tmp_path, baseline)
    phase = phase.removeprefix('ram_')
    n = int(phase != 'input')
    assert saved.cpu_cost == dict(calls=n, total_ns=n * 29)
    assert calls == ['source', 'input', 'cpu', 'output', 'close', 'flush', 'model'][:calls.index(phase)+1] + (
      ['close'] if phase in ('input', 'cpu', 'output') else [])
    assert saved.stream.tell() == (history._ROW_BYTES if phase in ('close', 'flush', 'model') else 0)
    assert saved.receipt is None


def test_recorded_hidden_words_drive_next_input_even_if_output_is_reused(small_spec):  # noqa: F811
  buffer = np.zeros((1, 5152), np.float16)[:, ::2]
  def predict(_):
    buffer.fill(0)
    return {'outputs': buffer}
  expected = tuple(history._records(small_spec, 2, predict))
  rows = history._records(small_spec, 2, predict)
  assert next(rows) == expected[0]
  buffer.view(np.uint16)[0, 1575] ^= 1
  assert next(rows) == expected[1]


@pytest.mark.parametrize('fault', ['low', 'unknown', 'budget'])
def test_cpu_child_reports_interrupted_history_without_accepting_it(tmp_path, monkeypatch, capsys, fault):
  source = proof()['cpu_replay']['reference']
  def prepare(*args, **kwargs):
    return {}, ({}, None, source, ())
  def stop(*args):
    if fault == 'budget':
      raise fe.ContinuousBudgetError()
    fe.require_reserve()
  monkeypatch.setattr(fe, 'prepare_comparison', prepare)
  available = (2 << 30) - 1024
  sample = {} if fault == 'unknown' else {'MemAvailable_bytes': available}
  monkeypatch.setattr(experiments, '_host_memory', lambda: sample)
  cost = dict(calls=4067, total_ns=4067 * 100_000_000)
  saved = SimpleNamespace(check_budget=lambda: None, write=stop, rows_written=4066, cpu_cost=cost)
  stream = io.BytesIO()
  fe._cpu_payload(stream, tmp_path, tmp_path, history=saved)
  result = {}
  with pytest.raises(fe.ContinuousBudgetError if fault == 'budget' else MemoryError):
    fe._consume_cpu(stream, tmp_path, tmp_path, result, history=saved)
  assert 'continuous_cpu' not in result
  reply = study.verdict(result, paced='continuous')
  reason = 'GPU_9001_BUDGET' if fault == 'budget' else 'RAM_FLOOR'
  assert reply['reason'] == reason and not reply['synthetic_passed']
  assert reply['cpu_history_rows'] == 4066 and reply['cpu_history_cost'] == cost
  assert reply.get('cpu_low_bytes') == (available if fault == 'low' else None)
  with pytest.raises(cli.Stop, match=reason):
    cli.summarize(reply, True, paced='continuous')
  text = capsys.readouterr().out
  assert '4,066 / 9,001' in text
  assert '4,067회 · 누적 406.700초 · 평균 100.000ms · 기록 전 중단 1회' in text
  assert ('2,097,151 KiB' in text) == (fault == 'low')


@pytest.mark.parametrize('key', ['cpu_low_bytes', 'cpu_history_rows', 'cpu_history_cost'])
def test_interruption_evidence_cannot_coexist_with_success(key):
  result = evidence()
  result[key] = 1
  assert not study.verdict(result, paced='continuous')['synthetic_passed']
  reply = study.verdict(evidence(), paced='continuous')
  reply['watchdog_elapsed_ns'] = 915 * 10**9
  cli.validate_paced(reply, paced='continuous')
  reply[key] = 1
  with pytest.raises(cli.Stop):
    cli.validate_paced(reply, paced='continuous')


@pytest.mark.parametrize('flag', [True, 1, False, None])
@pytest.mark.parametrize('where', ['worker', 'terminal'])
def test_continuous_budget_marker_is_failure_only(flag, where):
  result = evidence()
  if where == 'worker':
    result['continuous_budget_lost'] = flag
    assert not study.verdict(result, paced='continuous')['synthetic_passed']
  else:
    reply = study.verdict(result, paced='continuous')
    reply['watchdog_elapsed_ns'] = 915 * 10**9
    cli.validate_paced(reply, paced='continuous')
    reply['continuous_budget_lost'] = flag
    with pytest.raises(cli.Stop):
      cli.validate_paced(reply, paced='continuous')


@pytest.mark.parametrize('stage', ['last_read_ram', 'eof_clock', 'eof_ram'])
def test_parent_does_not_accept_late_history(tmp_path, monkeypatch, small_spec, stage):  # noqa: F811
  now, read = 0, 0
  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  identity = proof()['cpu_replay']['reference']
  baseline = ({}, small_spec, identity, ())
  child = os.getpid() + 1
  with closing(history.ContinuousHistory(tmp_path, fe.PERIOD_NS + 100)) as saved:
    receipt = saved._transfer(small_spec, identity, child, iter((bytes(history._ROW_BYTES),)))
    original = saved.stream.read
    def measured(size):
      nonlocal now, read
      data = original(size)
      read += 1
      if read == 2 and stage == 'eof_clock':
        now = 100
      return data
    def memory():
      if (read == 1 and stage == 'last_read_ram') or (read == 2 and stage == 'eof_ram'):
        raise MemoryError
    monkeypatch.setattr(fe, 'require_reserve', memory)
    monkeypatch.setattr(saved.stream, 'read', measured)
    with pytest.raises(fe.ContinuousBudgetError if stage == 'eof_clock' else MemoryError):
      saved.accept(child, baseline, receipt)
    assert saved.receipt is None


def test_history_index_is_compact_and_rejects_mutation(tmp_path, monkeypatch, small_spec):  # noqa: F811
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: 0))
  with closing(history.ContinuousHistory(tmp_path, 960 * 10**9)) as saved:
    frames = 150
    data = bytes(history._ROW_BYTES)
    saved.stream.write(data * frames)
    index = history._FileRows(saved)
    assert history._binding(small_spec, frames, index) == history._binding(small_spec, frames, (data,)*frames)
    assert type(index.checks) is bytes and len(index.checks) == frames * 32
    assert index[148] == data
    os.pwrite(saved.stream.fileno(), b'X', 148 * history._ROW_BYTES)
    with pytest.raises(ValueError, match='Changed'):
      index[148]


@pytest.mark.parametrize('rows,cost', [
  (None, dict(calls=1, total_ns=1)), (1, dict(calls=True, total_ns=1)), (1, dict(calls=1, total_ns=True)),
  (2, dict(calls=1, total_ns=1)), (1, dict(calls=3, total_ns=1)), (9001, dict(calls=9002, total_ns=1)),
  (0, dict(calls=0, total_ns=1)), (1, dict(calls=1, total_ns=0)), (1, dict(calls=1, total_ns=960_000_000_001)),
  (1, dict(calls=1, total_ns=1, other=0)), (1, None),
])
def test_history_cost_rejects_invalid_interrupted_handoff(tmp_path, rows, cost):
  record = dict(failed=True, continuous_budget_lost=True, cpu_history_cost=cost)
  if rows is not None:
    record['cpu_history_rows'] = rows
  with pytest.raises(ValueError, match='timing'):
    fe._consume_cpu(io.BytesIO(json.dumps(record).encode() + b'\n'), tmp_path, tmp_path, {}, history=object())
  reply = study.verdict(record, paced='continuous')
  assert not reply['synthetic_passed'] and 'cpu_history_cost' not in reply


def test_history_cost_includes_only_calls_between_cpu_checks(monkeypatch):
  now = 0
  def advance(ns):
    nonlocal now
    now += ns
  options = SimpleNamespace(intra_op_num_threads=1, inter_op_num_threads=1, graph_optimization_level=0,
                            enable_cpu_mem_arena=False, enable_mem_pattern=False)
  session = SimpleNamespace(get_providers=lambda: ['CPUExecutionProvider'], get_session_options=lambda: options)
  cpu = SimpleNamespace(session=session, run=advance, fp16_images=set(), evidence=dict(version='1.23.2', graph_optimization='disabled'))
  monkeypatch.setattr(fe, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  cost = dict(calls=0, total_ns=0)
  run = fe.checked_cpu_runner(cpu, set(), '1.23.2', check_budget=lambda: advance(100), call_cost=cost)
  run(13)
  run(27)
  # One initial check, then two before each call and one afterwards.
  assert now == 740 and cost == dict(calls=2, total_ns=40)
  assert fe.valid_history_cost(cost, 2) and fe.valid_history_cost(cost, 1)


@pytest.mark.parametrize('phase', ['providers', 'options'])
@pytest.mark.parametrize('fault', ['expired', 'reversed', 'low_ram', 'last_tick'])
def test_history_rechecks_after_session_queries(tmp_path, monkeypatch, phase, fault):
  now, available, calls = 10, 2 << 30, []
  def query(which, result):
    nonlocal now, available
    if armed and which == phase:
      now = {'expired': 100, 'reversed': 9, 'low_ram': 20, 'last_tick': 99}[fault]
      if fault == 'low_ram':
        available -= 1024
    return result

  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(experiments, '_host_memory', lambda: {'MemAvailable_bytes': available})
  options = SimpleNamespace(intra_op_num_threads=1, inter_op_num_threads=1, graph_optimization_level=0,
                            enable_cpu_mem_arena=False, enable_mem_pattern=False)
  session = SimpleNamespace(get_providers=lambda: query('providers', ['CPUExecutionProvider']),
                            get_session_options=lambda: query('options', options))
  cpu = SimpleNamespace(session=session, run=calls.append, fp16_images=set(),
                        evidence=dict(version='1.23.2', graph_optimization='disabled'))
  armed = False
  with closing(history.ContinuousHistory(tmp_path, fe.PACED_FRAMES * fe.PERIOD_NS + 100)) as saved:
    run = fe.checked_cpu_runner(cpu, set(), '1.23.2', check_budget=saved.check_room)
    armed = True
    if fault == 'last_tick':
      run(1)
      assert calls == [1]
    else:
      with pytest.raises(MemoryError if fault == 'low_ram' else fe.ContinuousBudgetError):
        run(1)
      assert not calls


@pytest.mark.parametrize('phase', ['stimulus', 'fingerprint', 'queue'])
@pytest.mark.parametrize('stamp', [0, 100])
def test_history_input_budget_boundary(tmp_path, small_spec, monkeypatch, phase, stamp):  # noqa: F811
  # Losing the replay reserve (or a backward tick) must stop the CPU child
  # before the next input operation, without saving a partial row.
  now, seen = 1, []
  phases = ['stimulus', 'fingerprint', 'queue', 'normalize']

  def mark(name):
    nonlocal now
    seen.append(name)
    now = stamp if phase == name else 1

  generate, raw, buffers, normalize = history._stimuli, history._stimulus_hash, fe.recurrent_buffers, fe._input_hash

  def stimuli(*args):
    for item in generate(*args):
      mark('stimulus')
      yield item

  def measured(name, call):
    def wrapped(*args, **kwargs):
      result = call(*args, **kwargs)
      mark(name)
      return result
    return wrapped

  def recurrent(*args, **kwargs):
    source, inputs = buffers(*args, **kwargs)
    return SimpleNamespace(step_into=measured('queue', source.step_into)), inputs

  monkeypatch.setattr(history, '_stimuli', stimuli)
  monkeypatch.setattr(history, '_stimulus_hash', measured('fingerprint', raw))
  monkeypatch.setattr(fe, 'recurrent_buffers', recurrent)
  monkeypatch.setattr(fe, '_input_hash', measured('normalize', normalize))
  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  options = SimpleNamespace(intra_op_num_threads=1, inter_op_num_threads=1, graph_optimization_level=0,
                            enable_cpu_mem_arena=False, enable_mem_pattern=False)
  cpu = SimpleNamespace(session=SimpleNamespace(get_providers=lambda: ['CPUExecutionProvider'], get_session_options=lambda: options),
                        run=lambda _: pytest.fail('expired input reached CPU'), fp16_images=set(), close=lambda: seen.append('close'),
                        evidence=dict(version='1.23.2', graph_optimization='disabled'))
  monkeypatch.setattr(history, 'CPUReference', lambda *a, **kw: cpu)
  monkeypatch.setattr(history, 'digest', lambda _: history.MODEL_SHA)
  monkeypatch.setattr(experiments, '_host_memory', lambda: {'MemAvailable_bytes': 2 << 30})
  baseline = ({}, small_spec, proof()['cpu_replay']['reference'], ())
  with closing(history.ContinuousHistory(tmp_path, fe.PERIOD_NS + 100)) as saved:
    monkeypatch.setattr(history, 'os', SimpleNamespace(getpid=lambda: saved.owner + 1, getppid=lambda: saved.owner))
    with pytest.raises(fe.ContinuousBudgetError):
      saved.write(tmp_path, baseline)
    assert saved.rows_written == saved.stream.tell() == 0
    assert seen == phases[:phases.index(phase)+1] + ['close']


@pytest.mark.parametrize('phase', ['header', 'first', 'second', 'tail', 'state'])
@pytest.mark.parametrize('stamp', [0, 99, 100])
def test_reference_digest_reserve(tmp_path, small_spec, monkeypatch, phase, stamp):  # noqa: F811
  # Restore the clock at the next read. A final-only check could accept
  # the expired normalization and even launch the next CPU prediction.
  now = 1
  events = []
  raw = np.arange(2 * 6144 + 7, dtype=np.uint8)
  inputs = {'big_img': raw, 'features_buffer': np.zeros(4, np.float16), 'img': raw[::-1].copy()}
  expected = fe._input_hash(inputs, original=True)
  stages = ('header', 'first', 'second', 'tail', 'state_header', 'state')
  sha = hashlib.sha256

  def digest(*args):
    d = sha(*args)
    if args:
      return d

    def update(value):
      nonlocal now
      d.update(value)
      index = len(events)
      events.append(stages[index] if index < len(stages) else 'extra')
      now = stamp if events[-1] == phase else max(1, min(now, 99))

    return SimpleNamespace(update=update, hexdigest=d.hexdigest)

  def predict(_):
    events.append('cpu')
    return {'outputs': np.zeros((1, 2576), np.float16)}

  monkeypatch.setattr(fe, 'hashlib', SimpleNamespace(sha256=digest))
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(fe, 'recurrent_buffers', lambda *a, **kw: (SimpleNamespace(step_into=lambda *a: None), inputs))
  with closing(history.ContinuousHistory(tmp_path, fe.PACED_FRAMES * fe.PERIOD_NS + 100)) as saved:
    rows = history._records(small_spec, 1, predict, check_budget=saved.check_budget)
    if stamp == 99:
      assert next(rows)[32:64].hex() == expected
      assert events[-1] == 'cpu'
    else:
      with pytest.raises(fe.ContinuousBudgetError):
        next(rows)
      assert events == list(stages[:stages.index(phase)+1])


@pytest.mark.parametrize('start,end,expected_calls', [
  (51, 75, 1), (70, 75, 2), (50, 99, 2), (10, 56, 1), (49, 75, 1), (100, 101, 1), (51, 51, 2),
  (51, 49, 2), (51, 100, 2), (51, 101, 2), (True, 78, 1), (51, 90.5, 2),
])
def test_history_call_boundaries_cannot_be_hidden_by_other_samples(tmp_path, small_spec, monkeypatch, start, end, expected_calls):  # noqa: F811
  # The guards alone are monotone. For the first two cases only the
  # interleaved sequence reveals 70 -> 51 before or 75 -> 71 after a call.
  options = SimpleNamespace(intra_op_num_threads=1, inter_op_num_threads=1, graph_optimization_level=0,
                            enable_cpu_mem_arena=False, enable_mem_pattern=False)
  session = SimpleNamespace(get_providers=lambda: ['CPUExecutionProvider'], get_session_options=lambda: options)
  calls = []
  cpu = SimpleNamespace(session=session, run=calls.append, close=lambda: None, fp16_images=set(),
                        evidence=dict(version='1.23.2', graph_optimization='disabled'))

  def records(spec, frames, run, *, check_budget):
    for i in range(frames):
      run(i)
      yield bytes(history._ROW_BYTES)

  monkeypatch.setattr(fe, 'PACED_FRAMES', 2)
  guards = (10, 70, 71) if end == 75 and start in (51, 70) else (10, 50, 99)
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: guards[len(calls)]))
  monkeypatch.setattr(history, 'CPUReference', lambda *a, **kw: cpu)
  monkeypatch.setattr(history, '_records', records)
  monkeypatch.setattr(history, 'digest', lambda _: history.MODEL_SHA)
  monkeypatch.setattr(fe, 'require_reserve', lambda: None)
  ticks = iter((11, 50, start, end))
  monkeypatch.setattr(fe, 'time', SimpleNamespace(monotonic_ns=lambda: next(ticks)))
  baseline = ({}, small_spec, proof()['cpu_replay']['reference'], ())
  with closing(history.ContinuousHistory(tmp_path, 2 * fe.PERIOD_NS + 100)) as saved:
    monkeypatch.setattr(history, 'os', SimpleNamespace(getpid=lambda: saved.owner + 1, getppid=lambda: saved.owner))
    if (start, end) == (50, 99):
      assert saved.write(tmp_path, baseline)['cpu_pid'] == saved.owner + 1
      assert saved.cpu_cost == dict(calls=2, total_ns=88)
    else:
      with pytest.raises(fe.ContinuousBudgetError):
        saved.write(tmp_path, baseline)
      assert saved.rows_written == 1 and saved.receipt is None
    assert len(calls) == expected_calls


@pytest.mark.parametrize('level', [0, 1, 127, 254, 255])
def test_solid_reference_checks_every_pixel_and_tail(level):
  raw = np.full(2 * 6144 + 3, level, np.uint8)
  for index in (None, 0, 3072, 6143, 6144, -4, -1):
    data = raw.copy()
    if index is not None:
      data[index] ^= 1
    source = {'img': data, 'big_img': data[::-1].copy()}
    expected = fe._input_hash({k: v.astype(np.float16) for k, v in source.items()})
    checkpoints = []
    assert fe._input_hash(source, original=True, check_budget=lambda marks=checkpoints: marks.append(1)) == expected
    assert len(checkpoints) == 8


@pytest.mark.parametrize('writing', [False, True])
@pytest.mark.parametrize('boundary', [0, 32])
@pytest.mark.parametrize('remaining', [-1, 0, 1])
def test_reserve_probe_cannot_consume_next_history_row(tmp_path, monkeypatch, small_spec, writing, boundary, remaining):  # noqa: F811
  frames = 34
  now = probes = generated = 0
  deadline = study.WATCHDOG_S * 10**9
  monkeypatch.setattr(fe, 'PACED_FRAMES', frames)
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: now))

  def probe():
    nonlocal now, probes
    if probes * 32 == boundary:
      now = deadline - frames * fe.PERIOD_NS - remaining
    probes += 1

  def records():
    nonlocal generated
    for _ in range(frames):
      generated += 1
      yield bytes(history._ROW_BYTES)

  monkeypatch.setattr(fe, 'require_reserve', probe)
  with closing(history.ContinuousHistory(tmp_path, deadline)) as saved:
    if not writing:
      saved.stream.write(bytes(frames * history._ROW_BYTES))
    source = records() if writing else None
    if remaining <= 0:
      with pytest.raises(fe.ContinuousBudgetError):
        saved._transfer(small_spec, {}, os.getpid() + 1, source)
      count = boundary
    else:
      saved._transfer(small_spec, {}, os.getpid() + 1, source)
      count = frames
    assert saved.stream.tell() == count * history._ROW_BYTES
    assert generated == (count if writing else 0)


@pytest.mark.parametrize('fault', ['late', 'reverse', 'last_ns'])
@pytest.mark.parametrize('index', [0, 30, 31, 32, 148, 149])
def test_preflight_history_read_deadline(tmp_path, small_spec, monkeypatch, index, fault):  # noqa: F811
  # A slow pread must not be hidden by the next row or by a subsequent
  # memory probe. Do not publish any row hashes after an aborted scan.
  now, frames, reads = 10, 150, []
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(fe, 'require_reserve', lambda: None)
  with closing(history.ContinuousHistory(tmp_path, fe.PACED_FRAMES * fe.PERIOD_NS + 100)) as saved:
    row = bytes(history._ROW_BYTES)
    saved.stream.write(row * frames)
    rows = history._FileRows(saved)
    original = rows._read

    def read(i, count):
      nonlocal now
      result = original(i, count)
      reads.append(i)
      now = dict(late=100, reverse=9, last_ns=99)[fault] if i == index else 99 if i > index else 10
      return result

    monkeypatch.setattr(rows, '_read', read)
    if fault == 'last_ns':
      assert history._binding(small_spec, frames, rows) == history._binding(small_spec, frames, (row,) * frames)
      assert len(rows.checks) == 32 * frames
    else:
      with pytest.raises(fe.ContinuousBudgetError):
        history._binding(small_spec, frames, rows)
      assert rows.checks == b'' and reads == list(range(index + 1))


@pytest.mark.parametrize('stage', ['start', 'export', 'reference', 'cpu'])
@pytest.mark.parametrize('stamp', [9, 99, 100])
def test_cpu_preparation_checks_reserve_before_next_stage(tmp_path, monkeypatch, stage, stamp):
  # An expired or reversed clock after reclaim must stop before opening
  # another CPU session, even if a later phase would recover the clock.
  now = 10
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  phases, events = ['export', 'reference', 'cpu'], []
  report = proof()['cpu_replay']

  def trim(phase, memory):
    nonlocal now
    now = stamp if phase == stage else 99

  monkeypatch.setattr(fe, '_cpu_trim', trim)
  monkeypatch.setattr(fe, 'require_reserve', lambda: None)
  monkeypatch.setattr(fe, 'export', lambda *_: events.append('export') or {})
  monkeypatch.setattr(fe, 'reference', lambda *a, **kw: events.append('reference') or object())
  monkeypatch.setattr(fe, 'cpu_check', lambda *a, **kw: events.append('cpu') or report)
  with closing(history.ContinuousHistory(tmp_path, fe.PACED_FRAMES * fe.PERIOD_NS + 100)) as saved:
    if stage == 'start':
      now = stamp
    if stamp == 99:
      fe.prepare_comparison(tmp_path, tmp_path, {}, check_budget=saved.check_budget)
      assert events == phases
    else:
      with pytest.raises(fe.ContinuousBudgetError):
        fe.prepare_comparison(tmp_path, tmp_path, {}, check_budget=saved.check_budget)
      assert events == ([] if stage == 'start' else phases[:phases.index(stage) + 1])


@pytest.mark.parametrize('stamp', [9, 99, 100])
def test_candidate_digest_cannot_spend_session_reserve(tmp_path, monkeypatch, stamp):
  from openpilot.tools.jetson import model_accuracy, prepare_engine

  now = 10
  opened = []
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(fe, 'require_reserve', lambda: None)

  def digest(_):
    nonlocal now
    now = stamp
    return fe.CANDIDATE

  def session(*args, **kwargs):
    opened.append(True)
    raise RuntimeError('session entered')

  monkeypatch.setattr(prepare_engine, 'digest', digest)
  monkeypatch.setattr(model_accuracy, 'CPUReference', session)
  with closing(history.ContinuousHistory(tmp_path, fe.PACED_FRAMES * fe.PERIOD_NS + 100)) as saved:
    with pytest.raises(RuntimeError if stamp == 99 else fe.ContinuousBudgetError):
      fe.cpu_check({'onnx': tmp_path}, baseline=({}, None, {}, ()), check_budget=saved.check_budget)
  assert opened == ([True] if stamp == 99 else [])


@pytest.mark.parametrize('stage', ['contract', 'digest', 'trim'])
@pytest.mark.parametrize('stamp', [9, 99, 100])
def test_original_preparation_reserve(tmp_path, monkeypatch, small_spec, stage, stamp):  # noqa: F811
  from jetlink import spec
  from openpilot.tools.jetson import model_accuracy, onnx_contract

  now = 10
  events = []
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(fe, 'require_reserve', lambda: None)

  def finish(name, value=None):
    nonlocal now
    events.append(name)
    now = stamp if name == stage or now == 99 else 10
    return value

  def session(*args, **kwargs):
    events.append('session')
    raise RuntimeError('session entered')

  contract = dict(nbytes=small_spec.nbytes, inputs=[], outputs=[], metadata={})
  monkeypatch.setattr(onnx_contract, 'inspect_model', lambda *_: finish('contract', contract))
  monkeypatch.setattr(spec, 'sha256_file', lambda _: finish('digest', (small_spec.sha256, small_spec.nbytes)))
  monkeypatch.setattr(spec, 'spec_from_meta', lambda *a, **kw: finish('spec', small_spec))
  monkeypatch.setattr(fe, '_cpu_trim', lambda *_: finish('trim'))
  monkeypatch.setattr(model_accuracy, 'CPUReference', session)
  with closing(history.ContinuousHistory(tmp_path, fe.PACED_FRAMES * fe.PERIOD_NS + 100)) as saved:
    with pytest.raises(RuntimeError if stamp == 99 else fe.ContinuousBudgetError):
      fe.reference(tmp_path, check_budget=saved.check_budget)
  stages = ['contract', 'digest', 'spec', 'trim', 'session']
  assert events == (stages if stamp == 99 else stages[:stages.index(stage) + 1])


def test_short_reference_reuses_only_private_scratch(tmp_path, monkeypatch, small_spec):  # noqa: F811
  from jetlink import spec
  from openpilot.tools.jetson import model_accuracy, onnx_contract

  contract = dict(nbytes=small_spec.nbytes, inputs=[], outputs=[], metadata={})
  monkeypatch.setattr(onnx_contract, 'inspect_model', lambda *_: contract)
  monkeypatch.setattr(spec, 'sha256_file', lambda _: (small_spec.sha256, small_spec.nbytes))
  monkeypatch.setattr(spec, 'spec_from_meta', lambda *a, **kw: small_spec)
  monkeypatch.setattr(fe, 'require_reserve', lambda: None)
  monkeypatch.setattr(fe, '_cpu_trim', lambda *_: None)
  monkeypatch.setattr(model_accuracy, 'CPUReference', lambda *a, **kw: SimpleNamespace(close=lambda: None, evidence={}))
  output = {'outputs': np.zeros((1, 2576), np.float16)}
  monkeypatch.setattr(fe, 'checked_cpu_runner', lambda *a, **kw: lambda _: output)
  buffers = []
  allocate = fe._reference_workspace

  def workspace():
    space = allocate()
    buffers.append(space[2])
    return space

  def sequence(contract, spec, step, *, original):
    assert original
    for i in range(8 + fe.FRAMES):
      step('static' if i < 8 else 'recurrent', {'img': np.full(6145, i, np.uint8)})
      buffers[-1].fill(65535)

  monkeypatch.setattr(fe, '_reference_workspace', workspace)
  monkeypatch.setattr(fe, '_sequence', sequence)
  expected = [fe._input_hash({'img': np.full(6145, i, np.float16)}) for i in range(8 + fe.FRAMES)]
  for _ in range(2):
    assert fe.reference(tmp_path)[2]['frame_hashes'] == expected
  assert len(buffers) == 2 and not np.shares_memory(*buffers)


@pytest.mark.parametrize('writing', [True, False])
@pytest.mark.parametrize('phase', ['last_row', 'reference', 'output', 'eof'])
@pytest.mark.parametrize('stamp', [9, 99, 100])
def test_history_transfer_ends_inside_reserve(tmp_path, small_spec, monkeypatch, writing, phase, stamp):  # noqa: F811
  # A later EOF read or memory check must not mask the expired or reversed sample.
  now = 10
  marks = []
  monkeypatch.setattr(fe, 'PACED_FRAMES', 1)
  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: now))

  def mark(name):
    nonlocal now
    marks.append(name)
    if name == phase:
      now = stamp
    elif phase in marks:
      now = 99

  class Digest:
    def __init__(self, *args):
      self.digest = hashlib.sha256(*args)

    def update(self, data):
      self.digest.update(data)
      mark('reference' if len(data) == history._ROW_BYTES else 'output')

    def hexdigest(self):
      return self.digest.hexdigest()

  def rows():
    mark('last_row')
    yield bytes(history._ROW_BYTES)
    mark('eof')

  monkeypatch.setattr(history, 'hashlib', SimpleNamespace(sha256=Digest))
  monkeypatch.setattr(fe, 'require_reserve', lambda: mark('memory'))
  with closing(history.ContinuousHistory(tmp_path, fe.PERIOD_NS + 100)) as saved:
    source = rows()
    if not writing:
      monkeypatch.setattr(saved.stream, 'read', lambda _: next(source, b''))
    args = (small_spec, {}, os.getpid() + 1, source if writing else None)
    if stamp == 99:
      saved._transfer(*args)
      assert marks == ['memory', 'last_row', 'memory', 'reference', 'output', 'eof', 'memory']
    else:
      with pytest.raises(fe.ContinuousBudgetError):
        saved._transfer(*args)
      assert marks[-1] == phase


def test_reference_uniform_run_keeps_exact_bytes_and_checks(monkeypatch):
  # Force two identical full blocks, invalidate on a single interior bit,
  # then change cameras after a tail has overwritten the lookup workspace.
  block = 6144
  left = np.full(4 * block + 3, 37, np.uint8)
  left[2 * block + 511] ^= 1
  left[-3:] = 255
  right = np.full(2 * block, 37, np.uint8)
  raw = {'big_img': left, 'img': right}
  expected = fe._input_hash({k: v.astype(np.float16) for k, v in raw.items()})
  fill_calls, checks = [], []
  empty = np.empty

  class Scratch(np.ndarray):
    def fill(self, value):
      fill_calls.append(value)
      super().fill(value)

  def make(n, dtype):
    buf = empty(n, dtype)
    return buf.view(Scratch) if dtype == np.uint16 else buf

  monkeypatch.setattr(np, 'empty', make)
  assert fe._input_hash(raw, original=True, check_budget=lambda: checks.append(1)) == expected
  assert len(checks) == 9 and len(fill_calls) == 3


def test_reference_scratch_lifetime(small_spec, monkeypatch):  # noqa: F811
  # Interleave two generators. Reuse allocations, never normalized pixels or feedback.
  def predict(_):
    return {'outputs': np.zeros((1, 2576), np.float16)}

  expected = tuple(history._records(small_spec, 9, predict))
  empty = np.empty
  buffers = []

  def track(shape, dtype=float, *args, **kwargs):
    dest = empty(shape, dtype, *args, **kwargs)
    if shape == 6144 and dtype == np.uint16:
      buffers.append(dest)
    return dest

  monkeypatch.setattr(np, 'empty', track)
  first, second = (history._records(small_spec, 9, predict) for _ in range(2))
  for i, row in enumerate(expected):
    assert next(first) == row
    assert next(second) == row
    assert len(buffers) == 2 and not np.shares_memory(*buffers)
    for buffer in buffers:
      buffer.fill(65535 - i)


@pytest.mark.parametrize('stage', ['after_flush', 'aggregate', 'row'])
@pytest.mark.parametrize('stamp', [9, 99, 100])
def test_preflight_checks_every_hash_boundary(tmp_path, small_spec, monkeypatch, stage, stamp):  # noqa: F811
  now = 10
  events = []
  def mark(name):
    nonlocal now
    events.append(name)
    now = stamp if name == stage else 99

  monkeypatch.setattr(history, 'time', SimpleNamespace(monotonic_ns=lambda: now))
  monkeypatch.setattr(fe, 'require_reserve', lambda: mark('memory'))
  with closing(history.ContinuousHistory(tmp_path, fe.PACED_FRAMES * fe.PERIOD_NS + 100)) as saved:
    row = bytes(history._ROW_BYTES)
    saved.stream.write(row)
    saved.stream.flush()
    rows = history._FileRows(saved)
    monkeypatch.setattr(saved.stream, 'flush', lambda: mark('after_flush'))
    aggregate = hashlib.sha256()
    def update(data):
      aggregate.update(data)
      mark('aggregate')
    def sha(data):
      mark('row')
      return hashlib.sha256(data)
    monkeypatch.setattr(history, 'hashlib', SimpleNamespace(sha256=sha))
    digest = SimpleNamespace(update=update, digest=aggregate.digest)
    if stamp == 99:
      assert rows.bind(digest, 1) == hashlib.sha256(row).digest()
      assert rows.checks == hashlib.sha256(row).digest()
    else:
      with pytest.raises(fe.ContinuousBudgetError):
        rows.bind(digest, 1)
      assert events[-1] == stage and rows.checks == b''
