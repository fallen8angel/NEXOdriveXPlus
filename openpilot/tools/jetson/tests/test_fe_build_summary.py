"""Isolated TensorRT diagnostic tests. No CUDA calls or persistent engine."""
import json
from pathlib import Path
import tracemalloc

import pytest

from openpilot.tools.jetson import trt_diagnostics as diag
from openpilot.tools.jetson.tests.test_trt_diagnostics import builder  # noqa: F401


def test_large_sidecar_keeps_full_atomic_file_and_bounded_verification(tmp_path):
  path = tmp_path / 'experiment.build.json'
  capture = diag.BuildSummary()
  log = [{'severity': 'WARNING', 'message': 'x' * 2000}] * 2000
  details = dict(state='built', workspace_bytes=256 << 20, optimization_level=1, tactic_sources='한글',
                 log_tail=log, warning_error_tail=log[-200:])
  capture.save(path, dict(state='building'))
  assert capture.verified(path) is None
  capture.save(path, details)
  assert path.read_bytes() == json.dumps(details, indent=2).encode()
  assert path.stat().st_size > 4 << 20
  tracked = tracemalloc.is_tracing()
  if not tracked:
    tracemalloc.start()
  try:
    result = capture.verified(path)
    if not tracked:
      assert tracemalloc.get_traced_memory()[1] < 512 << 10
  finally:
    if not tracked:
      tracemalloc.stop()
  assert result['workspace_bytes'] == 256 << 20 and result['tactic_sources'] == '한글'
  assert 'log_tail' not in result and 'warning_error_tail' not in result


@pytest.mark.parametrize('fault', ['no_start', 'no_end', 'next_build', 'deleted', 'replaced', 'symlink', 'corrupt'])
def test_no_evidence_from_stale_or_incomplete_file(tmp_path, monkeypatch, fault):
  path = tmp_path / 'experiment.build.json'
  capture = diag.BuildSummary()
  if fault != 'no_start':
    capture.save(path, dict(state='building'))
  if fault != 'no_end':
    capture.save(path, dict(state='built', workspace_bytes=256 << 20))
  if fault == 'next_build':
    capture.save(path, dict(state='building'))
  elif fault == 'deleted':
    path.unlink()
  elif fault in ('replaced', 'symlink'):
    copy = tmp_path / 'same.json'
    copy.write_bytes(path.read_bytes())
    if fault == 'replaced':
      copy.replace(path)
    else:
      path.unlink()
      path.symlink_to(copy)
  elif fault == 'corrupt':
    # Reproduce a same-size edit even if metadata cannot distinguish it.
    original = path.lstat()
    path.write_bytes(path.read_bytes().replace(b'268435456', b'268435455'))
    monkeypatch.setattr(Path, 'lstat', lambda _: original)
  assert capture.verified(path) is None


@pytest.mark.parametrize('fault', ['first', 'last', 'native', 'ok'])
def test_fe_capture_distinguishes_interrupted_snapshots_and_native_errors(builder, tmp_path, monkeypatch, fault):  # noqa: F811
  vendor = builder['vendor']
  path = builder['destination'].with_suffix('.build.json')
  previous = b'previous diagnostic'
  path.write_bytes(previous)
  calls = []

  def native(source, destination, **kwargs):
    calls.append(True)
    assert json.loads(path.read_bytes())['state'] == 'building'
    if fault == 'native':
      raise RuntimeError('original native failure')
    return destination

  replace = Path.replace
  def interrupted(source, target):
    if target == path and ((fault == 'first' and not calls) or (fault in ('last', 'native') and calls)):
      raise OSError('injected save failure')
    return replace(source, target)

  monkeypatch.setattr(Path, 'replace', interrupted)
  vendor.build_engine = native
  def run(capture):
    diag.instrument_builder(vendor, builder['trt'], analysis=lambda p: {}, summary=capture)
    vendor.build_engine(tmp_path / 'unused', builder['destination'], workspace=256 << 20)

  capture = diag.BuildSummary()
  if fault == 'ok':
    run(capture)
    assert capture.verified(path)['workspace_bytes'] == 256 << 20
    second = diag.BuildSummary()
    run(second)
    assert second.verified(path)['workspace_bytes'] == 256 << 20
    assert capture.verified(path) is None and len(calls) == 2
  else:
    with pytest.raises(RuntimeError if fault == 'native' else OSError,
                       match='original native failure' if fault == 'native' else 'injected save failure'):
      run(capture)
    assert capture.verified(path) is None
    if fault == 'first':
      assert not calls and path.read_bytes() == previous
    else:
      assert calls == [True] and json.loads(path.read_bytes())['state'] == 'building'
    assert not path.with_suffix('.json.tmp').exists()
    # A new, explicitly invoked build must acquire its own proof.
    fault = 'ok'
    run(capture)
    assert capture.verified(path)['workspace_bytes'] == 256 << 20


@pytest.mark.parametrize('message', ['한글', 'x'*16384, 'x'*16385, '넥쏘🎮'*20000, 'x' * 65537 + chr(0xd800)])
@pytest.mark.parametrize('extra', [-1, 0, 1])
def test_verbose_capacity_counts_encoded_bytes_and_never_splits_line(message, extra):
  import io
  expected = ('3 ' + message + '\n').encode(errors='replace')
  start = (32 << 20) - len(expected) - extra
  capture = dict(log_bytes=start, log_truncated=False)
  stream = io.BytesIO()
  diag._write_verbose(capture, stream, 3, message)
  assert stream.getvalue() == (b'' if extra < 0 else expected)
  assert capture == dict(log_truncated=extra < 0, log_bytes=start + len(stream.getvalue()))


@pytest.mark.parametrize('failed', [None, 0, 1, 'exception'])
def test_verbose_file_failure_does_not_break_native_logger(failed):
  class Stream:
    def write(self, data):
      if failed == 'exception':
        raise OSError('full')
      return failed
  capture = dict(log_bytes=0)
  diag._write_verbose(capture, Stream(), 1, 'x'*65536)
  assert capture['log_error'] == ('OSError' if failed == 'exception' else 'partial_write')
  assert capture['log_bytes'] == (1 if failed == 1 else 0)


def test_fe_compact_rows_preserve_short_long_and_unknown_diagnostics():
  lines = ['한글', 'Error Code 10', 'CUDA' * 660 + ' out of memory', chr(0xd800), '456' * 200]
  entries = [diag._TailEntry(str(i), line) for i, line in enumerate(lines)]
  expected = [dict(severity=str(i), message=line[:2000]) for i, line in enumerate(lines)]
  assert diag._SummaryEncoder(indent=2).encode(entries) == json.dumps(expected, indent=2)
  assert diag.classify_failure('', entries) == diag.classify_failure('', expected)


def test_fe_long_native_logs_stay_bounded_and_preserve_exact_evidence(builder):  # noqa: F811
  vendor, destination = builder['vendor'], builder['destination']
  summary = diag.BuildSummary()
  profile = 'nexo-experiment-fe_gelu_replay'
  marker = 'cudaErrorMemoryAllocation' + '한글' * 500 + chr(0xd800)
  def line(i):
    return f'Node {i} ' + 'tactic 123: 4.0 ms; blocked by workspace limit. ' * 50

  retained = []
  def noisy(source, output, **kwargs):
    logger = vendor.trt.Logger(2)
    logger.log(1, marker)
    tracked = tracemalloc.is_tracing()
    if not tracked:
      tracemalloc.start()
    try:
      for i in range(2010):
        logger.log(4, line(i))
      if not tracked:
        retained.append(tracemalloc.get_traced_memory()[0])
    finally:
      if not tracked:
        tracemalloc.stop()
    raise RuntimeError('simulated build failure')

  vendor.build_engine = noisy
  diag.instrument_builder(vendor, builder['trt'], profile=profile, analysis=lambda _: {}, verbose_log=True, summary=summary)
  with pytest.raises(RuntimeError, match='simulated build failure'):
    vendor.build_engine('unused', destination, report=lambda *args: None, workspace=256 << 20)
  path = destination.with_suffix('.build.json')
  actual = json.loads(path.read_bytes())
  assert actual['message_count'] == 2011 and actual['truncated']
  assert actual['log_tail'] == [dict(severity='4', message=line(i)[:2000]) for i in range(10, 2010)]
  assert actual['warning_error_tail'] == [dict(severity='1', message=marker)]
  assert summary.verified(path)['failure_diagnosis']['memory_failure_observed']
  verbose = destination.with_suffix('.trt.log').read_bytes()
  assert verbose.startswith(('1 ' + marker + '\n').encode(errors='replace'))
  assert verbose.endswith(('4 ' + line(2009) + '\n').encode())
  if retained:
    assert retained[0] < 2 << 20


@pytest.mark.parametrize('failure', ['serialize', 'move', 'nested', 'cancel', 'ok', 'cancel_disk', 'move_oom', 'ok_oom'])
def test_fe_drops_builder_allocations_before_final_diagnostic(builder, monkeypatch, failure):  # noqa: F811
  from types import SimpleNamespace
  import weakref
  from jetlink import onnx_patch

  vendor, trt, destination = builder['vendor'], builder['trt'], builder['destination']
  live, observed, retained, loggers, entries = [], [], [], [], []
  failure, _, diagnostic_error = failure.partition('_')

  class Buffer(bytearray):
    num_layers = 1

  def allocate():
    block = Buffer(1 << 20)
    live.append(weakref.ref(block))
    return block

  class Entry(diag._TailEntry):
    def __init__(self, *args):
      super().__init__(*args)
      entries.append(weakref.ref(self))

  class Summary(diag.BuildSummary):
    def save(self, target, details):
      if live:
        observed.append(sum(len(ref()) for ref in live if ref() is not None))
        if diagnostic_error == 'disk':
          raise OSError('diagnostic disk full')
        if diagnostic_error == 'oom':
          raise MemoryError('diagnostic allocation failed')
      super().save(target, details)

  class Native(trt.Builder):
    def create_network(self, flags):
      return allocate()

    def build_serialized_network(self, network, config):
      loggers.append(self.logger)
      self.logger.log(1, 'simulated warning')
      plan = allocate()
      if failure in ('move', 'ok'):
        return plan
      try:
        raise MemoryError('simulated tactic allocation failure')
      except MemoryError as error:
        retained.append(error)
        if failure == 'nested':
          raise RuntimeError('simulated build failure') from None
        if failure == 'cancel':
          raise KeyboardInterrupt('simulated cancellation') from error
        raise

  def interrupted(source, target):
    assert Path(source).stat().st_size == 1 << 20
    raise OSError('simulated plan move failure')

  # Keep the pinned builder's call stack, staged write and diagnostic path.
  monkeypatch.setattr(onnx_patch, 'patch_file', lambda src, dst: Path(dst).write_bytes(b''))
  monkeypatch.setattr(diag, '_TailEntry', Entry)
  monkeypatch.setattr(trt, 'Builder', Native)
  if failure == 'move':
    monkeypatch.setattr(vendor, 'shutil', SimpleNamespace(move=interrupted))
  summary = Summary()
  diag.instrument_builder(vendor, trt, profile='nexo-experiment-fe_gelu_replay', analysis=lambda _: {}, summary=summary)

  def run():
    return vendor.build_engine('unused', destination, report=lambda *args: None, fp16=False, workspace=256 << 20)

  if failure == 'ok' and diagnostic_error:
    with pytest.raises(MemoryError, match='diagnostic allocation') as raised:
      run()
    retained.append(raised.value)
  elif failure == 'ok':
    assert run() == destination and destination.stat().st_size == 1 << 20
  else:
    kind = {'serialize': MemoryError, 'move': OSError, 'nested': RuntimeError, 'cancel': KeyboardInterrupt}[failure]
    with pytest.raises(kind, match='simulated') as raised:
      run()
    retained.append(raised.value)
    assert not destination.exists() and all(error.__traceback__ is not None for error in retained)
  assert len(live) == 2 and observed == [0]
  assert all(ref() is None for ref in live)
  # Neither a retained plugin logger nor an exception should keep the tail.
  path = destination.with_suffix('.build.json')
  if diagnostic_error:
    assert summary.verified(path) is None and json.loads(path.read_bytes())['state'] == 'building'
  else:
    assert json.loads(path.read_bytes())['warning_error_tail'] == [dict(severity='1', message='simulated warning')]
  loggers[0].log(1, 'late warning')
  assert builder['console'] == ['simulated warning', 'late warning']
  assert entries and all(ref() is None for ref in entries)
  evidence = summary.verified(path)
  if failure == 'cancel' or diagnostic_error:
    assert evidence is None
  else:
    assert (evidence['failure_diagnosis'] is None) == (failure == 'ok')
