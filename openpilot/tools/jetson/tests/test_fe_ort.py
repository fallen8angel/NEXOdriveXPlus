"""FE CPU reference admission and read-only parked checks. No device access."""
import hashlib
import json
import os
import sys

import pytest

from openpilot.tools.jetson import fe_gelu, fe_ort, fe_study as study, nexo_n16_partition_cpu_parity as parity
from openpilot.tools.jetson.tests import test_fe_parked, test_fe_study
from openpilot.tools.nexo_usb import fe_bench as cli

runtime = test_fe_study.runtime
observed = test_fe_parked.observed


@pytest.fixture
def cache(runtime, monkeypatch):
  directory = runtime/'cache/nexo-ort-validation-deps'
  package = directory/'onnxruntime'
  (package/'capi').mkdir(parents=True)
  monkeypatch.setattr(parity, 'ORT_CACHE', runtime/'cache/nexo-n16-cpu-ort')
  monkeypatch.setattr(parity, 'ORT_VALIDATION_CACHE', directory)
  mock = {}
  for key in fe_ort.FILES:
    data = b'__version__ = "1.23.2"\nraise AssertionError("never execute")\n'
    if key.endswith(fe_ort.EXTENSION):
      data = b'\x7fELF\x02\x01\x01' + bytes(9) + b'\x03\x00\xb7\x00' + bytes(270000)
    (package/key).write_bytes(data)
    mock[key] = len(data), hashlib.sha256(data).hexdigest()
  assert len(mock) == 9
  monkeypatch.setattr(fe_ort, 'FILES', mock)
  monkeypatch.setattr(study.importlib.util, 'find_spec', lambda name: None if name == 'onnxruntime' else True)
  return directory


def test_only_verified_subset_reaches_scratch(cache, tmp_path):
  package = cache/'onnxruntime'
  for extra in ('experimental.py', 'capi/extra.so', 'capi/__init__.pyc', 'unsafe.pth'):
    (package/extra).write_bytes(b'not part of the reference')
  copied = tmp_path/'private'
  before = list(sys.path)
  assert fe_ort.verify(cache, lambda: None, destination=copied) == ('match', 9)
  assert {str(p.relative_to(copied)) for p in copied.rglob('*') if p.is_file()} == set(fe_ort.FILES)
  assert all((copied/k).read_bytes() == (package/k).read_bytes() and not (copied/k).samefile(package/k) for k in fe_ort.FILES)
  assert sys.path == before and copied.stat().st_mode & 0o077 == 0


@pytest.mark.parametrize('fault', ['digest', 'truncated', 'link', 'parent_link', 'fifo', 'hardlink', 'missing'])
def test_reject_unexpected_files_before_cpu_or_gpu(runtime, cache, fault):
  path = cache/'onnxruntime/capi'/fe_ort.EXTENSION
  if fault == 'digest':
    data = path.read_bytes()
    path.write_bytes(data[:-1] + b'X')
  elif fault == 'truncated':
    path.write_bytes(b'')
  elif fault in ('link', 'parent_link'):
    part = path if fault == 'link' else path.parent
    part.symlink_to(part.rename(runtime/'moved'))
  elif fault == 'hardlink':
    os.link(path, runtime/'other')
  else:
    path.unlink()
    if fault == 'fifo':
      os.mkfifo(path)
  report = {}
  with pytest.raises(study.Blocked, match='ORT_VALIDATION_FILES'):
    study.study(runtime, True, report)
  assert report['missing'] == ['onnxruntime'] and report['ort_validation']['matched'] < 9
  assert not (runtime/'cache/nexo-engine-preparation.lock').exists()


def test_change_during_verification_and_interrupt(cache):
  path = cache/'onnxruntime/capi'/fe_ort.EXTENSION
  calls = []
  def change():
    calls.append(1)
    if len(calls) == 19:  # two checks per small file, plus a check before each chunk of the last file
      data = path.read_bytes()
      path.rename(cache/'old')
      path.write_bytes(data)
  assert fe_ort.verify(cache, change) == ('changed', 8)
  with pytest.raises(study.Blocked, match='INSTALL_OR_LINK'):
    study.verify_ort(cache.parent, lambda: False, {})


def test_read_only_parked_proof_does_not_admit_worker(cache, observed, monkeypatch, capsys):
  monkeypatch.setattr(fe_ort, 'cpu_package', lambda *_: pytest.fail('unexpected CPU work'))
  monkeypatch.setattr(study.select, 'select', lambda *_: ([], [], []))
  monkeypatch.setattr(study.os, 'getpid', os.getpid, raising=False)
  monkeypatch.setattr(study, 'hud_memory', lambda current: {})
  monkeypatch.setattr(test_fe_study.supervisor, 'memory_attribution', lambda: observed[1])
  study.parked_main(resources=True)
  report = json.loads(capsys.readouterr().out)
  assert report['missing'] == ['onnxruntime'] and report['reverse_offroad'] is False
  assert report['ort_validation'] == {'state': 'match', 'matched': 9}
  cli.summarize_parked(report, resources=True)
  assert '9 / 9' in capsys.readouterr().out
  with pytest.raises(cli.Stop):
    cli.summarize_parked({**report, 'reverse_code': 'unknown'}, resources=True)
  with pytest.raises(cli.Stop):
    cli.summarize(report, True)
  assert list(cache.parent.iterdir()) == [cache]


@pytest.mark.parametrize('change', ['normal', 'ram', 'offroad', 'other_package'])
def test_verified_cache_only_resolves_ort_and_preserves_guards(runtime, cache, monkeypatch, change):
  report = {}
  monkeypatch.setattr(study, 'reverse', lambda port=None: 22)
  if change == 'ram':
    monkeypatch.setattr(test_fe_study.supervisor, 'available', lambda: (6656 << 20) - 1)
  elif change == 'offroad':
    monkeypatch.setattr(study, 'reverse', lambda port=None: 22 if port is None else 44)
  elif change == 'other_package':
    monkeypatch.setattr(study.importlib.util, 'find_spec', lambda name: None if name in ('onnxruntime', 'onnx') else True)
  if change != 'normal':
    reason = {'ram': 'RAM_RESERVE', 'offroad': 'OFFROAD_DENIED', 'other_package': 'MISSING_PACKAGES'}[change]
    with pytest.raises(study.Blocked, match=reason):
      study.study(runtime, True, report)
    return
  study.study(runtime, False, report)
  assert report['default_ort_missing'] and report['missing'] == [] and report['phase'] == 'preflight_only'
  assert 'ort_sidecar_loaded' not in report and not (cache.parent/'nexo-engine-preparation.lock').exists()


@pytest.mark.parametrize('state,matched', [('missing', 9), ('match', 8), ('match', True), ('match', 10), ('unknown', 0), ([], 0)])
def test_reject_inconsistent_hash_reports(state, matched):
  with pytest.raises(cli.Stop):
    cli.show_ort({'ort_validation': {'state': state, 'matched': matched}})


def test_cpu_child_cannot_proceed_with_unverified_runtime(tmp_path, monkeypatch):
  import io
  monkeypatch.setattr(fe_ort, 'cpu_package', lambda *_: (_ for _ in ()).throw(RuntimeError('private details')))
  monkeypatch.setattr(fe_gelu, 'prepare_comparison', lambda *_: pytest.fail('unexpected model comparison'))
  stream = io.BytesIO()
  fe_gelu._cpu_payload(stream, tmp_path/'source', tmp_path/'models', sidecar=True)
  assert json.loads(stream.getvalue()) == {'failed': True}
  with pytest.raises(ValueError, match='preparation'):
    fe_gelu._consume_cpu(stream, None, None, {}, sidecar=True)


def test_hud_rollups_are_scoped_and_private(tmp_path):
  base, proc = tmp_path/'groups', tmp_path/'proc'
  service = base/'system.slice/carrot-jetlink-hud.service'
  service.mkdir(parents=True)
  (base/'cgroup.controllers').touch()
  members = service/'cgroup.procs'
  members.write_text('1\n2\n3\n4\n')
  for index, cmd in enumerate((b'/bin/ffmpeg', b'/opt/carrot-jetlink/venv/bin/python\0/opt/carrot-jetlink/current/tools/jetlink/hud.py',
                               b'python\0-m\0openpilot.tools.jetson.hud\0--renderer-child', b'private-data'), 1):
    path = proc/str(index)
    path.mkdir(parents=True)
    (path/'cmdline').write_bytes(cmd+b'\0private-data')
    (path/'smaps_rollup').write_text(f'Pss: {index} kB\nPrivate_Dirty: 2 kB\n')
  rows = study.hud_memory(lambda: True, base, proc)
  assert rows == {k: {'Pss': i, 'Private_Dirty': 2} for i, k in enumerate(('encoder', 'supervisor', 'renderer'), 1)}
  with pytest.raises(study.Blocked):
    study.hud_memory(lambda: False, base, proc)
  members.write_text('1\n..\n')
  assert not study.hud_memory(lambda: True, base, proc)


def test_verified_run_selects_disposable_cpu_child(runtime, cache, monkeypatch):
  called = []
  def monitor(*args, sidecar, paced):
    called.append((sidecar, paced))
    return {'reason': 'CPU_PARITY', 'synthetic_passed': False}
  monkeypatch.setattr(study, 'reverse', lambda port=None: 22)
  monkeypatch.setattr(study, 'supervise', monitor)
  report = {}
  study.study(runtime, True, report)
  assert called == [(True, False)]
  assert report['ort_validation']['matched'] == 9 and report['reason'] == 'CPU_PARITY'
  assert report['synthetic_passed'] is False


def test_parked_full_observation_needs_own_hash_evidence(cache, observed, monkeypatch, capsys):
  monkeypatch.setattr(fe_ort, 'cpu_package', lambda *_: pytest.fail('unexpected CPU work'))
  study.parked_main()
  reply = json.loads(capsys.readouterr().out)
  assert reply['missing'] == ['onnxruntime'] and reply['phase'] == 'parked_observed'
  assert reply['ort_validation'] == {'state': 'match', 'matched': 9} and reply['reverse_offroad'] is False
  cli.summarize_parked(reply)
  reply['ort_validation'] = {'state': 'digest', 'matched': 8}
  with pytest.raises(cli.Stop):
    cli.summarize_parked(reply)


@pytest.mark.parametrize('case', ['complete', 'partial', 'eof', 'revoked'])
def test_small_ort_buffer_keeps_guard_window(cache, tmp_path, monkeypatch, case):
  from contextlib import contextmanager
  from types import SimpleNamespace

  original = os.fdopen
  windows, blocks = [], set()
  def guard():
    if case == 'revoked' and windows and windows[-1] == 128 << 10:
      raise study.Blocked('INSTALL_OR_LINK')
    windows.append(0)

  @contextmanager
  def observe(fd, mode, **options):
    assert options['buffering'] == 0
    with original(fd, mode, **options) as source:
      def readinto(buf):
        blocks.add(id(buf.obj))
        assert len(buf.obj) <= 32 << 10
        if case == 'eof' and windows[-1] >= 32 << 10:
          return 0
        if case == 'partial' and len(buf) > 4096:
          assert windows[-1] == 0
          buf = buf[:4096]
        count = source.readinto(buf)
        windows[-1] += count
        return count
      yield SimpleNamespace(readinto=readinto, read=source.read)

  monkeypatch.setattr(fe_ort.os, 'fdopen', observe)
  target = tmp_path/'private'
  if case == 'revoked':
    with pytest.raises(study.Blocked, match='INSTALL_OR_LINK'):
      fe_ort.verify(cache, guard, destination=target)
  else:
    expected = ('changed', 8) if case == 'eof' else ('match', 9)
    assert fe_ort.verify(cache, guard, destination=target) == expected
    if case != 'eof':
      assert all((target/p).read_bytes() == (cache/'onnxruntime'/p).read_bytes() for p in fe_ort.FILES)
  assert len(blocks) == 1 and 0 < max(windows) <= 128 << 10
  if case == 'complete':
    assert windows[-4:] == [128 << 10, 128 << 10, 270020 - (256 << 10), 0]


def test_short_scratch_copy_never_approves_the_source_digest(cache, tmp_path, monkeypatch):
  from contextlib import contextmanager
  from pathlib import Path
  from types import SimpleNamespace

  target = tmp_path/'private'
  original = Path.open

  @contextmanager
  def incomplete(path, mode, *args, **kwargs):
    with original(path, mode, *args, **kwargs) as stream:
      if mode == 'xb' and path == target/'capi'/fe_ort.EXTENSION:
        yield SimpleNamespace(write=lambda data: stream.write(data[:-1]))
      else:
        yield stream

  monkeypatch.setattr(Path, 'open', incomplete)
  assert fe_ort.verify(cache, lambda: None, destination=target) == ('changed', 8)
