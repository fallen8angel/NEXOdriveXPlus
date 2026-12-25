"""Non-bootable archive fixtures only. No live system manager or hardware required."""
import hashlib
from pathlib import Path
import tarfile
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.tools.nexo_usb import parked_cpu as cpu, parked_pair as pair


UID = 1093


@pytest.fixture
def inputs(tmp_path, monkeypatch):
  # Never grant privileges. Simulate the offline build host in CI containers, too.
  monkeypatch.setattr(pair, 'os', NS(geteuid=lambda: 1092, path=pair.os.path, fstat=pair.os.fstat))
  comma = {p: p.encode() for p in pair.STOCK}
  jetson = {'etc/nv_tegra_release': b'# R36 (release)\n', pair.SYSTEM+'sockets.target': b'[Unit]\n',
            'etc/passwd': b'root:x:0:0::/:/bin/sh\nworker:x:1093:1093::/:/bin/sh\n'}
  monkeypatch.setattr(pair.image.agnos_session, 'WATCHER_SHA', hashlib.sha256(comma[pair.STOCK[-1]]).hexdigest())
  def profile(path):
    return pair.image.agnos_session.owner.PROFILE if all((path/p).read_bytes() == p.encode() for p in pair.STOCK) else {}
  monkeypatch.setattr(pair, 'agnos_profile', profile)
  def stage(uid=UID, trailer=b''):
    sources = [tmp_path/'stock.tar', tmp_path/'host.tar']
    for path, base in zip(sources, (comma, jetson), strict=True):
      with tarfile.open(path, 'x') as out:
        pair.image.add_assets(out, base)
    with sources[-1].open('ab') as out:
      out.write(trailer)
    pair.build_pair(*sources, uid, tmp_path/'pair')
  return comma, jetson, stage


def test_pair_preserves_existing_entries_and_checks_pins(tmp_path, inputs):
  comma, jetson, stage = inputs
  stage()
  ns = {}
  exec(cpu.worker_program(True, restricted=True), ns)
  for board, original, contents, uid in [('comma', 'stock.tar', comma, None), ('jetson', 'host.tar', jetson, UID)]:
    base, output = tmp_path/original, tmp_path/'pair'/(board+'.tar')
    with tarfile.open(base) as old, tarfile.open(output) as new:
      old.getmembers()
      assert output.read_bytes()[:old.offset] == base.read_bytes()[:old.offset]
      assert set(new.getnames()) == set(contents) | set(pair.image.assets(uid))
      for key in pair.image.assets(uid):
        entry = new.getmember(key)
        assert entry.uid == entry.gid == 0
        if entry.issym():
          assert entry.linkname == '../'+Path(key).name
          continue
        if key.endswith('LICENSE.jetlink'):
          continue
        blob = tmp_path/'fixture'
        blob.write_bytes(new.extractfile(entry).read())
        kind = ('program' if key.endswith(('.pyz', '.py')) else 'opt_in' if key.endswith('/opt-in')
                else 'broker' if key.endswith('@.service') else 'unit')
        check = ns['pinned_boot_file']
        assert check(board, kind, blob, uid)
        if uid and kind != 'broker':
          assert not check(board, kind, blob, uid+1)
        blob.write_bytes(blob.read_bytes()+b'\n')
        assert not check(board, kind, blob, uid)
  with pytest.raises(ValueError):
    pair.build_pair(tmp_path/'stock.tar', tmp_path/'host.tar', UID, tmp_path/'pair')


@pytest.mark.parametrize('fault', ['uid', 'root', 'duplicate', 'other', 'override', 'old', 'bench', 'parent', 'unit', 'watcher', 'boot', 'tail', 'path'])
def test_pair_never_returns_half_a_build(tmp_path, inputs, fault):
  comma, jetson, stage = inputs
  if fault == 'duplicate':
    jetson['etc/passwd'] += b'another:x:1093:1099::/:/bin/sh\n'
  if fault == 'other':
    jetson['etc/nv_tegra_release'] = b'# R35 (release)'
  if fault == 'override':
    comma['etc/systemd/system/adbd.service.d/wrong.conf'] = b'[Unit]'
  if fault == 'old':
    jetson['etc/systemd/system/nexo-fe-ai3.socket'] = b'old'
  if fault == 'bench':
    comma['etc/nexo-fe-bench/detached'] = b'bench'
  if fault == 'parent':
    jetson['usr/lib/nexo-fe-parked'] = '/etc'
  if fault == 'unit':
    jetson['etc/systemd/system/sockets.target'] = '/dev/null'
  if fault == 'watcher':
    comma[pair.STOCK[-1]] = b'modified'
  if fault == 'boot':
    comma['VERSION'] = b'20.8'
  if fault == 'path':
    jetson['etc/../bad'] = b'file'
  with pytest.raises(ValueError):
    stage({'uid': UID+1, 'root': 0}.get(fault, UID), b'invalid' if fault == 'tail' else b'')
  assert not (tmp_path/'pair').exists()
  assert sorted(p.name for p in tmp_path.iterdir()) == ['host.tar', 'stock.tar']


@pytest.mark.parametrize('board', ['comma', 'jetson'])
def test_wrong_boot_image_disallows_live(board, monkeypatch):
  report = dict(restricted=True, request_bulk=True, host_usb=dict(image={'unit': 'unexpected'}))
  monkeypatch.setattr(cpu, 'image_files', lambda *a, **kw: {'program': 'unexpected'})
  monkeypatch.setattr(cpu.v, 'bulk_gadget', lambda: cpu.FE_IDS)
  monkeypatch.setattr(cpu.v, 'agnos_profile', lambda: pair.image.agnos_session.owner.PROFILE)
  monkeypatch.setattr(cpu, 'transport_identity', lambda: pytest.fail('Must not claim a mismatched installation'))
  assert cpu.parked_mapping(report) is None
  assert report['bulk']['status'] == 'boot_image_unverified'
  assert board+'_boot_image_unverified' in cpu.live_blockers(report)


@pytest.mark.parametrize('counts', [None, [], [2, 3, 9], [2., 3, 10], [10, 3, 2], [2, 3, 10]])
def test_only_exact_parked_cube_profile(counts):
  expected = np.zeros((24, cpu.OUTPUTS), '<f2')
  row = dict(ns=[60_000_000]*24, process_ns=[100_000_000]*24, stage_max_ms=[17]*4, stage_mean_ms=[14]*4,
             setup_ns=100, prime_ns=1000, policy_weights=43, late_weights=8, worst_stages_ms=[15]*4,
             status='measured', first_changed_input_index={}, comparison={}, sha256=hashlib.sha256(expected).hexdigest())
  if counts is not None:
    row['widened_cubes'] = counts
  report = dict(cpu_comparison={}, bind_policy=True, bind_late=True, cubes=True)
  if counts != [2, 3, 10] or type(counts[0]) is not int:
    with pytest.raises(ValueError, match='cube proof'):
      cpu.verify_split(report, row, expected)
    assert not report['arm_split']['bit_exact']
  else:
    cpu.verify_split(report, row, expected)
    assert report['arm_split']['bit_exact'] and report['arm_split']['over_50ms'] == 24
    assert 'cpu_bit_exact' not in report and 'live' not in report


def test_cube_graph_requires_pins_and_bindings():
  with pytest.raises(ValueError, match='require late'):
    cpu.worker_source('ab'*32, screen_split=True, bind_policy=True, cubes=True)
  source = cpu.worker_source('ab'*32, screen_split=True, bind_policy=True, bind_late=True, cubes=True)
  assert 'cubes=True' in source
  ns = {}
  exec(cpu.worker_program(), ns)
  with pytest.raises(ValueError, match='Unexpected cube source'):
    ns['vision_cubes'](b'wrong', parked=True)


@pytest.mark.parametrize('fault', ['missing_peer', 'missing_unit', 'unexpected_file', 'no_uid', 'bad_uid', 'missing_socket', None])
def test_boot_evidence_incomplete_even_when_usb_is_available(fault):
  comma = dict(image=dict.fromkeys(('unit', 'program', 'wants', 'opt_in'), 'present'))
  jetson = dict(image=dict.fromkeys(('unit', 'program', 'wants', 'broker'), 'present'), ai3_state='present', worker_uid=UID)
  if fault == 'missing_peer':
    jetson.pop('image')
  if fault == 'missing_unit':
    del comma['image']['unit']
  if fault == 'unexpected_file':
    jetson['image']['program'] = 'unexpected'
  if fault == 'no_uid':
    jetson.pop('worker_uid')
  if fault == 'bad_uid':
    jetson['worker_uid'] = 0
  if fault == 'missing_socket':
    jetson['ai3_state'] = 'missing'
  assert bool(list(cpu.boot_blockers(comma, jetson))) == bool(fault)


def test_matching_content_cannot_mask_replaced_boot_file(tmp_path):
  path = tmp_path/'unit'
  path.write_text(pair.image.UNIT)
  st = path.lstat()
  assert cpu.pinned_boot_file('comma', 'unit', path, None, st)
  path.rename(tmp_path/'other')
  path.write_text(pair.image.UNIT)
  assert not cpu.pinned_boot_file('comma', 'unit', path, None, st)


def test_every_finite_widened_half_cube():
  import onnx
  from onnx import helper as h, TensorProto as tp
  import onnxruntime as ort
  values = np.arange(65536, dtype=np.uint16).view(np.float16)
  values = values[np.isfinite(values)]
  assert len(values) == 63488

  def desc(name, dtype):
    return h.make_tensor_value_info(name, dtype, [len(values)])
  nodes = [h.make_node('Cast', ['input'], ['x'], to=tp.FLOAT), h.make_node('Pow', ['x', 'three'], ['original']),
           h.make_node('Mul', ['x', 'x'], ['square']), h.make_node('Mul', ['square', 'x'], ['candidate'])]
  graph = h.make_graph(nodes, 'cube', [desc('input', tp.FLOAT16)], [desc('original', tp.FLOAT), desc('candidate', tp.FLOAT)],
                       [h.make_tensor('three', tp.FLOAT, [], [3])])
  model = h.make_model(graph, opset_imports=[h.make_opsetid('', 17)], ir_version=10)
  onnx.checker.check_model(model, full_check=True)
  for threads in (2, 4, 6):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), sess_options=opts, providers=['CPUExecutionProvider'])
    original, candidate = session.run(None, {'input': values})
    assert np.isfinite(original).all() and original.tobytes() == candidate.tobytes()
