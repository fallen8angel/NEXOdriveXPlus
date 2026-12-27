"""Non-bootable archive fixtures only. No live system manager or hardware required."""
import hashlib
import io
from pathlib import Path
import tarfile
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.tools.nexo_usb import parked_cpu as cpu, parked_pair as pair


UID = 1093
# Headers only, no executable test components.
ARM_HEADER = b'\x7fELF\x02\x01\x01'+bytes(9)+b'\x03\0\xb7\0'+bytes(44)


PROGRAMS = ('systemctl', 'bash', 'mount', 'umount')


def stock_members(out, base, *, no_exec=None):
  for name, data in base.items():
    if isinstance(data, bytes) and (name in ('usr/comma/adbd', 'usr/comma/set_adb.sh', pair.LAUNCHER) or
                                    name.startswith(('usr/bin/', 'bin/', 'usr/lib/systemd/system-generators/'))):
      entry = tarfile.TarInfo(name)
      entry.size, entry.mode = len(data), 0o644 if name == no_exec else 0o755
      if name != no_exec and name in ('usr/bin/mount', 'usr/bin/umount'):
        entry.mode = 0o4755
      out.addfile(entry, io.BytesIO(data))
    else:
      pair.image.add_assets(out, {name: data})


@pytest.fixture
def inputs(tmp_path, monkeypatch):
  # Never grant privileges. Simulate the offline build host in CI containers, too.
  monkeypatch.setattr(pair, 'os', NS(geteuid=lambda: 1092, path=pair.os.path, fstat=pair.os.fstat, open=pair.os.open,
                                      O_NOFOLLOW=pair.os.O_NOFOLLOW, O_NONBLOCK=pair.os.O_NONBLOCK))
  comma = {p: p.encode() for p in (*pair.STOCK, pair.COMMA)}
  comma[pair.LAUNCHER] = b'launcher'
  monkeypatch.setattr(pair, 'LAUNCHER_SHA', hashlib.sha256(comma[pair.LAUNCHER]).hexdigest())
  monkeypatch.setattr(pair, 'COMMA_SHA', hashlib.sha256(comma[pair.COMMA]).hexdigest())
  for key in (*pair.STOCK[3:], pair.COMMA):
    comma[pair.START+Path(key).name] = '/'+key
  jetson = {'etc/nv_tegra_release': b'# R36 (release)\n', pair.SYSTEM+'sockets.target': b'[Unit]\n',
            'etc/passwd': b'root:x:0:0::/:/bin/sh\nworker:x:1093:1093::/:/bin/sh\n'}
  monkeypatch.setattr(pair.image.agnos_session, 'WATCHER_SHA', hashlib.sha256(comma[pair.STOCK[-1]]).hexdigest())
  def profile(path):
    return pair.image.agnos_session.owner.PROFILE if all((path/p).read_bytes() == p.encode() for p in pair.STOCK) else {}
  monkeypatch.setattr(pair, 'agnos_profile', profile)
  comma.update({'usr/bin/'+name: ARM_HEADER for name in PROGRAMS})
  comma['bin'] = 'usr/bin'
  comma.update({'usr/bin/python3': 'python3.12', 'usr/bin/python3.12': ARM_HEADER, 'usr/comma/adbd': b'fixture',
                'etc/passwd': b'comma:x:1000:1000::/home/comma:/bin/bash\n'})
  monkeypatch.setattr(pair, 'ADBD_SHA', hashlib.sha256(comma['usr/comma/adbd']).hexdigest())
  jetson.update({'usr/bin/python3': '/usr/bin/python3.10', 'usr/bin/python3.10': ARM_HEADER})
  def stage(uid=UID, trailer=b'', *, no_exec=None, overlays=False, runtime=False, generators=False, register=False):
    sources = [tmp_path/'stock.tar', tmp_path/'host.tar']
    for path, base in zip(sources, (comma, jetson), strict=True):
      with tarfile.open(path, 'x') as out:
        stock_members(out, base, no_exec=no_exec)
    with sources[-1].open('ab') as out:
      out.write(trailer)
    pair.build_pair(*sources, uid, tmp_path/'pair', overlays=overlays, runtime=runtime, generators=generators, register=register)
  return comma, jetson, stage


@pytest.mark.parametrize('fault', [None, 'mixed', 'tamper', 'mode', 'uid', 'mount', 'alias', 'late', 'wrong_origin'])
def test_volatile_pair_uses_only_trusted_tmpfs_and_matching_worker(tmp_path, inputs, monkeypatch, fault):
  import os
  import zipfile
  inputs[-1](runtime=True)
  ns = {}
  exec(cpu.worker_program(True, restricted=True), ns)
  # Only simulate ownership in this temporary tree, never change a real owner.
  real = Path.lstat
  def trusted(path):
    st = real(path)
    return NS(st_uid=0, st_mode=st.st_mode, st_size=st.st_size, st_ctime_ns=st.st_ctime_ns, st_dev=st.st_dev, st_ino=st.st_ino)
  monkeypatch.setattr(Path, 'lstat', trusted)
  monkeypatch.setattr(os, 'geteuid', lambda: UID + int(fault == 'uid'))
  for board, worker in [('comma', None), ('jetson', UID)]:
    root = tmp_path/board
    mount = root/'proc/self/mountinfo'
    mount.parent.mkdir(parents=True)
    fs = 'tmpfs' if fault != 'mount' else 'ext4'
    mount.write_text(f'19 0 0:1 / /run rw,nosuid,nodev - {fs} tmpfs rw\n')
    with tarfile.open(tmp_path/'pair'/(board+'-run.tar')) as layer:
      assert set(layer.getnames()) == set(pair.image.runtime_assets(worker))
      for entry in layer:
        assert entry.name.startswith('run/') and '..' not in Path(entry.name).parts
        file = root/entry.name
        file.parent.mkdir(parents=True, exist_ok=True)
        if entry.issym():
          file.symlink_to(entry.linkname)
          assert file.resolve(strict=True).parent == root/'run/systemd/system'
        else:
          file.write_bytes(layer.extractfile(entry).read())
    code = root/'run/nexo-fe-parked-code'
    units = root/'run/systemd/system'
    if worker is None:
      unit, program = units/pair.image.OWNER, code/'owner.pyz'
      assert 'Before=adbd.service' in unit.read_text() and 'Type=notify' in unit.read_text()
      assert 'ConditionPathExists=/run/nexo-fe-parked-code/opt-in' in unit.read_text()
      with zipfile.ZipFile(program) as owner:
        assert b'/run/nexo-fe-parked-code/opt-in' in owner.read('__main__.py')
        compile(owner.read('__main__.py'), 'boot', 'exec')
    else:
      unit, program = units/pair.BROKER, code/'ai3.py'
      assert f'SocketUser={UID}\nSocketMode=0600' in (units/pair.image.SOCKET).read_text()
    assert '/'+str(program.relative_to(root)) in unit.read_text()
    if fault == 'mixed':
      copy = root/'usr/lib/nexo-fe-parked'/program.name
      copy.parent.mkdir(parents=True)
      copy.write_bytes(program.read_bytes())
    if fault == 'tamper':
      program.write_bytes(program.read_bytes()+b' ')
    if fault == 'mode':
      code.chmod(0o777)
    if fault == 'alias':
      code.rename(root/'other')
      code.symlink_to('../other')
    if fault == 'late':
      next(units.glob('*.wants/*')).unlink()
    if fault == 'wrong_origin':
      unit.write_bytes(pair.image.assets(worker)['etc/systemd/system/'+unit.name])
    for verify in (cpu.image_files, ns['image_files']):
      ok = set(verify(board, root, verify=True).values()) == {'present'}
      assert ok == (fault is None or (board == 'comma' and fault == 'uid'))


@pytest.mark.parametrize('problem', ['competing', 'override', 'partial', 'dependency', 'dropin'])
def test_volatile_pair_never_publishes_a_partial_build(tmp_path, inputs, problem):
  comma, host, stage = inputs
  if problem == 'competing':
    host['etc/systemd/system/nexo-fe-ai3.socket'] = b'untrusted'
  if problem == 'override':
    comma['run/systemd/system'] = '../tmp'
  if problem == 'partial':
    host['run/nexo-fe-parked-code/ai3.py'] = b'old'
  if problem == 'dependency':
    del host['usr/bin/python3']
  if problem == 'dropin':
    comma['run/systemd/system/adbd.service.d/extra.conf'] = b'unverified'
  with pytest.raises(ValueError):
    stage(runtime=True)
  assert not (tmp_path/'pair').exists()


def test_pair_preserves_existing_entries_and_checks_pins(tmp_path, inputs):
  comma, jetson, stage = inputs
  stage()
  pair.verify_pair(tmp_path/'pair/comma.tar', tmp_path/'pair/jetson.tar', UID)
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


@pytest.mark.parametrize('target', [*pair.STOCK[3:], pair.COMMA])
@pytest.mark.parametrize('fault', ['missing', 'retarget', 'stock_changed', 'lib_without_alias', 'lib', 'relative'])
def test_require_stock_activation(tmp_path, inputs, target, fault):
  comma, _, stage = inputs
  link = pair.START+Path(target).name
  if fault == 'missing':
    del comma[link]
  elif fault == 'retarget':
    comma[link] = '/dev/null'
  elif fault == 'stock_changed':
    comma[target] += b'\n'
  elif fault.startswith('lib'):
    comma[link] = '/'+target.removeprefix('usr/')
    if fault == 'lib':
      comma['lib'] = 'usr/lib'
  else:
    comma[link] = '../../../../'+target
  if fault in ('lib', 'relative'):
    stage()
    pair.verify_pair(tmp_path/'pair/comma.tar', tmp_path/'pair/jetson.tar', UID)
  else:
    with pytest.raises(ValueError):
      stage()
    assert not (tmp_path/'pair').exists()


@pytest.mark.parametrize('fault', ['lost_link', 'lost_socket', 'changed_broker', 'changed_uid', 'wrong_opt_in', 'reordered'])
def test_final_repacked_archives_are_verified_read_only(tmp_path, inputs, fault):
  comma, jetson, stage = inputs
  stage()
  files = [tmp_path/'final-comma.tar', tmp_path/'final-jetson.tar']
  originals = [comma | pair.image.assets(), jetson | pair.image.assets(UID)]
  if fault == 'lost_link':
    del originals[0]['etc/systemd/system/adbd.service.wants/'+pair.image.OWNER]
  elif fault == 'lost_socket':
    del originals[1]['etc/systemd/system/sockets.target.wants/'+pair.image.SOCKET]
  elif fault == 'changed_broker':
    originals[1]['etc/systemd/system/'+pair.BROKER] += b' '
  elif fault == 'changed_uid':
    originals[1].update(pair.image.assets(UID+1))
  elif fault == 'wrong_opt_in':
    originals[0]['etc/nexo-fe-parked/opt-in'] = b'untrusted'
  for file, assets in zip(files, originals, strict=True):
    with tarfile.open(file, 'x') as archive:
      stock_members(archive, dict(reversed(list(assets.items()))))
  before = [f.read_bytes() for f in files]
  if fault == 'reordered':
    pair.verify_pair(*files, UID)
  else:
    with pytest.raises(ValueError):
      pair.verify_pair(*files, UID)
  assert [f.read_bytes() for f in files] == before


@pytest.mark.parametrize('rows', [None, 2.0, 1, 2, 4, 9])
def test_only_two_row_receipt_for_requested_tail(rows):
  expected = np.zeros((24, cpu.OUTPUTS), '<f2')
  row = dict(ns=[60_000_000]*24, process_ns=[100_000_000]*24, stage_max_ms=[17]*4, stage_mean_ms=[14]*4,
             setup_ns=100, prime_ns=1000, policy_weights=43, late_weights=8, worst_stages_ms=[15]*4,
             status='measured', first_changed_input_index={}, comparison={}, sha256=hashlib.sha256(expected).hexdigest(),
             widened_cubes=[2, 3, 10])
  if rows is not None:
    row['policy_tail_rows'] = rows
  report = dict(cpu_comparison={}, bind_policy=True, bind_late=True, cubes=True, tail2=True)
  if type(rows) is int and rows == 2:
    cpu.verify_split(report, row, expected)
    assert report['arm_split']['bit_exact'] and report['arm_split']['policy_tail_rows'] == 2
    assert report['arm_split']['over_50ms'] == 24 and 'cpu_bit_exact' not in report
  else:
    with pytest.raises(ValueError, match='tail proof'):
      cpu.verify_split(report, row, expected)
    assert not report['arm_split']['bit_exact']


def test_tail_worker_requires_exact_graph_and_full_attention():
  with pytest.raises(ValueError, match='requires cubes'):
    cpu.worker_source('ab'*32, bind_late=True, tail2=True)
  program = cpu.worker_source('ab'*32, True, restricted=True, inspect_usb=True, screen_split=True,
                              bind_policy=True, bind_late=True, cubes=True, tail2=True)
  assert 'tail2=True' in program
  ns = {}
  exec(cpu.worker_program(True, restricted=True), ns)
  with pytest.raises(ValueError, match='tail source'):
    ns['policy_tail'](b'invalid', 2)


@pytest.mark.parametrize('fault', ['expired', 'replaced', 'lost', 'oversized', 'bad', 'reconnected'])
def test_same_bytes_never_cache_an_admission(tmp_path, monkeypatch, fault):
  import json
  from openpilot.tools.jetson import jetlink_ai_indicator as indicator
  path = tmp_path/'display'
  monkeypatch.setattr(indicator, 'DISPLAY_STATUS', path)
  clock = [100.]
  monkeypatch.setattr(cpu, 'time', NS(monotonic=lambda: clock[0]))
  raw = json.dumps(dict(updated=99.98, state='connected', last_peer_rx_mono=99.99, hello_complete=True,
                        inference_enabled=False, peer=dict(jetson_boot_id='test-private')))
  path.write_text(raw)
  link = {}
  cpu.decode_display.cache_clear()
  try:
    for _ in range(4):
      assert cpu.display_peer(link) == dict(jetson_boot_id='test-private')
    assert link['display']['parses'] == 1
    if fault == 'expired':
      clock[0] += 3
    elif fault == 'lost':
      path.unlink()
    elif fault == 'replaced':
      path.write_text(raw.replace('"connected"', '"not_ready"'))
    elif fault == 'oversized':
      path.write_text(raw+' '*65536)
    elif fault == 'bad':
      path.write_text('{')
    else:
      path.write_text(raw.replace('test-private', 'test-changed'))
      assert cpu.display_peer(link) == dict(jetson_boot_id='test-changed')
      assert link['display']['parses'] == 2
    if fault != 'reconnected':
      with pytest.raises(ValueError, match='Display Only'):
        cpu.display_peer(link)
    assert 'test-private' not in json.dumps(link) and link['display']['checks'] == 5
  finally:
    cpu.decode_display.cache_clear()


@pytest.mark.parametrize('overlays', [False, True])
@pytest.mark.parametrize('fault', ['comma_python', 'jetson_python', 'adbd', 'bad_cpu', 'python_link', 'no_user', 'no_gid',
                                   'usr/comma/adbd', 'usr/comma/set_adb.sh', 'usr/bin/python3.10', 'usr/bin/python3.12', 'alias'])
def test_boot_requires_the_stock_execution_chain(tmp_path, inputs, fault, overlays):
  comma, jetson, stage = inputs
  if fault == 'comma_python':
    del comma['usr/bin/python3']
  if fault == 'jetson_python':
    del jetson['usr/bin/python3.10']
  if fault == 'adbd':
    comma['usr/comma/adbd'] += b'!'
  if fault == 'bad_cpu':
    jetson['usr/bin/python3.10'] = ARM_HEADER.replace(b'\xb7', b'\x3e')
  if fault == 'python_link':
    jetson['usr/bin/python3'] = '../../../host/python3'
  if fault == 'no_user':
    del comma['etc/passwd']
  if fault == 'no_gid':
    comma['etc/passwd'] = b'comma:x:1000:0::/:/bin/sh\n'
  if fault == 'alias':
    jetson['usr/bin'] = '/host'
  with pytest.raises(ValueError):
    stage(no_exec=fault, overlays=overlays)
  assert not (tmp_path/'pair').exists()


@pytest.mark.parametrize('board', ['comma', 'jetson'])
def test_build_layers_reach_final_verifier_but_missing_dependency_fails(tmp_path, inputs, board):
  comma, jetson, stage = inputs
  stage(overlays=True)
  final = []
  for name, base, uid in [('comma', comma, None), ('jetson', jetson, UID)]:
    layer = tmp_path/'pair'/(name+'-overlay.tar')
    final.append(tmp_path/(name+'-final.tar'))
    with tarfile.open(layer, 'r:') as overlay, tarfile.open(final[-1], 'x') as out:
      stock_members(out, base)
      assert set(overlay.getnames()) == set(pair.image.assets(uid))
      assert not set(overlay.getnames()).intersection(base)
      for member in overlay:
        out.addfile(member, overlay.extractfile(member) if member.isfile() else None)
  pair.verify_pair(*final, UID)
  broken = tmp_path/'incomplete.tar'
  i = 0 if board == 'comma' else 1
  with tarfile.open(final[i], 'r:') as old, tarfile.open(broken, 'x') as out:
    for member in old:
      if member.name != 'usr/bin/python3':
        out.addfile(member, old.extractfile(member) if member.isfile() else None)
  final[i] = broken
  with pytest.raises(ValueError, match='executable'):
    pair.verify_pair(*final, UID)


@pytest.mark.parametrize('fault', [*PROGRAMS, 'bin', 'uid', 'early', 'broker', 'alias', 'split', 'no_exec'])
def test_owner_and_broker_startup_order(tmp_path, inputs, fault):
  comma, host, stage = inputs
  if fault in PROGRAMS:
    del comma['usr/bin/'+fault]
  if fault == 'bin':
    comma['bin'] = 'opt/bin'
  if fault == 'uid':
    comma['etc/passwd'] += b'second:x:01000:999::/:/bin/sh\n'
  if fault == 'early':
    comma[pair.START+'adbd.service'] = '/'+pair.SYSTEM+'adbd.service'
  if fault == 'broker':
    host[pair.START+'nexo-fe-ai3@early.service'] = '../'+pair.BROKER
  if fault == 'alias':
    comma['bin'] = '/usr/bin'
  if fault == 'split':
    del comma['bin']
    for name in ('mount', 'umount', 'bash'):
      comma['bin/'+name] = comma.pop('usr/bin/'+name)
  if fault in ('alias', 'split'):
    stage()
    pair.verify_pair(tmp_path/'pair/comma.tar', tmp_path/'pair/jetson.tar', UID)
  else:
    with pytest.raises(ValueError, match='executable|bin link|account|adbd startup|broker instance'):
      stage(no_exec='usr/bin/umount' if fault == 'no_exec' else None, overlays=True)
    assert not (tmp_path/'pair').exists()


@pytest.mark.parametrize('fault', [None, 'script', 'docker', 'meta', 'host', 'same_tree', 'jetson_in_tree', 'uid'])
def test_native_builder_joins_at_export_without_running_or_editing_stock(tmp_path, inputs, monkeypatch, fault):
  import subprocess
  tree = tmp_path/'build-tree'
  tree.mkdir()
  source = ('#!/bin/bash\nset -e\nDIR="$(cd .)"\nROOTFS_DIR="$BUILD_DIR/agnos-rootfs"\n'+pair.EXPORT+'\n'+pair.UNPACK+'\n').encode()
  for name, key, blob, case in [('build_system.sh', 'AGNOS_SCRIPT', source, 'script'),
                                ('Dockerfile.agnos', 'AGNOS_DOCKER', b'agnos', 'docker'),
                                ('Dockerfile.builder', 'AGNOS_META', b'meta', 'meta')]:
    monkeypatch.setattr(pair, key, hashlib.sha256(blob).hexdigest())
    (tree/name).write_bytes(blob+(b'!' if case == fault else b''))
  host = (tree if fault == 'jetson_in_tree' else tmp_path)/"approved host's.tar"
  if fault == 'host':
    del inputs[1]['etc/nv_tegra_release']
  with tarfile.open(host, 'x') as out:
    stock_members(out, inputs[1])
  target = (tree if fault == 'same_tree' else tmp_path)/'result'
  if fault:
    with pytest.raises(ValueError):
      pair.prepare_builder(tree, host, UID+1 if fault == 'uid' else UID, target)
    assert not target.exists()
    return
  pair.prepare_builder(tree, host, UID, target)
  result = target/'build-p24.sh'
  subprocess.run(['bash', '-n', result], check=True)
  raw = result.read_text()
  assert raw.index(pair.EXPORT) < raw.index('--output') < raw.index('--verify-built') < raw.index('tar -xf -')
  assert pair.UNPACK not in raw and '< "$PAIR/comma.tar"' in raw and 'jetson.tar' in raw
  assert 'exec_as_root readlink' in raw and 'exec_as_root sha256sum' in raw
  assert not (target/'pair').exists() and (tree/'build_system.sh').read_bytes() == source
  assert len(list(tree.iterdir())) == 3 and hashlib.sha256(host.read_bytes()).hexdigest() in raw
  with pytest.raises(ValueError):
    pair.prepare_builder(tree, host, UID, target)


def test_missing_boot_pair_never_falls_back_to_camera_or_ssh(monkeypatch):
  before = dict(usb0_ifindex=11, carrier=True, port7000_listeners=[76042])
  monkeypatch.setattr(cpu.p, 'ncm_baseline', lambda: before)
  monkeypatch.setattr(cpu.p, 'shutdown_link', lambda *args: None)
  monkeypatch.setattr(cpu.v, 'bulk_gadget', lambda: None)
  monkeypatch.setattr(cpu.v, 'agnos_profile', dict)
  monkeypatch.setattr(cpu, 'stock_startup', dict)
  monkeypatch.setattr(cpu, 'prebind_snapshot', dict)
  monkeypatch.setattr(cpu, 'image_files', lambda *a, **kw: dict.fromkeys(('unit', 'program', 'wants', 'opt_in'), 'missing'))
  monkeypatch.setattr(cpu.probe, 'child', lambda *a: pytest.fail('SSH started'))
  monkeypatch.setattr(cpu.p, 'capture', lambda *a, **kw: pytest.fail('unexpected capture'))
  report = dict(boot_first=True, request_bulk=True, restricted=True)
  with pytest.raises(ValueError, match='boot owner'):
    cpu.run_session(report, None, None, None)
  assert report['phase'] == 'boot_pair' and not report['ssh_started'] and not report['boot_check']['host_checked']
  assert 'capture' not in report and 'live' not in report


@pytest.mark.parametrize('fault', [None, 'unit', 'socket', 'uid', 'ambiguous', 'usb1', 'wrong_interface', 'owner',
                                   'ncm', 'listener', 'route', 'veto', 'truncated'])
def test_pre_capture_host_check_does_not_grant_bulk(monkeypatch, fault):
  from contextlib import nullcontext
  import io
  import json
  import os
  before = dict(usb0_ifindex=11, carrier=True, port7000_listeners=[76042])
  after = dict(before)
  owner = dict(scope='fe_parked_transport_v1', pid=72)
  report = dict(ncm_start=before, bulk=dict(boot_observed=True, image=dict.fromkeys(('program', 'opt_in', 'unit', 'wants'), 'present')))
  cpu.boot_first(report, owner)
  row = dict(status='observed', usb1=True, ai3_state='present', ai3_socket=True, superspeed=True, worker_uid=UID,
             image=dict.fromkeys(('program', 'unit', 'wants', 'broker'), 'present'), ai_interfaces=1, interface3=True)
  if fault == 'unit':
    row['image']['unit'] = 'unexpected'
  if fault == 'socket':
    row['ai3_socket'] = False
  if fault == 'uid':
    row['worker_uid'] = 0
  if fault == 'ambiguous':
    row['ai_interfaces'] = True
  if fault == 'usb1':
    row['usb1'] = False
  if fault == 'wrong_interface':
    row['interface3'] = False
  if fault == 'listener':
    after['port7000_listeners'] = [76043]
  if fault == 'ncm':
    after['usb0_ifindex'] = 12
  calls = []
  def route(iface):
    assert iface == 'usb0'
    if fault == 'route':
      raise ValueError('route lost')
  def check(*args):
    if calls and fault == 'veto':
      raise ValueError('veto')
  monkeypatch.setattr(cpu.probe, 'require_usb_route', route)
  monkeypatch.setattr(cpu.v, 'home_ncm_snapshot', lambda: after if calls else before)
  monkeypatch.setattr(cpu, 'parked_mapping', lambda r: dict(owner, pid=73) if fault == 'owner' else owner)
  src = cpu.boot_host_source()
  compile(src, '<boot>', 'exec')
  assert all(x not in src for x in ('send_ai_fd', 'parked_fd', 'cpu_host', 'sudo', 'socket.connect', 'sys.stdin'))
  r, w = os.pipe()
  with os.fdopen(r, 'rb') as stream, cpu.local_reads() as pool:
    with os.fdopen(w, 'wb') as out:
      out.write(b'{' if fault == 'truncated' else json.dumps(row).encode())
    def child(argv):
      assert argv[0] == 'mock' and fault != 'route'
      calls.append('inventory')
      return nullcontext(NS(stdin=io.BytesIO(), stdout=stream, wait=lambda timeout: 0))
    monkeypatch.setattr(cpu.probe, 'child', child)
    with pytest.raises(ValueError) if fault else nullcontext():
      cpu.boot_peer(report, owner, ['mock'], check, pool)
  assert report['boot_check']['ready'] is (fault is None)
  assert 'host_usb' not in report and 'ai3_replay_verified' not in report['bulk']


def test_committed_launcher_pins_only_the_boot_first_trial():
  import subprocess
  folder = Path(cpu.__file__).parent
  script = folder/'parked_check.sh'
  subprocess.run(['bash', '-n', script], check=True)
  contents = script.read_text()
  digest = hashlib.sha256(b''.join((folder/f).read_bytes() for f in ('parked_cpu.py', 'parked_shadow.py', 'level5.py')))
  assert 'pin='+digest.hexdigest()+'\n' in contents
  assert all(flag in contents for flag in ('--require-boot-pair', '--use-parked-ai3', '--check-existing-bulk', '--live-bulk-9001'))
  assert all(cmd not in contents for cmd in ('sudo', 'systemctl', 'chmod', 'reboot', 'set_adb', 'git checkout'))


def test_passive_inventory_handles_jetson_mounts_without_identifiers(tmp_path):
  root = tmp_path
  for key, data in {
    'proc/device-tree/model': 'NVIDIA Jetson Orin Nano Developer Kit\0',
    'proc/sys/kernel/osrelease': '5.15.148-tegra\n',
    'etc/nv_tegra_release': '# R36 (release), REVISION: 4.7, GCID: private\n',
    'run/carrot-storage.json': '{"state":"protected","system_read_only":true,"serial":"private"}',
    'proc/self/mountinfo': ('1 0 179:1 / / ro,relatime - ext4 /dev/mmcblk0p1 rw\n'
                            + '2 1 0:2 / /run rw,nosuid,nodev shared:1 - tmpfs tmpfs rw\n'
                            + '3 1 179:4 /runtime /opt/carrot-jetlink rw - ext4 /dev/disk/by-uuid/private rw\n'),
  }.items():
    out = root/key
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(data)
  env = cpu.boot_environment(root)
  assert 'private' not in str(env)
  assert env['model'].startswith('NVIDIA Jetson') and env['l4t'] == '36.4.7' and env['storage_marker'] is True
  mounts = env['mounts']
  assert mounts['/usr'] == dict(own_mount=False, mode='ro', source='/dev/mmcblk0p1', fs='ext4')
  assert mounts['/run'] == dict(own_mount=True, mode='rw', source=None, fs='tmpfs')
  assert mounts['/opt/carrot-jetlink'] == dict(own_mount=True, mode='rw', source=None, fs='ext4')
  (root/'run/carrot-storage.json').write_bytes(b'\xff')
  assert cpu.boot_environment(root)['storage_marker'] is None


@pytest.mark.parametrize('mode', ['--inspect-boot-environment', '--inspect-boot-routes'])
@pytest.mark.parametrize('extra', ['--allow-parked-camera-cpu-to-jetson', '--live-bulk-9001', '--check-existing-bulk', '--check-boot-roundtrip',
                                   '--lossless-upload', '--inspect-boot-env'])
def test_passive_inventory_never_authorizes_a_trial(monkeypatch, mode, extra):
  monkeypatch.setattr(cpu.sys, 'argv', ['check', '--parked-fe-no-research', mode, extra])
  with pytest.raises(SystemExit) as error:
    cpu.main()
  assert error.value.code == 2


def empty_bus(*args, **kwargs):
  return {}


@pytest.mark.parametrize('routes', [False, True])
@pytest.mark.parametrize('fault', [None, 'park', 'warning', 'selector', 'route', 'listener', 'peer', 'malformed', 'exit'])
def test_passive_inventory_without_comma_owner(monkeypatch, fault, routes):
  from contextlib import nullcontext
  import io
  import json
  import os
  import shlex
  before = dict(usb0_ifindex=11, carrier=True, port7000_listeners=[70815])
  report = dict(request_bulk=True, restricted=True, inventory_only=True, status='aborted')
  if routes:
    report['routes_requested'] = True
    monkeypatch.setattr(cpu, 'loaded_unit', empty_bus)
  calls = []
  def parked(params, sm, wait):
    assert sm.strict
    if fault == 'warning' and calls:
      raise ValueError('Camera warning')
  def route(iface):
    assert iface == 'usb0'
    if fault == 'route':
      raise ValueError('Wrong route')
  def snapshot():
    return dict(before, port7000_listeners=[1]) if calls and fault == 'listener' else before
  def admit(params):
    if fault == 'park':
      raise ValueError('Park required')
  sm = NS(strict=False, admit=admit)
  monkeypatch.setattr(cpu.p, 'ncm_baseline', lambda: before)
  monkeypatch.setattr(cpu.p, 'shutdown_link', lambda *a: None)
  monkeypatch.setattr(cpu.p, 'parked', parked)
  monkeypatch.setattr(cpu.p, 'sha256_file', lambda _: [cpu.v.MODEL])
  monkeypatch.setattr(cpu.p, 'memory_floor', lambda _: None)
  monkeypatch.setattr(cpu.v, 'bulk_gadget', lambda: None)
  monkeypatch.setattr(cpu.v, 'agnos_profile', dict)
  monkeypatch.setattr(cpu, 'stock_startup', dict)
  monkeypatch.setattr(cpu, 'prebind_snapshot', dict)
  monkeypatch.setattr(cpu, 'image_files', lambda *a, **kw: dict.fromkeys(('unit', 'program', 'wants', 'opt_in'), 'missing'))
  monkeypatch.setattr(cpu, 'display_peer', lambda _: {'jetson_boot_id': 'second' if calls and fault == 'peer' else 'first'})
  monkeypatch.setattr(cpu, 'management_selector', lambda: bool(calls and fault == 'selector'))
  monkeypatch.setattr(cpu.v, 'home_ncm_snapshot', snapshot)
  monkeypatch.setattr(cpu.probe, 'require_usb_route', route)
  monkeypatch.setattr(cpu.probe, 'ssh_command', lambda _: ['mock'])
  monkeypatch.setattr(cpu.p, 'capture', lambda *a, **k: pytest.fail('captured'))
  monkeypatch.setattr(cpu, 'packed_program', lambda *a, **k: pytest.fail('worker prepared'))
  host = dict(status='observed', interface3=False, ai3_state='missing', ai_interfaces=0, worker_uid=UID,
              image=dict.fromkeys(('unit', 'program', 'wants', 'broker'), 'missing'), environment={'mounts': {}})
  if routes:
    host['routes'] = dict(data_restore_observed=True, sockets_already_active=True)
  r, w = os.pipe()
  with os.fdopen(r, 'rb') as stream, cpu.local_reads() as pool:
    with os.fdopen(w, 'wb') as out:
      out.write(b'{}' if fault == 'malformed' else json.dumps(host).encode())
    def child(argv):
      calls.append('inventory')
      code = shlex.split(argv[1])[-1]
      compile(code, 'read_only', 'exec')
      assert 'boot_environment()' in code and all(x not in code for x in ('sudo', 'systemctl', 'cpu_host', 'send_ai_fd', 'socket.connect'))
      return nullcontext(NS(stdin=io.BytesIO(), stdout=stream, wait=lambda timeout: int(fault == 'exit')))
    monkeypatch.setattr(cpu.probe, 'child', child)
    with pytest.raises(ValueError) if fault else nullcontext():
      cpu.run_session(report, None, sm, pool)
  assert calls == ([] if fault in ('park', 'route') else ['inventory'])
  assert 'capture' not in report and 'boot_check' not in report and not report['upload_complete']
  if not fault:
    assert report['status'] == 'inventory_observed' and report['inventory']['kept']['same_listener']
    if routes:
      assert report['inventory']['routes']['jetson'] == host['routes'] and not report.get('roundtrip_verified')
    assert set(report['inventory']['blocked']) == {'comma_boot_image_unverified', 'jetson_boot_image_unverified', 'jetson_usb_unverified',
                                                 'comma_mapping_unverified', 'host_ai3_account_unverified', 'jetson_interface3_unverified'}
  else:
    assert report['status'] == 'aborted'


@pytest.mark.parametrize('failure', [None, 'existing', 'revision', 'broker'])
def test_generator_pair_is_an_offline_review_artifact(tmp_path, inputs, failure):
  comma, host, stage = inputs
  host['etc/nv_tegra_release'] = b'# R36 (release), REVISION: 4.7, GCID: fixture\n'
  if failure == 'existing':
    comma['usr/lib/systemd/system-generators/nexo-fe-boot'] = b'existing'
  if failure == 'revision':
    host['etc/nv_tegra_release'] = b'# R36 (release), REVISION: 4.6, GCID: fixture\n'
  if failure == 'broker':
    host['run/systemd/generator/nexo-fe-parked-code/ai3.py'] = b'untrusted'
  out = tmp_path/'pair'
  if failure:
    with pytest.raises(ValueError):
      stage(generators=True)
    assert not out.exists()
    return
  stage(generators=True)
  for board, uid in [('comma', None), ('jetson', UID)]:
    file = out/board/pair.image.GENERATOR
    assert file.read_bytes() == pair.image.generator(uid)
    assert b'etc/passwd' not in file.read_bytes()
    with tarfile.open(out/(board+'-generator.tar'), 'r:') as bundle:
      entry, = bundle.getmembers()
      assert entry.name == 'run/systemd/system-generators/nexo-fe-boot'
      assert entry.isfile() and entry.mode == 0o755 and entry.uid == entry.gid == 0
      assert bundle.extractfile(entry).read() == file.read_bytes()


@pytest.mark.parametrize('fault', [None, 'bad_host', 'changed', 'uid', 'tamper', 'swapped', 'extra', 'alias', 'trailer', 'manifest'])
def test_maintenance_is_add_only_and_for_both(tmp_path, inputs, monkeypatch, fault):
  import json
  comma, host, _ = inputs
  bases = tmp_path/'comma.tar', tmp_path/'jetson.tar'
  for source, board in zip(bases, (comma, host), strict=True):
    board['usr/lib/systemd/system-generators/systemd-fstab-generator'] = ARM_HEADER
    board['usr/bin/busctl'] = ARM_HEADER
    if board is host:
      host['etc/nv_tegra_release'] = b'# R36 (release), REVISION: 4.7, GCID: fixture\n'
      if fault == 'bad_host':
        host[pair.image.REGISTRATION] = b'existing'
    board['etc/keep'] = b'unrelated private content'
    with tarfile.open(source, 'x') as archive:
      stock_members(archive, board)
  original = [p.read_bytes() for p in bases]
  monkeypatch.setattr(pair, 'compose', lambda *a, **kw: pytest.fail('unnecessary rootfs copy'))
  dest = tmp_path/'output'
  if fault == 'bad_host':
    with pytest.raises(ValueError):
      pair.maintenance_inputs(*bases, UID, dest)
    assert not dest.exists()
    return
  pair.maintenance_inputs(*bases, UID, dest)
  assert original == [p.read_bytes() for p in bases]
  with pytest.raises(ValueError, match='Fresh'):
    pair.maintenance_inputs(*bases, UID, dest)
  entries = [dest/(k+'-nexo-fe-boot') for k in ('comma', 'jetson')]
  manifest = dest/'registration.json'
  record = json.loads(manifest.read_bytes())
  assert set(dest.iterdir()) == {*entries, manifest}
  for change, path, data in zip(record['changes'], entries, original, strict=True):
    assert change['path'] == '/'+pair.image.REGISTRATION and change['operation'] == 'add_if_absent'
    assert change['base_tar_sha256'] == hashlib.sha256(data).hexdigest() and not path.stat().st_mode & 0o111
    assert change['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert b'unrelated private content' not in path.read_bytes()
  if fault == 'changed':
    bases[1].write_bytes(original[1].replace(b'unrelated private content', b'different private content'))
  elif fault == 'tamper':
    data = entries[0].read_bytes()
    entries[0].write_bytes(data[:-1]+b'x')
  elif fault == 'swapped':
    entries[1].write_bytes(entries[0].read_bytes())
  elif fault == 'extra':
    (dest/'unexpected').touch()
  elif fault == 'alias':
    entries[1].rename(tmp_path/'other')
    entries[1].symlink_to(tmp_path/'other')
  elif fault == 'trailer':
    bases[1].write_bytes(original[1]+b'extra')
  elif fault == 'manifest':
    manifest.write_bytes(manifest.read_bytes().replace(b'0755', b'0777'))
  if fault:
    with pytest.raises(ValueError):
      pair.maintenance_inputs(*bases, UID+int(fault == 'uid'), dest, verify=True)
  else:
    pair.maintenance_inputs(*bases, UID, dest, verify=True)


@pytest.mark.parametrize('fault', [None, 'host_version', 'second', 'root_alias', 'shadow', 'missing_tool', 'old', 'nonexec',
                                   'altered', 'wrong_worker', 'duplicate', 'lib', 'extra_owner', 'wrong_mode'])
def test_vendor_registration_pair(tmp_path, inputs, fault):
  comma, host, stage = inputs
  stock_generator = 'usr/lib/systemd/system-generators/systemd-fstab-generator'
  for base in (comma, host):
    base.update({stock_generator: ARM_HEADER, 'usr/bin/busctl': ARM_HEADER, 'etc/keep': b'unchanged'})
  host['etc/nv_tegra_release'] = b'# R36 (release), REVISION: 4.7, GCID: fixture\n'
  entry = pair.image.REGISTRATION
  if fault == 'host_version':
    host['etc/nv_tegra_release'] = b'# R36 (release), REVISION: 4.6, GCID: fixture'
  if fault == 'second':
    host[entry] = b'owned'
  if fault == 'shadow':
    host['usr/local/lib/systemd/system-generators/nexo-fe-boot'] = b'other'
  if fault == 'old':
    host['run/nexo-fe-parked-code/ai3.py'] = b'stale'
  if fault == 'root_alias':
    comma['usr/lib/systemd/system-generators'] = '/data/openpilot'
  if fault == 'missing_tool':
    del host['usr/bin/busctl']
  if fault == 'lib':
    host['lib'] = '/tmp'
  if fault == 'extra_owner':
    host['etc/systemd/system/nexo-fe-ai3@other.service'] = b'stale'
  out = tmp_path/'pair'
  if fault not in (None, 'altered', 'wrong_worker', 'duplicate', 'wrong_mode'):
    with pytest.raises(ValueError):
      stage(register=True, no_exec=stock_generator if fault == 'nonexec' else None)
    assert not out.exists()
    return
  stage(register=True)
  first, second = out/'comma.tar', out/'jetson.tar'
  for board, worker, source, artifact in [('comma', None, 'stock.tar', first), ('jetson', UID, 'host.tar', second)]:
    base = tmp_path/source
    with tarfile.open(base) as original, tarfile.open(artifact) as registered, tarfile.open(out/(board+'-registration.tar')) as delta:
      assert registered.getnames() == original.getnames()+[entry]
      assert artifact.read_bytes()[:original.offset] == base.read_bytes()[:original.offset]
      assert delta.getnames() == [entry] and entry not in original.getnames()
      for archive in (registered, delta):
        record = archive.getmember(entry)
        assert record.isfile() and record.uid == record.gid == 0 and record.mode == 0o755
        assert archive.extractfile(entry).read() == pair.image.generator(worker)
  pair.verify_registration(first, second, UID)
  if fault == 'duplicate':
    with tarfile.open(second, 'a:') as archive:
      pair.image.add_assets(archive, pair.registered_files(UID))
  if fault in ('altered', 'wrong_mode'):
    with tarfile.open(second) as archive:
      record = archive.getmember(entry)
    with second.open('r+b') as dst:
      if fault == 'altered':
        dst.seek(record.offset_data)
        dst.write(b'?')
      else:
        record.mode = 0o644
        dst.seek(record.offset)
        dst.write(record.tobuf())
  if fault:
    with pytest.raises(ValueError):
      pair.verify_registration(first, second, UID+int(fault == 'wrong_worker'))


@pytest.mark.parametrize('fault', [None, 'other_board', 'tamper', 'changed_base', 'provider_failure', 'wrong_uid', 'rollback',
                                   'missing_launcher', 'wrong_launcher', 'launcher_mode', 'wrong_unit'])
def test_boot_packages_are_data_only_and_paired(tmp_path, inputs, monkeypatch, fault):
  import json
  import subprocess
  comma, host, _ = inputs
  bases = tmp_path/'comma.tar', tmp_path/'jetson.tar'
  host['etc/nv_tegra_release'] = b'# R36 (release), REVISION: 4.7, GCID: fixture\n'
  if fault == 'missing_launcher':
    del comma[pair.LAUNCHER]
  elif fault == 'wrong_launcher':
    comma[pair.LAUNCHER] += b'!'
  elif fault == 'wrong_unit':
    comma[pair.COMMA] += b'!'
  for source, board in zip(bases, (comma, host), strict=True):
    board['usr/lib/systemd/system-generators/systemd-fstab-generator'] = ARM_HEADER
    board['usr/bin/busctl'] = ARM_HEADER
    board['etc/keep'] = b'private contents'
    with tarfile.open(source, 'x') as tar:
      stock_members(tar, board, no_exec=pair.LAUNCHER if fault == 'launcher_mode' else None)
  originals = [p.read_bytes() for p in bases]
  root = tmp_path/'output'
  if fault in ('missing_launcher', 'wrong_launcher', 'launcher_mode', 'wrong_unit'):
    with pytest.raises(ValueError, match='comma.sh|comma startup unit'):
      pair.maintenance_inputs(*bases, UID, root, packages=True)
    assert not root.exists() and originals == [p.read_bytes() for p in bases]
    return
  if fault == 'provider_failure':
    pack = pair.registration_deb
    def failure(change, payload):
      if change['board'] == 'jetson':
        raise OSError('host failed')
      return pack(change, payload)
    monkeypatch.setattr(pair, 'registration_deb', failure)
    with pytest.raises(OSError, match='host failed'):
      pair.maintenance_inputs(*bases, UID, root, packages=True)
    assert not root.exists() and originals == [p.read_bytes() for p in bases]
    return
  with monkeypatch.context() as guard:
    guard.setattr(subprocess, 'Popen', lambda *a, **kw: pytest.fail('external package builder'))
    pair.maintenance_inputs(*bases, UID, root, packages=True)
  assert originals == [p.read_bytes() for p in bases]
  manifest = root/'registration.json'
  record = json.loads(manifest.read_bytes())
  assert record['format'] == 'nexo-fe-parked-deb-v1'
  packages = []
  for base, change, worker in zip(bases, record['changes'], (None, UID), strict=True):
    path = root/change['package']
    packages.append(path)
    assert change['operation'] == 'add_if_absent'
    assert change['base_tar_sha256'] == hashlib.sha256(base.read_bytes()).hexdigest()
    assert change['package_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert change['rollback'] == dict(operation='remove_if_unchanged', path=change['path'], sha256=change['sha256'])
    raw = path.read_bytes()
    assert b'private contents' not in raw
    if fault:
      continue
    # Confirm the final envelope with an independent reader on the clean pair.
    assert subprocess.check_output(['/usr/bin/dpkg-deb', '-f', str(path), 'Architecture'], timeout=10).strip() == b'arm64'
    for flag in ('--ctrl-tarfile', '--fsys-tarfile'):
      data = subprocess.check_output(['/usr/bin/dpkg-deb', flag, str(path)], timeout=10)
      with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        item, = tar.getmembers()
        assert item.isfile() and item.uid == item.gid == 0
        if flag == '--ctrl-tarfile':
          assert item.name == './control' and item.mode == 0o644
          assert change['base_tar_sha256'].encode() in tar.extractfile(item).read()
        else:
          assert item.name == pair.image.REGISTRATION and item.mode == 0o755
          assert tar.extractfile(item).read() == pair.image.generator(worker)
  if fault == 'other_board':
    packages[0].write_bytes(packages[1].read_bytes())
  elif fault == 'changed_base':
    with bases[0].open('ab') as f:
      f.write(bytes(1024))
  elif fault == 'tamper':
    packages[1].write_bytes(packages[1].read_bytes()+b'X')
  elif fault == 'rollback':
    record['changes'][0]['rollback']['sha256'] = '0'*64
    manifest.write_text(json.dumps(record))
  if fault:
    with pytest.raises(ValueError):
      pair.maintenance_inputs(*bases, UID+int(fault == 'wrong_uid'), root, verify=True, packages=True)
  else:
    pair.maintenance_inputs(*bases, UID, root, verify=True, packages=True)


@pytest.mark.parametrize('fault', [None, 'group', 'mixed', 'world', 'tamper', 'unrelated', 'size'])
def test_offline_factory_export_needs_both_exact_root_owned_startup_files(tmp_path, inputs, monkeypatch, fault):
  comma, host, stage = inputs
  for base in (comma, host):
    base.update({'usr/lib/systemd/system-generators/systemd-fstab-generator': ARM_HEADER, 'usr/bin/busctl': ARM_HEADER})
  host['etc/nv_tegra_release'] = b'# R36 (release), REVISION: 4.7, GCID: fixture\n'
  comma[pair.COMMA], comma[pair.LAUNCHER] = b's'*367, b'l'*2898
  if fault == 'size':
    comma[pair.LAUNCHER] += b'l'
  monkeypatch.setattr(pair, 'COMMA_SHA', hashlib.sha256(comma[pair.COMMA]).hexdigest())
  monkeypatch.setattr(pair, 'LAUNCHER_SHA', hashlib.sha256(comma[pair.LAUNCHER]).hexdigest())
  if fault == 'tamper':
    comma[pair.LAUNCHER] = b'x'*2898
  add = tarfile.TarFile.addfile

  def factory(archive, item, fileobj=None):
    if item.name == pair.COMMA:
      item.mode = 0o666 if fault == 'world' else 0o664
      item.gid = int(fault == 'group')
    if item.name == pair.LAUNCHER and fault != 'mixed':
      item.mode = 0o775
    if item.name == 'etc/passwd' and fault == 'unrelated':
      item.mode = 0o664
    return add(archive, item, fileobj)
  monkeypatch.setattr(tarfile.TarFile, 'addfile', factory)
  if fault:
    with pytest.raises(ValueError):
      stage(register=True)
    assert not (tmp_path/'pair').exists()
    return
  stage(register=True)
  pair.verify_registration(tmp_path/'pair/comma.tar', tmp_path/'pair/jetson.tar', UID)
  with tarfile.open(tmp_path/'pair/comma.tar') as result:
    assert [result.getmember(k).mode for k in (pair.COMMA, pair.LAUNCHER)] == [0o664, 0o775]


def test_committed_stock_checker_precedes_any_connection():
  script = (Path(cpu.__file__).parent/'parked_check.sh').read_text()
  source = Path(pair.parked_stock.__file__).read_bytes()
  pin = hashlib.sha256(source).hexdigest()
  assert 'stock_pin='+pin+'\n' in script
  launch = script.index('--check-boot-roundtrip </dev/null')
  assert script.index('sha256sum -c --status') < script.index('python3 -I -S -B "$d/parked_stock.py"') < launch
  assert script.index('if [[ $2 == --check-agnos-stock ]]') < script.index('for f in parked_cpu.py')
  assert launch < script.index('--allow-parked-camera-cpu-to-jetson')
  assert 'set -euo pipefail' in script
  data = pair.image.generator()
  assert pair.parked_stock.OWNER == (0o755, len(data), hashlib.sha256(data).hexdigest())
  assert pair.image.REGISTRATION == pair.parked_stock.GENERATOR
  assert pair.parked_stock.USB[pair.STOCK[-1]][2] == pair.image.agnos_session.WATCHER_SHA


@pytest.fixture
def seven_files(monkeypatch):
  stock = pair.parked_stock
  data = {}
  for section in ('LAUNCH', 'USB'):
    layout = {}
    for name, (mode, size, _) in getattr(stock, section).items():
      content = data[name] = bytes([65+len(data)])*size
      layout[name] = (mode, size, hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(stock, section, layout)
  return data


@pytest.mark.parametrize('fault', [None, 'mixed', 'gid', 'uid', 'link', 'world', 'setuid', 'length', 'dependency', 'nonregistration',
                                   *pair.parked_stock.USB])
def test_exact_seven_file_export_only_for_generator(inputs, seven_files, tmp_path, monkeypatch, fault):
  comma, jetson, stage = inputs
  comma.update(seven_files)
  for base in (comma, jetson):
    base.update({'usr/lib/systemd/system-generators/systemd-fstab-generator': ARM_HEADER, 'usr/bin/busctl': ARM_HEADER})
  jetson['etc/nv_tegra_release'] = b'# R36 (release), REVISION: 4.7, GCID: fixture\n'
  layout = pair.parked_stock.LAUNCH | pair.parked_stock.USB
  for key, constant in ((pair.COMMA, 'COMMA_SHA'), (pair.LAUNCHER, 'LAUNCHER_SHA'), ('usr/comma/adbd', 'ADBD_SHA')):
    monkeypatch.setattr(pair, constant, layout[key][2])
  monkeypatch.setattr(pair.image.agnos_session, 'WATCHER_SHA', layout[pair.STOCK[-1]][2])
  monkeypatch.setattr(pair, 'agnos_profile', lambda _: pair.image.agnos_session.owner.PROFILE)
  if fault in layout:
    comma[fault] = b'!'+comma[fault][1:]
  if fault == 'length':
    comma['usr/comma/adbd'] += b'!'
  add = tarfile.TarFile.addfile
  def factory(archive, item, fileobj=None):
    if item.name in layout:
      item.mode = layout[item.name][0]
    if item.name == 'usr/comma/adbd':
      item.gid, item.uid = int(fault == 'gid'), int(fault == 'uid')
      if fault == 'link':
        item.type, item.linkname, item.size = tarfile.SYMTYPE, '/other', 0
      item.mode = {'world': 0o777, 'mixed': 0o755, 'setuid': 0o4775}.get(fault, item.mode)
    if item.name == 'usr/bin/busctl' and fault == 'dependency':
      item.mode = 0o775
    return add(archive, item, fileobj)
  monkeypatch.setattr(tarfile.TarFile, 'addfile', factory)
  if fault:
    with pytest.raises(ValueError):
      stage(register=fault != 'nonregistration')
    assert not (tmp_path/'pair').exists()
    return
  stage(register=True)
  pair.verify_registration(tmp_path/'pair/comma.tar', tmp_path/'pair/jetson.tar', UID)
  with tarfile.open(tmp_path/'pair/comma.tar') as result:
    for key, content in seven_files.items():
      assert result.getmember(key).mode == layout[key][0] and result.extractfile(key).read() == content


@pytest.mark.parametrize('layout', ['standard', 'factory_pair', 'factory_seven'])
def test_suite_checks_read_only_identities_before_any_connection(tmp_path, monkeypatch, seven_files, layout, capsys):
  import os
  stock = pair.parked_stock
  for name, content in seven_files.items():
    path = tmp_path/name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    mode = (stock.LAUNCH | stock.USB)[name][0]
    if layout == 'standard' or (layout == 'factory_pair' and name in stock.USB):
      mode &= ~0o020
    path.chmod(mode)
  mount = NS(f_flag=os.ST_RDONLY)
  def owned(st):
    return NS(st_uid=0, st_gid=0, **{k: getattr(st, k) for k in ('st_dev', 'st_ino', 'st_ctime_ns', 'st_mode', 'st_size', 'st_nlink')})
  lstat = Path.lstat
  monkeypatch.setattr(stock, 'os', NS(path=os.path, statvfs=lambda _: mount, fstatvfs=lambda _: mount, fstat=lambda fd: owned(os.fstat(fd)),
                                      open=os.open, O_NOFOLLOW=os.O_NOFOLLOW, O_NONBLOCK=os.O_NONBLOCK, ST_RDONLY=os.ST_RDONLY))
  monkeypatch.setattr(Path, 'lstat', lambda path: owned(lstat(path)))
  assert stock.identities(tmp_path) == layout
  details = cpu.registration_requirements('comma', tmp_path)
  assert details['stock_layout'] == layout and not (stock.USB.keys() & details['issues'].keys())
  verify = stock.verify_local
  with pytest.raises(ValueError, match='comma_registration_missing'):
    verify(tmp_path, '--check-ai-suite')
  verify(tmp_path, '--check-agnos-stock')
  assert 'comma_registration_missing' in capsys.readouterr().out
  verify(tmp_path, '--inspect-registration')
  path = tmp_path/pair.image.REGISTRATION
  path.parent.mkdir()
  data = pair.image.generator()
  path.write_bytes(data)
  path.chmod(0o755)
  verify(tmp_path, '--check-boot-roundtrip')
  mount.f_flag = 0
  with pytest.raises(ValueError, match='읽기 전용'):
    verify(tmp_path, '--check-agnos-stock')
  mount.f_flag = os.ST_RDONLY
  path.write_bytes(b'!'+data[1:])
  with pytest.raises(ValueError, match='해시 불일치'):
    verify(tmp_path, '--check-ai-suite')
  path.unlink()
  path.symlink_to(tmp_path/pair.LAUNCHER)
  with pytest.raises(ValueError, match='파일 형식'):
    verify(tmp_path, '--inspect-registration')
  path.unlink()
  adb = tmp_path/'usr/comma/adbd'
  adb.chmod(0o755 if layout == 'factory_seven' else 0o775)
  with pytest.raises(ValueError, match='권한 조합'):
    verify(tmp_path, '--check-agnos-stock')
  adb.chmod(0o775)
  adb.write_bytes(b'!'+adb.read_bytes()[1:])
  with pytest.raises(ValueError, match='해시 불일치'):
    verify(tmp_path, '--inspect-registration')
  rejected = cpu.registration_requirements('comma', tmp_path)
  assert rejected['stock_layout'] == 'unverified' and rejected['issues']['usr/comma/adbd'] == 'untrusted_metadata'
  adb.write_bytes(seven_files['usr/comma/adbd'])
  os.link(adb, tmp_path/'other')
  with pytest.raises(ValueError, match='파일 형식'):
    verify(tmp_path, '--check-agnos-stock')


@pytest.mark.parametrize('fault', [None, 'second_link', 'uid', 'masked', 'different', 'changed_host', 'indirect', 'present', 'symlink', 'race',
                                   'strict_mask', 'post_mask', 'post_storage', 'post_uid', 'existing_side_changed'])
def test_existing_offline_ext4_pair(tmp_path, inputs, monkeypatch, fault):
  import os
  from openpilot.tools.nexo_usb import parked_roots as roots
  comma, jetson, _ = inputs
  jetson['etc/nv_tegra_release'] = b'# R36 (release), REVISION: 4.7, GCID: fixture'
  service = 'etc/systemd/system/carrot-jetlink-update-apply.service'
  jetson[service] = (b'[Unit]\nDescription=Validate and activate staged Jetson release before inference\n' +
                     b'After=local-fs.target carrot-image-setup.service\nBefore=carrot-jetlink.service carrot-jetlink-hud.service\n' +
                     b'[Service]\nType=oneshot\nExecStart=/opt/carrot-jetlink/venv/bin/python /opt/carrot-jetlink/updater/update_host.py activate\n' +
                     b'TimeoutStartSec=1000\nRemainAfterExit=yes\n[Install]\nWantedBy=multi-user.target\n')
  jetson[service+'.d/storage.conf'] = (b'[Unit]\nRequires=carrot-protected-storage.service\nAfter=carrot-protected-storage.service\n' +
                                     b'[Service]\nEnvironment=PYTHONDONTWRITEBYTECODE=1\n')
  if fault == 'changed_host':
    jetson[service] += b'!'
  if fault == 'masked':
    jetson['etc/systemd/system-generators/nexo-fe-boot'] = '/dev/null'
  boards = (tmp_path/'comma', tmp_path/'jetson')
  for board, source in zip(boards, (comma, jetson), strict=True):
    source.update({'usr/bin/busctl': ARM_HEADER, 'usr/lib/systemd/system-generators/systemd-fstab-generator': ARM_HEADER})
    for name, content in source.items():
      path = board/name
      path.parent.mkdir(parents=True, exist_ok=True)
      if isinstance(content, str):
        path.symlink_to(content)
      else:
        path.write_bytes(content)
        if name.startswith(('usr/bin/', 'usr/lib/systemd/system-generators/', 'usr/comma/')):
          path.chmod(0o755)
  first, second = (p/roots.ENTRY for p in boards)
  if fault == 'indirect':
    second.parent.rename(tmp_path/'hidden')
    second.parent.symlink_to(tmp_path/'hidden')
  if fault in ('different', 'present', 'existing_side_changed'):
    first.write_bytes(b'original' if fault == 'different' else pair.image.generator())
    first.chmod(0o755)
  if fault == 'symlink':
    first.symlink_to(tmp_path/'untouched')
  def snapshot():
    return {p: (p.lstat().st_mode, os.readlink(p) if p.is_symlink() else p.read_bytes())
            for board in boards for p in board.rglob('*') if p.is_symlink() or p.is_file()}
  baseline = snapshot()
  def owned(st):
    return NS(st_uid=0, st_gid=0, **{k: getattr(st, k) for k in ('st_dev', 'st_ino', 'st_ctime_ns', 'st_mode', 'st_size', 'st_nlink')})
  class Simulated:
    def __getattr__(self, key):
      return getattr(os, key)
    def stat(self, *args, **kwargs):
      return owned(os.stat(*args, **kwargs))
    def fstat(self, fd):
      return owned(os.fstat(fd))
    def geteuid(self):
      return 0
    getegid = geteuid
    links = 0
    def link(self, *args, **kwargs):
      self.links += 1
      if self.links == 2:
        if fault == 'second_link':
          raise OSError('offline media error')
        if fault == 'race':
          second.write_bytes(b'other')
      result = os.link(*args, **kwargs)
      if self.links == 1:
        if fault == 'post_mask':
          (boards[0]/'etc/systemd/system-generators').mkdir(exist_ok=True)
          (boards[0]/'etc/systemd/system-generators/nexo-fe-boot').symlink_to('/dev/null')
        if fault == 'post_uid':
          (boards[1]/'etc/passwd').write_bytes(b'')
        if fault == 'post_storage':
          (boards[1]/service).write_bytes(b'other')
        if fault == 'existing_side_changed':
          first.write_bytes(b'changed independently')
      return result
  monkeypatch.setattr(roots, 'os', Simulated())
  monkeypatch.setattr(roots, 'platform', NS(system=lambda: 'Linux', machine=lambda: 'x86_64'))
  monkeypatch.setattr(roots, 'offline_devices', lambda paths, *args, **kw: tuple(p.stat().st_dev for p in paths))
  def run(write=True):
    old = os.umask(0o077 if fault == 'strict_mask' else 0o022)
    try:
      return roots.maintain(*boards, UID+1 if fault == 'uid' else UID, apply=write)
    finally:
      os.umask(old)
  if fault not in (None, 'present', 'strict_mask'):
    with pytest.raises((ValueError, OSError)):
      run()
    if fault in ('post_mask', 'post_uid', 'post_storage', 'existing_side_changed'):
      assert not second.exists()
      if fault == 'existing_side_changed':
        assert first.read_bytes() == b'changed independently'
      else:
        assert not first.exists()
      return
    if fault == 'race':
      assert second.read_bytes() == b'other'
      baseline[second] = (second.lstat().st_mode, b'other')
    assert snapshot() == baseline
    return
  assert not run(False)['roots']['jetson']['present'] and snapshot() == baseline
  row = run()
  assert row['roots']['jetson']['added'] and row['roots']['comma']['added'] == (fault != 'present')
  assert row['registration_verified'] is True
  assert not row['boot_verified'] and not row['roundtrip_verified']
  updated = snapshot()
  assert first.read_bytes() == pair.image.generator() and second.read_bytes() == pair.image.generator(UID)
  assert all(updated[key] == value for key, value in baseline.items())
  assert updated.keys() == baseline.keys() | {first, second}
  assert all(item['present'] for item in run()['roots'].values()) and snapshot() == updated


@pytest.mark.parametrize('fault', [None, '/', '/usr', '/etc', '/run', 'submount', 'alias', 'overlay', 'readonly',
                                   'subtree', 'mapped', 'missing', 'duplicate'])
def test_validate_separate_offline_partitions(tmp_path, monkeypatch, fault):
  import os
  from openpilot.tools.nexo_usb import parked_roots as roots
  devices = (os.makedev(8, 1), os.makedev(8, 17))
  boards = (tmp_path/'comma', tmp_path/'jetson')
  for board in boards:
    board.mkdir()
  mapping = dict(zip(boards, devices, strict=True))
  # A CI host can itself boot from 8:1. Model every live device in this
  # synthetic mount namespace, including an explicit collision for each.
  for i, key in enumerate(('/', '/usr', '/etc', '/run')):
    mapping[Path(key)] = devices[i % 2] if fault == key else os.makedev(253, i)
  stat = Path.stat
  def view(path, *a, **kw):
    return NS(st_dev=mapping[path]) if path in mapping else stat(path, *a, **kw)
  monkeypatch.setattr(Path, 'stat', view)
  table = f'6 1 8:1 / {boards[0]} rw - ext4 /dev/sda1 rw\n7 1 8:17 / {boards[1]} rw - ext4 /dev/sdb1 rw\n'
  if fault == 'alias':
    table += '8 1 8:1 / /usr ro - ext4 /dev/sda1 ro\n'
  if fault == 'submount':
    table += f'9 1 8:3 / {boards[1]}/usr rw - ext4 /dev/sda3 rw\n'
  if fault == 'readonly':
    table = table.replace('rw -', 'ro -')
    assert roots.offline_devices(boards, table, write=False) == devices
  if fault == 'subtree':
    table = table.replace('8:1 / ', '8:1 /mounted ')
  if fault == 'overlay':
    table = table.replace('ext4', 'overlay')
  if fault == 'mapped':
    table = table.replace('/dev/sda1', '/dev/dm-0')
  if fault == 'missing':
    table = table.splitlines()[0]
  if fault == 'duplicate':
    boards = (boards[0], boards[0])
  if not fault:
    assert roots.offline_devices(boards, table, write=True) == devices
  else:
    with pytest.raises(ValueError):
      roots.offline_devices(boards, table, write=True)


def test_registration_report_exposes_modes_only(tmp_path, monkeypatch):
  import os
  vendor = tmp_path/Path(pair.image.REGISTRATION).parent
  vendor.mkdir(parents=True)
  name = 'usr/comma/adbd'
  path = tmp_path/name
  path.parent.mkdir()
  path.write_bytes(b'private-string')
  path.chmod(0o775)
  (tmp_path/'usr/comma/set_adb.sh').symlink_to(path)
  lstat = Path.lstat
  monkeypatch.setattr(Path, 'lstat', lambda p: NS(st_mode=lstat(p).st_mode, st_uid=0, st_dev=lstat(p).st_dev))
  monkeypatch.setattr(os, 'statvfs', lambda _: NS(f_flag=os.ST_RDONLY))
  report = cpu.registration_requirements('comma', tmp_path)
  assert report['vendor'] == 'ro' and report['modes'][name] == '0775'
  assert report['issues'][name] == 'untrusted_metadata' and report['issues']['usr/comma/set_adb.sh'] == 'wrong_type'
  assert 'private-string' not in str(report)
  source = cpu.boot_host_source(inventory=True, order=True)
  compile(source, '<peer>', 'exec')
  assert "prerequisites=registration_requirements('jetson')" in source
  assert 'boot_echo_host' not in source and 'registration_requirements' not in cpu.boot_host_source()


def test_maintenance_kit_reconstructs_the_same_both_generators(tmp_path):
  import subprocess
  import sys
  import zipfile
  from openpilot.tools.nexo_usb import parked_kit
  kit = tmp_path/'pair.pyz'
  kit.write_bytes(parked_kit.build())
  assert parked_kit.build() == kit.read_bytes()
  with zipfile.ZipFile(kit) as z:
    assert not any('ssh_preflight' in name or 'selfdrive' in name for name in z.namelist())
  cmd = [sys.executable, '-ISB']
  help_text = subprocess.check_output([*cmd, kit, '--help'], cwd=tmp_path)
  assert b'--apply' in help_text and b'--jetson-research-uid' in help_text
  # Exercise zipimport with no site packages or repository path.
  script = """
import sys, hashlib
sys.path.insert(0, sys.argv[1])
from openpilot.tools.nexo_usb import parked_pair
for uid in (None, int(sys.argv[2])):
  data, = parked_pair.registered_files(uid).values()
  print(hashlib.sha256(data).hexdigest())
"""
  result = subprocess.check_output([*cmd, '-c', script, kit, str(UID)], cwd=tmp_path, text=True)
  assert result.splitlines() == [hashlib.sha256(pair.image.generator(uid)).hexdigest() for uid in (None, UID)]
  result = subprocess.run([*cmd, kit, '--comma-root', '/', '--jetson-root', tmp_path, '--jetson-research-uid', str(UID)],
                          cwd=tmp_path, capture_output=True)
  assert result.returncode != 0 and not result.stdout and list(tmp_path.iterdir()) == [kit]
