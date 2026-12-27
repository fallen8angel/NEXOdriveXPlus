"""Offline systemd discovery and isolated wire tests. No USB hardware or privileged process."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack, nullcontext
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from types import SimpleNamespace as NS

import pytest

from openpilot.tools.jetson.tests.test_nexo_home_bulk import HostStream
from openpilot.tools.nexo_usb import parked_cpu as c, parked_image as image


def root_stat(monkeypatch):
  real = Path.lstat
  def trusted(path):
    st = real(path)
    return NS(st_uid=0, st_gid=0, st_mode=st.st_mode, st_size=st.st_size, st_ctime_ns=st.st_ctime_ns, st_dev=st.st_dev, st_ino=st.st_ino)
  monkeypatch.setattr(Path, 'lstat', trusted)


@pytest.mark.parametrize('uid', [None, 1093])
@pytest.mark.parametrize('fault', [None, 'duplicate', 'shadow', 'symlink', 'wrong_account', 'tag', 'fail_link'])
def test_generate_and_verify_every_boot(tmp_path, monkeypatch, uid, fault):
  board = 'comma' if uid is None else 'jetson'
  if not uid and fault == 'wrong_account':
    fault = 'shadow'
  script = image.generator(uid)
  assert script.startswith(b'#!/usr/bin/python3 -ISB\n')
  assert b'os.system(' not in script and b'daemon-reload' not in script
  ns = {}
  source = script.decode()
  exec(source[:source.index('\ngenerator_entry(')], ns)
  with pytest.raises(ValueError, match='invocation'):
    ns['generator_entry']([], board)
  entries = image.runtime_assets(uid, generated=True)
  payload = [(str(Path('/'+k).relative_to(image.GENERATED)), v) for k, v in entries.items()]
  assert f'generator_entry({payload!r}, {board!r})\n' in source
  root_stat(monkeypatch)
  monkeypatch.setattr(os, 'geteuid', lambda: 1072 if fault == 'wrong_account' else uid or 1000)
  for generation in ('boot1', 'boot2'):
    base = tmp_path/generation
    out = base/image.GENERATED.lstrip('/')
    out.mkdir(parents=True)
    mount = base/'proc/self/mountinfo'
    mount.parent.mkdir(parents=True)
    mount.write_text('19 0 0:1 / /run rw,nosuid,nodev - tmpfs tmpfs rw\n')
    code = out/'nexo-fe-parked-code'
    if fault == 'duplicate':
      file = out/payload[-2][0]
      file.write_bytes(b'foreign')
      with pytest.raises(ValueError, match='Existing'):
        ns['generate_units'](out, payload)
      assert file.read_bytes() == b'foreign'
      continue
    if fault == 'symlink':
      code.symlink_to(base)
      with pytest.raises(ValueError, match='Unsafe'):
        ns['generate_units'](out, payload)
      assert not (base/'owner.pyz').exists() and not (base/'ai3.py').exists()
      continue
    if fault == 'fail_link':
      def refuse(*_):
        raise OSError('simulated publication failure')
      monkeypatch.setattr(Path, 'symlink_to', refuse)
      with pytest.raises(OSError):
        ns['generate_units'](out, payload)
      assert not any(os.path.lexists(out/k) for k, _ in payload)
      continue
    ns['generate_units'](out, payload)
    if fault == 'shadow':
      other = base/'run/systemd/system'/payload[-2][0]
      other.parent.mkdir(parents=True)
      other.write_bytes(b'other')
    if fault == 'tag':
      (out/payload[0][0]).write_bytes(b'changed')
    assert (set(c.image_files(board, base, verify=True).values()) == {'present'}) == (fault is None)
    assert (out/payload[-1][0]).resolve(strict=True).parent == out
    with pytest.raises(ValueError):
      ns['generate_units'](out, payload)


@pytest.mark.parametrize('board', ['comma', 'jetson'])
@pytest.mark.parametrize('fault', [None, 'missing', 'override', 'reversed', 'inactive', 'wants', 'path', 'after', 'failure', 'short', 'type'])
def test_loaded_order(tmp_path, board, fault, monkeypatch):
  root_stat(monkeypatch)
  monkeypatch.setattr(os, 'geteuid', lambda: 1093)
  program = tmp_path/'usr/lib/systemd/system-generators/nexo-fe-boot'
  program.parent.mkdir(parents=True)
  if fault != 'missing':
    program.write_bytes(image.generator(None if board == 'comma' else 1093))
    program.chmod(0o755)
  name = image.OWNER if board == 'comma' else image.SOCKET
  def show(argv, **kwargs):
    assert argv[:6] == ['/usr/bin/busctl', '--system', '--auto-start=no', '--json=short', 'get-property', 'org.freedesktop.systemd1']
    assert kwargs['timeout'] == 2
    if fault == 'failure':
      raise subprocess.TimeoutExpired('show', 2)
    target = argv[6] != '/org/freedesktop/systemd1/unit/'+name.replace('-', '_2d').replace('.', '_2e')
    ready = 80 if fault == 'reversed' else 30
    data = dict(FragmentPath='/etc/other' if fault == 'path' else image.GENERATED+'/'+name,
                ActiveState='inactive' if fault == 'inactive' else 'active',
                MainPID=72, DropInPaths=['other'] if fault == 'override' else [],
                ActiveEnterTimestampMonotonic=50 if target else ready, ExecMainStartTimestampMonotonic=45,
                Wants=[name] if fault != 'wants' else [], After=[name] if fault != 'after' else [])
    def kind(k):
      if fault == 'type':
        return 's'
      return 'u' if k == 'MainPID' else {int: 't', list: 'as', str: 's'}[type(data[k])]
    return '\n'.join(json.dumps(dict(type=kind(k), data=data[k])) for k in argv[8+int(fault == 'short'):])
  monkeypatch.setattr(subprocess, 'check_output', show)
  row = c.boot_order(board, tmp_path)
  assert row['verified'] == (fault is None)
  if not fault:
    assert row['target_us'] == (45 if board == 'comma' else 50)


@pytest.mark.parametrize('fault', [None, 'digest', 'stale', 'key', 'deadline', 'guard', 'mapping', 'bad_exit'])
def test_ssh_is_control_only_and_bytes_require_usb(monkeypatch, fault):
  worker = {}
  source = c.echo_source(1000, 80)
  assert all(word not in source for word in ('cpu_host(', 'replay.receive', 'sudo', 'PubMaster', 'onnxruntime'))
  exec(source.removesuffix('boot_echo_host(1000, 80)\n'), worker)
  key = bytes(range(32))
  active = []
  with ExitStack() as scope:
    client, host = (scope.enter_context(stream) for stream in socket.socketpair())
    read, write = os.pipe()
    reader = scope.enter_context(os.fdopen(read, 'rb'))
    output = scope.enter_context(os.fdopen(write, 'wb', buffering=0))
    def send():
      with output:
        output.write(b'K'+key)
        if fault in ('guard', 'mapping'):
          return
        remote = HostStream(host, interface=3)
        token = key+b'fe-boot'
        if fault == 'key':
          token += b'!'
        if fault == 'stale':
          real = worker['usb_send']
          worker['usb_send'] = lambda stream, secret, msg, seq, *a, **kw: real(stream, secret, msg, seq+1, *a, **kw)
        if fault == 'digest':
          worker['hashlib'] = NS(sha256=lambda _: NS(digest=lambda: bytes(32)))
        if fault == 'deadline':
          time.sleep(.08)
        try:
          worker['answer_boot_challenge'](remote, token)
          output.write(b'{"closed":true}')
        except ValueError:
          assert fault == 'key'
          host.shutdown(socket.SHUT_RDWR)
    @contextmanager
    def comma(ids):
      assert ids == c.FE_IDS
      active.append(True)
      yield c.v.bulk_ffs(client.fileno(), client.fileno())
    original = c.v.bulk_io
    monkeypatch.setattr(c.v, 'bulk_io', lambda ids, token: original(ids, token, comma))
    incoming = scope.enter_context(ThreadPoolExecutor(max_workers=1)).submit(send)
    peer = NS(stdout=reader, wait=lambda timeout: int(fault == 'bad_exit'))
    def guard():
      if fault == 'guard':
        raise ValueError('Stopped')
    def confirm():
      if fault == 'mapping':
        raise ValueError('Changed')
    evidence = {}
    with pytest.raises((RuntimeError, ValueError, TimeoutError)) if fault else nullcontext():
      receipt = c.verify_boot_exchange(peer, guard, time.monotonic()+1, evidence, confirm)
      assert receipt == {'closed': True} and active == [True]
      assert evidence['request_bytes'] == 16319 and evidence['reply_bytes'] == 32
      assert 0 < evidence['elapsed_ns'] <= 50_000_000
    incoming.result(timeout=2)
    if fault == 'guard':
      assert not active


@pytest.mark.parametrize('fault', [None, 'missing', 'wrong_pid', 'order', 'no_socket', 'wrong_jetson', 'inspect_only',
                                   'reopened', 'replaced', 'listener', 'carrier', 'bad_close', 'other_worker'])
def test_guarded_boot_check(monkeypatch, fault):
  before = dict(usb0_ifindex=11, carrier=True, port7000_listeners=[14])
  current = before.copy()
  order = dict(verified=fault != 'order', unit_us=22)
  report = dict(ncm_start=before, roundtrip_requested=True, roundtrip_verified=False, status='aborted',
                bulk=dict(boot_observed=True, image=dict.fromkeys(('unit', 'program', 'wants', 'opt_in'), 'present')))
  report['registration_only'] = fault == 'inspect_only'
  owner = dict(pid=72, scope='fe_parked_transport_v1')
  calls = []
  monkeypatch.setattr(c, 'registration_requirements', lambda _: dict(vendor='ro', issues={}))
  def read_peer(report, row, args, check, pool, *, inventory):
    assert inventory
    row.update(host_checked=True, host=dict(worker_uid=1000))
    return dict(status='observed', environment=dict(mounts={}, l4t='36.4.7', storage_marker=fault != 'wrong_jetson'),
                image=dict.fromkeys(('unit', 'program', 'wants', 'broker'), 'missing' if fault == 'missing' else 'present'),
                ai3_state='present', worker_uid=1000, ai3_socket=fault != 'no_socket', usb1=True,
                superspeed=True, interface3=True, ai_interfaces=1, order=order, prerequisites=dict(vendor='ro', issues={}))
  def exchange(peer, guard, deadline, evidence, confirm):
    assert peer.stdin.closed and deadline > time.monotonic()
    confirm()
    guard()
    calls.append(1)
    if fault == 'listener':
      current['port7000_listeners'] = [33]
    if fault == 'carrier':
      current['carrier'] = False
    return dict(uid=1011 if fault == 'other_worker' else 1000, closed=fault != 'bad_close', interface=3,
                order=dict(order, unit_us=41) if fault == 'reopened' else order)
  def child(cmd):
    assert cmd[0] == 'ssh-stub' and 'boot_echo_host(1000, 22)' in cmd[-1]
    return nullcontext(NS(stdin=io.BytesIO()))
  monkeypatch.setattr(c, 'read_boot_peer', read_peer)
  monkeypatch.setattr(c, 'boot_environment', dict)
  monkeypatch.setattr(c, 'boot_order', lambda _: dict(verified=True, pid=77 if fault == 'wrong_pid' else 72))
  monkeypatch.setattr(c, 'parked_mapping', lambda _: {} if calls and fault == 'replaced' else owner)
  monkeypatch.setattr(c, 'transport_identity', lambda: owner)
  monkeypatch.setattr(c.v, 'bulk_gadget', lambda: c.FE_IDS)
  monkeypatch.setattr(c.v, 'home_ncm_snapshot', lambda: current)
  monkeypatch.setattr(c.probe, 'require_usb_route', lambda dev: None)
  monkeypatch.setattr(c.probe, 'child', child)
  monkeypatch.setattr(c, 'verify_boot_exchange', exchange)
  blocked = fault in ('missing', 'wrong_pid', 'order', 'no_socket', 'wrong_jetson', 'inspect_only')
  with ThreadPoolExecutor(max_workers=1) as pool:
    with pytest.raises(ValueError) if fault and not blocked else nullcontext():
      c.inspect_boot(report, ['ssh-stub'], lambda delay=0: None, pool, owner)
  assert bool(calls) == (not blocked)
  assert report['roundtrip_verified'] == (not fault)
  if blocked:
    assert report['status'] == 'boot_roundtrip_blocked' and report['inventory']['blocked']
  if not fault:
    assert report['status'] == 'boot_roundtrip_verified' and report['roundtrip']['ncm']['passed']
    assert report['roundtrip']['kept']['same_listener'] and report['roundtrip']['closed']


@pytest.mark.parametrize('fault', ['runtime', 'empty', 'altered', 'duplicate', 'account', 'writable', 'link'])
def test_registration_rejects_incomplete_or_modified_source(tmp_path, monkeypatch, fault):
  root_stat(monkeypatch)
  monkeypatch.setattr(os, 'geteuid', lambda: 1030 if fault == 'account' else 1000)
  program = tmp_path/image.REGISTRATION
  program.parent.mkdir(parents=True)
  program.write_bytes(image.generator(1000))
  program.chmod(0o755)
  if fault == 'empty':
    program.write_bytes(b'')
  if fault == 'altered':
    program.write_bytes(program.read_bytes()+b'#extra')
  if fault == 'writable':
    program.parent.chmod(0o777)
  if fault == 'link':
    saved = program.with_suffix('.other')
    program.rename(saved)
    program.symlink_to(saved)
  if fault in ('duplicate', 'runtime'):
    other = tmp_path/'run/systemd/system-generators/nexo-fe-boot'
    other.parent.mkdir(parents=True)
    if fault == 'runtime':
      program.rename(other)
    else:
      other.symlink_to(program)
  def read(args, **kwargs):
    assert args[6].endswith('sockets_2etarget')
    return '\n'.join(json.dumps(dict(type=k, data=v)) for k, v in zip(
      ['s', 'as', 's', 't', 'as', 'as'], ['x', [], 'active', 55, [image.SOCKET], [image.SOCKET]], strict=True))
  monkeypatch.setattr(subprocess, 'check_output', read)
  outcome = c.boot_order('jetson', tmp_path)
  assert not outcome['verified']
  assert outcome['reason'] == dict(runtime='vendor_registration_missing', empty='generator_metadata',
                                   altered='generator_mismatch', duplicate='generator_untrusted',
                                   account='generator_account', writable='generator_parent', link='generator_untrusted')[fault]
