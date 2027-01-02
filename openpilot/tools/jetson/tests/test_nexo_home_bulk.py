"""No USB device, sudo, vehicle or external service. Exercise the shipped JLNK data path."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import shlex
import socket
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.modeld.jetlink import protocol as wire
from openpilot.tools.jetson.transport.base import StreamTransport
from openpilot.tools.jetson.transport.usbbulk import UsbBulkTransport
from openpilot.tools.nexo_usb import level5 as bench
from openpilot.tools.nexo_usb.inference import photo_frame


def files(root, **values):
  root.mkdir(parents=True, exist_ok=True)
  for field, value in values.items():
    (root / field).write_text(str(value)+'\n')


@pytest.fixture
def gadget(tmp_path):
  g, m, mounts, udc = (tmp_path / key for key in ('g1', 'ffs-nexo-ai', 'mountinfo', 'udc'))
  files(g, UDC='a600000.dwc3', idVendor='0x1209', idProduct='0x0001')
  files(udc / 'a600000.dwc3', current_speed='super-speed', state='configured')
  files(m, ep0='', ep1='', ep2='')
  mounts.write_text(f'45 23 0:1 / {m} rw - functionfs nexo-ai rw\n')
  config = g / 'configs/c.1'
  config.mkdir(parents=True)
  for name in ('ncm.0', 'ffs.adb', 'ffs.nexo-ai'):
    fn = g / 'functions' / name
    files(fn, **({'ifname': 'usb0'} if name == 'ncm.0' else {}))
    (config / name).symlink_to(fn)
  return g, m, mounts, udc


@pytest.mark.parametrize('fault', ['missing', 'adb', 'hs', 'ifname', 'other', 'absent', 'state'])
def test_g1_requires_existing_composite(gadget, fault):
  g, m, mounts, udc = gadget
  assert bench.bulk_gadget(*gadget) == (0x1209, 1)
  if fault == 'missing':
    (g / 'configs/c.1/ffs.nexo-ai').unlink()
    assert bench.bulk_gadget(*gadget) is None
    return
  if fault == 'adb':
    mounts.write_text(mounts.read_text().replace('functionfs nexo-ai', 'functionfs adb'))
  if fault == 'hs':
    files(udc / 'a600000.dwc3', current_speed='high-speed')
  if fault == 'ifname':
    files(g / 'functions/ncm.0', ifname='usb1')
  if fault == 'other':
    (g / 'configs/c.2').mkdir()
  if fault == 'absent':
    (m / 'ep2').unlink()
  if fault == 'state':
    files(udc / 'a600000.dwc3', state='suspended')
  with pytest.raises(ValueError):
    bench.bulk_gadget(*gadget)
  assert (g / 'UDC').read_text() == 'a600000.dwc3\n' and (m / 'ep0').read_text() == '\n'


@pytest.mark.parametrize('fault', ['missing_adb', 'duplicate_adb', 'duplicate_ai', 'duplicate_ncm', 'other_ffs'])
def test_bulk_requires_unique_composite_links(gadget, fault):
  g, m, _, _ = gadget
  config = g / 'configs/c.1'
  if fault == 'missing_adb':
    (config / 'ffs.adb').unlink()
  else:
    name = {'duplicate_adb': 'ffs.adb', 'duplicate_ai': 'ffs.nexo-ai', 'duplicate_ncm': 'ncm.0', 'other_ffs': 'ffs.other'}[fault]
    target = g / 'functions' / name
    target.mkdir(exist_ok=True)
    (config / 'unexpected').symlink_to(target)
  with pytest.raises(ValueError):
    bench.bulk_gadget(*gadget)
  assert (g / 'UDC').read_text() == 'a600000.dwc3\n' and (m / 'ep0').read_text() == '\n'


@pytest.mark.parametrize('fault', ['ok', 'configuration', 'alias', 'ncm', 'swapped', 'extra'])
def test_agnos_bulk_rechecks_boot_layout(monkeypatch, gadget, fault):
  g, mount, _, _ = gadget
  config = g / 'configs/c.1'
  files(g, idVendor='0x04d8', idProduct='0x1234')
  ids = (0x04d8, 0x1234)
  probe = bench.bulk_gadget
  monkeypatch.setattr(bench, 'bulk_gadget', lambda: probe(*gadget))
  monkeypatch.setattr(bench, 'Path', lambda path: mount if path == '/dev/ffs-nexo-ai' else pytest.fail(path))
  error = nullcontext() if fault == 'ok' else pytest.raises(ValueError, match='AGNOS')
  with error, bench.bulk_endpoints(ids):
    # Keep usb0, VID/PID and all three FunctionFS endpoint files unchanged.
    if fault == 'configuration':
      config.rename(config.with_name('c.2'))
    elif fault == 'alias':
      config.symlink_to(config.rename(g / 'other'))
    elif fault == 'ncm':
      (config / 'ncm.0').unlink()
      files(g / 'functions/ncm.1', ifname='usb0')
      (config / 'ncm.0').symlink_to(g / 'functions/ncm.1')
    elif fault == 'swapped':
      adb, ai = config / 'ffs.adb', config / 'ffs.nexo-ai'
      saved = adb.rename(g / 'prior')
      ai.rename(adb)
      saved.rename(ai)
    elif fault == 'extra':
      (g / 'functions/acm.usb0').mkdir()
      (config / 'acm.usb0').symlink_to(g / 'functions/acm.usb0')
  assert (g / 'UDC').read_text() == 'a600000.dwc3\n' and (mount / 'ep0').read_text() == '\n'


@pytest.mark.parametrize('ep', ['ep0', 'ep1', 'ep2'])
@pytest.mark.parametrize('when', ['before_open', 'replay'])
def test_agnos_rejects_shadowed_functionfs_endpoint(monkeypatch, gadget, ep, when):
  g, mount, mounts, _ = gadget
  files(g, idVendor='0x04d8', idProduct='0x1234')
  ids = (0x04d8, 0x1234)
  # A sibling mount is unrelated. A bind over an endpoint can even report the
  # same FunctionFS source and device as the original mount.
  mounts.write_text(mounts.read_text() + f'46 23 0:2 / {mount}-other rw - functionfs adb rw\n')
  original = mounts.read_text()
  source = 'ep1' if ep == 'ep0' else 'ep0'
  shadowed = original + f'47 45 0:1 /{source} {mount}/{ep} rw - functionfs nexo-ai rw\n'
  probe = bench.bulk_gadget
  monkeypatch.setattr(bench, 'bulk_gadget', lambda: probe(*gadget))
  monkeypatch.setattr(bench, 'Path', lambda path: mount if path == '/dev/ffs-nexo-ai' else pytest.fail(path))
  assert bench.bulk_gadget() == ids
  if when == 'before_open':
    mounts.write_text(shadowed)
    monkeypatch.setattr(bench, 'os', SimpleNamespace(**{**vars(bench.os), 'open': lambda *_: pytest.fail('opened shadowed FunctionFS')}))
  with pytest.raises(ValueError, match='FunctionFS'), bench.bulk_endpoints(ids):
    mounts.write_text(shadowed)
  assert (g / 'UDC').read_text() == 'a600000.dwc3\n' and (mount / 'ep0').read_text() == '\n'


@pytest.mark.parametrize('when,name', [('stable', None), ('open', 'ep1'), ('open', 'ep2'), ('between', 'ep2'),
                                       *((when, name) for when in ('ready', 'replay') for name in ('ep0', 'ep1', 'ep2'))])
def test_bulk_keeps_open_functionfs_endpoints(monkeypatch, gadget, when, name):
  import os
  from pathlib import Path
  g, mount, _, _ = gadget
  ids = bench.bulk_gadget(*gadget)
  opened = []
  probe = bench.bulk_gadget

  def replace():
    path = mount / name
    path.rename(mount / 'old')
    path.touch()

  def open_data(path, flags):
    path = Path(path)
    assert path.parent in (Path('/dev/ffs-nexo-ai'), mount) and path.name in ('ep1', 'ep2')
    local = mount / path.name
    # Even a transient replacement can leave an fd to a different endpoint.
    if when == 'open' and path.name == name:
      replace()
    fd = os.open(local, flags)
    opened.append(fd)
    if when == 'open' and path.name == name:
      (mount / 'old').replace(local)
    if when == 'between' and path.name == 'ep1':
      replace()
    return fd

  def check():
    if when == 'ready' and opened:
      replace()
    return probe(*gadget)

  monkeypatch.setattr(bench, 'os', SimpleNamespace(**{**vars(os), 'open': open_data}))
  monkeypatch.setattr(bench, 'Path', lambda path: mount if path == '/dev/ffs-nexo-ai' else pytest.fail(path))
  monkeypatch.setattr(bench, 'bulk_gadget', check)
  error = nullcontext() if when == 'stable' else pytest.raises(ValueError, match='FunctionFS')
  with error, bench.bulk_endpoints(ids):
    assert when in ('stable', 'replay')
    if when == 'replay':
      replace()
  assert opened
  for fd in opened:
    with pytest.raises(OSError):
      os.fstat(fd)
  assert (g / 'UDC').read_text() == 'a600000.dwc3\n'


@pytest.mark.parametrize('fault', ['ok', 'ncm', 'adb', 'ai', 'product', 'speed', 'controller', 'mount'])
def test_bulk_rechecks_composite_at_return(monkeypatch, gadget, fault):
  g, mount, mounts, udc = gadget
  config = g / 'configs/c.1'
  probe = bench.bulk_gadget
  ids = probe(*gadget)
  monkeypatch.setattr(bench, 'bulk_gadget', lambda: probe(*gadget))
  monkeypatch.setattr(bench, 'Path', lambda path: mount if path == '/dev/ffs-nexo-ai' else pytest.fail(path))
  error = nullcontext() if fault == 'ok' else pytest.raises(ValueError)
  with error, bench.bulk_endpoints(ids):
    # Keep every FunctionFS inode intact while changing the active composite.
    if fault == 'ncm':
      files(g / 'functions/ncm.0', ifname='usb1')
    elif fault in ('adb', 'ai'):
      (config / ('ffs.adb' if fault == 'adb' else 'ffs.nexo-ai')).unlink()
    elif fault == 'product':
      files(g, idProduct='0x0002')
    elif fault == 'speed':
      files(udc / 'a600000.dwc3', current_speed='high-speed')
    elif fault == 'controller':
      files(udc / 'a600000.dwc3', state='suspended')
    elif fault == 'mount':
      mounts.write_text(mounts.read_text().replace('functionfs nexo-ai', 'functionfs adb'))
  assert (g / 'UDC').read_text() == 'a600000.dwc3\n' and (mount / 'ep0').read_text() == '\n'


@pytest.fixture
def host(tmp_path):
  device = tmp_path / '1-4'
  net, ai = [device / f'1-4:1.{i}' for i in (0, 5)]
  files(device, idVendor='1209', idProduct='0001', speed=5000, busnum=1, devnum=4, bConfigurationValue=1)
  files(net, interface='NCM')
  files(tmp_path / 'cdc_ncm')
  (net / 'driver').symlink_to(tmp_path / 'cdc_ncm')
  files(ai, interface='NEXO FE AI bench', bInterfaceClass='ff', bInterfaceSubClass='ff', bInterfaceProtocol='ff',
        bAlternateSetting=0, bNumEndpoints='02', bInterfaceNumber='05')
  for address in ('86', '07'):
    files(ai / ('ep_'+address), bmAttributes='02', wMaxPacketSize='0400', bEndpointAddress=address)
  return net, ai


@pytest.mark.parametrize('fault', ['number', 'owner', 'adb', 'speed', 'duplicate', 'direction', 'packet', 'interrupt', 'label', 'count'])
def test_bulk_endpoint_scope(host, fault):
  net, ai = host
  assert bench.bulk_target(net, (0x1209, 1)) == (1, 4, 1, 5, 0x86, 7)
  if fault == 'number':
    files(ai.parent, idProduct='0002')
  if fault == 'owner':
    (ai / 'driver').symlink_to(net / 'driver')
  if fault == 'adb':
    files(ai, bInterfaceSubClass='42', bInterfaceProtocol='01')
  if fault == 'speed':
    files(ai.parent, speed=480)
  if fault == 'duplicate':
    files(ai.parent / '1-4:1.6', interface='NEXO FE AI bench')
  if fault == 'direction':
    files(ai / 'ep_86', bEndpointAddress='06')
  if fault == 'packet':
    files(ai / 'ep_07', wMaxPacketSize='0200')
  if fault == 'interrupt':
    files(ai / 'ep_07', bmAttributes='03')
  if fault == 'count':
    files(ai, bNumEndpoints='01')
  if fault == 'label':
    files(ai, interface='NEXO display link')
  with pytest.raises(ValueError):
    bench.bulk_target(net, (0x1209, 1))


def agnos_mapping(slots=(0, 1, 2)):
  return (1, 4, 1, 3, 0x86, 7, (slots[0], 0x81), (slots[1], 6, 0x82), (slots[2], 2, 0x87))


@pytest.fixture
def agnos_host(host):
  net, ai = host
  files(ai.parent, idVendor='04d8', idProduct='1234', bNumConfigurations=1, bNumInterfaces=' 4')
  ai = ai.rename(ai.with_name('1-4:1.3'))
  files(ai, bInterfaceNumber='03')
  # Same endpoint numbers in opposite directions are not an address collision.
  for index, (cls, sub, protocol, addresses) in enumerate((('02', '0d', '00', ('81',)),
                                                           ('0a', '00', '01', ('82', '06')),
                                                           ('ff', '42', '01', ('87', '02')))):
    other = net.with_name(f'1-4:1.{index}')
    files(other, bInterfaceNumber=f'{index:02x}', bInterfaceClass=cls, bInterfaceSubClass=sub, bInterfaceProtocol=protocol,
          bAlternateSetting=' 1' if cls == '0a' else ' 0', bNumEndpoints=f'{len(addresses):02x}')
    if cls == '0a':
      (other / 'driver').symlink_to((net / 'driver').resolve())
    for address in addresses:
      files(other / ('ep_'+address), bEndpointAddress=address, bmAttributes='03' if index == 0 else '02',
            wMaxPacketSize='0010' if index == 0 else '0400')
  return net, ai


@pytest.mark.parametrize('claimed', [False, True])
@pytest.mark.parametrize('slot,ep,attributes', [(0, '81', '13'), (1, '82', '82'), (1, '06', '06'), (2, '87', '42'), (2, '02', '0a')])
def test_agnos_companion_endpoint_attributes(agnos_host, claimed, slot, ep, attributes):
  net, ai = agnos_host
  if claimed:
    usbfs = net.parent.parent / 'usbfs'
    usbfs.mkdir()
    (ai / 'driver').symlink_to(usbfs)
  ids = (0x04d8, 0x1234)
  assert bench.bulk_target(net, ids, claimed=claimed) == agnos_mapping()
  # Preserve the low two transfer-type bits but change the full descriptor.
  files(net.with_name(f'1-4:1.{slot}') / ('ep_'+ep), bmAttributes=attributes)
  with pytest.raises(ValueError, match='NCM'):
    bench.bulk_target(net, ids, claimed=claimed)


@pytest.mark.parametrize('claimed', [False, True])
@pytest.mark.parametrize('slot,field,value', [(0, 'bInterfaceProtocol', '01'), (0, 'bAlternateSetting', ' 1'), (0, 'bNumEndpoints', '00'),
                                              (1, 'bInterfaceSubClass', '01'), (1, 'bInterfaceProtocol', '00'),
                                              (1, 'bAlternateSetting', ' 0'), (1, 'bNumEndpoints', '00'),
                                              (2, 'bAlternateSetting', ' 1'), (2, 'bNumEndpoints', '01'), (3, 'bNumEndpoints', '00')])
def test_agnos_requires_active_descriptors_with_visible_endpoints(agnos_host, claimed, slot, field, value):
  net, ai = agnos_host
  ids = (0x04d8, 0x1234)
  if claimed:
    usbfs = net.parent.parent / 'usbfs'
    usbfs.mkdir()
    (ai / 'driver').symlink_to(usbfs)
  assert bench.bulk_target(net, ids, claimed=claimed) == agnos_mapping()
  # Keep the endpoint directories and cdc_ncm driver symlinks, as in a mixed sysfs snapshot.
  files(net.with_name(f'1-4:1.{slot}'), **{field: value})
  with pytest.raises(ValueError, match=('NCM', 'NCM', 'ADB', 'AI')[slot]):
    bench.bulk_target(net, ids, claimed=claimed)


@pytest.mark.parametrize('claimed', [False, True])
@pytest.mark.parametrize('slots', [(0, 1, 2), (1, 2, 0), (0, 2, 1), (1, 0, 2), (2, 0, 1), (2, 1, 0)])
def test_agnos_keeps_ncm_pair_together(agnos_host, claimed, slots):
  net, ai = agnos_host
  if claimed:
    usbfs = net.parent.parent / 'usbfs'
    usbfs.mkdir()
    (ai / 'driver').symlink_to(usbfs)
  # Move complete interfaces, including drivers and endpoints. NCM control and
  # data must remain consecutive, even if ADB is enumerated before NCM.
  moved = [net.with_name(f'1-4:1.{i}').rename(net.with_name(f'tmp{i}')) for i in range(3)]
  for src, slot in zip(moved, slots, strict=True):
    files(src.rename(net.with_name(f'1-4:1.{slot}')), bInterfaceNumber=f'{slot:02x}')
  net = net.with_name(f'1-4:1.{slots[0]}')
  if slots in ((0, 1, 2), (1, 2, 0)):
    assert bench.bulk_target(net, (0x04d8, 0x1234), claimed=claimed) == agnos_mapping(slots)
  else:
    with pytest.raises(ValueError, match='NCM'):
      bench.bulk_target(net, (0x04d8, 0x1234), claimed=claimed)


@pytest.mark.parametrize('claimed', [False, True])
@pytest.mark.parametrize('fault', ['missing', 'usbfs', 'unrelated', 'dangling'])
def test_agnos_ncm_data_driver(agnos_host, claimed, fault):
  net, ai = agnos_host
  ids = (0x04d8, 0x1234)
  driver = net.with_name('1-4:1.1') / 'driver'
  usbfs = net.parent.parent / 'usbfs'
  usbfs.mkdir()
  if claimed:
    (ai / 'driver').symlink_to(usbfs)
  assert bench.bulk_target(net, ids, claimed=claimed) == agnos_mapping()
  driver.unlink()
  if fault == 'usbfs':
    driver.symlink_to(usbfs)
  elif fault in ('unrelated', 'dangling'):
    other = net.parent.parent / 'other' / 'cdc_ncm'
    if fault == 'unrelated':
      other.mkdir(parents=True)
    driver.symlink_to(other)
  with pytest.raises(ValueError, match='NCM data driver'):
    bench.bulk_target(net, ids, claimed=claimed)


@pytest.mark.parametrize('fault', ['ncm_number', 'wrong_config', 'other_interface', 'endpoint_name', 'endpoint_alias',
                                   'missing_adb', 'missing_data', 'changed_adb', 'changed_ncm', 'wrong_slot', 'extra',
                                   'adb_out', 'ncm_in', 'changed_net', 'idle_data', 'missing_adb_in', 'missing_notify',
                                   'notify_out', 'notify_bulk', 'notify_short', 'extra_notify', 'data_interrupt', 'adb_interrupt',
                                   'data_hs', 'adb_hs', 'data_unbound', 'inactive_alt'])
def test_agnos_bulk_rejects_mismatched_claim_before_libusb(monkeypatch, agnos_host, fault):
  net, ai = agnos_host
  ids = (0x04d8, 0x1234)
  adb, data = (ai.with_name(f'1-4:1.{i}') for i in (2, 1))
  assert bench.bulk_target(net, ids) == agnos_mapping()
  if fault == 'ncm_number':
    files(ai, bInterfaceNumber='00')
  elif fault == 'wrong_config':
    ai.rename(ai.with_name('1-4:2.3'))
    files(ai.parent, bConfigurationValue=2)
  elif fault == 'other_interface':
    files(ai, bInterfaceNumber='02')
    adb.rename(adb.with_name('absent'))
    ai.rename(ai.with_name('1-4:1.2'))
  elif fault == 'endpoint_name':
    files(ai / 'ep_86', bEndpointAddress='81')
  elif fault == 'endpoint_alias':
    (ai / 'ep_86').rename(net / 'ep_86')
    (ai / 'ep_86').symlink_to(net / 'ep_86')
  elif fault == 'missing_adb':
    adb.rename(adb.with_name('absent'))
  elif fault == 'missing_data':
    data.rename(data.with_name('absent'))
  elif fault == 'changed_adb':
    files(adb, bInterfaceProtocol='ff')
  elif fault == 'changed_ncm':
    files(net, bInterfaceSubClass='06')
  elif fault == 'wrong_slot':
    files(adb, bInterfaceNumber='03')
  elif fault == 'extra':
    files(ai.with_name('1-4:1.4'), bInterfaceNumber='04')
  elif fault == 'adb_out':
    files((adb / 'ep_02').rename(adb / 'ep_07'), bEndpointAddress='07')
  elif fault == 'ncm_in':
    files((data / 'ep_82').rename(data / 'ep_86'), bEndpointAddress='86')
  elif fault == 'data_unbound':
    (data / 'driver').unlink()
  elif fault == 'inactive_alt':
    files(data, bAlternateSetting=' 0', bNumEndpoints='00')
  elif fault == 'idle_data':
    (data / 'ep_82').rename(data / 'removed')
    (data / 'ep_06').rename(data / 'disabled')
  elif fault == 'missing_adb_in':
    (adb / 'ep_87').rename(adb / 'removed')
  elif fault == 'missing_notify':
    (net / 'ep_81').rename(net / 'removed')
  elif fault == 'notify_out':
    files((net / 'ep_81').rename(net / 'ep_01'), bEndpointAddress='01')
  elif fault == 'notify_bulk':
    files(net / 'ep_81', bmAttributes='02')
  elif fault == 'notify_short':
    files(net / 'ep_81', wMaxPacketSize='0008')
  elif fault == 'extra_notify':
    files(net / 'ep_83', bEndpointAddress='83', bmAttributes='03', wMaxPacketSize='0010')
  elif fault == 'data_interrupt':
    files(data / 'ep_82', bmAttributes='03')
  elif fault == 'adb_interrupt':
    files(adb / 'ep_02', bmAttributes='03')
  elif fault == 'data_hs':
    files(data / 'ep_06', wMaxPacketSize='0200')
  elif fault == 'adb_hs':
    files(adb / 'ep_87', wMaxPacketSize='0200')
  elif fault == 'changed_net':
    (net / 'driver').rename(adb / 'driver')
    net = adb
  monkeypatch.setitem(sys.modules, 'usb1', SimpleNamespace(USBContext=lambda: pytest.fail('opened libusb')))
  monkeypatch.setattr(bench, 'usb_interface', lambda: 'test')
  monkeypatch.setattr(socket, 'if_nametoindex', lambda _: 7)
  monkeypatch.setattr(bench, 'bulk_target', lambda path, ids, resolve=bench.bulk_target: resolve(net, ids))
  with pytest.raises(ValueError), bench.bulk_host(ids):
    pytest.fail('claimed USB')


def simulate_bulk_claim(monkeypatch, host, ids, *, fault=None, change=lambda stage: None):
  net, ai = host
  calls = []
  class Device:
    def getBusNumber(self): return 1
    def getDeviceAddress(self): return 4
    def getVendorID(self): return ids[0]
    def getProductID(self): return ids[1]
    def getDeviceSpeed(self):
      change('enumeration')
      return 4
    def getConfiguration(self): return 1
    def open(self):
      change('open')
      return self
    def claimInterface(self, index):
      calls.append(('claim', index))
      if fault == 'busy':
        raise OSError('busy')
      if fault != 'missing_driver':
        owner = net.parent.parent / ('cdc_ncm' if fault == 'other_driver' else 'usbfs')
        owner.mkdir(exist_ok=True)
        (ai / 'driver').symlink_to(owner)
      if fault == 'endpoint':
        files((ai / 'ep_07').rename(ai / 'ep_08'), bEndpointAddress='08')
      if fault == 'speed':
        files(net.parent, speed=480)
      change('claim')
    def releaseInterface(self, index):
      calls.append(('release', index))
      (ai / 'driver').unlink(missing_ok=True)
      change('release')
    def close(self): calls.append('close')

  @contextmanager
  def context():
    yield SimpleNamespace(getDeviceIterator=lambda **kwargs: [Device()])

  monkeypatch.setitem(sys.modules, 'usb1', SimpleNamespace(USBContext=context, SPEED_SUPER=4))
  monkeypatch.setattr(bench, 'usb_interface', lambda: 'test')
  monkeypatch.setattr(socket, 'if_nametoindex', lambda _: 7)
  resolve = bench.bulk_target
  monkeypatch.setattr(bench, 'bulk_target', lambda path, ids, **kwargs: resolve(net, ids, **kwargs))
  return calls


@pytest.mark.parametrize('scan', ['preflight', 'enumeration', 'open'])
@pytest.mark.parametrize('fault', ['none', 'route', 'index'])
def test_agnos_rechecks_ncm_after_host_scan(monkeypatch, agnos_host, scan, fault):
  net, _ = agnos_host
  ids = (0x04d8, 0x1234)
  stage = 'preflight'
  changed = False

  def change(when):
    nonlocal stage, changed
    stage = when
    if when == scan == 'enumeration':
      changed = True

  calls = simulate_bulk_claim(monkeypatch, agnos_host, ids, change=change)
  original = type(net).read_text

  def read_text(path, *args, **kwargs):
    nonlocal changed
    value = original(path, *args, **kwargs)
    # The sysfs tree can remain intact while the route or netdev changes.
    if stage == scan and path == net.parent / 'devnum':
      changed = True
    return value

  monkeypatch.setattr(type(net), 'read_text', read_text)
  monkeypatch.setattr(bench, 'usb_interface', lambda: 'other' if changed and fault == 'route' else 'test')
  monkeypatch.setattr(socket, 'if_nametoindex', lambda _: 8 if changed and fault == 'index' else 7)
  error = nullcontext() if fault == 'none' else pytest.raises(ValueError, match='NCM')
  with error, bench.bulk_host(ids):
    calls.append('ready')
  assert changed
  if fault == 'none':
    assert calls == [('claim', 3), 'ready', ('release', 3), 'close']
  else:
    assert calls == (['close'] if scan == 'open' else [])


@pytest.mark.parametrize('when', ['preflight', 'claim', 'replay', 'release'])
@pytest.mark.parametrize('field,value', [('bNumConfigurations', '2'), ('bNumInterfaces', ' 3'), ('bNumInterfaces', ' 5')])
def test_agnos_host_requires_declared_boot_layout(monkeypatch, agnos_host, when, field, value):
  net, _ = agnos_host
  ids = (0x04d8, 0x1234)
  assert bench.bulk_target(net, ids) == agnos_mapping()
  original = (net.parent / field).read_text().strip()

  def change(stage):
    # Preserve configuration 1 and all four visible interfaces and endpoints.
    if stage == when:
      files(net.parent, **{field: value})
    elif stage == 'release' and when == 'replay':
      files(net.parent, **{field: original})

  calls = simulate_bulk_claim(monkeypatch, agnos_host, ids, change=change)
  if when == 'preflight':
    monkeypatch.setattr(sys.modules['usb1'], 'USBContext', lambda: pytest.fail('opened libusb'))
  change('preflight')
  with pytest.raises(ValueError, match='AGNOS'), bench.bulk_host(ids):
    calls.append('ready')
    change('replay')
  ready = ['ready'] if when in ('replay', 'release') else []
  assert calls == ([] if when == 'preflight' else [('claim', 3), *ready, ('release', 3), 'close'])


@pytest.mark.parametrize('when', ['open', 'claim', 'release'])
@pytest.mark.parametrize('fault', ['none', 'notify', 'swap_in', 'swap_out'])
def test_agnos_keeps_companion_addresses(monkeypatch, agnos_host, when, fault):
  net, ai = agnos_host
  ids = (0x04d8, 0x1234)
  data, adb = (net.with_name(f'1-4:1.{i}') for i in (1, 2))

  def change(stage):
    if when != stage or fault == 'none':
      return
    if fault == 'notify':
      files((net / 'ep_81').rename(net / 'ep_83'), bEndpointAddress='83')
    else:
      # Keep the complete address set valid, but change endpoint ownership.
      a, b = ('ep_82', 'ep_87') if fault == 'swap_in' else ('ep_06', 'ep_02')
      (data / a).rename(adb / a)
      (adb / b).rename(data / b)

  calls = simulate_bulk_claim(monkeypatch, agnos_host, ids, change=change)
  error = pytest.raises(ValueError, match='USB') if fault != 'none' else nullcontext()
  with error, bench.bulk_host(ids):
    calls.append('ready')
  if fault != 'none' and when == 'open':
    assert calls == ['close']
  else:
    ready = ['ready'] if fault == 'none' or when == 'release' else []
    assert calls == [('claim', 3), *ready, ('release', 3), 'close']


@pytest.mark.parametrize('when', ['claim', 'replay'])
@pytest.mark.parametrize('owner', ['ok', 'other_bus', 'file'])
def test_agnos_requires_usbfs_driver_on_ncm_bus(monkeypatch, agnos_host, when, owner):
  net, ai = agnos_host
  ids = (0x04d8, 0x1234)

  def change(stage):
    if stage != when or owner == 'ok':
      return
    driver = ai / 'driver'
    usbfs = driver.resolve(strict=True)
    if owner == 'file':
      usbfs.rmdir()
      usbfs.touch()
    else:
      other = usbfs.parent / 'other' / 'usbfs'
      other.mkdir(parents=True)
      driver.unlink()
      driver.symlink_to(other)

  calls = simulate_bulk_claim(monkeypatch, agnos_host, ids, change=change)
  error = nullcontext() if owner == 'ok' else pytest.raises(ValueError, match='interface')
  with error, bench.bulk_host(ids):
    calls.append('ready')
    change('replay')
  ready = ['ready'] if when == 'replay' or owner == 'ok' else []
  assert calls == [('claim', 3), *ready, ('release', 3), 'close']


@pytest.mark.parametrize('when', ['claim', 'replay'])
@pytest.mark.parametrize('slot', [None, 0, 1, 3])
def test_agnos_rechecks_bindings_after_descriptor_scan(monkeypatch, agnos_host, when, slot):
  net, ai = agnos_host
  ids = (0x04d8, 0x1234)
  state = None
  removed = None

  def change(stage):
    nonlocal state, removed
    state = stage
    if stage == 'release' and removed is not None and slot != 3:
      # Restore the NCM binding to make a post-release-only check insufficient.
      removed.symlink_to(net.parent.parent / 'cdc_ncm')

  original = type(net).read_text

  def read_text(path, *args, **kwargs):
    nonlocal removed
    value = original(path, *args, **kwargs)
    if state == when and slot is not None and path == ai.parent / 'devnum' and removed is None:
      # The directories, descriptor contents and route still match after unbind.
      removed = net.with_name(f'1-4:1.{slot}') / 'driver'
      removed.unlink()
    return value

  calls = simulate_bulk_claim(monkeypatch, agnos_host, ids, change=change)
  monkeypatch.setattr(type(net), 'read_text', read_text)
  error = nullcontext() if slot is None else pytest.raises(ValueError)
  with error, bench.bulk_host(ids):
    calls.append('ready')
    change('replay')
  ready = ['ready'] if when == 'replay' or slot is None else []
  assert calls == [('claim', 3), *ready, ('release', 3), 'close']


@pytest.mark.parametrize('claimed', [False, True])
@pytest.mark.parametrize('slot,name', [(0, 'ep_81'), (1, 'ep_82'), (2, 'ep_02'), (3, 'ep_07')])
@pytest.mark.parametrize('fault', ['stable', 'lost', 'replaced', 'extra'])
def test_agnos_endpoint_set_must_survive_scan(monkeypatch, agnos_host, claimed, slot, name, fault):
  from shutil import copytree
  net, ai = agnos_host
  if claimed:
    usbfs = net.parent.parent / 'usbfs'
    usbfs.mkdir()
    (ai / 'driver').symlink_to(usbfs)
  original = type(net).read_text

  def read_text(path, *args, **kwargs):
    result = original(path, *args, **kwargs)
    if path == ai.parent / 'devnum':
      # The driver, interface and alternate setting are unchanged. An endpoint
      # can disappear or be recreated after its descriptors were sampled.
      ep = net.with_name(f'1-4:1.{slot}') / name
      if fault == 'extra':
        files(ep.with_name('ep_85'), bmAttributes='02', wMaxPacketSize='0400', bEndpointAddress='85')
      elif fault != 'stable':
        old = ep.rename(ep.with_name('old'))
        if fault == 'replaced':
          copytree(old, ep)
    return result

  monkeypatch.setattr(type(net), 'read_text', read_text)
  with (nullcontext() if fault == 'stable' else pytest.raises(ValueError, match='USB endpoint')):
    assert bench.bulk_target(net, (0x04d8, 0x1234), claimed=claimed) == agnos_mapping()


@pytest.mark.parametrize('claimed', [False, True])
@pytest.mark.parametrize('field,value', [('bAlternateSetting', ' 0'), ('bNumEndpoints', '00')])
def test_agnos_data_must_stay_active_through_scan(monkeypatch, agnos_host, claimed, field, value):
  net, ai = agnos_host
  data = net.with_name('1-4:1.1')
  if claimed:
    usbfs = net.parent.parent / 'usbfs'
    usbfs.mkdir()
    (ai / 'driver').symlink_to(usbfs)
  original = type(net).read_text

  def read_text(path, *args, **kwargs):
    result = original(path, *args, **kwargs)
    if path == ai.parent / 'devnum':
      # The cdc_ncm binding and both endpoint directories can still be visible.
      files(data, **{field: value})
    return result

  monkeypatch.setattr(type(net), 'read_text', read_text)
  with pytest.raises(ValueError, match='NCM'):
    bench.bulk_target(net, (0x04d8, 0x1234), claimed=claimed)


@pytest.mark.parametrize('fault', ['ok', 'unbound', 'ncm', 'index', 'mapping'])
def test_bulk_rechecks_claim_before_return(monkeypatch, agnos_host, fault):
  net, ai = agnos_host
  ids = (0x04d8, 0x1234)
  active = False

  def change(stage):
    nonlocal active
    if stage == 'release':
      active = False
      if fault == 'mapping':
        files((net / 'ep_83').rename(net / 'ep_81'), bEndpointAddress='81')

  calls = simulate_bulk_claim(monkeypatch, agnos_host, ids, change=change)
  monkeypatch.setattr(bench, 'usb_interface', lambda: 'other' if active and fault == 'ncm' else 'test')
  monkeypatch.setattr(socket, 'if_nametoindex', lambda _: 8 if active and fault == 'index' else 7)
  error = nullcontext() if fault == 'ok' else pytest.raises(ValueError)
  with error, bench.bulk_host(ids):
    # Post-release state alone cannot confirm that the claim survived replay.
    active = True
    if fault == 'unbound':
      (ai / 'driver').unlink()
    if fault == 'mapping':
      files((net / 'ep_81').rename(net / 'ep_83'), bEndpointAddress='83')
  assert calls == [('claim', 3), ('release', 3), 'close']


@pytest.mark.parametrize('fault', ['ok', 'busy', 'missing_driver', 'other_driver', 'endpoint', 'speed'])
def test_libusb_claim_only_ai(monkeypatch, host, fault):
  calls = simulate_bulk_claim(monkeypatch, host, (0x1209, 1), fault=fault)
  expected = {'ok': 'stopped', 'busy': 'busy'}
  error = pytest.raises(OSError, match=expected[fault]) if fault in expected else pytest.raises(ValueError)
  with error, bench.bulk_host((0x1209, 1)) as stream:
    assert fault == 'ok'
    assert stream.wire_protocol is wire and (stream.ep_in, stream.ep_out) == (0x86, 7)
    raise OSError('stopped')
  assert calls == [('claim', 5), *([('release', 5)] if fault != 'busy' else []), 'close']


@pytest.fixture
def planes():
  return np.random.default_rng(114).integers(256, size=(6, 128, 256), dtype=np.uint8)


def test_bounded_fixture_preserves_independent_reference(monkeypatch, planes):
  frames = bench.HomeReplay(planes, 9001)
  assert frames.retained == 1179648 and len(frames) == 9001
  batch = frames[:24]
  for i in [*range(256), 256, 4097, 6000, 9000]:
    assert frames[i].readonly and frames[i] == photo_frame(planes, i).tobytes()
  assert batch == [photo_frame(planes, i).tobytes() for i in range(24)]
  with pytest.raises(IndexError):
    _ = frames[9001]
  monkeypatch.setattr(bench, 'HOME_HUD', True)
  monkeypatch.setattr(bench, 'SOAK_FRAMES', 9000)
  frames.photo.planes[0, 0, 0] ^= 1
  with pytest.raises(ValueError, match='fixture drift'):
    bench.panel_reference(planes, None, frames, None)


def test_bulk_bound_inputs_preserve_views_and_recurrent_wire(planes):
  inputs = bench.BulkInputs(planes)
  rng = np.random.default_rng(445)
  owners = {}
  saved = {}
  for i in [*range(258), 445, 1826, 8999, 9000]:
    hidden = rng.normal(size=512).astype(np.float16)
    hidden[0] = -0.
    pixels, packet = inputs.fill(i, hidden)
    assert packet.readonly and pixels.readonly and pixels.obj is packet.obj
    assert owners.setdefault(i % 2, packet.obj) is packet.obj
    original = photo_frame(planes, i).tobytes()
    assert pixels == original
    assert packet == original + bench.bridge_state(bench.usb_controls(i, hidden))
    other = (i + 1) % 2
    if other in owners:
      assert owners[other] is not packet.obj and owners[other] == saved[other]
    saved[i % 2] = bytes(packet)
  assert len(owners) == 2
  with pytest.raises(ValueError, match='fixture'):
    bench.BulkInputs(planes[..., :-1])


@pytest.mark.parametrize('delay', ['tag', 'write', 'expire'])
def test_bulk_send_cost_and_deadline(monkeypatch, delay):
  import hmac
  import struct
  stream = bench.bulk_ffs(1, 2)
  key = bytes(range(32))
  packet = memoryview(bytes(bench.RAW_SIZE))
  kind = wire.Msg.INFER_REQ
  expected = hmac.digest(key, struct.pack('<II', kind, 445)+bytes(packet), 'sha256')
  now = [0]
  called = []
  stream.frame_until = 250_000_000
  original = hmac.new
  def auth(*args):
    now[0] += {'tag': 15_788_958, 'write': 0, 'expire': stream.frame_until}[delay]
    return original(*args)
  def write(fd, bufs):
    called.append(fd)
    assert bufs[1] == expected and bufs[2] == packet
    now[0] += 127_192_780 if delay == 'write' else 1
    return sum(part.nbytes for part in bufs)
  monkeypatch.setattr(hmac, 'new', auth)
  monkeypatch.setattr(bench.time, 'perf_counter_ns', lambda: now[0])
  monkeypatch.setattr(bench.os, 'writev', write)
  if delay == 'expire':
    with pytest.raises(ValueError, match='deadline'):
      bench.usb_send(stream, key, kind, 445, packet, timeout=.25)
    assert not called
  else:
    bench.usb_send(stream, key, kind, 445, packet, timeout=.25)
    assert called == [2]
    assert stream.auth_ns == (15_788_958 if delay == 'tag' else 0)
    assert stream.writev_ns == (127_192_780 if delay == 'write' else 1)


@pytest.mark.parametrize('split', [False, True])
@pytest.mark.parametrize('offset', [-1, 0, 1])
def test_bulk_read_keeps_original_deadline_across_dispatch_and_fragments(monkeypatch, split, offset):
  stream = bench.bulk_ffs(1, 2)
  stream.frame_until = 50_000_000
  now = [0]
  key, kind, payload = bytes(32), wire.Msg.INFER_RESP, b'ok'
  body = bench.usb_tag(key, kind, 498, payload) + payload
  header = wire.pack_header(kind, 498, len(body))
  pending = [header, body] if split else [header + body]

  def read(fd, bufs):
    assert fd == 1
    part = pending.pop(0)
    bufs[0][:len(part)] = part
    now[0] = stream.frame_until + offset
    return len(part)

  monkeypatch.setattr(bench.os, 'readv', read)
  monkeypatch.setattr(bench, 'time', SimpleNamespace(perf_counter_ns=lambda: now[0]))
  monkeypatch.setattr('openpilot.tools.jetson.transport.base.time', SimpleNamespace(monotonic=lambda: now[0]*1e-9))
  timeout = bench.bulk_remaining(stream.frame_until)
  # Deschedule after computing the relative timeout but before recv starts.
  now[0] = 30_000_000 if split else stream.frame_until + offset
  error = nullcontext() if offset < 0 else pytest.raises(ValueError, match='Bulk deadline')
  with error:
    assert bench.usb_receive(stream, key, kind, 498, len(payload), timeout=timeout) == payload
  assert len(pending) == int(offset >= 0)


@pytest.mark.parametrize('stage', ['dispatch', 'read_dispatch', 'write', 'read'])
@pytest.mark.parametrize('offset', [-1, 0, 1])
def test_bulk_ffs_syscall_deadline(monkeypatch, stage, offset):
  stream = bench.bulk_ffs(1, 2)
  until = stream.frame_until = 50_000_000
  calls = []
  now = [1]

  def tick():
    sample = now[0]
    if stage in ('dispatch', 'read_dispatch'):
      # The worker resumes between the budget check and the syscall timestamp.
      now[0] = until + offset
    return sample

  def io(fd, bufs):
    calls.append(fd)
    now[0] = until + offset
    return bufs[0].nbytes

  monkeypatch.setattr(bench, 'time', SimpleNamespace(perf_counter_ns=tick))
  monkeypatch.setattr(bench, 'os', SimpleNamespace(writev=io, readv=io))
  buf = memoryview(bytearray(16))
  with nullcontext() if offset < 0 else pytest.raises(ValueError, match='Bulk deadline'):
    if stage in ('read', 'read_dispatch'):
      assert stream._read_into(buf, .05) == len(buf)
    else:
      assert stream._write([buf]) == len(buf)
  if stage in ('dispatch', 'read_dispatch') and offset >= 0:
    assert not calls
  else:
    assert calls == [1 if stage in ('read', 'read_dispatch') else 2]


@pytest.mark.parametrize('start,end', [(1, 49_999_999), (1, 50_000_000), (1, 50_000_001),
                                       (50_000_000, 50_000_000), (50_000_001, 50_000_002), (10, 9)])
def test_bulk_ffs_tag_keeps_absolute_deadline(monkeypatch, start, end):
  stream = bench.bulk_ffs(-1, -1)
  until = stream.frame_until = 50_000_000
  now = start
  calls = []

  def tag(*args):
    nonlocal now
    calls.append('tag')
    now = end
    return b''

  monkeypatch.setattr(bench, 'time', SimpleNamespace(perf_counter_ns=lambda: now))
  monkeypatch.setattr(bench, 'usb_tag', tag)
  stream.send = lambda *args, **kwargs: calls.append('send')
  valid = start <= end < until
  with nullcontext() if valid else pytest.raises(ValueError, match='Bulk deadline'):
    stream.send_tagged(b'', 2, 498, b'', .05)
  assert calls == ['tag'] * (start < until) + ['send'] * valid


@pytest.mark.parametrize('edge', ['tag_write', 'write_write', 'write_read', 'read_read'])
@pytest.mark.parametrize('delta', [-1, 0, 1])
def test_bulk_ffs_checks_time_between_fragments(monkeypatch, edge, delta):
  # A second fragment can finish on time even though it began before
  # the previous one completed. It must not touch either descriptor.
  stream = bench.bulk_ffs(1, 2)
  stream.frame_until = 50_000_000
  now, calls = 10, []
  buf = memoryview(bytearray(16))

  def io(fd, bufs):
    nonlocal now
    calls.append(fd)
    now = 30 if len(calls) == 1 else 40
    return bufs[0].nbytes

  monkeypatch.setattr(bench, 'time', SimpleNamespace(perf_counter_ns=lambda: now))
  monkeypatch.setattr(bench, 'os', SimpleNamespace(readv=io, writev=io))
  def step(stage):
    if stage == 'tag':
      stream.send = lambda *args, **kw: None
      stream.send_tagged(bytes(32), wire.Msg.INFER_REQ, 498, buf, .05)
    elif stage == 'read':
      stream._read_into(buf, .05)
    else:
      stream._write([buf])

  previous, following = edge.split('_')
  step(previous)
  before = len(calls)
  now += delta
  with pytest.raises(ValueError, match='Bulk deadline') if delta < 0 else nullcontext():
    step(following)
  assert len(calls) == before + int(delta >= 0)


def test_bulk_read_rejects_reversed_completion(monkeypatch):
  stream = bench.bulk_ffs(1, 2)
  stream.frame_until = 50_000_000
  now = [42]
  def read(fd, bufs):
    now[0] -= 1
    return bufs[0].nbytes
  monkeypatch.setattr(bench, 'time', SimpleNamespace(perf_counter_ns=lambda: now[0]))
  monkeypatch.setattr(bench, 'os', SimpleNamespace(readv=read))
  with pytest.raises(ValueError, match='Bulk deadline'):
    stream._read_into(memoryview(bytearray(16)), .05)


@pytest.mark.parametrize('stage', ['zero_copy', 'bulk_read', 'second_read', 'reply'])
@pytest.mark.parametrize('offset', [-12_500_000, -1, 0, 1])
def test_host_rechecks_absolute_budget_before_libusb(monkeypatch, agnos_host, stage, offset):
  ids = (0x04d8, 0x1234)
  calls = simulate_bulk_claim(monkeypatch, agnos_host, ids)
  usb = sys.modules['usb1']
  usb.USBErrorTimeout, usb.USBError = TimeoutError, OSError
  usb.create_binary_buffer = lambda buf: (buf, None)
  clock = [0]
  until = bench.OUTAGE_MS * 1_000_000
  monkeypatch.setattr(bench, 'time', SimpleNamespace(perf_counter_ns=lambda: clock[0]))
  monkeypatch.setattr('openpilot.tools.jetson.transport.base.time', SimpleNamespace(monotonic=lambda: clock[0]*1e-9))
  key, kind, packet = bytes(32), wire.Msg.INFER_REQ, bytes(16319)
  body = bench.usb_tag(key+b'ffs-test', kind, 1, packet) + packet
  pending = bytearray(wire.pack_header(kind, 1, len(body)) + body + b'\x00')
  assert len(pending) == wire.GADGET_TX_ALIGN
  transfers = []

  def read(ep, n, timeout):
    assert ep == 0x86
    transfers.append(('read', timeout))
    data = pending[:n]
    del pending[:n]
    return data

  def transfer(ep, dest, n, timeout):
    data = read(ep, n, timeout)
    dest[:len(data)] = data
    return len(data)

  def write(ep, data, timeout):
    assert ep == 7
    transfers.append(('write', timeout))
    return len(data)

  with bench.bulk_host(ids) as stream:
    stream.handle.bulkRead, stream.handle._bulkTransfer, stream.handle.bulkWrite = read, transfer, write
    stream._zero_copy_reads = stage != 'bulk_read'
    operation = {'reply': 'send', 'second_read': '_read_into'}.get(stage, 'recv')
    original = getattr(stream, operation)

    def delayed(*args, **kwargs):
      # Pause when the message or its second read already has a relative timeout.
      if stage != 'second_read' or transfers:
        clock[0] = until + offset
      return original(*args, **kwargs)

    monkeypatch.setattr(stream, operation, delayed)
    control = SimpleNamespace(send=lambda *a, **kw: None)
    with nullcontext() if offset < 0 else pytest.raises(ValueError, match='Bulk deadline'):
      bench.bulk_hello_host(control, key, stream)
    early = {'reply': 2, 'second_read': 1}.get(stage, 0)
    expected = [('read', bench.OUTAGE_MS)]*early
    if offset < 0:
      timeout = 12 if offset == -12_500_000 else 1
      expected += [('read', timeout)]*(2-early) + [('write', timeout)]
    assert transfers == expected
  assert calls == [('claim', 3), ('release', 3), 'close']


@pytest.mark.parametrize('stage', ['zero_copy', 'bulk_read', 'reply'])
@pytest.mark.parametrize('fault', ['none', 'between', 'reversed', 'expired'])
def test_host_checks_each_libusb_completion(monkeypatch, agnos_host, stage, fault):
  ids = (0x04d8, 0x1234)
  claims = simulate_bulk_claim(monkeypatch, agnos_host, ids)
  usb = sys.modules['usb1']
  usb.USBErrorTimeout, usb.USBError = TimeoutError, OSError
  usb.create_binary_buffer = lambda buf: (buf, None)
  clock, calls = [10], []
  monkeypatch.setattr(bench, 'time', SimpleNamespace(perf_counter_ns=lambda: clock[0]))

  def transfer(*args, **kwargs):
    calls.append(clock[0])
    clock[0] = 20 if len(calls) == 1 else {'reversed': 19, 'expired': 30}.get(fault, 29)
    return bytes(1) if stage == 'bulk_read' else 1

  with bench.bulk_host(ids) as stream:
    stream.frame_until = 30
    stream.handle.bulkRead = stream.handle._bulkTransfer = stream.handle.bulkWrite = transfer
    stream._zero_copy_reads = stage == 'zero_copy'
    block = memoryview(bytearray(1024))

    def fragment():
      return stream._write([block]) if stage == 'reply' else stream._read_into(block, .01)

    assert fragment() == 1
    if fault == 'between':
      clock[0] -= 1
    with nullcontext() if fault == 'none' else pytest.raises(ValueError, match='Bulk deadline'):
      assert fragment() == 1
    assert calls == ([10] if fault == 'between' else [10, 20])
  assert claims == [('claim', 3), ('release', 3), 'close']


def test_short_write_fails_closed(monkeypatch):
  stream = bench.bulk_ffs(1, 2)
  def short_write(fd, bufs):
    assert fd == 2 and sum(v.nbytes for v in bufs) == 409600
    return 1024
  monkeypatch.setattr(bench.os, 'writev', short_write)
  with pytest.raises(ValueError, match='Short'):
    bench.usb_send(stream, bytes(32), wire.Msg.INFER_REQ, 1, bytes(bench.RAW_SIZE))


@pytest.mark.parametrize('fault', ['late', 'stale', 'tag', 'disconnect', 'blocked'])
def test_unusable_bulk_session_never_retries(monkeypatch, fault):
  calls, release, closed = [], threading.Event(), threading.Event()
  key = bytes(32)
  class Endpoint:
    def send(self, kind, seq, parts, **kwargs):
      calls.append(seq)
      if fault == 'disconnect':
        raise OSError('disconnected')
      if fault == 'late':
        monkeypatch.setattr(bench, 'time', SimpleNamespace(perf_counter_ns=lambda: limit+1))
      if fault == 'blocked':
        release.wait(1)
    def recv(self, **kwargs):
      seq = 2 if fault == 'stale' else 1
      kind = wire.Msg.INFER_RESP
      payload = b'ok'
      tag = bench.usb_tag(key, kind, seq, b'bad' if fault == 'tag' else payload)
      return SimpleNamespace(msg_type=kind, seq=seq, flags=0, payload=memoryview(tag+payload))
  @contextmanager
  def opener(ids):
    try:
      yield Endpoint()
    finally:
      closed.set()
  try:
    with pytest.raises((TimeoutError, RuntimeError, ValueError)), bench.bulk_io((1, 1), key, opener) as exchange:
      limit = time.perf_counter_ns()+(80_000_000 if fault == 'blocked' else 500_000_000)
      exchange(1, b'packet', limit)
  finally:
    release.set()
  assert closed.wait(1) and calls == [1]


@pytest.mark.parametrize('extra', [0, 1, 'full'])
def test_bulk_single_request_rejects_read_ahead(monkeypatch, extra):
  # One outstanding request. The same read must not start another response.
  key, kind = bytes(32), wire.Msg.INFER_RESP
  def response(seq):
    body = bench.usb_tag(key, kind, seq, b'ok') + b'ok'
    return wire.pack_header(kind, seq, len(body)) + body
  incoming = response(1) + response(2)[:None if extra == 'full' else extra]

  @contextmanager
  def opener(ids):
    yield bench.bulk_ffs(-1, -1)

  def read(fd, bufs):
    bufs[0][:len(incoming)] = incoming
    return len(incoming)

  monkeypatch.setattr(bench.os, 'readv', read)
  monkeypatch.setattr(bench.os, 'writev', lambda fd, bufs: sum(b.nbytes for b in bufs))
  with pytest.raises(RuntimeError, match='Unexpected bulk read-ahead') if extra else nullcontext():
    with bench.bulk_io((1, 1), key, opener) as exchange:
      assert exchange(1, b'request', time.perf_counter_ns()+250_000_000) == b'ok'


@pytest.mark.parametrize('fault', ['slot', 'first', 'duplicate', 'digest', 'mode', 'mixed', 'peak', 'stage', 'dispatch',
                                   'partial', 'wake', 'verify', 'overlap', 'auth', 'send_sum',
                                   'local_service_first', 'local_service_worst', 'local_service_verify_peak', 'local_service_post_write_peak',
                                   'tag_service_first', 'tag_service_worst', 'tag_service_verify_peak', 'tag_service_post_write_peak',
                                   'io_first', 'io_worst', 'io_verify_peak', 'io_post_write_peak',
                                   'io_short_write', 'io_short_read', 'io_missing', 'io_short_tag',
                                   'peak_missing', 'peak_verify', 'peak_post_write', 'peak_duplicate', 'peak_frame',
                                   'first_cutoff', 'steady_cutoff', 'first_exact', 'steady_exact', 'early_end', 'late_end', 'last_mismatch', 'service_peak',
                                   'late_last', 'late_last_mismatch', 'late_service_exact', 'late_service_over',
                                   'late_service_missing', 'late_service_spurious', 'service_exceeds_total',
                                   'late_last_high', 'late_last_low', 'late_last_repeat', 'late_last_omitted',
                                   'late_last_counted', 'late_last_extra_service', 'late_last_few_service',
                                   'late_last_service_max', 'late_last_unseen_max',
                                   'unseen_2_1', 'unseen_2_0', 'unseen_3_1', 'unseen_3_0', 'unseen_4_1', 'unseen_4_0'])
def test_bulk_evidence_cannot_mask_misses(fault):
  def event(i):
    return dict(frame=i, wake_ns=100, guard_ns=100, pack_ns=100, exchange_ns=9_999_700, service_ns=1_000_000, total_ns=10_000_000,
                wait_entry_late_ns=20, final_wake_late_ns=80, dispatch_ns=200, write_ns=500_000, read_ns=9_499_000, finish_ns=500,
                post_write_ns=1000, verify_ns=300, finish_cpu_ns=100)
  sha = 'a'*64
  control = dict(image_sha256=sha, output_sha256=sha)
  path = dict(control, bulk=dict(interface=3, frames=9001), service_ms=[1.0]*3)
  data = dict(transport='ffs_bulk', frames=9001, first_ms=10., first_missed=False,
              trace=dict(first=event(0), worst=event(10), verify_peak=event(11), post_write_peak=event(12)),
              misses=0, skipped=0, service_over_50ms=0, steady_elapsed_s=450.01, steady_slot_hz=20,
              worst_ms=dict(total=10.), image_sha256=sha, received_sha256=sha)
  data['bulk_hello'] = dict(interface=3, elapsed_ns=100, request_wire_bytes=16384)
  bench.verify_bulk(path, data, control, 9000)
  assert path['first_deadline_met'] and path['steady_deadlines_met']
  if fault.startswith('unseen_'):
    # An unretained service maximum consumes its own skipped slots.
    # Another omitted miss must still be charged at least one.
    _, slots, other = fault.split('_')
    slots, other = int(slots), int(other)
    peak = slots * 50_000_000
    worst = peak + 2_000_000
    data['trace']['worst'].update(total_ns=worst, exchange_ns=worst-300, read_ns=worst-501_000)
    data['worst_ms']['total'] = worst * 1e-6
    skipped = slots + slots - 1 + other
    data.update(misses=2+other, skipped=skipped, service_over_50ms=1,
                steady_elapsed_s=(9000+skipped)*.05+.01, steady_slot_hz=round(180000/(9000+skipped), 4))
    path['service_ms'][2] = peak * 1e-6
    bench.verify_bulk(path, data, control, 9000)
    path['service_ms'][2] = (peak + 1) * 1e-6
    with pytest.raises(ValueError, match='bulk'):
      bench.verify_bulk(path, data, control, 9000)
    data.update(skipped=skipped+1, steady_elapsed_s=(9001+skipped)*.05+.01,
                steady_slot_hz=round(180000/(9001+skipped), 4))
    bench.verify_bulk(path, data, control, 9000)
    return
  if fault in ('first_exact', 'steady_exact'):
    first = fault == 'first_exact'
    data['trace']['first' if first else 'worst'].update(total_ns=50_000_000, exchange_ns=49_999_700, read_ns=49_499_000)
    if first:
      data['first_ms'] = 50.
    else:
      data['worst_ms']['total'] = 50.
    bench.verify_bulk(path, data, control, 9000)
    assert path['first_deadline_met'] is (not first) and path['steady_deadlines_met'] is first
    return
  if fault in ('first_cutoff', 'steady_cutoff'):
    # The exchange must finish strictly before the same cutoff enforced
    # by the worker. Only the final nanosecond changes between the cases.
    first = fault == 'first_cutoff'
    event_row = data['trace']['first' if first else 'worst']
    cutoff = bench.OUTAGE_MS * 1_000_000
    for total in (cutoff - 1, cutoff):
      event_row.update(total_ns=total, exchange_ns=total-300, read_ns=total-501_000)
      if first:
        data.update(first_ms=total*1e-6, first_missed=True)
      else:
        data.update(misses=1, skipped=4, steady_elapsed_s=450.21, steady_slot_hz=round(180000/9004, 4))
        data['worst_ms']['total'] = total*1e-6
      if total < cutoff:
        bench.verify_bulk(path, data, control, 9000)
  if fault == 'early_end':
    data['steady_elapsed_s'] = 450.
  if fault == 'late_end':
    data['steady_elapsed_s'] = 450.010000001
  if fault == 'last_mismatch':
    data['trace']['worst']['frame'] = 9000
    data['steady_elapsed_s'] = 450.009999999
  if fault.startswith(('local_service_', 'tag_service_')):
    # Dispatch, request tagging and post-receipt checks cannot overlap
    # Jetson processing. The write syscall itself can overlap it.
    rec = data['trace'][fault.split('_service_')[1]]
    if fault.startswith('tag_service_'):
      rec.update(auth_ns=200_000, writev_ns=300_000)
    rec['service_ns'] = rec['write_ns'] + rec['read_ns'] - rec.get('auth_ns', 0)
    if rec['frame']:
      path['service_ms'][2] = rec['service_ns'] * 1e-6
    bench.verify_bulk(path, data, control, 9000)
    rec['service_ns'] += 1
    if rec['frame']:
      path['service_ms'][2] = rec['service_ns'] * 1e-6
  if fault.startswith('io_'):
    for rec in data['trace'].values():
      rec.update(auth_ns=100_000, writev_ns=200_000, pre_write_ns=200_000, after_read_ns=100_000)
    rec = data['trace'].get(fault[3:], data['trace']['worst'])
    if fault == 'io_short_write':
      rec['pre_write_ns'] = 300_001
    elif fault == 'io_short_tag':
      rec['pre_write_ns'] = 99_999
    elif fault == 'io_short_read':
      rec['after_read_ns'] = rec['read_ns'] - rec['post_write_ns'] + 1
    elif fault == 'io_missing':
      del rec['after_read_ns']
    else:
      rec['service_ns'] = rec['write_ns'] + rec['read_ns'] - rec['pre_write_ns'] - rec['after_read_ns']
      if rec['frame']:
        path['service_ms'][2] = rec['service_ns'] * 1e-6
      bench.verify_bulk(path, data, control, 9000)
      rec['service_ns'] += 1
      if rec['frame']:
        path['service_ms'][2] = rec['service_ns'] * 1e-6
  if fault == 'service_exceeds_total':
    path['service_ms'][2] = 10.000001
  if fault == 'service_peak':
    data['trace']['post_write_peak']['service_ns'] += 1
  if fault.startswith(('late_last', 'late_service_')):
    # A final 100 ms frame skips exactly one slot and ends at the next boundary.
    data['trace']['worst'].update(frame=9000, total_ns=100_000_000, exchange_ns=99_999_700, read_ns=99_499_000)
    data.update(misses=1, skipped=1, steady_elapsed_s=450.1, steady_slot_hz=round(180000/9001, 4))
    data['worst_ms']['total'] = 100.
    if fault == 'late_last_high':
      # An exact 100 ms frame cannot skip two whole slots.
      data.update(skipped=2, steady_elapsed_s=450.15, steady_slot_hz=round(180000/9002, 4))
    if fault == 'late_last_low':
      # 100 ms + 1 ns requires two skips, even with a matching 1 ns tail.
      data['trace']['worst'].update(total_ns=100_000_001, exchange_ns=99_999_701, read_ns=99_499_001)
      data['worst_ms']['total'] = 100_000_001 * 1e-6
      data['steady_elapsed_s'] = 450.050000001
    if fault == 'late_last_repeat':
      data['trace']['verify_peak'] = data['trace']['post_write_peak'] = data['trace']['worst'].copy()
    if fault in ('late_last_counted', 'late_last_omitted', 'late_last_few_service'):
      data['trace']['verify_peak'].update(total_ns=70_000_000, exchange_ns=69_999_700, read_ns=69_499_000)
    if fault in ('late_last_counted', 'late_last_few_service'):
      data.update(misses=2, skipped=2, steady_elapsed_s=450.15, steady_slot_hz=round(180000/9002, 4))
    if fault in ('late_last_extra_service', 'late_last_few_service'):
      path['service_ms'][2] = 55.
      data['service_over_50ms'] = 1
      if fault == 'late_last_few_service':
        for key in ('worst', 'verify_peak'):
          data['trace'][key]['service_ns'] = 55_000_000
    if fault in ('late_last_service_max', 'late_last_unseen_max'):
      data['trace']['worst']['service_ns'] = 55_000_000
      path['service_ms'][2] = 55.000001
      data['service_over_50ms'] = 1
      if fault == 'late_last_unseen_max':
        data.update(misses=2, skipped=2, service_over_50ms=2, steady_elapsed_s=450.15, steady_slot_hz=round(180000/9002, 4))
    if fault.startswith('late_service_'):
      over = fault in ('late_service_over', 'late_service_missing')
      data['trace']['worst']['service_ns'] = 50_000_000 + int(over)
      path['service_ms'][2] = 50.000001 if over else 50.
      data['service_over_50ms'] = int(fault in ('late_service_over', 'late_service_spurious'))
    if fault in ('late_last', 'late_service_exact', 'late_service_over', 'late_last_repeat', 'late_last_counted', 'late_last_unseen_max'):
      bench.verify_bulk(path, data, control, 9000)
      assert not path['steady_deadlines_met']
      return
    if fault == 'late_last_mismatch':
      data['steady_elapsed_s'] -= 1e-9
  if fault == 'peak_missing':
    del data['trace']['verify_peak']
  if fault == 'peak_verify':
    data['trace']['verify_peak']['verify_ns'] -= 1
  if fault == 'peak_post_write':
    data['trace']['post_write_peak']['post_write_ns'] -= 1
  if fault == 'peak_duplicate':
    data['trace']['verify_peak'].update(frame=10, verify_ns=400)
  if fault == 'peak_frame':
    data['trace']['post_write_peak']['frame'] = 9001
  if fault == 'slot':
    data['skipped'] = 1
  if fault == 'first':
    data['first_missed'] = True
  if fault == 'duplicate':
    path['bulk']['frames'] += 1
  if fault == 'digest':
    data['received_sha256'] = 'b'*64
  if fault == 'mode':
    data['transport'] = 'ncm_tcp'
  if fault == 'mixed':
    data['response_pair'] = {}
  if fault == 'peak':
    data['worst_ms']['total'] = 51.
  if fault == 'auth':
    data['trace']['worst'].update(auth_ns=100)
  if fault == 'send_sum':
    data['trace']['first'].update(auth_ns=200_001, writev_ns=300_000)
  if fault == 'overlap':
    data['trace']['first']['post_write_ns'] = 9_499_001
  if fault == 'verify':
    data['trace']['worst'].update(verify_ns=501, finish_cpu_ns=100)
  if fault == 'dispatch':
    data['trace']['first']['dispatch_ns'] += 1
  if fault == 'partial':
    del data['trace']['first']['read_ns']
  if fault == 'wake':
    data['trace']['worst']['final_wake_late_ns'] = 100
  if fault == 'stage':
    data['trace']['worst']['wake_ns'] = 200
  with pytest.raises(ValueError):
    bench.verify_bulk(path, data, control, 9000)


class HostStream(UsbBulkTransport):
  wire_protocol = wire

  def _read_into(self, dest, timeout):
    self.handle.settimeout(timeout)
    return self.handle.recv_into(dest)

  def _write(self, bufs):
    return self.handle.sendmsg(bufs)


class Control(StreamTransport):
  wire_protocol = wire

  def __init__(self, sock):
    super().__init__()
    self.sock = sock

  def _read_into(self, dest, timeout):
    self.sock.settimeout(timeout)
    return self.sock.recv_into(dest)

  def _write(self, bufs):
    return self.sock.sendmsg(bufs)

  def close(self):
    self.sock.close()


@pytest.fixture(scope='module')
def bulk_worker_source():
  # Only share the immutable source. Each replay still gets a fresh worker and endpoints.
  with pytest.MonkeyPatch.context() as patch:
    for flag in ('HOME_HUD', 'JETLINK_RENDERER'):
      patch.setattr(bench, flag, True)
    patch.setattr(bench, 'SOAK_FRAMES', 9000)
    patch.setattr(bench, 'HOME_BULK', (0x1209, 1))
    source = bench.bundle_source(bench.native_usb_source(tuned=True, stem=True, policy_gpu=True, front_gpu=True,
                                                         bundle=True, middle=True, fused=True, soak=True, panel=True))
  assert len(shlex.quote(source).encode()) < 130000
  return source


@pytest.mark.parametrize('fault', ['missing', 'aborted', 'release', 'repeat'])
def test_bulk_replay_requires_clean_seed_release(monkeypatch, agnos_host, fault):
  ids = (0x04d8, 0x1234)
  progress = {}
  monkeypatch.setattr(bench, 'HOME_BULK', ids)
  def change(stage):
    if stage == 'release' and fault == 'release':
      raise OSError('release failed')
  calls = simulate_bulk_claim(monkeypatch, agnos_host, ids, change=change)
  if fault != 'missing':
    error = nullcontext() if fault == 'repeat' else pytest.raises(OSError)
    with error, bench.bulk_ready(progress):
      if fault == 'aborted':
        raise OSError('challenge aborted')
  assert ('bulk_mapping' in progress) is (fault == 'repeat')
  with pytest.raises(RuntimeError, match='Missing or repeated bulk challenge'), bench.bulk_ready(progress, replay=fault != 'repeat'):
    pytest.fail('unexpected claim')
  assert calls == ([] if fault == 'missing' else [('claim', 3), ('release', 3), 'close'])


@pytest.mark.parametrize('fault', ['none', 'route', 'index', 'address', 'port', 'ai', 'notify', 'swap_in', 'swap_out'])
def test_shipped_bulk_reopens_only_the_challenged_composite(monkeypatch, agnos_host, bulk_worker_source, fault):
  # The host releases AI for the lengthy CPU reference. Each claim can
  # look valid on its own even if the two claims belong to different paths.
  ids = (0x04d8, 0x1234)
  net, ai = agnos_host
  calls = simulate_bulk_claim(monkeypatch, agnos_host, ids)
  worker, progress = {}, {}
  exec(bulk_worker_source, worker)
  worker.update(HOME_BULK=ids, usb_interface=bench.usb_interface, bulk_target=bench.bulk_target)
  with worker['bulk_ready'](progress) as stream:
    assert stream.interface == 3
  expected = [('claim', 3), ('release', 3), 'close']
  assert calls == expected
  if fault == 'route':
    worker['usb_interface'] = lambda: 'other'
  elif fault == 'index':
    monkeypatch.setattr(socket, 'if_nametoindex', lambda _: 8)
  elif fault in ('address', 'port'):
    files(net.parent, **{'devnum' if fault == 'address' else 'busnum': 5})
  elif fault == 'ai':
    files((ai / 'ep_07').rename(ai / 'ep_08'), bEndpointAddress='08')
  elif fault == 'notify':
    files((net / 'ep_81').rename(net / 'ep_83'), bEndpointAddress='83')
  elif fault in ('swap_in', 'swap_out'):
    data, adb = (net.with_name(f'1-4:1.{i}') for i in (1, 2))
    a, b = ('ep_82', 'ep_87') if fault == 'swap_in' else ('ep_06', 'ep_02')
    (data / a).rename(adb / a)
    (adb / b).rename(data / b)
  if fault != 'none':
    # Reject before even entering libusb, including a different valid AI map.
    monkeypatch.setattr(sys.modules['usb1'], 'USBContext', lambda: pytest.fail('opened a changed composite'))
  error = nullcontext() if fault == 'none' else pytest.raises(RuntimeError, match='changed since bulk challenge')
  with error, worker['bulk_ready'](progress, replay=True) as stream:
    assert stream.interface == 3
  # Restoring the original descriptors must not rearm a spent challenge.
  worker.update(usb_interface=bench.usb_interface, bulk_target=lambda *a, **kw: agnos_mapping())
  monkeypatch.setattr(socket, 'if_nametoindex', lambda _: 7)
  with pytest.raises(RuntimeError, match='Missing or repeated bulk challenge'), worker['bulk_ready'](progress, replay=True):
    pytest.fail('reused bulk challenge')
  assert calls == (expected*2 if fault == 'none' else expected)


@pytest.mark.parametrize('start,tagged,guarded,sent,actions', [
  (1, 2, 3, 4, 'tag panel send'), (99, 99, 99, 99, 'tag panel send'),
  (100, 100, 100, 100, ''), (101, 101, 101, 101, ''),
  (1, 100, 100, 100, 'tag'), (2, 1, 3, 4, 'tag'),
  (1, 2, 100, 100, 'tag panel'), (1, 3, 2, 4, 'tag panel'),
  (1, 2, 3, 100, 'tag panel send'), (1, 2, 4, 3, 'tag panel send'),
])
def test_bulk_host_reply_checks_each_boundary(bulk_worker_source, start, tagged, guarded, sent, actions):
  worker = {}
  exec(bulk_worker_source, worker)
  now = start
  calls = []

  def tag(*args):
    nonlocal now
    calls.append('tag')
    now = tagged
    return b'tag'

  def panel_check():
    nonlocal now
    calls.append('panel')
    now = guarded

  def send(kind, seq, parts, timeout):
    nonlocal now
    calls.append('send')
    assert kind == wire.Msg.INFER_RESP and seq == 498 and parts == (b'tag', b'result')
    assert timeout == (100 - guarded) * 1e-9
    now = sent

  worker.update(usb_tag=tag, time=SimpleNamespace(perf_counter_ns=lambda: now))
  with nullcontext() if start <= tagged <= guarded <= sent < 100 else pytest.raises(ValueError, match='Bulk deadline'):
    worker['bulk_reply'](SimpleNamespace(send=send), bytes(32), 498, b'result', 100, SimpleNamespace(check=panel_check))
  assert calls == actions.split()


@pytest.mark.parametrize('stage', ['warm', 'prepare'])
@pytest.mark.parametrize('fault', ['expired', 'reversed', 'lost_panel'])
def test_bulk_warm_reset_and_launch_guard(bulk_worker_source, stage, fault):
  worker = {}
  exec(bulk_worker_source, worker)
  now, stopped, actions = 0, False, []

  def interrupt(at):
    nonlocal now, stopped
    if stage == at:
      if fault == 'lost_panel':
        stopped = True
      else:
        now = bench.OUTAGE_MS * 1_000_000 if fault == 'expired' else 1

  def check():
    if stopped:
      raise ValueError('HUD stopped')

  class Warm(bytes):
    def __eq__(self, expected):
      matches = super().__eq__(expected)
      interrupt('warm')
      return matches

  class Spec:
    @property
    def warped_shape(self):
      interrupt('prepare')
      return (2, 6, 128, 256)

  def receive(*args, **kwargs):
    nonlocal now
    now = 2
    return Warm(bytes(bench.IMAGE_SIZE) + bench.bridge_state(np.zeros(524, np.float32)))

  def infer(*args):
    actions.append('infer')
    pytest.fail('launched inference after losing the warm-up guard')

  infer.reset = lambda: actions.append('reset')
  worker.update(time=SimpleNamespace(perf_counter_ns=lambda: now), PANEL_WARMUPS=1, usb_count=lambda _: 1,
                usb_receive=receive, usb_send=lambda *a, **kw: None, HudWindow=object)
  records = {}
  with pytest.raises(ValueError, match='deadline|HUD stopped'):
    worker['bulk_serve'](SimpleNamespace(links=[None]), bytes(32), Spec(), infer, [None]*2, [None]*2, None, None, [],
                         SimpleNamespace(check=check), ExitStack(), records, SimpleNamespace())
  assert actions == ([] if stage == 'warm' else ['reset'])
  assert not records


@pytest.mark.parametrize('fault', ['ok', 'expired_rx', 'lost_panel', 'expired_tag', 'lost_tag', 'expired_receipt', 'late_receipt', 'lost_receipt',
                                   'lost_handoff', 'expired_handoff', 'reversed_handoff', 'near_handoff',
                                   'expired_reset', 'reversed_reset', 'near_reset'])
def test_bulk_host_shared_budget_and_hud_guard(bulk_worker_source, fault):
  worker = {}
  exec(bulk_worker_source, worker)
  now, launched, sent = [0], [], []
  stop = False
  budget = bench.OUTAGE_MS * 1_000_000
  key = bytes(32)
  image = bytes(bench.IMAGE_SIZE)
  expected = [np.zeros(2576, np.float16) for _ in range(2)]

  def receive(stream, secret, kind, seq, limit, *, timeout):
    nonlocal stop
    assert stream.frame_until == now[0] + budget
    now[0] += 1
    if seq == 4:
      if fault == 'expired_receipt':
        now[0] += budget
      return hashlib.sha256(bytes(5152*2)).digest()
    if seq == 2:
      if fault == 'expired_rx':
        now[0] += budget
      stop = fault == 'lost_panel'
    controls = np.zeros(524, np.float32) if seq == 1 else bench.usb_controls(seq-2, np.zeros(512, np.float32))
    return image+bench.bridge_state(controls)

  def check():
    if stop:
      raise ValueError('HUD stopped')

  def infer(image, controls):
    launched.append(True)
    now[0] += 1
    return expected[0]

  def tag(secret, kind, seq, payload):
    nonlocal stop
    if kind == wire.Msg.INFER_RESP:
      if fault == 'expired_tag' and seq == 2:
        now[0] += budget
      if (fault == 'lost_tag' and seq == 2) or (fault == 'lost_receipt' and seq == 4):
        stop = True
    return bench.usb_tag(secret, kind, seq, payload)

  def send(kind, seq, parts, timeout):
    nonlocal stop
    sent.append(seq)
    if fault == 'lost_handoff' and seq == 1:
      stop = True
    if fault == 'late_receipt' and seq == 4:
      now[0] += budget

  reply = worker['bulk_reply']
  resets = []

  def interrupt(step):
    if fault == 'expired_' + step:
      now[0] = budget
    elif fault == 'near_' + step:
      now[0] = budget - 1
    elif fault == 'reversed_' + step:
      now[0] -= 1

  def respond(*args):
    completed = reply(*args)
    if sent == [1]:
      interrupt('handoff')
    return completed

  def reset(*args):
    resets.append(len(sent))
    interrupt('reset')

  infer.reset = lambda: None
  panel = SimpleNamespace(check=check, summary=dict)
  spec = SimpleNamespace(warped_shape=(2, 6, 128, 256), output_slices={'hidden_state': slice(1064, 1576)})
  records = {}
  clock = SimpleNamespace(perf_counter_ns=lambda: now[0], monotonic_ns=lambda: now[0])
  worker.update(time=clock, PANEL_WARMUPS=1, usb_count=lambda _: 1, usb_receive=receive, usb_tag=tag,
                bulk_reply=respond, reset_warm_session=reset, observe_cpu=lambda run, _: run,
                HudWindow=lambda: SimpleNamespace(observe=lambda: None, result=dict))
  control = SimpleNamespace(links=[SimpleNamespace(send=lambda *a, **k: None)])
  def run():
    worker['bulk_serve'](control, key, spec, infer, [image]*2, expected, None, None, [], panel, ExitStack(), records,
                         SimpleNamespace(send=send, interface=3))
  if fault in ('ok', 'near_handoff', 'near_reset'):
    run()
    assert 'native_tuned' in records and sent == [1, 2, 3, 4] and resets == [1]
  else:
    with pytest.raises(ValueError, match='deadline|HUD stopped'):
      run()
    assert not records
    if fault.endswith(('_handoff', '_reset')):
      assert len(launched) == 1 and sent == [1]
      assert resets == ([1] if fault.endswith('_reset') else [])
    elif fault.endswith('_receipt'):
      assert len(launched) == 3 and sent == ([1, 2, 3, 4] if fault == 'late_receipt' else [1, 2, 3])
    else:
      assert len(launched) == (2 if fault.endswith('_tag') else 1) and sent == [1]


@pytest.mark.parametrize('changed', [1, 5, 10])
@pytest.mark.parametrize('word', [0, 1575, 2575])
def test_bulk_host_reset_output_drift(bulk_worker_source, changed, word):
  worker = {}
  exec(bulk_worker_source, worker)
  warm = bytes(bench.IMAGE_SIZE) + bench.bridge_state(np.zeros(524, np.float32))
  sent, records = [], {}
  resets = 0

  def reset():
    nonlocal resets
    resets += 1

  def infer(image, controls):
    values = np.zeros(2576, np.float16)
    if resets == changed:
      values.view(np.uint16)[word] ^= 0x8000  # -0 compares numerically equal to +0.
    return values

  infer.reset = reset
  worker.update(usb_count=lambda _: 1, usb_receive=lambda *a, **kw: warm, usb_send=lambda *a, **kw: None,
                HudWindow=object, reset_warm_session=lambda *a: pytest.fail('accepted inconsistent reset outputs'))
  stream = SimpleNamespace(send=lambda kind, seq, parts, timeout: sent.append(seq))
  spec = SimpleNamespace(warped_shape=(2, 6, 128, 256))
  with pytest.raises(ValueError, match='Bulk warm-up output drift'):
    worker['bulk_serve'](SimpleNamespace(links=[None]), bytes(32), spec, infer, [None]*2, [None]*2, None, None, [],
                         SimpleNamespace(check=lambda: None), ExitStack(), records, stream)
  assert not records and resets == max(2, changed)
  assert sent == list(range(1, resets))


def test_raw_tag_does_not_concatenate_full_payload():
  import hmac
  import struct
  class Payload(bytes):
    def __radd__(self, prefix):
      pytest.fail('second full image allocation')
  key = bytes(range(32))
  payload = Payload(bench.RAW_SIZE)
  expected = hmac.digest(key, struct.pack('<II', 2, 498)+bytes(payload), 'sha256')
  assert bench.usb_tag(key, 2, 498, payload) == expected


@pytest.mark.parametrize('delay_frame', [None, 0, 3, 'overlap', 'both'])
def test_shipped_bulk_reset_feedback_and_receipt(monkeypatch, planes, delay_frame, bulk_worker_source):
  for flag in ('HOME_HUD', 'JETLINK_RENDERER'):
    monkeypatch.setattr(bench, flag, True)
  monkeypatch.setattr(bench, 'HOME_BULK', (0x1209, 1))
  worker = {}
  exec(bulk_worker_source, worker)
  monkeypatch.setattr(bench, 'SOAK_FRAMES', 5)
  spec = SimpleNamespace(warped_shape=(2, 6, 128, 256), output_slices={'hidden_state': slice(1064, 1576)})
  expected = [np.full(2576, i+1, np.float16) for i in range(6)]
  reference = [bench.home_output_token(i, v.tobytes()) for i, v in enumerate(expected)]
  session = SimpleNamespace(durations=[[] for _ in range(4)], front_cpu=[])
  gpu = SimpleNamespace(times=[], middle=SimpleNamespace(frames=0), policy=SimpleNamespace(times=[]), bundle=SimpleNamespace(times=[]))
  panel = SimpleNamespace(check=lambda: None, summary=dict)
  received, records, samples = [], {}, []
  class Run:
    def reset(self):
      self.i = 0

    def __call__(self, image, packed):
      for row in (*session.durations, session.front_cpu, gpu.times, gpu.policy.times, gpu.bundle.times):
        row.append(1)
      gpu.middle.frames += 1
      if len(received) < 10:
        assert not image.any() and not packed.any()
      else:
        assert image.tobytes() == photo_frame(planes, self.i).tobytes()
        assert np.all(packed[12:] == self.i)
      received.append(self.i)
      self.i += 1
      return np.full(2576, self.i, np.float16)

  with ExitStack() as sockets:
    x, y, c, d = [sockets.enter_context(s) for s in (*socket.socketpair(), *socket.socketpair())]
    @contextmanager
    def host(ids, *, expected):
      assert expected is None
      stream = HostStream(y, interface=4)
      stream.mapping = (ids, 'test', 7, (1, 4, 1, 4, 0x86, 7))
      yield stream
    @contextmanager
    def comma(ids):
      yield bench.bulk_ffs(x.fileno(), x.fileno())
    worker.update(bulk_host=host, SOAK_FRAMES=5, HudWindow=lambda: SimpleNamespace(observe=lambda: None, result=dict))
    monkeypatch.setattr(bench, 'bulk_io', lambda ids, key, start=bench.bulk_io: start(ids, key, comma))
    key = bytes(32)
    pool = sockets.enter_context(ThreadPoolExecutor(max_workers=1))
    stream = sockets.enter_context(worker['bulk_ready']({}))
    trial = pool.submit(worker['bulk_hello_host'], Control(d), key, stream)
    hello = bench.bulk_hello(Control(c), key, lambda: None)
    trial.result(timeout=2)
    assert bench.valid_bulk_hello({'bulk_hello': hello}, 4)
    task = pool.submit(worker['bulk_serve'], SimpleNamespace(links=[Control(d)]), key, spec, Run(), bench.HomeReplay(planes, 6), expected,
                       session, gpu, samples, panel, ExitStack(), records, stream)
    stages = []
    def capture(fn):
      def call(*args, **kwargs):
        stages.append((fn.__name__, threading.get_ident()))
        if fn.__name__ == 'home_output_token' and args[0] == (3 if delay_frame == 'both' else delay_frame):
          time.sleep(.055)
        return fn(*args, **kwargs)
      return call
    for fn in (bench.usb_send, bench.bridge_values, bench.home_output_token):
      monkeypatch.setattr(bench, fn.__name__, capture(fn))
    checks, triggers = [], []
    def guard():
      checks.append(threading.get_ident())
    def request_sample():
      triggers.append(len(checks))
      if delay_frame in ('overlap', 'both'):
        time.sleep(.055)
    guard.request_sample = request_sample
    data = bench.bulk_stream(Control(c), key, planes, guard, reference, {})
    assert len(checks) == 18 and triggers == [13]  # setup, 10 resets, frames 0 and 1
    for rec in data['trace'].values():
      assert 0 < rec['auth_ns']+rec['writev_ns'] <= rec['write_ns']
      assert rec['auth_ns'] <= rec['pre_write_ns'] <= rec['write_ns'] - rec['writev_ns']
      assert 0 <= rec['after_read_ns'] <= rec['read_ns'] - rec['post_write_ns']
      assert rec['service_ns'] <= rec['write_ns'] + rec['read_ns'] - rec['pre_write_ns'] - rec['after_read_ns']
    assert 0 < data['trace']['first']['post_write_ns'] <= data['trace']['first']['read_ns']
    assert {name for name, _ in stages} == {'usb_send', 'bridge_values', 'home_output_token'}
    owners = {tid for _, tid in stages}
    assert len(owners) == 1 and threading.get_ident() not in owners
    for stage, peak in (('total_ns', 'worst'), ('verify_ns', 'verify_peak'), ('post_write_ns', 'post_write_peak')):
      assert all(data['trace'][peak][stage] >= data['trace'][k][stage] for k in ('worst', 'verify_peak', 'post_write_peak'))
    if delay_frame in ('overlap', 'both'):
      required = 2 if delay_frame == 'both' else 1
      assert data['misses'] >= required and data['skipped'] >= required
      assert data['trace']['post_write_peak']['post_write_ns'] >= 55_000_000
    if delay_frame is not None and delay_frame != 'overlap':
      trace = data['trace']['first' if not delay_frame else 'verify_peak']
      assert trace['finish_ns'] >= trace['verify_ns'] >= 55_000_000 and trace['finish_cpu_ns'] >= 0
      if not delay_frame:
        assert data['first_missed']
      else:
        assert data['misses'] >= 1 and data['skipped'] >= 1
    assert len(task.result(timeout=2)) == len(samples) == 6
  row = records['native_tuned']
  bench.verify_warmup(data['warmup'], row['warmup_sha256'])
  assert row['image_sha256'] == data['image_sha256']
  assert row['output_sha256'] == data['received_sha256'] == hashlib.sha256(b''.join(v.tobytes() for v in expected)).hexdigest()
  assert received == [0]*10 + list(range(6)) and row['bulk'] == {'interface': 4, 'frames': 6}
  assert panel.frame == 5 and 0 < panel.start <= panel.end


@pytest.mark.parametrize('mode', ['ready', 'no_function', 'denied'])
def test_only_explicit_home_can_select_bulk(monkeypatch, mode):
  def probe():
    if mode == 'denied':
      raise PermissionError('denied')
    return (1, 2) if mode == 'ready' else None
  monkeypatch.setattr(bench, 'bulk_gadget', probe)
  monkeypatch.setattr(bench, 'run_cli', lambda args, parser: bench.HOME_BULK)
  args = ['level5.py', '--parked-no-research', '--disconnected-bench', '--prefer-home-bulk']
  monkeypatch.setattr(sys, 'argv', args)
  with pytest.raises(SystemExit):
    bench.main()
  args.append('--test-jetlink-home-hud')
  assert bench.main() == ((1, 2) if mode == 'ready' else None)
  assert bench.HOME_BULK is None


@pytest.mark.parametrize('partial', [0, 1, 29])
@pytest.mark.parametrize('cut', [35, 65])
def test_idle_prefix_survives_pause_after_one_read(monkeypatch, partial, cut):
  from openpilot.tools.jetson.transport import base
  monkeypatch.setattr(bench, 'HOME_HUD', True)
  tick = [1.]
  monkeypatch.setattr(base, 'time', SimpleNamespace(monotonic=lambda: tick[0]))
  key, kind, data = bytes(32), wire.Msg.INFER_RESP, b'\x04\x00\x00\x00'
  packet = wire.pack_header(kind, 1, 32+len(data), 0)+bench.usb_tag(key, kind, 1, data)+data
  with ExitStack() as stack:
    sender, receiver = [stack.enter_context(s) for s in socket.socketpair()]
    lane = bench.bench_tcp(receiver)
    if partial:
      lane.rx.writable()[:partial] = packet[:partial]
      lane.rx.committed(partial)
    sender.sendall(packet[partial:cut])
    lane.idle_probe = True
    original = lane._read_into
    def paused(dest, timeout):
      n = original(dest, timeout)
      tick[0] += .001
      return n
    monkeypatch.setattr(lane, '_read_into', paused)
    with pytest.raises(base.LinkTimeout):
      bench.usb_receive(lane, key, kind, 1, 4, timeout=.0008)
    assert lane.rx.available == cut and lane.direct_reads == 1 and not lane.wait_reads
    lane.idle_probe = False
    sender.sendall(packet[cut:])
    assert bench.usb_receive(lane, key, kind, 1, 4) == data and not lane.rx.available


def test_idle_read_stops_at_shortest_authenticated_packet(monkeypatch):
  monkeypatch.setattr(bench, 'HOME_HUD', True)
  with ExitStack() as stack:
    a, b = [bench.bench_tcp(stack.enter_context(s)) for s in socket.socketpair()]
    b.idle_probe = True
    key, kind = bytes(32), wire.Msg.INFER_RESP
    for seq in (1, 2):
      bench.usb_send(a, key, kind, seq, bytes([seq]))
    for seq in (1, 2):
      assert bench.usb_receive(b, key, kind, seq, 1) == bytes([seq])
      assert not b.rx.available and b.direct_reads == seq


@pytest.mark.parametrize(('resume_ms', 'sample_ms'), [(230, [120, 230]), (249, [120, 249]), (250, [120]), (251, [120])])
def test_unpaced_silence_never_collects_after_cutoff(monkeypatch, resume_ms, sample_ms):
  """Keep the wall-clock test as well. No second probe may extend a blacked-out request."""
  from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport
  from openpilot.tools.nexo_usb import probe
  now = [10_000_000_000]
  def expire(read, write, errors, timeout):
    now[0] += round(timeout*1e9)
    if now[0] == 10_230_000_000:
      now[0] = 10_000_000_000 + resume_ms*1_000_000
    return [], [], []
  monkeypatch.setattr(bench, 'time', SimpleNamespace(monotonic=lambda: now[0]/1e9, perf_counter_ns=lambda: now[0]))
  monkeypatch.setattr(bench, 'select', SimpleNamespace(select=expire))
  monkeypatch.setattr(bench, 'tcp_outage', lambda _: [dict(unacked=1)]*2)
  monkeypatch.setattr(probe, 'read', lambda _: None)
  with ExitStack() as scope:
    a, _, b, _, c, _ = [JetlinkNcmTcpTransport(scope.enter_context(s)) for _ in range(3) for s in socket.socketpair()]
    tx = bench.PairedUSB((a, b), 1, reserve=c, duplex=True, recovery=True)
    tx.three_way = tx.intake = True
    tx.REQUEST_SILENCE_MS = 36
    with pytest.raises(ValueError, match=r'frame 1 reply aborted .*limit 250 ms'):
      bench.bounded_exchange(tx, bytes(32), 2, b'input', now[0])
    assert tx.rescue_count == 1 and tx.next_frame == 2
    assert [item['elapsed_ms'] for item in tx.last_probe['stalls']] == sample_ms
    assert now[0] == 10_000_000_000 + max(250, resume_ms)*1_000_000


@pytest.mark.parametrize('change', ['none', 'carrier', 'index', 'new_listener', 'closed', 'loopback', 'no_table', 'ipv6',
                                    'cycled', 'missing_count', 'partial', 'added'])
def test_passive_management_samples(tmp_path, change):
  net, proc = tmp_path/'usb0', tmp_path/'proc'
  files(net, carrier=1, ifindex=11, carrier_changes=4)
  line = '0: 00000000:1B58 00000000:0000 0A 0:0 0:0 0 0 0 233'
  both = line+'\n'+line.replace('233', '234')
  files(proc, tcp=both if change == 'partial' else line)
  before = bench.home_ncm_snapshot(net, proc)
  assert before['port7000_listeners'] == ([233, 234] if change == 'partial' else [233])
  if change == 'cycled':
    files(net, carrier_changes=6)
  if change == 'missing_count':
    (net / 'carrier_changes').unlink()
  if change == 'partial':
    files(proc, tcp=both.replace('234', '235'))
  if change == 'added':
    files(proc, tcp=both)
  if change == 'carrier':
    files(net, carrier=0)
  if change == 'index':
    files(net, ifindex=12)
  if change == 'new_listener':
    files(proc, tcp=line.replace('233', '234'))
  if change == 'closed':
    files(proc, tcp=line.replace(' 0A ', ' 01 '))
  if change == 'loopback':
    files(proc, tcp=line.replace('00000000:', '0100007F:'))
  if change == 'no_table':
    proc = tmp_path/'none'
  if change == 'ipv6':
    files(proc, tcp='', tcp6=line.replace('00000000:', '0'*32+':'))
  keep = bench.home_preservation(before, bench.home_ncm_snapshot(net, proc))
  assert keep['same_usb0'] is (change not in ('carrier', 'index', 'cycled', 'missing_count'))
  assert keep['same_listener'] is (change in ('none', 'index', 'carrier', 'ipv6', 'cycled', 'missing_count'))


@pytest.mark.parametrize('table', ['tcp', 'tcp6'])
@pytest.mark.parametrize('fault', ['ok', 'missing', 'first', 'last'])
def test_management_rejects_incomplete_tables(tmp_path, table, fault):
  net, proc = tmp_path / 'usb0', tmp_path / 'proc'
  files(net, carrier=1, ifindex=11, carrier_changes=4)
  # The surviving table always reports exactly the original listener.
  line = '0: {}:1B58 00000000:0000 0A 0:0 0:0 0 0 0 233'
  files(proc, tcp=line.format('0'*8) if table == 'tcp6' else '', tcp6=line.format('0'*32) if table == 'tcp' else '')

  def sample(phase):
    if fault == phase:
      (proc / table).unlink()
      (proc / table).mkdir()  # unreadable as a file even as root
    elif fault == 'missing' and phase == 'last':
      (proc / table).unlink()
    result = bench.home_ncm_snapshot(net, proc)
    if fault == phase:
      (proc / table).rmdir()
      (proc / table).touch()
    return result

  keep = bench.home_preservation(sample('first'), sample('last'))
  assert keep['same_usb0']
  assert keep['same_listener'] is (fault == 'ok')


@pytest.mark.parametrize('samples, gap, elapsed, valid', [
  (151, 3_000_000_000, 450.000000001, False),
  (151, 1_050_000_000, 450.001, False),
  (451, 900_000_000, 450.001, False),
  (451, 1_000_000_001, 450.000000450, True),
  (451, 1_000_000_001, 450.000000451, False),
  (451, 1_050_000_000, 450.001, True),
  (152, 3_000_000_000, 450.001, True),
  (451, 1_050_000_000, float('nan'), False),
])
def test_ncm_monitor_must_cover_bulk_replay(samples, gap, elapsed, valid):
  monitor = dict(passed=True, samples=samples, max_gap_ns=gap)
  usb = dict(ncm_monitor=monitor, steady_elapsed_s=elapsed)
  report = dict(bulk_probe=True, agnos_owner_required=True, paths=dict(native_tuned=dict(usb=usb)))
  assert bench.home_verdict(report)['ncm_during_bulk'] is valid


@pytest.mark.parametrize('field, change', [
  ('baseline', {}), ('baseline', {'carrier_changes': 6}), ('baseline', {'usb0_ifindex': 12}),
  ('baseline', {'port7000_listeners': [233, 234]}), ('baseline', {'tables': ['tcp']}), ('baseline', {'carrier': 1}),
  ('before', {'port7000_listeners': [234]}), ('after', {'carrier_changes': 6}),
  ('span_ns', 450_000_999_999), ('span_ns', 450_001_000_000), ('span_ns', 472_500_000_000), ('span_ns', 472_500_000_001),
  ('span_ns', None), ('baseline', None), ('steady_elapsed_s', None),
])
def test_ncm_monitor_must_match_outer_samples_and_duration(field, change):
  # A different listener set can be stable throughout Bulk and disappear
  # before the final sample. Both checks used to pass independently.
  row = dict(usb0_ifindex=11, carrier=True, carrier_changes=4, tables=['tcp', 'tcp6'], port7000_listeners=[233])
  keep = bench.home_preservation(row.copy(), row.copy())
  monitor = dict(passed=True, samples=451, max_gap_ns=1_050_000_000, baseline=row.copy(), span_ns=453_000_000_000)
  usb = dict(ncm_monitor=monitor, steady_elapsed_s=450.001)
  target = keep if field in ('before', 'after') else usb if field == 'steady_elapsed_s' else monitor
  if change is None:
    target.pop(field)
  elif isinstance(change, dict):
    target[field].update(change)
  else:
    target[field] = change
  report = dict(bulk_probe=True, agnos_owner_required=True, paths=dict(native_tuned=dict(usb=usb)), ncm_preservation=keep)
  verdict = bench.home_verdict(report)
  assert verdict['ncm_during_bulk'] and verdict['ncm'] and verdict['listener_7000']
  assert verdict['ncm_window'] is (change in ({}, 450_001_000_000, 472_500_000_000))


@pytest.mark.parametrize('boundary', [1, 2, 3, 4])
@pytest.mark.parametrize('delta', [-1, 0, 1])
def test_ncm_monitor_clock_order(monkeypatch, boundary, delta):
  # Baseline, first sample, frame guard, exit guard, final sample.
  ticks = [100, 200, 300, 400, 500]
  ticks[boundary] = ticks[boundary-1] + delta
  monkeypatch.setattr(bench, 'time', SimpleNamespace(monotonic_ns=iter(ticks).__next__))
  snapshot = dict(usb0_ifindex=11, carrier=True, carrier_changes=4, port7000_listeners=[233])
  monkeypatch.setattr(bench, 'home_ncm_snapshot', lambda: snapshot)
  monkeypatch.setattr(bench, 'agnos_owner_proof', lambda _: {'id': 1})
  evidence = {}
  with (pytest.raises(ValueError, match='NCM monitor') if delta < 0 else nullcontext()):
    with bench.home_bulk_monitor({'id': 1}, lambda: True, evidence) as check:
      assert check()
  assert evidence['passed'] is (delta >= 0)
  if delta >= 0:
    assert evidence['baseline'] == snapshot and evidence['span_ns'] == ticks[-1]-ticks[1]


@pytest.mark.parametrize('mode', ['bulk', 'ncm', 'aborted', 'partial', 'mixed', 'digest', 'missing', 'iface', 'copies', 'receipts', 'stale'])
def test_home_measured_transport_requires_receipts(mode):
  digest = bench.RENDERER_BASELINE
  usb = dict(received_sha256=digest)
  row = dict(output_sha256=digest, usb=usb)
  report = dict(status='native_usb_measured', frames=9001, usb_inference_measured=True, paths=dict(native_tuned=row),
                bulk_probe='dedicated function present', ai_path_requested='ffs_bulk')
  if mode in ('bulk', 'mixed', 'iface', 'partial', 'stale'):
    row['bulk'] = dict(interface=True if mode == 'iface' else 4, frames=9001)
    usb.update(transport='ffs_bulk', frames=9000 if mode == 'partial' else 9001,
               bulk_hello=dict(interface=4, elapsed_ns=100, request_wire_bytes=16384))
  if mode not in ('bulk', 'iface', 'partial', 'missing', 'stale'):
    row['request_pair'] = dict(copies_verified=9000, receipts=8999, rescue_first=1)
    usb.update(response_pair=dict(copies_verified=8999 if mode == 'copies' else 9000, receipts=9000 if mode == 'receipts' else 8999),
               first_lanes=[14424, 14058, 14472])
  if mode == 'aborted':
    report['status'] = 'aborted'
  if mode == 'digest':
    usb['received_sha256'] = '0'*64
  if mode == 'stale':
    report['usb_inference_measured'] = False
  measured = bench.home_ai_path(report)
  assert measured == {'bulk': 'ffs_bulk', 'ncm': 'ncm_tcp'}.get(mode)
  report['ai_path_measured'] = measured
  assert bench.home_verdict(report)['transport'] is (mode == 'bulk')
  if mode == 'ncm':
    report['ai_path_requested'] = 'ncm_tcp'
    assert bench.home_verdict(report)['transport'] and not bench.home_verdict(report)['opening']


def test_home_priming_round_trip(monkeypatch):
  import zstandard as zstd
  for flag in ('HOME_HUD', 'JETLINK_RENDERER'):
    monkeypatch.setattr(bench, flag, True)
  monkeypatch.setattr(bench, 'SOAK_FRAMES', 9000)
  worker = {}
  source = bench.native_usb_source(tuned=True, stem=True, policy_gpu=True, front_gpu=True,
                                   bundle=True, middle=True, fused=True, soak=True, panel=True)
  exec(bench.bundle_source(source), worker)
  session = SimpleNamespace(durations=[[] for _ in range(4)], front_cpu=[])
  gpu = SimpleNamespace(times=[], middle=SimpleNamespace(frames=0), policy=SimpleNamespace(times=[]), bundle=SimpleNamespace(times=[]))
  resets = []
  class Run:
    def reset(self):
      resets.append(1)

    def __call__(self, image, packed):
      assert not packed.any() and not image.any()
      for row in (*session.durations, session.front_cpu, gpu.times, gpu.policy.times, gpu.bundle.times):
        row.append(1)
      gpu.middle.frames += 1
      return np.ones(2576, np.float16)

  key = bytes(32)
  encoder = bench.StreamEncoder(bench.StripCompressor(zstd.ZstdCompressor(level=1), None))
  encoder.prepare_opening()
  spec = SimpleNamespace(warped_shape=(2, 6, 128, 256))
  with ExitStack() as stack, worker['usb_decode'](strips=True, reuse=True) as restore, ThreadPoolExecutor(max_workers=1) as pool:
    endpoints = [socket.socketpair() for _ in range(3)]
    client, host = [SimpleNamespace(links=lanes[:2], reserve=lanes[2], three_way=True) for lanes in
                    zip(*[(bench.bench_tcp(stack.enter_context(a)), worker['bench_tcp'](stack.enter_context(b))) for a, b in endpoints], strict=True)]
    task = pool.submit(worker['serve_warmup'], host, key, restore, spec, session, gpu, Run())
    proof = bench.warm_candidate(client, key, lambda: None, prepared=(encoder, {}))
    bench.verify_warmup(proof, task.result())
  assert len(resets) == 11 and not gpu.times and not gpu.middle.frames and not encoder.short_head
  samples = proof['window_primes']
  assert [(p['reset'], p['bytes_per_lane']) for p in samples] == [(9, 16384), (10, 24576)]
  assert bench.valid_window_primes(samples)
  assert not bench.valid_window_primes(samples[::-1])
  samples[1]['after'] = [dict(cwnd=True, mss=1448)]*3
  assert not bench.valid_window_primes(samples)


@pytest.mark.parametrize('fault', ['late', 'different_round', 'wrong_lane', 'content', 'short'])
def test_authenticated_window_prime_rejects_faults(monkeypatch, fault):
  for flag in ('HOME_HUD', 'JETLINK_RENDERER'):
    monkeypatch.setattr(bench, flag, True)
  monkeypatch.setattr(bench, 'PANEL_WARMUPS', 2)
  size, domain = bench.window_prime(0, b'key')
  other = bench.window_prime(1, b'key')[1]
  tick = [1.]
  monkeypatch.setattr(bench, 'time', SimpleNamespace(monotonic=lambda: tick[0]))
  with ExitStack() as stack:
    a, b = [Control(stack.enter_context(s)) for s in socket.socketpair()]
    for i in range(3):
      secret = (other if fault == 'different_round' else domain)+bytes([(i+1)%3 if fault == 'wrong_lane' else i])
      payload = bytearray(size-int(fault == 'short'))
      payload[-1] = int(fault == 'content')
      bench.usb_send(a, secret, wire.Msg.INFER_REQ, 1, bytes(payload))
    def receive(*args, **kwargs):
      result = original(*args, **kwargs)
      if fault == 'late':
        tick[0] += .09
      return result
    original = bench.usb_receive
    monkeypatch.setattr(bench, 'usb_receive', receive)
    expected = 'Late window prime' if fault == 'late' else 'authentication' if fault in ('different_round', 'wrong_lane') else 'Invalid window prime'
    with pytest.raises(ValueError, match=expected):
      bench.serve_warmup(SimpleNamespace(links=[b, b], reserve=b), b'key', None, None, None, None, None)


def test_short_opening_defers_32_rows_and_checks_both_views():
  native = bench.home_native_overlap()
  if native is None:
    pytest.skip('No native helper')
  src = np.random.default_rng(116).integers(0, 256, (6, 128, 256), np.uint8)
  image = bytearray(src.tobytes()+src[..., ::-1].tobytes())
  expected = np.empty((184, 512), np.uint8)
  bench.OpeningBlocks.luma(src[:, :92], expected)
  scratch = np.bitwise_not(expected)
  assert native.pack(image, None, scratch, short=True)
  assert np.array_equal(scratch[:104], expected[:104]) and np.all(scratch[104:] != expected[104:])
  native.rest(src, scratch[104:], False, short=True)
  assert np.array_equal(scratch, expected)
  image[-1] ^= 1
  assert not native.pack(image, None, scratch, short=True)
  with pytest.raises(ValueError, match='Short opening buffer'):
    native.pack(image, None, scratch[:103], short=True)
  with pytest.raises(ValueError, match='Invalid opening tail'):
    native.rest(src, scratch[105:], False, short=True)


@pytest.mark.parametrize('mode', ['tcp', 'bulk', 'wrong_link', 'lost_listener', 'lost_usb', 'missing_prime', 'late_first'])
def test_preferred_home_cli_requires_measured_path_and_preservation(monkeypatch, capsys, mode):
  import json
  use_bulk = mode in ('bulk', 'wrong_link')
  samples = iter([dict(usb0_ifindex=11, carrier_changes=4, carrier=True, port7000_listeners=[123]),
                  dict(usb0_ifindex=11, carrier_changes=4, carrier=mode != 'lost_usb', port7000_listeners=[] if mode == 'lost_listener' else [123])])
  monkeypatch.setattr(bench, 'home_ncm_snapshot', lambda: next(samples))
  monkeypatch.setattr(bench, 'bulk_gadget', lambda: (0x1209, 1) if use_bulk else None)

  def trial(*args, **kwargs):
    usb = dict(prefix_6001_sha256=bench.PANEL_BASELINE_SHA, received_sha256=bench.RENDERER_BASELINE,
               steady_slot_hz=20, misses=0, skipped=0, service_over_50ms=0, first_ms=50.586915 if mode == 'late_first' else 40,
               worst_ms=dict(total=49))
    panel = dict(missed=0, skipped=0, late_total=0, writes=9001, peak_render_and_output_ns=48_000_000)
    tuned = dict(usb=usb, output_sha256=bench.RENDERER_BASELINE, panel20=panel,
                 sample_20hz_exact=True, sample_byte_identical=True, original=[0]*6, static_original=[0]*6)
    if mode == 'bulk':
      usb.update(transport='ffs_bulk', frames=9001, bulk_hello=dict(interface=4, elapsed_ns=100, request_wire_bytes=16384))
      tuned['bulk'] = dict(frames=9001, interface=4)
    else:
      primes = [dict(reset=i, bytes_per_lane=n, before=[None]*3, after=[None]*3) for i, n in [(9, 16384), (10, 24576)]]
      tuned['request_pair'] = dict(copies_verified=9000, receipts=9000, rescue_first=0)
      usb.update(first_lanes=[14424, 14058, 14472], response_pair=dict(copies_verified=9000, receipts=9000),
                 warmup=dict(window_primes=primes[:1] if mode == 'missing_prime' else primes))
    renderer = dict(source='cluster_sim_drive', writes_20fps=True, render_and_output_within_50ms=True, simultaneous_pass=True)
    control = dict(recovery=dict(before_700ms=True, before_237ms=True))
    return dict(status='native_usb_measured', frames=9001, renderer_bench=renderer, paths=dict(native_control=control, native_tuned=tuned))
  monkeypatch.setattr(bench, 'client', trial)
  monkeypatch.setattr(sys, 'argv', ['level5.py', '--parked-no-research', '--disconnected-bench',
                                   '--test-jetlink-home-hud', '--prefer-home-bulk'])
  passed = mode in ('tcp', 'bulk')
  assert bench.main() == int(not passed)
  result = json.loads(capsys.readouterr().out)
  assert result['home_bench']['passed'] is passed
  assert result['ai_path_measured'] == ('ffs_bulk' if mode == 'bulk' else 'ncm_tcp')
  assert ('prime_bytes_per_lane' in result) is not use_bulk
  assert not result['driving_approved'] and not result['vehicle_fallback_verified']


@pytest.mark.parametrize('mode', ['absent', 'invalid', 'other', 'mixed'])
def test_strict_bulk_stops_before_ssh(monkeypatch, capsys, mode):
  import json
  def unavailable():
    if mode == 'invalid':
      raise ValueError('Changed UDC')
  monkeypatch.setattr(bench, 'bulk_gadget', unavailable)
  monkeypatch.setattr(bench, 'run_cli', lambda *args: pytest.fail('unexpected connection'))
  args = ['level5.py', '--parked-no-research', '--disconnected-bench', '--require-home-bulk']
  if mode != 'other':
    args.append('--test-jetlink-home-hud')
  if mode == 'mixed':
    args.append('--prefer-home-bulk')
  monkeypatch.setattr(sys, 'argv', args)
  if mode in ('mixed', 'other'):
    with pytest.raises(SystemExit):
      bench.main()
  else:
    assert bench.main() == 1
    result = json.loads(capsys.readouterr().out)
    assert result['phase'] == 'bulk_preflight' and result['ai_path_measured'] is None and not result['home_bench']['passed']
  assert bench.HOME_BULK is None


@pytest.mark.parametrize('bad', [None, {}, dict(interface=4), dict(interface=3), dict(interface=True),
                                 dict(elapsed_ns=0), dict(elapsed_ns=True), dict(elapsed_ns=250000001), dict(request_wire_bytes=0)])
def test_bulk_challenge_invalid_receipt(bad):
  row = dict(interface=1, elapsed_ns=200000, request_wire_bytes=16384)
  assert bench.valid_bulk_hello(dict(bulk_hello=row), 1)
  assert not bench.valid_bulk_hello(dict(bulk_hello=dict(row, **bad) if bad else bad), 1)


@pytest.mark.parametrize('failure', ['prefix', 'digest', 'late'])
def test_bulk_handshake_does_not_fall_back(monkeypatch, failure):
  clock = [10]
  monkeypatch.setattr(bench, 'usb_receive', lambda *a, **k: b'bad' if failure == 'prefix' else b'ffs1\x03')
  monkeypatch.setattr(bench.time, 'perf_counter_ns', lambda: clock[0])
  @contextmanager
  def opener(ids, secret):
    assert failure != 'prefix' and secret == bytes(32)+b'ffs-test'
    def exchange(seq, packet, until):
      assert len(packet) == 16319 and seq == 1
      if failure == 'late':
        clock[0] = until+1
      return bytes(32) if failure == 'digest' else hashlib.sha256(packet).digest()
    yield exchange
  monkeypatch.setattr(bench, 'bulk_io', opener)
  with pytest.raises(ValueError, match='Missing dedicated|mismatch|deadline'):
    bench.bulk_hello(None, bytes(32), lambda: None)


@pytest.mark.parametrize('fault', ['ok', 'slot', 'missing', 'replacement', 'stale', 'slow_open', 'slow_close'])
def test_bulk_hello_binds_agnos_owner(monkeypatch, fault):
  monkeypatch.setattr(bench, 'HOME_BULK', (0x04d8, 0x1234))
  monkeypatch.setattr(bench, 'usb_receive', lambda *a, **k: b'ffs1\x02' if fault == 'slot' else b'ffs1\x03')
  called, clock, guards = [], [100], []
  monkeypatch.setattr(bench.time, 'perf_counter_ns', lambda: clock[0])
  def check():
    guards.append(True)
    if len(guards) == 2 and fault == 'stale':
      raise ValueError('Guard lost while waiting for ready')

  def proof(interface):
    assert interface == 3
    if fault == 'missing':
      raise ValueError('Missing owner')
    if (fault == 'slow_open' and not called) or (fault == 'slow_close' and called):
      clock[0] += bench.OUTAGE_MS*1_000_000
    return dict(pid=23 if fault == 'replacement' and called else 22)

  @contextmanager
  def opener(ids, secret):
    called.append('open')
    clock[0] += 1
    yield lambda seq, packet, until: hashlib.sha256(packet).digest()

  monkeypatch.setattr(bench, 'agnos_owner_proof', proof)
  monkeypatch.setattr(bench, 'bulk_io', opener)
  if fault == 'ok':
    result = bench.bulk_hello(None, bytes(32), check)
    assert result['agnos_owner'] == dict(pid=22) and bench.valid_bulk_hello(dict(bulk_hello=result), 3)
  else:
    with pytest.raises(ValueError):
      bench.bulk_hello(None, bytes(32), check)
  assert called == ([] if fault in ('slot', 'missing', 'stale', 'slow_open') else ['open'])


@pytest.mark.parametrize('fault', ['guard', 'worker', 'disk', 'deadline', 'memory_floor'])
def test_monitor_evidence_precedes_cleanup(monkeypatch, fault):
  calls = []
  monkeypatch.setattr(bench, 'HOME_HUD', True)
  monkeypatch.setattr(bench, 'JETLINK_PANEL', True)
  monkeypatch.setattr(bench.time, 'monotonic', lambda: 1600 if calls and fault == 'deadline' else 0)
  def write(fd, line):
    assert fd == 1
    calls.append(bench.home_reply_failure(None, None, 0, line))
    return len(line)
  monkeypatch.setattr(bench.os, 'write', write)
  monkeypatch.setattr(bench.select, 'select', lambda *a: ([], [1], []))
  supervisor = SimpleNamespace(available=lambda: 0 if calls and fault == 'memory_floor' else 7 << 30,
                               RUNTIME_FLOOR=2 << 30, stop_child=lambda c: calls.append('stop'))
  code = -9 if fault == 'worker' else None
  child = SimpleNamespace(start=lambda: calls.append('start'), is_alive=lambda: False, join=lambda: None, exitcode=code)
  with pytest.raises(ValueError):
    bench.monitor_resident(supervisor, child, lambda: not calls or fault != 'guard', lambda: not calls or fault != 'disk', native_usb=True)
  assert calls == ['start', dict(source='supervisor', reason=fault, exitcode=code), 'stop']


@pytest.mark.parametrize('line', [b'{}', b'{"reason":"worker","exitcode":true}', b'{"reason":"guard","exitcode":3,"extra":2}',
                                  b'{"reason":"bad","exitcode":0}', b'{"reason":"worker","exitcode":256}'])
def test_monitor_evidence_invalid(line):
  assert bench.home_reply_failure(None, None, 0, b'NEXO_MON1 '+line+b'\n') is None


@pytest.mark.parametrize('index', [0, 1, 2])
@pytest.mark.parametrize('blocking', [True, False])
def test_close_on_each_lane(monkeypatch, index, blocking):
  monkeypatch.setattr(bench, 'HOME_HUD', True)
  with ExitStack() as scope:
    sockets = [[scope.enter_context(s) for s in socket.socketpair()] for _ in range(3)]
    lanes = [bench.bench_tcp(a) for a, _ in sockets]
    sockets[index][0].setblocking(blocking)
    sockets[index][1].shutdown(socket.SHUT_WR)
    with pytest.raises(OSError, match='peer disconnected'):
      lanes[index].recv(timeout=.1)
    evidence = bench.home_tcp_close(SimpleNamespace(links=lanes[:2], reserve=lanes[2]))
    assert [r['eof'] for r in evidence] == [i == index for i in range(3)]


@pytest.mark.parametrize('width', [464, 480])
@pytest.mark.parametrize('outcome', ['ok', 'short', 'failure'])
def test_aligned_nv12_borrow_only_inside_encoder(width, outcome):
  pixels = bytearray(width*2880-int(outcome == 'short'))
  alive = []
  class UI:
    @contextmanager
    def render_to_nv12_buffer(self, state, *layout, flip_x):
      assert layout == (width, 1920, width, 1920, 960, width*1920, width*2880) and flip_x
      alive.append(True)
      try:
        yield pixels
      finally:
        alive.pop()
  bench.home_nv12_capture(UI, SimpleNamespace(guarded_capture=lambda f, _: f))
  manager = UI().render_to_rgba_buffer(None, portrait_upload=True, output_width=width, output_height=1920, flip_x=False)
  if outcome == 'short':
    with pytest.raises(ValueError, match='packed SIM'), manager:
      pytest.fail('short frame reached encoder')
  else:
    with ExitStack() as stack:
      if outcome == 'failure':
        stack.enter_context(pytest.raises(OSError))
      with manager as (raw, w, h):
        assert alive and raw.readonly and raw.obj is pixels and raw.nbytes == w*h*3//2
        if outcome == 'failure':
          raise OSError('pipe')
    with pytest.raises(ValueError):
      raw.tobytes()
  assert not alive


@pytest.mark.parametrize('late', [0, 2_000_000, 20_909_755])
def test_home_wakes_without_moving_slot(monkeypatch, late):
  now = [0]
  def wait(*args):
    timeout = round(args[3]*1e9)
    assert timeout == 47_000_000
    now[0] += timeout+late
    return [], [], []
  monkeypatch.setattr(bench, 'HOME_HUD', True)
  monkeypatch.setattr(bench.select, 'select', wait)
  monkeypatch.setattr(bench.time, 'perf_counter_ns', lambda: now[0])
  monkeypatch.setattr(bench.time, 'sleep', lambda left: now.__setitem__(0, now[0]+round(left*1e9)))
  reserve = SimpleNamespace(sock=object())
  link = SimpleNamespace(reply_count=0, receipts=0, reserve=reserve, links=[], pending={})
  assert bench.home_idle(link, None, None, 50_000_000, 0, {}) == (0, 0, 0)
  bench.home_wait(50_000_000)
  assert now[0] == max(50_000_000, 47_000_000+late) and not reserve.idle_probe


def test_bulk_signals_only_blocked_in_endpoint_worker():
  import signal
  def current():
    return signal.pthread_sigmask(signal.SIG_BLOCK, [])
  before = current()
  seen = []
  @contextmanager
  def opener(ids):
    seen.append(current())
    raise OSError('failed open')
    yield
  with pytest.raises(RuntimeError, match='failed open'), bench.bulk_io((1, 1), bytes(32), opener) as exchange:
    exchange(1, b'packet', time.perf_counter_ns()+500_000_000)
  assert len(seen) == 1 and signal.SIGUSR2 in seen[0] and current() == before


def test_unknown_agnos_never_runs_installed_setup(tmp_path):
  files(tmp_path, VERSION='18.4')
  files(tmp_path / 'usr/comma', **{'set_adb.sh': 'private unrecognized bytes'})
  result = bench.agnos_profile(tmp_path)
  assert result == dict(version='18.4', setup='different', watcher='unavailable', adbd='unavailable', bind_sequence='unknown')


def test_bulk_abandoned_replay_does_not_submit_again():
  release, closed = threading.Event(), threading.Event()
  sent = []
  key = bytes(32)
  class Endpoint:
    def send(self, kind, seq, parts, **kwargs):
      sent.append(seq)

    def recv(self, **kwargs):
      tag = bench.usb_tag(key, wire.Msg.INFER_RESP, 1, b'ok')
      return SimpleNamespace(msg_type=wire.Msg.INFER_RESP, seq=1, flags=0, payload=memoryview(tag+b'ok'))

  @contextmanager
  def opener(ids):
    try:
      yield Endpoint()
    finally:
      closed.set()

  def blocked(transfer, fd):
    assert transfer(1, b'one', until) == b'ok'
    release.wait(2)
    transfer(2, b'two', time.perf_counter_ns()+250_000_000)

  try:
    with pytest.raises(TimeoutError), bench.bulk_io((1, 1), key, opener) as exchange:
      until = time.perf_counter_ns()+150_000_000
      exchange.run(blocked, until)
  finally:
    release.set()
  assert closed.wait(1) and sent == [1]


@pytest.mark.parametrize('mode', ['normal', 'fast', 'ack', 'short'])
def test_sim_display_shortens_only_optional_drain(monkeypatch, mode):
  from pathlib import Path
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / 'selfdrive/carrot/cluster'))
  import cluster_usb_display as usb
  reads, writes = [], []
  panel = bench.home_panel(usb.TuringUsbDisplay)(fast_write=mode == 'fast')
  panel.dev = object()
  panel._build_command_packet_header = lambda _: bytearray(16)
  panel._encrypt_command_packet = bytes

  def read(size, timeout):
    reads.append(timeout)
    return b'ok'

  def write(data, timeout):
    writes.append((data, timeout))
    return len(data)-int(mode == 'short')

  panel._ep_in = SimpleNamespace(read=read)
  panel._ep_out = SimpleNamespace(write=write)
  raw = b'picture'
  if mode == 'short':
    with pytest.raises(RuntimeError, match='chunk write failed') as error:
      panel.send_h264_chunk(raw, is_last=True, wait_for_ack=False)
    assert 'Short TURZX H264 transfer' in str(error.value.__cause__.__cause__)
  else:
    panel.send_h264_chunk(raw, is_last=True, wait_for_ack=mode == 'ack')
    assert panel.sim_write_ns > 0
    assert (panel.sim_drain_ns > 0) is (mode != 'ack')
  assert reads == ([usb.USB_FRAME_TIMEOUT_MS] if mode == 'ack' else [1]*(3 if mode == 'fast' else 2))
  assert writes == [(panel._build_h264_chunk_payload(raw, is_last=True), usb.USB_FRAME_TIMEOUT_MS)]
  panel._drain_input(1, 2)
  assert reads[-1] == 2


@pytest.mark.parametrize('stage', ['before_digest', 'after_digest', 'before_read'])
@pytest.mark.parametrize('edge', ['reversed', 'same', 'next', 'last', 'expired'])
def test_bulk_digest_keeps_write_and_fragmented_read_in_order(monkeypatch, stage, edge):
  # The digest runs between completed send and receive, outside both
  # FunctionFS syscalls. Its clock can reverse while both still look valid.
  key, kind = bytes(32), wire.Msg.INFER_RESP
  body = bench.usb_tag(key, kind, 1, b'ok') + b'ok'
  pending = [wire.pack_header(kind, 1, len(body)), body]
  until = bench.OUTAGE_MS*1_000_000
  calls, now = [], 0
  owner = threading.get_ident()

  def boundary(start):
    return {'reversed': start-1, 'same': start, 'next': start+1, 'last': until-1, 'expired': until}[edge]

  def clock():
    nonlocal now
    if threading.get_ident() == owner:
      return 0  # Keep the controller's queue wait independent of worker scheduling.
    value = now
    if stage == 'before_read' and calls == ['write', 'digest'] and now == 40:
      now = boundary(40)
    return value

  def cpu():
    nonlocal now
    if calls == ['write']:
      now = boundary(20) if stage == 'before_digest' else 30
    return 0

  def write(fd, bufs):
    nonlocal now
    calls.append('write')
    now = 20
    return sum(b.nbytes for b in bufs)

  def digest():
    nonlocal now
    calls.append('digest')
    now = boundary(30) if stage == 'after_digest' else max(now, 40)

  def read(fd, bufs):
    nonlocal now
    calls.append('read')
    now = max(now, 50)
    part = pending.pop(0)
    bufs[0][:len(part)] = part
    return len(part)

  @contextmanager
  def opener(ids):
    yield bench.bulk_ffs(-1, -1)

  monkeypatch.setattr(bench, 'time', SimpleNamespace(perf_counter_ns=clock, thread_time_ns=cpu))
  monkeypatch.setattr('openpilot.tools.jetson.transport.base.time', SimpleNamespace(monotonic=lambda: now*1e-9))
  monkeypatch.setattr(bench.os, 'readv', read)
  monkeypatch.setattr(bench.os, 'writev', write)
  bad = edge in ('reversed', 'expired')
  with pytest.raises(RuntimeError, match='Bulk deadline') if bad else nullcontext():
    with bench.bulk_io((1, 1), key, opener) as exchange:
      assert exchange.run(lambda transfer, fd: transfer(1, b'frame', until, digest), until) == b'ok'
  assert calls == ['write'] + ['digest'] * (not bad or stage != 'before_digest') + ['read'] * (0 if bad else 2)


def test_bulk_stalled_post_write_never_reaches_read():
  release, closed = threading.Event(), threading.Event()
  stages = []
  class Endpoint:
    def send(self, *args, **kwargs):
      stages.append('send')
    def recv(self, **kwargs):
      stages.append('recv')

  @contextmanager
  def opener(ids):
    try:
      yield Endpoint()
    finally:
      closed.set()

  def work(transfer, fd):
    transfer(1, b'frame', until, lambda: release.wait(2))

  try:
    with pytest.raises(TimeoutError), bench.bulk_io((1, 1), bytes(32), opener) as exchange:
      until = time.perf_counter_ns()+150_000_000
      exchange.run(work, until)
  finally:
    release.set()
  assert closed.wait(1) and stages == ['send'] and exchange.stage == 'image_digest'


@pytest.mark.parametrize('case', ['unverified', 'verified', 'expired', 'idle', 'duplicate', 'late_send'])
def test_bulk_watchdog_between_slots(monkeypatch, case):
  now, sent = [0], []
  key = bytes(32)
  class Endpoint:
    def send(self, kind, seq, parts, **kwargs):
      sent.append(seq)

    def recv(self, **kwargs):
      seq = sent[-1]
      tag = bench.usb_tag(key, wire.Msg.INFER_RESP, seq, b'ok')
      return SimpleNamespace(msg_type=wire.Msg.INFER_RESP, seq=seq, flags=0, payload=memoryview(tag+b'ok'))

  @contextmanager
  def opener(ids):
    yield Endpoint()

  def late(transfer, fd):
    assert transfer(1, b'first', until) == b'ok'
    assert transfer.stage == 'verify'
    now[0] = until if case == 'expired' else 237_000_000
    if case != 'unverified':
      transfer.verified(now[0])
      if case == 'duplicate':
        transfer.verified(now[0])
    transfer.progress('pack', now[0])
    assert transfer.stage == 'pack'
    now[0] = now[0]+until if case == 'idle' else until
    transfer(2, b'next', until if case == 'late_send' else until*2)

  until = 250_000_000
  monkeypatch.setattr(bench.time, 'perf_counter_ns', lambda: now[0])
  if case == 'verified':
    with bench.bulk_io((1, 1), key, opener) as exchange:
      exchange.run(late, until)
    assert sent == [1, 2]
  else:
    with pytest.raises(RuntimeError, match='Abandoned bulk session|Bulk deadline exceeded'), bench.bulk_io((1, 1), key, opener) as exchange:
      exchange.run(late, until)
    assert sent == [1]
    if case in ('unverified', 'idle'):
      assert exchange.stage == 'dispatch'


@pytest.mark.parametrize('stage', ['wake', 'guard', 'pack'])
@pytest.mark.parametrize('delay', [-1, 0, 201_999_999, 202_000_000, 250_000_000])
def test_bulk_checks_preparation_even_on_non_peak_frames(monkeypatch, planes, stage, delay):
  # Frame 1 holds the peaks. A reversed clock on frame 2 can otherwise
  # disappear from the report, including after input preparation.
  now, sent, prepared = [0], [], []
  images = hashlib.sha256()
  output = np.zeros(2576, np.float16)
  target = bench.PANEL_WARMUPS + 2

  @contextmanager
  def opener(ids):
    yield SimpleNamespace()

  def wait(scheduled):
    now[0] = scheduled + (delay if stage == 'wake' and len(sent) == target else 0)

  def guard():
    if stage == 'guard' and len(sent) == target:
      now[0] += delay

  original = bench.BulkInputs.fill
  def fill(self, index, hidden):
    prepared.append(index)
    packet = original(self, index, hidden)
    if stage == 'pack' and index == 2:
      now[0] += delay
    return packet

  def send(stream, secret, kind, seq, packet, *, timeout):
    sent.append(seq)
    if bench.PANEL_WARMUPS < seq <= target+1:
      images.update(packet[:bench.IMAGE_SIZE])

  def receive(stream, secret, kind, seq, maximum, *, timeout):
    if seq == 0:
      return b'bulk-1'
    if seq == target+2:
      return images.digest()
    now[0] += 2_000_000 if seq == target else 1_000_000
    return bench.bridge_reply(output, 500_000, 0)

  monkeypatch.setattr(bench, 'time', SimpleNamespace(perf_counter_ns=lambda: now[0], thread_time_ns=lambda: 0))
  monkeypatch.setattr(bench, 'home_wait', wait)
  monkeypatch.setattr(bench.BulkInputs, 'fill', fill)
  monkeypatch.setattr(bench, 'bulk_io', lambda ids, key, start=bench.bulk_io: start(ids, key, opener))
  monkeypatch.setattr(bench, 'usb_send', send)
  monkeypatch.setattr(bench, 'usb_receive', receive)
  monkeypatch.setattr(bench, 'SOAK_FRAMES', 2)
  # Frame 1 took 2 ms. The idle watchdog expires 202 ms into frame 2.
  rejected = delay < 0 or delay >= 202_000_000
  with pytest.raises(RuntimeError, match='Abandoned bulk session') if rejected else nullcontext():
    data = bench.bulk_stream(None, bytes(32), planes, guard, [output.tobytes()]*3, {})
    if delay:
      assert data['misses'] == 1 and data['skipped'] == 4
    else:
      assert data['misses'] == data['skipped'] == 0
      assert all(row['frame'] == 1 for key, row in data['trace'].items() if key != 'first')
  assert prepared == ([0, 1] if rejected and stage != 'pack' else [0, 1, 2])
  assert sent == list(range(1, target + (1 if rejected else 3)))


@pytest.mark.parametrize('case', ['next_reset', 'first_photo', 'late_reset', 'late_guard', 'invalid_service',
                                  'masked_service_reset', 'masked_service_first', 'masked_service_steady',
                                  'tag_reset', 'tag_first', 'tag_steady', 'tag_exact',
                                  'prepare_reset', 'prepare_first', 'prepare_steady', 'prepare_exact',
                                  'receipt_reset', 'receipt_first', 'receipt_steady', 'receipt_exact',
                                  'drift_first', 'drift_middle', 'drift_last'])
def test_bulk_reset_watchdog(monkeypatch, planes, case):
  # The next guard can cross the old reset's deadline while remaining well
  # within its own slot. Exercise both the reset loop and its exit to frame 0.
  now, sent = [0], []
  resets = bench.PANEL_WARMUPS
  slow = {'next_reset': 1, 'masked_service_first': resets+1, 'masked_service_steady': resets+2,
          'tag_first': resets+1, 'tag_steady': resets+2}.get(case, resets)
  masked = case.startswith('masked_service_')
  tagged = case.startswith('tag_')
  bounded = case.startswith(('prepare_', 'receipt_'))
  if bounded and not case.endswith('_exact'):
    slow = resets + ('reset', 'first', 'steady').index(case.split('_')[1])
  changed = {'drift_first': 1, 'drift_middle': resets//2, 'drift_last': resets}.get(case)
  images = hashlib.sha256()
  output = np.zeros(2576, np.float16)

  @contextmanager
  def opener(ids):
    yield SimpleNamespace()

  def send(stream, secret, kind, seq, packet, *, timeout):
    sent.append(seq)
    if tagged:
      stream.auth_ns = 2_000_000 if seq == slow else 0
      stream.writev_ns = 0
      now[0] += stream.auth_ns
    if bounded:
      # Local scheduling between the tag and first write cannot cover remote work.
      stream.rx = SimpleNamespace(available=0)
      stream.auth_ns = stream.writev_ns = 0
      if seq == slow and case.startswith('prepare_'):
        now[0] += 2_000_000
      stream.first_write_ns = now[0]
    if resets < seq <= resets+2:
      images.update(packet[:bench.IMAGE_SIZE])

  def receive(stream, secret, kind, seq, maximum, *, timeout):
    if seq == 0:
      return b'bulk-1'
    if seq == resets+3:
      return images.digest()
    delay = (250 if case == 'late_reset' else 237) if seq == slow else 1
    now[0] += delay*1_000_000
    service = 238_000_000 if (masked or case == 'invalid_service') and seq == slow else 1_000_000
    if bounded:
      stream.last_read_ns = now[0]
      if seq == slow and case.startswith('receipt_'):
        now[0] += 2_000_000  # Local validation after the final read.
    if (tagged or bounded) and seq == slow:
      service = delay*1_000_000 + int(not case.endswith('_exact'))
    result = output.copy()
    if seq == changed:
      result.view(np.uint16)[1575] ^= 0x8000
    return bench.bridge_reply(result, service, 0)

  decode = bench.bridge_values
  def verify(reply):
    if masked and len(sent) == slow:
      now[0] += 2_000_000  # Decode after receipt cannot cover a 1 ms service discrepancy.
    return decode(reply)

  monkeypatch.setattr(bench, 'bridge_values', verify)

  def guard():
    if len(sent) == slow and case != 'invalid_service' and not case.endswith('_exact'):
      now[0] += 250_000_000 if case == 'late_guard' else 20_000_000

  def wait(scheduled):
    now[0] = scheduled

  monkeypatch.setattr(bench, 'time', SimpleNamespace(perf_counter_ns=lambda: now[0], thread_time_ns=lambda: 0))
  monkeypatch.setattr(bench, 'home_wait', wait)
  monkeypatch.setattr(bench, 'bulk_io', lambda ids, key, start=bench.bulk_io: start(ids, key, opener))
  monkeypatch.setattr(bench, 'usb_send', send)
  monkeypatch.setattr(bench, 'usb_receive', receive)
  monkeypatch.setattr(bench, 'SOAK_FRAMES', 1)
  if changed is not None:
    with pytest.raises(RuntimeError, match='Bulk warm-up output drift'):
      bench.bulk_stream(None, bytes(32), planes, guard, [output.tobytes()]*2, {})
    assert sent == list(range(1, max(2, changed)+1))
  elif case in ('next_reset', 'first_photo') or case.endswith('_exact'):
    data = bench.bulk_stream(None, bytes(32), planes, guard, [output.tobytes()]*2, {})
    assert sent == list(range(1, resets+4)) and data['warmup']['roundtrip_ms'][slow-1] == (239 if tagged or bounded else 237)
    assert data['first_ms'] == (21 if case == 'first_photo' else 1)
  else:
    reason = {'late_reset': 'Bulk deadline exceeded', 'late_guard': 'Abandoned bulk session',
              'invalid_service': 'Bulk transaction exceeded budget'}
    with pytest.raises(RuntimeError, match=reason['invalid_service' if masked or tagged or bounded else case]):
      bench.bulk_stream(None, bytes(32), planes, guard, [output.tobytes()]*2, {})
    assert sent == list(range(1, slow+1))


@pytest.mark.parametrize('replacement', ['missing', 'directory', 'symlink'])
def test_bulk_unclaimed_interface_must_survive_scan(monkeypatch, agnos_host, replacement):
  net, ai = agnos_host
  original = type(net).read_text

  def read_text(path, *args, **kwargs):
    value = original(path, *args, **kwargs)
    if path == ai.parent / 'devnum':
      moved = ai.rename(ai.with_name('absent'))
      if replacement == 'directory':
        ai.mkdir()
      elif replacement == 'symlink':
        ai.symlink_to(moved)
    return value

  monkeypatch.setattr(type(net), 'read_text', read_text)
  with pytest.raises(ValueError, match='binding changed'):
    bench.bulk_target(net, (0x04d8, 0x1234))
