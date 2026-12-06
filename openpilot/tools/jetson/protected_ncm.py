"""Explicit DATA configuration, volatile units and USB-only address recovery.

No APP/SETUP writes, NM profiles, default routes, gadget changes or model enable.
The protected updater replays DATA configuration before the existing services.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import shlex
import socket
import subprocess
import tempfile
import threading
import time
import stat

ROOT = Path('/opt/carrot-jetlink')
RUN = Path('/run')
NET = Path('/sys/class/net')
TAG = '# NEXO protected NCM v1\n'
UNIT = 'nexo-jetson-ncm.service'
BOOT_UNIT = 'carrot-jetlink-boot-display.service'
XORG_UNIT = 'carrot-jetlink-xorg.service'
LOCAL, PEER = '192.168.100.250', '192.168.100.127'


def configuration(interface, model_sha256, display_only=False):
  value = {'format': 1, 'transport': 'ncm-tcp', 'interface': interface, 'model_sha256': model_sha256}
  if display_only:
    value['display_only'] = True
  validate(value)
  return value


def validate(value):
  if (not isinstance(value, dict) or set(value) - {'format', 'transport', 'interface', 'model_sha256', 'display_only'}
      or not {'format', 'transport', 'interface', 'model_sha256'} <= set(value)
      or ('display_only' in value and value['display_only'] is not True)
      or value['format'] != 1 or value['transport'] != 'ncm-tcp'
      or re.fullmatch(r'[a-zA-Z0-9_.:-]{1,15}', str(value['interface'])) is None
      or value['interface'] in ('.', '..') or re.fullmatch('[0-9a-f]{64}', str(value['model_sha256'])) is None):
    raise ValueError('Invalid protected NCM configuration')
  return value


def config_path(root=ROOT):
  return root / 'updates/nexo-ncm.json'


def load(root=ROOT):
  path = config_path(root)
  if not path.exists():
    return None
  if path.is_symlink() or path.stat().st_size > 4096:
    raise ValueError('Unsafe protected NCM configuration')
  return validate(json.loads(path.read_bytes()))


def run(*args, timeout=5):
  return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=timeout,
                                 env={**os.environ, 'LC_ALL': 'C'}).strip()


def write(path, value, mode=0o644):
  """Atomic RAM files only; persistent DATA writes use protected_install.store."""
  if not path.resolve().is_relative_to(RUN.resolve()) or any(parent.is_symlink() for parent in path.parents if parent.is_relative_to(RUN)):
    raise ValueError('NCM runtime writes must stay inside /run without symlink parents')
  path.parent.mkdir(parents=True, exist_ok=True)
  if path.is_symlink():
    raise ValueError(f'Refusing symlink {path}')
  with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
    temporary = Path(stream.name)
    stream.write(value.encode())
  try:
    temporary.chmod(mode)
    os.replace(temporary, path)
  finally:
    temporary.unlink(missing_ok=True)


def read_json(path, default):
  try:
    if path.is_symlink() or path.stat().st_size > 65536:
      raise ValueError('Unsafe NCM state file')
    return json.loads(path.read_bytes())
  except FileNotFoundError:
    return default


def usb_device(interface):
  net = NET / interface
  if (net / 'device/driver').resolve().name != 'cdc_ncm':
    raise ValueError(f'{interface} is not cdc_ncm')
  for parent in (net / 'device').resolve().parents:
    if (parent / 'idVendor').is_file() and (parent / 'idProduct').is_file():
      if (parent / 'idVendor').read_text().strip().lower() == '04d8' and (parent / 'idProduct').read_text().strip().lower() == '1234':
        return str(parent)
      break
  raise ValueError(f'{interface} is not the verified 04d8:1234 comma USB device')


class NcmDeviceUnavailable(ValueError):
  """No verified Comma interface has enumerated yet."""


def discover(preferred):
  if (NET / preferred).exists():
    usb_device(preferred)  # A reused name must not admit Ethernet/Wi-Fi/TURZX.
    return preferred
  candidates = []
  for path in NET.glob('*'):
    try:
      usb_device(path.name)
      candidates.append(path.name)
    except (OSError, ValueError):
      continue
  if not candidates:
    raise NcmDeviceUnavailable('Waiting for verified 04d8:1234 cdc_ncm interface')
  if len(candidates) != 1:
    raise ValueError(f'Expected one comma cdc_ncm device; found {candidates}')
  return candidates[0]


def ip_json(*args):
  value = json.loads(run('ip', '-j', '-4', *args))
  if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
    raise ValueError('Invalid ip JSON')
  return value


def signature(value):
  return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def network_once(value):
  validate(value)
  interface = discover(value['interface'])
  index, device = socket.if_nametoindex(interface), usb_device(interface)
  links = json.loads(run('ip', '-j', 'link', 'show', 'dev', interface))
  if (not isinstance(links, list) or len(links) != 1 or links[0].get('ifname') != interface
      or links[0].get('ifindex') != index or not isinstance(links[0].get('flags'), list)):
    raise ValueError('NCM interface disappeared during link inspection')
  rows = ip_json('addr', 'show', 'dev', interface)
  if rows and (len(rows) != 1 or rows[0].get('ifname') != interface):
    raise ValueError('NCM interface disappeared during address inspection')
  addresses = rows[0].get('addr_info', []) if rows else []
  if not isinstance(addresses, list) or any(not isinstance(row, dict) for row in addresses):
    raise ValueError('Invalid NCM address information')
  if any(row.get('local') == LOCAL and row.get('prefixlen') != 24 for row in addresses):
    raise ValueError('Existing NCM local address has an unexpected prefix')
  managed = run('nmcli', '-g', 'GENERAL.NM-MANAGED', 'device', 'show', interface)
  if managed not in ('yes', 'no'):
    raise ValueError('Cannot establish NetworkManager ownership')
  routes = ip_json('route', 'show', 'exact', PEER + '/32')
  if routes and (len(routes) != 1 or routes[0].get('dev') != interface or routes[0].get('gateway')
                 or routes[0].get('prefsrc', LOCAL) != LOCAL):
    raise ValueError('A conflicting peer host route exists; refusing to overwrite it')
  leases_path = RUN / 'nexo-ncm-leases.json'
  leases = read_json(leases_path, {})
  before = signature(leases)
  for old_key, old in list(leases.items()):
    try:
      present = socket.if_nametoindex(old['interface']) == old['index'] and usb_device(old['interface']) == old['device']
    except (OSError, ValueError):
      present = False
    if not present:
      del leases[old_key]  # The removed kernel device cannot retain an address/route.
  key = f'{interface}:{index}'
  lease = leases.setdefault(key, {'interface': interface, 'index': index, 'device': device,
                                 'managed': managed, 'up': 'UP' in links[0]['flags'],
                                 'address_added': not any(a.get('local') == LOCAL and a.get('prefixlen') == 24 for a in addresses),
                                 'route_added': not routes, 'original_host_route': bool(routes)})
  if lease['device'] != device:
    raise ValueError('NCM ifindex was reused by a different USB device')
  # Record intent before mutation, including a failure halfway through setup.
  if signature(leases) != before or not leases_path.exists():
    write(leases_path, json.dumps(leases), 0o600)
  if usb_device(interface) != device or socket.if_nametoindex(interface) != index:
    raise ValueError('NCM interface changed before setup')
  if managed == 'yes':
    run('nmcli', 'device', 'set', interface, 'managed', 'no')
  def same_device():
    if usb_device(interface) != device or socket.if_nametoindex(interface) != index:
      raise ValueError('NCM interface changed during setup')
  same_device()
  if 'UP' not in links[0]['flags']:
    run('ip', 'link', 'set', 'dev', interface, 'up')
  # NM may remove its old address while relinquishing the device. Read again.
  current = ip_json('addr', 'show', 'dev', interface)
  present = any(a.get('local') == LOCAL and a.get('prefixlen') == 24 for row in current for a in row.get('addr_info', []))
  same_device()
  if not present:
    run('ip', 'addr', 'add', LOCAL + '/24', 'dev', interface, 'noprefixroute')
  if not ip_json('route', 'show', 'exact', PEER + '/32'):
    same_device()
    if lease['original_host_route']:
      raise ValueError('The original peer host route disappeared; refusing to replace its ownership')
    run('ip', 'route', 'add', PEER + '/32', 'dev', interface, 'src', LOCAL, 'proto', '186')
  if socket.if_nametoindex(interface) != index or usb_device(interface) != device:
    raise ValueError('NCM interface changed after setup')
  route = ip_json('route', 'get', PEER, 'from', LOCAL)
  if len(route) != 1 or route[0].get('dev') != interface or route[0].get('gateway'):
    raise ValueError('NCM peer does not have a direct USB route')
  carrier = (NET / interface / 'carrier').read_text().strip()
  return {'state': 'ready' if carrier == '1' else 'waiting_usb', 'interface': interface,
          'configured_interface': value['interface'], 'interface_renamed': interface != value['interface'],
          'interface_index': index, 'carrier': carrier,
          'updated': time.monotonic(), 'configuration': signature(value), 'error': ''}


def restore_network():
  path = RUN / 'nexo-ncm-leases.json'
  leases = read_json(path, {})
  for key, lease in list(leases.items()):
    interface = lease['interface']
    try:
      same = (socket.if_nametoindex(interface) == lease['index'] and usb_device(interface) == lease['device'])
    except (OSError, ValueError):
      same = False
    if same:
      routes = ip_json('route', 'show', 'exact', PEER + '/32')
      if lease['route_added'] and any(row.get('dev') == interface and str(row.get('protocol')) == '186' for row in routes):
        run('ip', 'route', 'del', PEER + '/32', 'dev', interface, 'proto', '186')
      if lease['address_added']:
        addresses = ip_json('addr', 'show', 'dev', interface)
        if any(a.get('local') == LOCAL and a.get('prefixlen') == 24 for row in addresses for a in row.get('addr_info', [])):
          run('ip', 'addr', 'del', LOCAL + '/24', 'dev', interface)
      if not lease['up']:
        run('ip', 'link', 'set', 'dev', interface, 'down')
      run('nmcli', 'device', 'set', interface, 'managed', lease['managed'])
    del leases[key]
    write(path, json.dumps(leases), 0o600)
  path.unlink(missing_ok=True)


def unit_files(root, value):
  base = '/opt/carrot-jetlink'
  command = (f'{base}/venv/bin/python {base}/current/tools/jetlink/server.py --backend trt --transport tcp '
             + f'--host {LOCAL} --port 5599 --cache {base}/cache --control-socket {base}/control.sock')
  server = f'''{TAG}[Unit]
After=nexo-jetson-ncm.service
[Service]
ExecStart=
ExecStart={command}
Environment=NEXO_JETLINK_TRANSPORT=ncm-tcp
Environment=NEXO_JETLINK_USB_IFACE={value['interface']}
Environment=NEXO_JETLINK_MODEL_SHA256={value['model_sha256']}
Environment=NEXO_JETLINK_DISPLAY_ONLY={int(value.get('display_only', False))}
AmbientCapabilities=CAP_NET_RAW
CapabilityBoundingSet=CAP_NET_RAW
NoNewPrivileges=yes
'''
  worker = f'''{TAG}[Unit]
After=NetworkManager.service carrot-protected-storage.service
Before=carrot-jetlink.service
[Service]
Type=simple
User=root
ExecStart=/usr/bin/python3 {base}/updater/nexo_ncm.py network
Restart=on-failure
RestartSec=2
'''
  return {RUN / 'systemd/system/carrot-jetlink.service.d/nexo-ncm.conf': server,
          RUN / ('systemd/system/' + UNIT): worker}


def owned_file(path):
  if path.is_symlink() or (path.exists() and not path.read_text().startswith(TAG)):
    raise ValueError(f'Unknown runtime override: {path}')


def unit_settings(text):
  """Read merged systemctl cat output, including list resets and continuations."""
  values = {}
  for line in text.replace('\\\n', '').splitlines():
    line = line.strip()
    if not line or line.startswith(('#', ';', '[')) or '=' not in line:
      continue
    key, value = line.split('=', 1)
    key, value = key.strip(), value.strip()
    if not value:
      # systemd resets the entire condition/assert list, not just this key.
      family = 'Condition' if key.startswith('Condition') else 'Assert' if key.startswith('Assert') else None
      if family:
        for previous in list(values):
          if previous.startswith(family):
            del values[previous]
      values[key] = []
    else:
      values.setdefault(key, []).append(value)
  return values


def xorg_files(root):
  path = RUN / f'systemd/system/{XORG_UNIT}.d/nexo-runtime.conf'
  release = root / 'current'
  # New bundles keep APP's original path. Older NEXO releases only have the
  # helper under carrot-server: repair that path in RAM during rollback too.
  if ((release / 'NEXO_RUNTIME.json').is_file() and
      not (release / 'tools/jetlink/xorg_auth.py').is_file()):
    if not (release / 'carrot-server/tools/jetlink/xorg_auth.py').is_file():
      raise ValueError('Selected release has no Xorg authorization helper')
    commands = unit_settings(run('systemctl', 'cat', XORG_UNIT)).get('ExecStartPre', [])
    expected = '/usr/bin/python3 /opt/carrot-jetlink/current/tools/jetlink/xorg_auth.py jetlink'
    replacement = expected.replace('/current/tools/', '/current/carrot-server/tools/')
    if commands not in ([expected], [replacement]):
      raise ValueError('Unknown Xorg pre-start commands; refusing to discard them')
    return {path: TAG + '[Service]\nExecStartPre=\nExecStartPre=' + replacement + '\n'}
  return {path: ''}


def configure_xorg(root, enabled=True):
  files = xorg_files(root) if enabled else {RUN / f'systemd/system/{XORG_UNIT}.d/nexo-runtime.conf': ''}
  for path, text in files.items():
    owned_file(path)
    if text:
      write(path, text)
    else:
      path.unlink(missing_ok=True)


def check_service_prerequisites(release):
  """Evaluate candidate paths and current conditions without starting/stopping units."""
  pending = ['carrot-jetlink.service', 'carrot-jetlink-hud.service', XORG_UNIT, 'carrot-protected-storage.service']
  checked = []
  while pending:
    unit = pending.pop(0)
    if unit in checked:
      continue
    load_state = run('systemctl', 'show', unit, '-p', 'LoadState', '--value')
    if load_state != 'loaded':
      raise RuntimeError(f'{unit}: LoadState={load_state}')
    settings = unit_settings(run('systemctl', 'cat', unit))
    required = set(run('systemctl', 'show', unit, '-p', 'Requires', '--value').split())
    if unit == 'carrot-jetlink-hud.service' and not {'carrot-protected-storage.service', XORG_UNIT} <= required:
      raise ValueError('Protected HUD storage/Xorg dependencies are missing')
    if unit == 'carrot-jetlink-hud.service':
      after = set(run('systemctl', 'show', unit, '-p', 'After', '--value').split())
      if not {'carrot-protected-storage.service', XORG_UNIT} <= after:
        raise ValueError('Protected HUD must start after storage and Xorg')
    pending.extend(sorted(name for name in required if name.startswith('carrot-') or name == 'nvpmodel.service'))
    conditions = []
    for key, values in settings.items():
      if key.startswith(('Condition', 'Assert')):
        # Preserve OR trigger groups across different Condition keys too.
        conditions.extend(key + '=' + value.replace('/opt/carrot-jetlink/current', str(release)) for value in values)
      elif key in ('ExecStart', 'ExecStartPre'):
        for value in values:
          for argument in shlex.split(value):
            if argument.startswith('/opt/carrot-jetlink/current/'):
              relative = argument.removeprefix('/opt/carrot-jetlink/current/')
              if not (release / relative).is_file():
                raise ValueError(f'{unit}: candidate entry point missing: {relative}')
    if conditions:
      try:
        run('systemd-analyze', 'condition', *conditions)
      except subprocess.SubprocessError as error:
        raise RuntimeError(f'{unit}: failed start conditions {conditions}: {getattr(error, "output", "")}') from error
    checked.append(unit)
  return checked


def panel_files(root):
  paths = {RUN / f'systemd/system/{unit}.d/nexo-panel.conf': ''
           for unit in (BOOT_UNIT, 'carrot-jetlink-hud.service')}
  # Rollback to an older release restores APP's original boot screen.
  if (root / 'current/openpilot/tools/jetson/boot_display.py').is_file():
    shared = (TAG + f'# release: {(root / "current").resolve().name}\n[Service]\nUser=jetlink\nRuntimeDirectory=carrot-jetlink-display\n'
              'RuntimeDirectoryMode=0700\nRuntimeDirectoryPreserve=yes\nEnvironment=NEXO_PANEL_OWNER=1\n')
    paths[RUN / f'systemd/system/{BOOT_UNIT}.d/nexo-panel.conf'] = (
      TAG + '[Unit]\nRequires=carrot-protected-storage.service\nAfter=carrot-protected-storage.service\n' + shared +
      'ExecStart=\nExecStart=/opt/carrot-jetlink/venv/bin/python '
      '/opt/carrot-jetlink/current/tools/jetlink/boot_display.py\n')
    paths[RUN / 'systemd/system/carrot-jetlink-hud.service.d/nexo-panel.conf'] = shared + (
      'WorkingDirectory=/run/carrot-jetlink-display\n'
      'ExecStart=\nExecStart=/opt/carrot-jetlink/venv/bin/python '
      '/opt/carrot-jetlink/current/tools/jetlink/hud.py\n')
  return paths


def configure_panel(root, enabled=True):
  files = panel_files(root)
  for path in files:
    owned_file(path)
  changed = any((text if enabled else '') != (path.read_text() if path.exists() else '')
                for path, text in files.items())
  if not changed:
    return False
  # Stop the immutable old process before admitting DATA's new lock protocol.
  run('systemctl', 'stop', BOOT_UNIT, timeout=30)
  for path, text in files.items():
    if enabled and text:
      write(path, text)
    else:
      path.unlink(missing_ok=True)
  return True


def check_runtime_files(root, value):
  for path in (*unit_files(root, value), *panel_files(root), RUN / f'systemd/system/{XORG_UNIT}.d/nexo-runtime.conf'):
    owned_file(path)


def activate(root=ROOT, wait=False):
  value = load(root)
  if value is None:
    return
  check_runtime_files(root, value)
  configure_xorg(root)
  panel_changed = configure_panel(root)
  for path, text in unit_files(root, value).items():
    write(path, text)
  run('systemctl', 'daemon-reload')
  run('systemctl', 'start', UNIT, timeout=30)
  if panel_changed:
    run('systemctl', 'start', BOOT_UNIT, timeout=30)
  if wait:
    started = time.monotonic()
    while time.monotonic() - started < 15:
      status = read_json(RUN / 'nexo-ncm-status.json', {})
      if (status.get('state') == 'ready' and status.get('configuration') == signature(value)
          and status.get('updated', 0) >= started and 0 <= time.monotonic() - status.get('updated', 0) < 3):
        return
      time.sleep(.25)
    raise RuntimeError('Protected NCM network did not become ready; inspect /run/nexo-ncm-status.json')


def deactivate(root=ROOT):
  configure_xorg(root, enabled=False)
  panel_changed = configure_panel(root, enabled=False)
  files = unit_files(root, configuration('unused', '0' * 64))
  for path in files:
    owned_file(path)
  if (RUN / ('systemd/system/' + UNIT)).exists():
    run('systemctl', 'stop', UNIT, timeout=30)
  restore_network()
  for path in files:
    path.unlink(missing_ok=True)
  (RUN / 'nexo-ncm-status.json').unlink(missing_ok=True)
  run('systemctl', 'daemon-reload')
  if panel_changed:
    run('systemctl', 'start', BOOT_UNIT, timeout=30)


def check_listener(timeout=30):
  deadline = time.monotonic() + timeout
  endpoint = re.compile(re.escape(LOCAL) + r'(?:%[A-Za-z0-9_.:-]+)?:5599\Z')
  while True:
    try:
      pid = run('systemctl', 'show', 'carrot-jetlink.service', '-p', 'MainPID', '--value')
      listeners = run('ss', '-H', '-ltnp', 'sport', '=', ':5599')
      if pid.isdigit() and int(pid) > 0 and any(
          len(row := line.split()) >= 4 and endpoint.fullmatch(row[3]) and f'pid={pid},' in line for line in listeners.splitlines()):
        return
    except (OSError, subprocess.SubprocessError):
      pass
    if time.monotonic() >= deadline:
      raise RuntimeError('The NEXO service does not own the dedicated USB TCP listener')
    time.sleep(.5)


# Read-only per-interface statistics. A high carrier does not establish
# data integrity; counters are cumulative driver observations, not packet loss.
NCM_COUNTERS = ('rx_packets', 'rx_errors', 'rx_dropped', 'rx_length_errors',
                'rx_crc_errors', 'rx_frame_errors', 'rx_fifo_errors',
                'rx_over_errors', 'tx_packets', 'tx_errors', 'tx_dropped', 'rx_bytes', 'tx_bytes')


def usb_topology(device):
  """Read the verified USB device and ancestor hubs; never reconfigure them."""
  chain = []
  for path in (Path(device), *Path(device).parents):
    try:
      values = {}
      for key in ('idVendor', 'idProduct', 'speed', 'bDeviceClass', 'busnum', 'devnum', 'devpath'):
        raw = (path / key).read_text().strip() if (path / key).is_file() else ''
        if re.fullmatch(r'[a-zA-Z0-9_.-]{1,32}', raw):
          values[key] = raw
      if 'idVendor' in values and 'idProduct' in values:
        chain.append({'node': path.name, **values})
    except OSError:
      continue
    if len(chain) >= 8:
      break
  return chain


def error_observation(counters):
  """Classify measured counter changes, not their physical cause."""
  delta = counters.get('delta') or {}
  keys = ('rx_length_errors', 'rx_crc_errors', 'rx_frame_errors', 'rx_fifo_errors', 'rx_over_errors')
  changed = {k: v for k, v in delta.items() if k in (*keys, 'rx_errors', 'rx_dropped', 'tx_errors', 'tx_dropped') and v > 0}
  if not changed:
    return None
  if delta.get('rx_errors', 0):
    if any(delta.get(k, 0) for k in keys):
      kind = 'rx_subcounter_increase'
    elif all(k in delta for k in keys):
      kind = 'rx_aggregate_only'
    else:
      kind = 'rx_subcounters_incomplete'
  else:
    kind = 'other_counter_increase'
  return {'sample_mono': counters['sample_mono'], 'interface_index': counters.get('interface_index'),
          'interval_s': counters.get('interval_s'), 'classification': kind, 'delta': changed,
          'rx_packets_delta': delta.get('rx_packets'), 'tx_packets_delta': delta.get('tx_packets'),
          'root_cause_confirmed': False}


def ncm_counter_sample(status, previous, now):
  interface, index = status.get('interface'), status.get('interface_index')
  unavailable = {'state': 'unavailable', 'sample_mono': now}
  if (status.get('state') != 'ready' or status.get('carrier') != '1'
      or not isinstance(interface, str) or type(index) is not int
      or re.fullmatch(r'[a-zA-Z0-9_.:-]{1,15}', interface) is None
      or interface in ('.', '..')):
    return unavailable
  try:
    device = usb_device(interface)
    if socket.if_nametoindex(interface) != index:
      return unavailable
    values = {}
    for key in NCM_COUNTERS:
      try:
        value = int((NET / interface / 'statistics' / key).read_text().strip())
        if value >= 0:
          values[key] = value
      except (OSError, ValueError):
        pass
    # Linux CDC-NCM ABI; inspect only. Do not change NTB size, timer or USB PM.
    ncm_parameters = {}
    for key in ('rx_max', 'tx_max', 'min_tx_pkt', 'tx_timer_usecs', 'ndp_to_end',
                'dwNtbInMaxSize', 'dwNtbOutMaxSize', 'wNtbOutMaxDatagrams',
                'wNdpInAlignment', 'wNdpOutAlignment', 'wNdpInDivisor', 'wNdpOutDivisor',
                'wNdpInPayloadRemainder', 'wNdpOutPayloadRemainder', 'bmNtbFormatsSupported'):
      try:
        raw = (NET / interface / 'cdc_ncm' / key).read_text().strip()
        if re.fullmatch(r'(?:[0-9]{1,12}|0x[0-9a-fA-F]{1,8}|[YN])', raw):
          ncm_parameters[key] = raw
      except OSError:
        pass
    usb_parameters = {}
    for key in ('speed', 'busnum', 'devnum', 'devpath', 'power/control', 'power/runtime_status', 'power/autosuspend_delay_ms'):
      try:
        raw = (Path(device) / key).read_text().strip()
        if re.fullmatch(r'[a-zA-Z0-9_.-]{1,32}', raw):
          usb_parameters[key] = raw
      except OSError:
        pass
    if (socket.if_nametoindex(interface) != index or usb_device(interface) != device
        or (NET / interface / 'carrier').read_text().strip() != '1'
        or not all(k in values for k in ('rx_errors', 'rx_packets'))):
      return unavailable
  except (OSError, ValueError):
    return unavailable
  result = {'state': 'baseline', 'sample_mono': now, 'interface': interface,
            'interface_index': index, 'device': device, 'totals': values,
            'ncm_parameters': ncm_parameters, 'usb_parameters': usb_parameters,
            'usb_topology': usb_topology(device)}
  if (not previous or previous.get('interface') != interface
      or previous.get('interface_index') != index or previous.get('device') != device):
    return result
  elapsed = now - previous['sample_mono']
  old = previous['totals']
  if elapsed <= 0 or elapsed > 15:
    return {**result, 'state': 'baseline_gap'}
  common = values.keys() & old.keys()
  if not {'rx_errors', 'rx_packets'} <= common or any(values[k] < old[k] for k in common):
    return {**result, 'state': 'counter_reset'}
  delta = {k: values[k] - old[k] for k in sorted(common)}
  return {**result, 'state': 'rx_errors_increasing' if delta['rx_errors'] else 'no_new_rx_errors',
          'interval_s': elapsed, 'delta': delta, 'rx_errors_per_s': delta['rx_errors'] / elapsed,
          'rx_bytes_per_s': delta['rx_bytes'] / elapsed if 'rx_bytes' in delta else None,
          'tx_bytes_per_s': delta['tx_bytes'] / elapsed if 'tx_bytes' in delta else None}


def worker_source_digest():
  # Capture once per process, before a later update can replace the bridge.
  try:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
  except OSError:
    return None


def worker_revision_status(root=ROOT):
  """Read-only attestation of the last live worker sample, not just its file."""
  expected = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
  status = read_json(RUN / 'nexo-ncm-status.json', {})
  if not isinstance(status, dict):
    status = {}
  age = time.monotonic() - status.get('updated', -1) if type(status.get('updated')) in (float, int) else -1
  live = status.get('worker_sha256')
  pid = status.get('worker_pid')
  fresh = 0 <= age < 5 and status.get('state') == 'ready'
  verified = fresh and live == expected and type(pid) is int and pid > 0
  return {'state': 'verified' if verified else 'reboot_required',
          'verified': verified, 'expected_sha256': expected,
          'observed_sha256': live if isinstance(live, str) else None,
          'worker_pid': pid if type(pid) is int else None,
          'fresh': fresh}


def network_loop(root=ROOT):
  started = time.monotonic()
  source_digest = worker_source_digest()
  first_ready = None
  last_state = None
  last_observed = started
  boot_wait = {'waiting_interface': 0., 'waiting_usb': 0., 'error': 0., 'unobserved': 0.}
  last_ready_index = None
  ready_since = None
  outage_since = None
  last_outage_s = None
  carrier_losses = 0
  interface_changes = 0
  recoveries = 0
  previous_counters = None
  error_history = []
  running = [True]
  def stop(*args):
    running[0] = False
  signal.signal(signal.SIGTERM, stop)
  signal.signal(signal.SIGINT, stop)
  try:
    while running[0]:
      try:
        value = load(root)
        if value is None:
          break
        status = network_once(value)
      except NcmDeviceUnavailable as error:
        status = {'state': 'waiting_interface', 'updated': time.monotonic(), 'error': str(error)}
      except (OSError, ValueError, subprocess.SubprocessError) as error:
        status = {'state': 'error', 'updated': time.monotonic(), 'error': f'{type(error).__name__}: {error}'[:400]}
      now = time.monotonic()
      if first_ready is None:
        key = last_state if last_state in boot_wait else 'unobserved'
        boot_wait[key] += max(0., now-last_observed)
      last_observed = now
      if status['state'] == 'ready':
        index = status.get('interface_index')
        changed = last_ready_index is not None and index != last_ready_index
        if changed:
          interface_changes += 1
        if first_ready is None:
          first_ready = now - started
        elif last_state != 'ready' or changed:
          recoveries += 1
        if last_state != 'ready' or changed:
          ready_since = now
        if outage_since is not None:
          last_outage_s = max(0., now - outage_since)
          outage_since = None
        last_ready_index = index
      else:
        if last_state == 'ready':
          ready_since = None
          outage_since = now
        if last_state != 'waiting_usb' and status['state'] == 'waiting_usb':
          carrier_losses += 1
      last_state = status['state']
      status.update(first_ready_delay_s=first_ready, boot_wait_observed_s=dict(boot_wait), ready_recoveries=recoveries,
                    carrier_loss_observations=carrier_losses, interface_changes=interface_changes,
                    ready_duration_s=None if ready_since is None else max(0., now-ready_since),
                    outage_duration_s=None if outage_since is None else max(0., now-outage_since),
                    last_outage_s=last_outage_s)
      counters = ncm_counter_sample(status, previous_counters, now)
      status['data_counters'] = counters
      event = error_observation(counters)
      if event is not None:
        error_history.append(event)
        del error_history[:-32]
      status['data_error_history'] = list(error_history)
      status['worker_sha256'] = source_digest
      status['worker_pid'] = os.getpid()
      previous_counters = counters if 'totals' in counters else None
      write(RUN / 'nexo-ncm-status.json', json.dumps(status))
      time.sleep(2)
  finally:
    restore_network()


# The factory volatile /var can accumulate hundreds of MiB of rebuildable
# APT metadata. Only reclaim cache files that actually occupy that tmpfs.
# Do not change package configuration, disable timers, remove locks, or touch
# the protected APP, SETUP, dpkg database or NVIDIA gadget backing image.
VOLATILE = Path('/run/carrot-volatile')
APT_MIN_AVAILABLE = 13 * 1024**3 // 2
APT_MIN_RECLAIM = 256 * 1024**2


def apt_mount(path):
  rows = json.loads(run('findmnt', '-J', '-o', 'TARGET,FSTYPE,OPTIONS', '-T', str(path)))['filesystems']
  if len(rows) != 1:
    raise ValueError('Ambiguous APT mount')
  return rows[0]


def apt_cache_view(visible, upper, volatile=VOLATILE):
  """Require a direct RAM bind or the exact reviewed overlay upper directory."""
  if any(p.is_symlink() for p in (visible, *visible.parents, upper, *upper.parents)):
    raise ValueError('Symlink in APT cache path')
  if not visible.is_dir() or not upper.is_dir() or not upper.is_relative_to(volatile):
    raise ValueError('Missing APT volatile directory')
  ram = apt_mount(volatile)
  if ram['fstype'] != 'tmpfs' or Path(ram['target']) != volatile or upper.stat().st_dev != volatile.stat().st_dev:
    raise ValueError('APT cache upper is not the factory tmpfs')
  mount = apt_mount(visible)
  if mount['fstype'] == 'tmpfs' and visible.samefile(upper):
    return
  if mount['fstype'] == 'overlay':
    options = dict(item.split('=', 1) for item in mount['options'].split(',') if '=' in item)
    relative = visible.relative_to(Path(mount['target']))
    if 'upperdir' in options and Path(options['upperdir']) / relative == upper:
      return
  raise ValueError('Unverified APT volatile cache view')


def apt_cache_candidates(lists, cache):
  # These are downloaded indices and generated binary caches, never packages,
  # lock files, partial downloads, credentials or dpkg status.
  return [p for p in lists.glob('ports.ubuntu.com_ubuntu-ports_dists_jammy*')
          if p.is_file() and not p.is_symlink()] + [
            p for p in (cache / 'pkgcache.bin', cache / 'srcpkgcache.bin')
            if p.is_file() and not p.is_symlink()]


def apt_memory_available():
  with open('/proc/meminfo') as stream:
    for line in stream:
      if line.startswith('MemAvailable:'):
        return int(line.split()[1]) * 1024
  raise ValueError('MemAvailable missing')


def apt_processes():
  names = {'apt', 'apt-get', 'apt-cache', 'aptitude', 'apt-helper', 'apt.systemd.dail',
           'dpkg', 'unattended-upgr', 'packagekitd'}
  found = set()
  for path in Path('/proc').glob('[0-9]*/comm'):
    try:
      name = path.read_text().strip()
      if name in names:
        found.add(name)
    except (FileNotFoundError, ProcessLookupError):
      continue
  return found


def apt_packagekit_idle_quit():
  """Never activate PackageKit or terminate an active transaction."""
  base = ('busctl', '--system', '--auto-start=no', 'call',
          'org.freedesktop.PackageKit', '/org/freedesktop/PackageKit', 'org.freedesktop.PackageKit')
  try:
    reply = run(*base, 'GetTransactionList', timeout=3)
    if reply != 'ao 0':
      return 'packagekit_busy' if re.fullmatch(r'ao [1-9][0-9]*(?: .*)?', reply) else 'packagekit_unconfirmed'
    run(*base, 'SuggestDaemonQuit', timeout=3)
    return 'packagekit_quit_requested'
  except (OSError, subprocess.SubprocessError, ValueError):
    return 'packagekit_unconfirmed'


def apt_owned_regular(info):
  return stat.S_ISREG(info.st_mode) and info.st_uid == 0 and info.st_nlink == 1


def apt_owned_directory(path):
  info = path.lstat()
  return stat.S_ISDIR(info.st_mode) and info.st_uid == 0


def apt_lock_parent(parent, upper, volatile):
  """Validate an existing lock directory, including an uncopied overlay directory."""
  if any(p.is_symlink() for p in (parent, *parent.parents, upper, *upper.parents)):
    raise ValueError('Symlink in APT lock path')
  if not parent.exists() and not upper.exists() and parent.name == upper.name == 'archives':
    # Some protected images omit the rebuildable archives directory entirely.
    # Only provision this exact child of the already verified cache view.
    apt_cache_view(parent.parent, upper.parent, volatile)
    if not apt_owned_directory(parent.parent):
      raise ValueError('Unsafe APT archives parent')
    parent.mkdir(mode=0o755, exist_ok=True)
  if not parent.is_dir() or not apt_owned_directory(parent):
    raise ValueError('Missing or unsafe APT lock directory')
  if upper.exists():
    apt_cache_view(parent, upper, volatile)
    return
  # An existing overlay directory can have no RAM upper until the first write.
  # Verify its parent and exact upper mapping before allowing that copy-up.
  apt_cache_view(parent.parent, upper.parent, volatile)
  mount = apt_mount(parent)
  options = dict(item.split('=', 1) for item in mount['options'].split(',') if '=' in item)
  if (mount['fstype'] != 'overlay' or 'upperdir' not in options
      or Path(options['upperdir']) / parent.relative_to(Path(mount['target'])) != upper):
    raise ValueError('Unverified APT lock directory upper')


def apt_take_lock(stack, lock, upper, volatile, created):
  """Use APT's own POSIX lock file, creating it only in the proven RAM view."""
  import fcntl
  apt_lock_parent(lock.parent, upper.parent, volatile)
  if lock.is_symlink() or upper.is_symlink():
    raise ValueError('Unsafe APT lock symlink')
  flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK
  try:
    fd = os.open(lock, flags)
  except FileNotFoundError:
    try:
      fd = os.open(lock, flags | os.O_CREAT | os.O_EXCL, 0o640)
      created.append(str(lock))
    except FileExistsError:
      fd = os.open(lock, flags)
  stack.callback(os.close, fd)
  info = os.fstat(fd)
  if not apt_owned_regular(info):
    raise ValueError('Unexpected APT lock identity')
  fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
  apt_cache_view(lock.parent, upper.parent, volatile)
  visible = lock.lstat()
  backing = upper.lstat()
  if (not apt_owned_regular(visible) or not apt_owned_regular(backing)
      or (info.st_dev, info.st_ino) != (visible.st_dev, visible.st_ino)):
    raise ValueError('APT lock replaced or not in verified RAM view')
  # Never remove a lock file, including one created by this worker.
  return fd


def apt_cache_pressure(volatile=VOLATILE, var=Path('/var')):
  from contextlib import ExitStack

  before = apt_memory_available()
  result = {'state': 'not_needed', 'available_before': before, 'removed_bytes': 0,
            'required_available_bytes': APT_MIN_AVAILABLE,
            'shortfall_bytes': max(0, APT_MIN_AVAILABLE - before), 'lock_files_created': []}
  if before >= APT_MIN_AVAILABLE:
    return result
  lists, cache = var / 'lib/apt/lists', var / 'cache/apt'
  upper_lists, upper_cache = volatile / 'var/lib/apt/lists', volatile / 'var/cache/apt'
  # Fresh boot and GPU allocations can leave low headroom with no APT
  # metadata in RAM at all. Do not create cache directories or locks in
  # that case; report observed absence rather than misdiagnose it as APT.
  if (not upper_lists.exists() or not upper_cache.exists()) and volatile.is_dir() and not any(p.is_symlink() for p in
      (volatile, *volatile.parents, lists, *lists.parents, cache, *cache.parents,
       upper_lists, *upper_lists.parents, upper_cache, *upper_cache.parents)):
    for visible, upper in ((lists, upper_lists), (cache, upper_cache)):
      if upper.exists():
        apt_cache_view(visible, upper, volatile)
    ram = apt_mount(volatile)
    if ram['fstype'] == 'tmpfs' and Path(ram['target']) == volatile:
      missing = [str(p) for p in (upper_lists, upper_cache) if not p.exists()]
      if len(missing) == 2:
        return {**result, 'state': 'no_volatile_apt_cache', 'candidate_bytes': 0,
                'missing_volatile_directories': missing}
      if missing:
        return {**result, 'state': 'volatile_cache_incomplete', 'missing_volatile_directories': missing}
  apt_cache_view(lists, upper_lists, volatile)
  apt_cache_view(cache, upper_cache, volatile)
  candidates = apt_cache_candidates(upper_lists, upper_cache)
  def reviewed(p):
    view = (lists if p.parent == upper_lists else cache) / p.name
    a, b = p.lstat(), view.lstat()
    if (not apt_owned_regular(a) or not apt_owned_regular(b) or b.st_size != a.st_size):
      raise ValueError('Unexpected APT cache file identity')
    return view, a.st_blocks * 512
  entries = [reviewed(p) for p in candidates]
  result['candidate_bytes'] = sum(size for _, size in entries)
  if result['candidate_bytes'] < APT_MIN_RECLAIM:
    return {**result, 'state': 'below_reclaim_threshold'}
  processes = apt_processes()
  if processes:
    if processes == {'packagekitd'}:
      # SuggestDaemonQuit may race a new request. Do not reclaim in this pass;
      # the next pass must independently see no process and acquire both locks.
      return {**result, 'state': apt_packagekit_idle_quit(), 'package_processes': sorted(processes)}
    return {**result, 'state': 'package_manager_present', 'package_processes': sorted(processes)}
  try:
    with ExitStack() as stack:
      # APT itself creates missing lock files. Do so only in the reviewed
      # volatile view, never bypass a lock or remove an existing lock inode.
      for lock, upper in ((lists / 'lock', upper_lists / 'lock'),
                          (cache / 'archives/lock', upper_cache / 'archives/lock')):
        apt_take_lock(stack, lock, upper, volatile, result['lock_files_created'])
      processes = apt_processes()
      if processes:
        return {**result, 'state': 'package_manager_present', 'package_processes': sorted(processes)}
      apt_cache_view(lists, upper_lists, volatile)
      apt_cache_view(cache, upper_cache, volatile)
      # Validate the entire set under both locks before deleting any entry.
      entries = [reviewed(p) for p in candidates]
      for view, size in entries:
        view.unlink()
        result['removed_bytes'] += size
  except BlockingIOError:
    return {**result, 'state': 'apt_busy'}
  except (OSError, ValueError, KeyError, TypeError) as error:
    return {**result, 'state': 'reclaim_incomplete' if result['removed_bytes'] else 'lock_or_cache_unconfirmed',
            'error': f'{type(error).__name__}: {error}'[:240], 'available_after': apt_memory_available()}
  after = apt_memory_available()
  result.update(state='reclaimed', available_after=after, available_change_bytes=after - before,
                shortfall_bytes=max(0, APT_MIN_AVAILABLE - after), ai_memory_admission_observed=after >= APT_MIN_AVAILABLE)
  return result


def apt_pressure_loop(stop, root=ROOT):
  # Separate from the two-second NCM loop; a slow package-manager check must
  # never delay address recovery or hold up the boot updater.
  last_reclaim = None
  while not stop.wait(30):
    try:
      value = load(root)
      if value is None or value.get('display_only') is not True:
        continue
      result = apt_cache_pressure()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
      result = {'state': 'skipped', 'error': f'{type(error).__name__}: {error}'[:240]}
    stamp = time.monotonic()
    if result.get('state') in ('reclaimed', 'reclaim_incomplete') and result.get('removed_bytes', 0) > 0:
      last_reclaim = {k: result.get(k) for k in ('state', 'removed_bytes', 'available_before', 'available_after', 'available_change_bytes')}
      last_reclaim['updated'] = stamp
    try:
      write(RUN / 'nexo-apt-pressure.json', json.dumps({**result, 'updated': stamp, 'last_reclaim': last_reclaim}))
    except (OSError, ValueError):
      pass


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('action', choices=('network',))
  parser.parse_args()
  spec = importlib.util.spec_from_file_location('nexo_storage_guard', ROOT / 'updater/nexo_protected.py')
  guard = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(guard)
  guard.storage_guard()
  import fcntl
  with (RUN / 'nexo-ncm-worker.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    stop = threading.Event()
    worker = threading.Thread(target=apt_pressure_loop, args=(stop,), name='nexo-apt-pressure', daemon=True)
    worker.start()
    try:
      network_loop()
    finally:
      stop.set()
      worker.join(timeout=1)


if __name__ == '__main__':
  main()
