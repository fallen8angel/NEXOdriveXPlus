"""Real HTTP routes and companion framing with device I/O simulated explicitly."""
import importlib.util
import ast
import asyncio
import json
import socket
from pathlib import Path
import struct
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
import pytest

from openpilot.selfdrive.carrot.server.services import jetson as status
from openpilot.tools.jetson import carrot, manage
from openpilot.tools.jetson.transport.base import LinkError, LinkTimeout, Message
from openpilot.tools.jetson.transport import protocol as nexd
from openpilot.tools.jetson.retry import UsbRetry

ROOT = Path(__file__).resolve().parents[4]


async def test_lamp_preferences_require_token_and_default_off(api, tmp_path, monkeypatch):
  from openpilot.tools.jetson import lamp_settings
  monkeypatch.setattr(lamp_settings, 'PATH', tmp_path/'prefs')
  app = web.Application()
  app['jetson_status_state'] = {'csrf': 'test-token'}
  path = '/api/jetson/vehicle-lamps'
  app.router.add_get(path, api.vehicle_lamp_settings)
  app.router.add_post(path, api.vehicle_lamp_settings)
  async with TestServer(app) as server, ClientSession() as client:
    url = server.make_url(path)
    defaults = await (await client.get(url)).json()
    assert defaults == dict.fromkeys(lamp_settings.KEYS, False)
    value = {**defaults, 'enabled': True, 'turn': True}
    assert (await client.post(url, json=value)).status == 403
    headers = {'X-Jetson-Token': 'test-token'}
    assert (await client.post(url, json={'enabled': 1}, headers=headers)).status == 400
    assert await (await client.post(url, json=value, headers=headers)).json() == value
    assert await (await client.get(url)).json() == value
# The existing web feature deliberately shares string keys with its parent app.
# Keep that migration advisory visible, while CI still errors on other warnings.
pytestmark = pytest.mark.filterwarnings('default::aiohttp.web_exceptions.NotAppKeyWarning')


@pytest.fixture
def api(monkeypatch, tmp_path):
  # Load the real feature with a namespace parent, without importing unrelated
  # Linux-only feature composition. No native cereal/Params modules are mocked.
  package = ModuleType('jetson_route_tests')
  package.__path__ = [str(ROOT / 'openpilot/selfdrive/carrot/server/features')]
  monkeypatch.setitem(sys.modules, package.__name__, package)
  spec = importlib.util.spec_from_file_location('jetson_route_tests.jetson', Path(package.__path__[0]) / 'jetson.py')
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  monkeypatch.setattr(module, 'CONFIG', tmp_path / 'config.json')
  monkeypatch.delenv('NEXO_JETSON_SSH_TARGET', raising=False)
  monkeypatch.setattr(status, 'DISPLAY_STATUS', tmp_path / 'display.json')
  monkeypatch.setattr(status, 'LINK_STATUS', (tmp_path / 'link.json',))
  monkeypatch.setattr(status, 'MODEL_STATUS', (tmp_path / 'model.json',))
  monkeypatch.setattr(status, 'UDC_ROOT', tmp_path / 'udcs')
  return module


def write(path, record):
  path.write_text(json.dumps(record))


async def test_real_udp_status_survives_invalid_optional_datagram(api):
  state = {'channels': {}}
  arrived = asyncio.Event()
  class Receiver(api._JetsonStatusProtocol):
    def datagram_received(self, data, addr):
      super().datagram_received(data, addr)
      arrived.set()
  loop = asyncio.get_running_loop()
  transport, _ = await loop.create_datagram_endpoint(lambda: Receiver(state), local_addr=('127.0.0.1', 0))
  try:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
      sender.setblocking(False)
      good = {'magic': api.JETSON_STATUS_MAGIC, 'transport': 'usb', 'usb_connected': True, 'hud_connected': True}
      for raw, count in ((json.dumps(good).encode(), 1), (b'{broken', 1), (json.dumps(good).encode(), 2)):
        arrived.clear()
        await loop.sock_sendto(sender, raw, transport.get_extra_info('sockname'))
        await asyncio.wait_for(arrived.wait(), 2)
        assert state['channels']['usb']['packets'] == count
        assert state['channels']['usb']['packet']['hud_connected']
  finally:
    transport.close()
    await asyncio.sleep(0)


def test_independent_channels_and_disconnect(api):
  state = {'channels': {}}
  receiver = api._JetsonStatusProtocol(state)
  receiver.datagram_received(json.dumps({'magic': api.JETSON_STATUS_MAGIC, 'comma_tcp': True, 'yolo_recent': True}).encode(), ('192.0.2.2', 20))
  receiver.datagram_received(json.dumps({'magic': api.JETSON_STATUS_MAGIC, 'transport': 'usb', 'usb_connected': False}).encode(), ('127.0.0.1', 20))
  now = time.monotonic()
  live = status.snapshot(state, now)
  assert live['connected'] and live['status']['comma_connected']
  assert live['status']['ip'] == '192.0.2.2'
  expired = status.snapshot(state, now + 6)
  assert not expired['connected']
  assert 'yolo_recent' not in expired['status'] and 'ip' not in expired['status']
  receiver.datagram_received(json.dumps({'magic': api.JETSON_STATUS_MAGIC, 'transport': 'usb', 'usb_connected': True}).encode(), ('127.0.0.1', 20))
  state['channels']['wifi']['received_mono'] = now - 6
  again = status.snapshot(state)
  assert again['connected'] and again['status']['usb_connected']
  assert again['status']['ip'] == ''


@pytest.mark.parametrize('raw', [b'[]', b'null', b'{"magic":"NEXO_JETSON_STATUS","x":NaN}', b'x'*65537, b'\xff', b'{}'],
                         ids=['array', 'null', 'nan', 'oversized', 'encoding', 'no_magic'])
def test_bad_beacons_do_not_break_receiver(api, raw):
  state = {'channels': {}}
  api._JetsonStatusProtocol(state).datagram_received(raw, ('192.0.2.2', 2))
  assert state['channels'] == {}


def test_remote_cannot_spoof_local_usb(api):
  state = {'channels': {}}
  api._JetsonStatusProtocol(state).datagram_received(b'{"magic":"NEXO_JETSON_STATUS","transport":"usb","usb_connected":true}', ('192.0.2.2', 2))
  assert state['channels'] == {}


async def test_single_receiver_recovers_after_port_owner_exits_and_beacons_expire(api, monkeypatch):
  blocker = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  blocker.bind(('0.0.0.0', 0))
  port = blocker.getsockname()[1]
  monkeypatch.setattr(api, 'JETSON_STATUS_PORT', port)
  app = {'jetson_status_state': {'channels': {}, 'transport': None, 'error': ''}}
  sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  try:
    await api._start_receiver(app)
    state = app['jetson_status_state']
    task = state['receiver_task']
    assert state['transport'] is None and state['error']
    await api._start_receiver(app)
    assert state['receiver_task'] is task
    blocker.close()
    await asyncio.sleep(2.05)  # The existing process recovers automatically.
    assert state['transport'] is not None and state['error'] == ''
    for channel in ('wifi', 'usb', 'usb'):
      sender.sendto(json.dumps({'magic': api.JETSON_STATUS_MAGIC, 'transport': channel,
                                'comma_tcp': True, 'usb_connected': True}).encode(), ('127.0.0.1', port))
    for _ in range(20):
      if state['channels'].get('usb', {}).get('packets') == 2:
        break
      await asyncio.sleep(.01)
    observed = api.beacon_observation(state)
    assert observed['usb']['packets'] == 2 and observed['wifi']['packets'] == 1
    assert status.snapshot(state)['connected']
    assert not status.snapshot(state, time.monotonic() + 6)['connected']
  finally:
    sender.close()
    blocker.close()
    await api._stop_receiver(app)
  assert task.cancelled() and state['transport'] is None


@pytest.mark.parametrize('state_name,stage,severity', [('connecting', 'hello', 'loading'),
                                                    ('loading', 'model', 'loading'),
                                                    ('retrying', 'transport', 'error'),
                                                    ('retrying', 'model', 'error'), ('retrying', 'session', 'error')])
def test_native_progress_and_error_survive_live_wifi_context(api, state_name, stage, severity, monkeypatch):
  now = time.monotonic()
  write(status.LINK_STATUS[0], {'updated': now, 'state': state_name, 'stage': stage,
                               'error': 'g1 owns UDC' if severity == 'error' else '', 'usb_checked': stage == 'hello'})
  result = status.snapshot({'channels': {'wifi': {'packet': {'comma_tcp': True, 'yolo_recent': True},
                                                 'source_ip': '192.0.2.2', 'received_mono': now}}}, now)
  assert result['native_link']['severity'] == severity
  monkeypatch.setattr(api, 'JETLINK_ENABLED', status.LINK_STATUS[0])
  local = api._local_jetlink_state({}, result)
  api._apply_local_jetlink_context(result, local)
  jetlink = next(s for s in result['stages'] if s['id'] == 'jetlink')
  assert jetlink['state'] == ('ERROR' if severity == 'error' else 'WAITING')
  assert result['state'] == ('오류' if severity == 'error' else '연결 중')


def test_host_health_error_beats_model_preparation_progress(api):
  now = time.monotonic()
  write(status.LINK_STATUS[0], {'updated': now, 'state': 'loading', 'stage': 'model'})
  result = status.snapshot({'channels': {'wifi': {'packet': {'host_telemetry': {
    'carrot_health': {'age_s': 0., 'severity': 'error', 'reason': 'host overheating'}}},
    'source_ip': '192.0.2.2', 'received_mono': now}}}, now)
  assert result['state'] == '오류' and result['diagnosis'] == 'host overheating'
  assert result['native_link']['severity'] == 'error'
  assert next(s for s in result['stages'] if s['id'] == 'jetlink')['state'] == 'ERROR'


@pytest.mark.parametrize('value', ['recent', {}, [], True, -1])
def test_invalid_frame_age_cannot_break_status(api, value):
  state = {'channels': {}}
  raw = json.dumps({'magic': api.JETSON_STATUS_MAGIC, 'inference_age_s': value}).encode()
  api._JetsonStatusProtocol(state).datagram_received(raw, ('192.0.2.2', 2))
  result = status.snapshot(state)
  assert result['connected'] and result['status']['camera_frame_seen'] is None


def test_native_health_frame_lease_and_clock(api):
  now = time.monotonic()
  write(status.LINK_STATUS[0], {'updated': now, 'state': 'ready', 'last_infer_monotonic': now,
                               'telemetry_updated': now, 'peer': {'carrot_health': {'age_s': .1,
                               'addresses': [{'address': '192.0.2.3'}]}}})
  write(status.MODEL_STATUS[0], {'updated': now, 'ready': True, 'active': True})
  live = status.snapshot({'channels': {}}, now + .2)
  assert live['connected'] and live['status']['model_active']
  assert live['status']['camera_frame_seen'] is None
  assert live['status']['ip'] == '192.0.2.3'
  assert not status.snapshot({'channels': {}}, now + 4)['connected']
  # Reboot/future timestamps must not stay fresh through max(0, age).
  assert not status.snapshot({'channels': {}}, now - 1)['connected']


def test_native_image_exchange_and_stale_active_flag_are_separate(api):
  now = time.monotonic()
  link = {'updated': now, 'state': 'ready', 'telemetry_updated': now,
          'last_infer_monotonic': now - .1, 'last_camera_tx_mono': now - .1, 'camera_requests_completed': 2}
  write(status.LINK_STATUS[0], link)
  write(status.MODEL_STATUS[0], {'updated': now, 'ready': True, 'active': True})
  result = status.snapshot({'channels': {}}, now)
  assert result['camera_tx_recent'] and result['status']['model_active']
  assert result['recent']['camera_frame_age_s'] is None  # No invented capture timestamp.
  link.update(last_infer_monotonic=now - 4, last_camera_tx_mono=now - 4)
  write(status.LINK_STATUS[0], link)
  result = status.snapshot({'channels': {}}, now)
  assert result['connected'] and not result['camera_tx_recent'] and not result['status']['model_active']


def test_ready_file_without_live_peer_is_not_connection(api):
  now = time.monotonic()
  write(status.LINK_STATUS[0], {'updated': now, 'state': 'ready', 'peer': {'ip': '192.0.2.3'},
                               'telemetry_updated': now - 10})
  assert not status.snapshot({'channels': {}}, now)['connected']


@pytest.mark.parametrize(('speed', 'usb3'), [('super-speed', True), ('super-speed-plus', True), ('high-speed', False), ('full-speed', False)])
def test_negotiated_usb_speed(api, tmp_path, speed, usb3):
  controller = tmp_path / 'udcs' / 'a'
  controller.mkdir(parents=True)
  (controller / 'state').write_text('configured')
  (controller / 'current_speed').write_text(speed)
  assert status.usb_status()['usb3'] is usb3


def test_protocol_never_allows_model_or_shutdown_requests():
  wire = carrot.CompanionWire()
  for kind in (3, 5, 6, 8, 17):
    with pytest.raises(nexd.ProtocolError):
      wire.pack_header(kind, 1, 0)
  raw = wire.pack_header(1, 1, 2)
  assert struct.unpack_from('<IH', raw) == (0x4B4E4C4A, 2)
  with pytest.raises(nexd.ProtocolError):
    wire.unpack_header(nexd.pack_header(1, 2, 0))


def test_legacy_protocol_is_preserved():
  wire = carrot.CompanionWire()
  packet = nexd.pack_header(nexd.Msg.HEARTBEAT, 2, 3)
  wire.unpack_header(packet)
  assert wire.mode == 'nexd'
  assert wire.pack_header(nexd.Msg.HUD, 3, 2) == nexd.pack_header(nexd.Msg.HUD, 3, 2)


def test_carrot_session_sends_only_hello_state_and_existing_hud(monkeypatch, tmp_path):
  sent, records = [], []
  responses = [Message(2, 1, 0, memoryview(b'{"protocol":2,"carrot_host":"jetson","carrot_hud_v1":true,"loaded":"abc"}')),
               Message(13, 2, 0, memoryview(b'{"loaded":"abc"}'))]
  transport = SimpleNamespace(send=lambda kind, seq, parts, **kw: sent.append(kind), recv=lambda timeout: responses.pop(0))
  monkeypatch.setattr(carrot, 'STATUS', tmp_path / 'status.json')
  sock = SimpleNamespace(sendto=lambda raw, addr: records.append(json.loads(raw)))
  turns = iter([True, False])
  packet = json.dumps({'version': 1, 'sent': time.monotonic(), 'events': {}, 'params': {}, 'cameras': {},
                       'mono': {}, 'received': {}, 'alive': {}, 'valid': {}}).encode()
  carrot.session(transport, lambda: next(turns), SimpleNamespace(snapshot=lambda enabled: packet), sock)
  assert sent == [1, 12, 0x4000]
  assert all(value['usb_connected'] and value['model_ready'] and not value['model_active'] for value in records)


def test_carrot_query_timeout_propagates_to_existing_retry(monkeypatch, tmp_path):
  monkeypatch.setattr(carrot, 'STATUS', tmp_path / 'status.json')
  def fail(timeout):
    raise LinkTimeout('detached')
  with pytest.raises(LinkError):
    carrot.session(SimpleNamespace(send=lambda *a, **kw: None, recv=fail), lambda: True, None, None)


@pytest.fixture
async def http(api):
  app = web.Application()
  app['params'] = SimpleNamespace(get_bool=lambda key: False)
  api.register(app)
  # Test the real routes without binding the production UDP port.
  app.on_startup.clear()
  server = TestServer(app)
  await server.start_server()
  async with ClientSession() as client:
    yield app, server, client
  await server.close()


async def test_http_no_jetson_pages_and_status(http):
  _, server, client = http
  for route, text in (('/jetson', 'Jetson 설치 가이드'), ('/jetson/install', '원본 설치 가이드 보기')):
    async with client.get(server.make_url(route)) as response:
      assert response.status == 200 and text in await response.text()
  async with client.get(server.make_url('/api/jetson/status')) as response:
    value = await response.json()
    assert value['ok'] and not value['connected'] and not value['can_restart']


async def test_actions_require_csrf_and_parked_server_state(api, http, monkeypatch):
  app, server, client = http
  calls = []
  async def fake(*args):
    calls.append(args)
    return {'ok': True}
  monkeypatch.setattr(api, 'ssh_action', fake)
  write(api.CONFIG, {'ssh_target': 'configured-jetson'})
  headers = {'X-Jetson-Token': app['jetson_status_state']['csrf']}
  async with client.post(server.make_url('/api/jetson/action'), json={'action': 'restart', 'confirm': True}) as response:
    assert response.status == 403
  async with client.post(server.make_url('/api/jetson/action'), json={'action': 'restart', 'confirm': True}, headers=headers) as response:
    assert response.status == 409
  monkeypatch.setattr(app['params'], 'get_bool', lambda key: key == 'IsOffroad')
  async with client.post(server.make_url('/api/jetson/action'), json={'action': 'restart'}, headers=headers) as response:
    assert response.status == 409
  async with client.post(server.make_url('/api/jetson/action'), json={'action': 'restart', 'confirm': True}, headers=headers) as response:
    assert response.status == 200
  assert calls == [('configured-jetson', 'restart', True)]


@pytest.mark.parametrize('action', ['enable', 'disable', 'probe'])
async def test_lte_controls_require_token_confirmation_offroad_and_idle_update(api, http, monkeypatch, action):
  app, server, client = http
  commands = []
  monkeypatch.setattr(api, '_hud_update_status', lambda: {'stage': 'idle'})
  monkeypatch.setattr(api.lte_share, 'offroad', lambda: False)
  def run(args, **kw):
    commands.append(args)
    value = json.dumps({'internet_dns_verified': False}) if action == 'probe' else 'configured, hardware unverified'
    return SimpleNamespace(returncode=0, stdout=value, stderr='')
  monkeypatch.setattr(api.subprocess, 'run', run)
  url = server.make_url('/api/jetson/lte-share')
  headers = {'X-Jetson-Token': app['jetson_status_state']['csrf']}
  assert (await client.post(url, json={'action': action, 'confirm': True})).status == 403
  assert (await client.post(url, json={'action': action}, headers=headers)).status == 400
  assert (await client.post(url, json={'action': action, 'confirm': True}, headers=headers)).status == 409
  monkeypatch.setattr(api.lte_share, 'offroad', lambda: True)
  monkeypatch.setattr(api, '_hud_update_status', lambda: {'stage': 'installing'})
  assert (await client.post(url, json={'action': action, 'confirm': True}, headers=headers)).status == 409
  assert not commands
  monkeypatch.setattr(api, '_hud_update_status', lambda: {'stage': 'idle'})
  response = await client.post(url, json={'action': action, 'confirm': True}, headers=headers)
  assert response.status == 200
  value = await response.json()
  if action == 'probe':
    assert value['probe']['internet_dns_verified'] is False
  assert commands == [[sys.executable, '-m', 'openpilot.tools.jetson.lte_share', action]]


@pytest.mark.parametrize('name', ['erase', 'setup', 'update', 'poweroff', 'shutdown', 'shell', 'reboot'])
async def test_dangerous_or_unknown_commands_have_no_route(http, name):
  app, server, client = http
  async with client.post(server.make_url('/api/jetson/action'), json={'action': name},
                         headers={'X-Jetson-Token': app['jetson_status_state']['csrf']}) as response:
    assert response.status == 400


@pytest.mark.parametrize('target', ['-oProxyCommand=bad', 'user@host;id', 'user@host\n', 'user@host/../../', 'a b'])
async def test_ssh_target_is_not_shell_input(http, target):
  app, server, client = http
  async with client.post(server.make_url('/api/jetson/action'), json={'action': 'configure', 'ssh_target': target},
                         headers={'X-Jetson-Token': app['jetson_status_state']['csrf']}) as response:
    assert response.status == 400


async def test_cross_origin_action_rejected(http):
  app, server, client = http
  async with client.post(server.make_url('/api/jetson/action'), json={'action': 'diagnose'},
                         headers={'X-Jetson-Token': app['jetson_status_state']['csrf'], 'Origin': 'https://example.invalid'}) as response:
    assert response.status == 403


async def test_receiver_bind_failure_is_optional(api, monkeypatch):
  loop = SimpleNamespace(create_datagram_endpoint=None)
  async def fail(*args, **kwargs):
    raise OSError('port occupied')
  loop.create_datagram_endpoint = fail
  monkeypatch.setattr(api.asyncio, 'get_running_loop', lambda: loop)
  app = {'jetson_status_state': {}}
  await api._start_receiver(app)
  assert 'port occupied' in app['jetson_status_state']['error']


def test_helper_refuses_non_jetson_and_unknown_action():
  with pytest.raises(ValueError):
    manage.handle('erase')
  if sys.platform == 'win32':
    with pytest.raises(ValueError, match='not a Jetson'):
      manage.handle('restart')


def test_required_helper_is_real(api):
  assert api.HELPER.is_file()


def test_bounded_retry_recovers_after_device_reboot_in_same_car_boot(tmp_path):
  path = tmp_path / 'retry.json'
  retry = UsbRetry(path, 'same-car-boot')
  retry.recover_after = 30.
  for now in (10, 11, 13):
    retry.begin(now)
    retry.failed(now)
  restarted = UsbRetry(path, 'same-car-boot')
  restarted.recover_after = 30.
  assert not restarted.ready(42.9)
  assert restarted.ready(43)
  restarted.begin(43)
  restarted.observe(True, 43)
  restarted.observe(True, 45.1)
  assert restarted.failures == 0


def test_native_poll_failure_exits_optional_session_without_ready_loop():
  # Exercise the actual function AST. Native imports require Linux builds, but
  # this session function only needs its explicit I/O and publishing dependencies.
  path = ROOT / 'openpilot/selfdrive/modeld/jetlink/daemon.py'
  tree = ast.parse(path.read_text(encoding='utf-8'))
  function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == '_serve_modeld')
  for argument in function.args.args:
    argument.annotation = None
  records = []
  now = [100.]
  class Listener:
    def accept(self):
      now[0] += .25  # Real accept waits; avoid a wall-clock busy loop in this double.
      raise TimeoutError
  class Client:
    last_state = {}
    def state(self, timeout):
      raise ConnectionError('Jetson rebooted')
  namespace = {'time': SimpleNamespace(monotonic=lambda: now[0]),
               'enabled': lambda: True, 'publish': lambda *a, **kw: records.append(a)}
  exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
  with pytest.raises(ConnectionError, match='rebooted'):
    namespace['_serve_modeld'](Listener(), Client(), None)
  assert records == [('ready', None)]


@pytest.mark.parametrize('action', ['status', 'offroad_system_status', 'carrot_catalog_status'])
async def test_ssh_uses_fixed_script_and_collects_chunked_output(api, monkeypatch, action):
  output = asyncio.StreamReader()
  error = asyncio.StreamReader()
  output.feed_data(b'{"ok":')
  output.feed_data(b'true}' + (b' ' * 70000 if action != 'status' else b''))
  output.feed_eof()
  error.feed_eof()
  sent, arguments = [], []
  async def drain():
    pass
  async def wait():
    proc.returncode = 0
  proc = SimpleNamespace(stdin=SimpleNamespace(write=sent.append, drain=drain, close=lambda: None),
                         stdout=output, stderr=error, wait=wait, returncode=None)
  async def create(*args, **kwargs):
    arguments.extend(args)
    return proc
  monkeypatch.setattr(api.asyncio, 'create_subprocess_exec', create)
  assert await api.ssh_action('registered-jetson', action) == {'ok': True}
  assert 'StrictHostKeyChecking=yes' in arguments and 'BatchMode=yes' in arguments
  import shlex
  assert arguments[-5:-2] == ['registered-jetson', 'python3', '-c']
  assert shlex.split(arguments[-2]) == [api.SSH_PYTHON_BOOTSTRAP]
  assert arguments[-1] == action
  monkeypatch.setattr(sys, 'path', sys.path.copy())
  assert len(sent) == 1 and sent[0].endswith(api.HELPER.read_bytes())
  namespace = {'__name__': 'embedded_read_only_helper'}
  exec(compile(sent[0], '<ssh-helper>', 'exec'), namespace)
  if action == 'offroad_system_status':
    assert sys.path[0] == '/opt/carrot-jetlink/current'
  diagnosis = namespace['build_failure_diagnosis'](
    {'error': 'Error Code 10: Could not find any implementation for node vision/node_conv2d_1 + vision/node_gelu_1'})
  assert diagnosis['category'] == 'conv_gelu_tactic_unavailable'
  assert diagnosis['root_cause_proven'] is False


@pytest.mark.parametrize('available', [False, True])
def test_read_only_ssh_selects_existing_runtime_python_without_installation(api, monkeypatch, available):
  calls = []
  monkeypatch.setattr(api.os.path, 'isfile', lambda p: available)
  monkeypatch.setattr(api.os, 'access', lambda p, mode: available)
  monkeypatch.setattr(api.os, 'execv', lambda p, args: calls.append((p, args)))
  monkeypatch.setattr(api.sys, 'argv', ['-c', 'model'])
  exec(api.SSH_PYTHON_BOOTSTRAP)
  selected = '/opt/carrot-jetlink/venv/bin/python' if available else sys.executable
  assert calls == [(selected, [selected, '-', 'model'])]


def test_helper_detects_service_names_and_redacts_logs(monkeypatch):
  def run(args, timeout=3):
    if args[0] == 'journalctl':
      return {'code': 0, 'output': 'service ready\npassword=secret\nframe received'}
    unit = args[2]
    if unit == 'carrot-jetlink.service':
      return {'code': 0, 'output': 'LoadState=loaded\nActiveState=active\nUnitFileState=enabled\nWorkingDirectory=/opt/runtime/carrot'}
    return {'code': 0, 'output': 'LoadState=not-found'}
  monkeypatch.setattr(manage, 'run', run)
  original = Path.is_file
  monkeypatch.setattr(Path, 'is_file', lambda path: True if path.as_posix() == '/etc/nv_tegra_release' else original(path))
  assert list(manage.services()) == ['carrot-jetlink.service']
  logs = manage.handle('logs')
  assert logs['ok'] and 'frame received' in logs['logs'] and 'secret' not in logs['logs']


def test_helper_restart_needs_confirmation_and_propagates_permission_failure(monkeypatch):
  original = Path.is_file
  monkeypatch.setattr(Path, 'is_file', lambda path: True if path.as_posix() == '/etc/nv_tegra_release' else original(path))
  monkeypatch.setattr(manage, 'services', lambda: {'carrot-jetlink.service': {'ActiveState': 'active'}})
  monkeypatch.setattr(sys, 'argv', ['manage', 'restart'])
  with pytest.raises(ValueError, match='confirmation'):
    manage.handle('restart')
  monkeypatch.setattr(sys, 'argv', ['manage', 'restart', '--confirmed-offroad'])
  commands = []
  def fail(args, timeout):
    commands.append(args)
    return {'code': 1, 'output': 'sudo permission required'}
  monkeypatch.setattr(manage, 'run', fail)
  with pytest.raises(RuntimeError, match='sudo permission'):
    manage.handle('restart')
  assert commands == [['sudo', '-n', 'systemctl', 'restart', 'carrot-jetlink.service']]


def test_hud_monitor_import_does_not_load_update_client():
  # Use a clean process because the HTTP route fixtures already load urllib.
  script = """
import sys
sys.path.insert(0, sys.argv[1])
from openpilot.tools.jetson.performance_history import PerformanceHistoryMonitor
monitor = PerformanceHistoryMonitor()
monitor.stop.set()  # Run the imports without polling services or writing history.
monitor.run()
assert 'urllib.request' not in sys.modules
"""
  subprocess.run([sys.executable, '-ISB', '-c', script, str(ROOT)], check=True)


def test_update_check_never_applies_unsigned_manifest(monkeypatch, tmp_path):
  import urllib.request
  raw = json.dumps({'format': 1, 'source_commit': 'a'*40}).encode()
  class Response:
    url = manage.MANIFEST_URL
    def __enter__(self):
      return self
    def __exit__(self, *args):
      pass
    def read(self, limit):
      return raw
  monkeypatch.setattr(urllib.request, 'urlopen', lambda *a, **kw: Response())
  result = manage.latest_carrot(tmp_path, {})
  assert not result['signature_verified'] and result['available'] is None and not result['applied']
  assert not list(tmp_path.iterdir())


async def test_diagnostic_actions_local_ssh_and_busy(api, http, monkeypatch, tmp_path):
  app, server, client = http
  state = app['jetson_status_state']
  headers = {'X-Jetson-Token': state['csrf']}
  async def request(name):
    async with client.post(server.make_url('/api/jetson/action'), json={'action': name}, headers=headers) as response:
      return response.status, await response.text()
  monkeypatch.setattr(api, 'JETLINK_ENABLED', tmp_path / 'off')
  monkeypatch.setattr(api, 'comma_model', lambda: ('a' * 64, {}))
  code, raw = await request('video_test')
  result = json.loads(raw)
  assert code == 200 and result['outcome'] == 'unconfirmed' and not result['video_received'] and 'SSH' in result['ssh']
  code, raw = await request('model')
  assert code == 200 and json.loads(raw)['outcome'] == 'off' and json.loads(raw)['sha_match'] is None
  async with state['action_lock']:
    assert (await request('model'))[0] == 409
  write(api.CONFIG, {'ssh_target': 'driver@jetson'})
  response = {'ok': False, 'error': 'Host key verification failed'}
  async def ssh(*args):
    return response
  monkeypatch.setattr(api, 'ssh_action', ssh)
  code, raw = await request('model')
  assert code == 502 and json.loads(raw)['error'] == response['error']
  response = {'ok': True, 'video_received': True}
  code, raw = await request('video_test')
  assert code == 200 and json.loads(raw)['decoded_over_ssh'] is True
  response = {'ok': True, 'installed_model': {'onnx_sha256': 'b' * 64}}
  code, raw = await request('model')
  assert code == 200 and json.loads(raw)['outcome'] == 'mismatch' and not json.loads(raw)['inference_enabled']

def test_jpeg_envelope_without_pillow_does_not_claim_decode(monkeypatch, tmp_path):
  import base64
  import builtins
  original_path = manage.Path
  original_import = builtins.__import__
  now = time.monotonic()
  shared = tmp_path / 'hud.json'
  shared.write_text(json.dumps({'version': 1, 'updated': now, 'sent': now,
    'cameras': {'road': {'time': now - .1, 'width': 384, 'height': 192,
                         'jpeg': base64.b64encode(b'\xff\xd8\xff\xdbdata\xff\xd9').decode()}}}))
  monkeypatch.setattr(manage, 'Path', lambda path: shared if str(path).endswith('hud.json') else original_path(path))
  def no_pillow(name, *args, **kwargs):
    if name == 'PIL':
      raise ImportError('not installed')
    return original_import(name, *args, **kwargs)
  monkeypatch.setattr(builtins, '__import__', no_pillow)
  result = manage.hud_receipt()
  assert result['image_envelope_ok'] is True
  assert result['decoded'] is False
  assert result['camera_rx_stream'] == 'road'
  assert 'Pillow' in result['decode_error']


@pytest.mark.parametrize('action', ['carrot_catalog_status', 'offroad_system_status'])
def test_bounded_diagnostic_preserves_trial_outcome(action):
  detail = 'x' * (256 << 10)
  result = {'ok': True, 'recorded_trials': {'3': {'state': 'failed', 'phase': 'engine_build', 'trace': detail}},
            'comma_research': {'trace': detail} if action == 'offroad_system_status' else {}}
  if action == 'offroad_system_status':
    del result['recorded_trials']['3']['trace']
  wire = manage.encode_diagnostic(action, result)
  assert len(wire.encode()) < 256 << 10
  reduced = json.loads(wire)
  assert reduced['omitted_details'] and reduced['recorded_trials']['3'] == {'state': 'failed', 'phase': 'engine_build'}
  assert detail not in wire


def test_operator_summary_is_read_only_and_does_not_disclose_private_evidence(tmp_path):
  cache = tmp_path / 'cache'
  cache.mkdir()
  path = cache / 'nexo-n16-last-reviewed.json'
  assert not manage.n16_trial_status(tmp_path)['operator_suite']
  row = {'source_commit': 'a' * 40, 'suite': 'b' * 24, 'passed_indices': [114], 'last_index': 111,
         'phase': 'entry_reserve', 'failure_code': 'blocked_memory_start_reserve', 'reused_indices': [114],
         'private_report': 'not exported'}
  path.write_text(json.dumps(row))
  (tmp_path / 'current').mkdir()
  (tmp_path / 'current/SOURCE_COMMIT').write_text('c' * 40)
  out = manage.n16_trial_status(tmp_path)
  result = out['operator_suite']
  assert result['matches_installation'] is False and result['failure_code'] == 'blocked_memory_start_reserve'
  assert result['passed_indices'] == [114] and 'private_report' not in result
  assert result['full_model_equivalence_verified'] is False and out['trial']['state'] == 'not_run'
  path.rename(cache / 'untrusted')
  path.symlink_to(cache / 'untrusted')
  assert not manage.recorded_operator_suite(tmp_path)
