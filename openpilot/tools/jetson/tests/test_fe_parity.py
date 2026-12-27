"""FE regression checks without an engine installation or a real USB gadget."""
from pathlib import Path
import sys
from types import SimpleNamespace
import multiprocessing

import pytest

from openpilot.tools.jetson import fe_gelu as fe, hud_encoder, ncm_display as display
from openpilot.tools.jetson.engine_experiments import TRIALS
from openpilot.tools.jetson.hud_pipeline_trace import HudPipelineTrace
from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA
from openpilot.tools.nexo_usb import fe_check, fe_loopback


def evidence():
  def counts(n):
    return dict(frames=n, elements=2576 * n, different_values=0, max_abs_error=0, first_difference=None)
  return dict(source_sha256=MODEL_SHA, candidate_sha256=fe.CANDIDATE, synthetic=True, vehicle_approved=False,
              production_cache_published=False, bit_exact=True, static=counts(8), recurrent=counts(140),
              reference=dict(backend='onnxruntime', provider='CPUExecutionProvider', graph_optimization='disabled', original_gpu_reference=False),
              machine='aarch64', cuda_graph_captured=True, raw_vs_replay=counts(148), repeat_vs_replay=counts(148),
              candidate_call_ms=dict(samples=148, p95=20., maximum=49.9, at_least_50_ms=0))


@pytest.mark.parametrize(('group', 'field', 'value'), [
  ('static', 'different_values', 1), ('recurrent', 'frames', 139), ('static', 'elements', 20607),
  ('recurrent', 'first_difference', 1), ('candidate_call_ms', 'samples', 147),
  ('candidate_call_ms', 'maximum', 50.), ('candidate_call_ms', 'at_least_50_ms', 1),
])
def test_replay_rejects_single_bit_incomplete_run_or_slow_sample(group, field, value):
  result = evidence()
  assert fe.accepted(result, True)
  result[group][field] = value
  assert not fe.accepted(result, True)
  assert fe.accepted(result) == (group == 'candidate_call_ms')


def test_original_and_parser_pins(tmp_path):
  assert fe.TRIAL not in TRIALS
  path = Path(__file__).resolve().parents[3] / 'selfdrive/modeld/models/driving_supercombo.onnx'
  trial = fe.export(path, tmp_path / 'models')
  assert trial['full_model'] and not trial['fp16_flag'] and trial['strict_fp32']
  assert trial['sha256'] == fe.CANDIDATE
  Path(trial['onnx']).write_bytes(b'x')
  with pytest.raises(ValueError, match='changed'):
    fe.cpu_check(trial)
  with pytest.raises(ValueError, match='original'):
    fe.export(Path(trial['onnx']), tmp_path / 'bad')


def test_no_missing_input_reuse(monkeypatch):
  monkeypatch.setattr(fe, 'compare', lambda path, run, **kw: run({'img': None}))
  with pytest.raises(ValueError, match='bindings'):
    fe.gpu_check({'source': 'test'}, SimpleNamespace(inputs={'img': None, 'big_img': None}))


def test_memory_reserve(monkeypatch):
  monkeypatch.setattr(Path, 'read_text', lambda self: 'MemAvailable:    2097151 kB')
  with pytest.raises(MemoryError):
    fe.require_reserve()


@pytest.mark.parametrize(('reason', 'pending'), [
  ('usb0 must be UP with explicitly provisioned 192.168.100.127/24', True),
  ("usb0 USB carrier is not connected (carrier='0')", True),
  ('direct route is not allowed', False),
])
def test_preflight_no_socket(monkeypatch, reason, pending):
  def reject(iface):
    raise display.ncm.LinkError(reason)
  monkeypatch.setattr(display.ncm, 'comma_interface', lambda: 'usb0')
  monkeypatch.setattr(display.ncm, 'require_usb_route', reject)
  with pytest.raises(display.ncm.LinkError) as exc:
    display.connect_display_ncm()
  assert isinstance(exc.value, display.DisplayLinkPending) is pending


def test_initial_wait_has_a_deadline(monkeypatch):
  calls, delays = [], []
  now = [0.]
  def connect():
    raise display.DisplayLinkPending('local carrier pending')
  def sleep(value):
    delays.append(value)
    now[0] += value
  monkeypatch.setitem(sys.modules, 'openpilot.common.params', SimpleNamespace(Params=lambda: None))
  monkeypatch.setattr(display, 'connect_display_ncm', connect)
  monkeypatch.setattr(display, 'time', SimpleNamespace(sleep=sleep, monotonic=lambda: now[0], time=lambda: 5000. + now[0]))
  monkeypatch.setattr(display, 'requested', lambda params: len(delays) < 21)
  monkeypatch.setattr(display, 'publish', lambda state, **kw: calls.append(state))
  display.main()
  assert delays == [.25] * 20 + [1]
  assert calls == ['waiting_usb_ncm'] * 20 + ['retrying', 'disabled']


def test_skip_old_vehicle_backlog_but_keep_neutral(monkeypatch):
  class Encoder:
    def check_error(self):
      pass
    def submit_rgba(self, *args):
      pass
  timing = dict(capture_mono=1., display_mode='vehicle')
  pipeline = hud_encoder.pipeline_class(Encoder, timing)()
  pipeline._layout = (1, 1, False, False)
  monkeypatch.setattr(hud_encoder, 'time', SimpleNamespace(monotonic=lambda: 1.16))
  for stamp in (1., 1.05, 1.1):
    timing['capture_mono'] = stamp
    pipeline.submit_rgba(b'', 1, 1)
  timing.update(capture_mono=1.15, display_mode='waiting_data')
  pipeline.submit_rgba(b'', 1, 1)
  assert timing['encoder_queue_skips'] == 1
  assert [f['capture_mono'] for f in pipeline._hud_frames] == [1., 1.05, 1.15]


def test_only_real_writes_count_and_restarts_invalidate_rate(capsys):
  trace = HudPipelineTrace()
  def sample(t, pid):
    pipeline = dict(trace=trace.snapshot(now=t), renderer_running=True, renderer_pid=pid)
    return t, t, 25., dict(updated=t, state='connected', pid=10, peer=dict(hud_pipeline=pipeline))
  trace.panel(now=1., mode='vehicle')
  first = sample(1., 41)
  trace.panel(now=1.05, mode='waiting_data')
  trace.panel(now=1.1, mode='vehicle')
  fe_check.analyze([first, sample(1.1, 41)])
  assert '20.0 회/초 · 차량 화면 10.0' in capsys.readouterr().out
  fe_check.analyze([first, sample(1.1, 42)])
  assert '속도 미확인' in capsys.readouterr().out
  fe_check.analyze([(1., 20., None, dict(updated=1., state='connected'))])
  assert '누락·오래된 표본 1' in capsys.readouterr().out
  assert fe_check.busy((0, 0), (100, 25)) == 75.
  assert fe_check.busy((100, 20), (50, 20)) is None


def test_no_bulk_claim_for_bound_stock(tmp_path, monkeypatch, capsys):
  monkeypatch.setattr(fe_check, 'G1', tmp_path)
  (tmp_path / 'UDC').write_text('test')
  (tmp_path / 'configs/c.1').mkdir(parents=True)
  for name in ('ncm.0', 'ffs.adb'):
    target = tmp_path / 'functions' / name
    target.mkdir(parents=True)
    (tmp_path / 'configs/c.1' / name).symlink_to(target)
  fe_check.bulk()
  assert '부팅 전 구성 필요' in capsys.readouterr().out
  assert (tmp_path / 'UDC').read_text() == 'test'


def test_short_tcp_loopback():
  rx, tx = multiprocessing.Pipe(duplex=False)
  with rx, tx:
    result = fe_loopback.loopback(rx, count=3)
    tx.send(True)
    with pytest.raises(RuntimeError, match='interrupted'):
      fe_loopback.loopback(rx, count=3)
  assert result['messages'] == 3 and result['dropped'] == 0


def test_idle_writes_are_bounded_while_recovery_and_polling_continue(monkeypatch):
  from openpilot.tools.jetson.hud_tx import HudTx
  writes, sends, recoveries = [], [], []
  ticks = [0]
  def clock():
    return ticks[0] * .02
  def send(sender):
    sends.append(clock())
    if ticks[0] == 5:
      publisher.status['state_health'] = 'delayed_unconfirmed'
  client = SimpleNamespace(hello=lambda timeout: {display.DISPLAY_CAPABILITY: True, display.CAPABILITY: True},
                           t=HudTx(SimpleNamespace(), clock), _next_seq=lambda: 1)
  publisher = SimpleNamespace(send=send, status={}, recover_snapshot=recoveries.append)
  monkeypatch.setattr(display, 'publish', lambda state, **kw: writes.append(ticks[0]))
  monkeypatch.setattr(display.StatePoll, 'poll', lambda self, receipt: None)
  display.send_session(client, publisher, lambda: ticks[0] < 50, clock, lambda delay: ticks.__setitem__(0, ticks[0] + 1))
  assert len(recoveries) == len(sends) == 50
  assert 0 in writes and 5 in writes and len(writes) <= 20
  assert max(b - a for a, b in zip(writes, writes[1:], strict=False)) <= 4


@pytest.mark.parametrize('mode', ['valid', 'busy', 'redirect', 'park_lost', 'other_action'])
def test_terminal_uses_only_parked_read_and_never_prints_session(monkeypatch, mode, capsys):
  import json
  calls = []
  token = 'b' * 64
  class Server:
    def __init__(self, host, port, timeout):
      assert (host, port) == ('127.0.0.1', 7000) and timeout <= 20
    def request(self, method, url, body=None, headers=None):
      calls.append(url)
      if method == 'GET':
        assert url == '/api/jetson/status' and not body
        self.value = dict(ok=True, csrf=token, management_busy=mode == 'busy')
        self.code = 302 if mode == 'redirect' else 200
      else:
        assert method == 'POST' and url == '/api/jetson/engine-experiment'
        assert json.loads(body) == {'action': 'parked_check'}
        assert headers['X-Jetson-Token'] == token
        self.value = dict(ok=True, mode='parked_read_only', read_only=True, model_sha_match=True,
                          driving_activation_performed=False, engine_build_performed=mode == 'other_action',
                          inference_readiness=dict(engine_file_present=False, blockers=['HUD_ONLY_RUNTIME'], hidden=token))
        self.code = 409 if mode == 'park_lost' else 200
    def getresponse(self):
      return SimpleNamespace(status=self.code, read=lambda n: json.dumps(self.value).encode())
    def close(self):
      calls.append('closed')
  monkeypatch.setattr(fe_check.http.client, 'HTTPConnection', Server)
  assert fe_check.parked_ai() == (mode == 'valid')
  text = capsys.readouterr().out
  assert token not in text and ('HUD_ONLY_RUNTIME' in text) == (mode == 'valid')
  assert calls[-1] == 'closed' and len(calls) == (2 if mode in ('busy', 'redirect') else 3)


def test_aggregate_replay_status_only(tmp_path):
  import json
  from openpilot.tools.jetson.manage import experiment_logs
  stage = tmp_path / 'cache/nexo-experiment-test'
  stage.mkdir(parents=True)
  result = dict(stage_directory=str(stage), state='experiment_complete', current_trial=fe.TRIAL,
                cpu_replay={**evidence(), 'input': 'unsafe'}, trials=[dict(name=fe.TRIAL, state='fe_replay_passed', gpu_replay=evidence())])
  (stage.parent / 'nexo-engine-experiments.json').write_text(json.dumps(result))
  value = experiment_logs(tmp_path)['experiments']
  assert value['cpu_replay']['recurrent']['elements'] == 360640
  assert value['trials'][0]['gpu_replay']['candidate_call_ms']['samples'] == 148
  assert 'unsafe' not in json.dumps(value)
  assert value['trials'][0]['gpu_replay']['raw_vs_replay']['elements'] == 381248
  assert value['trials'][0]['gpu_replay']['repeat_vs_replay']['different_values'] == 0


@pytest.mark.parametrize('key', ['cuda_graph_captured', 'machine', 'raw_vs_replay', 'repeat_vs_replay'])
def test_cpu_results_cannot_pass_as_gpu_evidence(key):
  result = evidence()
  del result[key]
  assert not fe.accepted(result, True)


@pytest.mark.parametrize('group,field,value', [
  ('reference', 'provider', 'CUDAExecutionProvider'), ('raw_vs_replay', 'frames', 147), ('repeat_vs_replay', 'different_values', 1),
  ('raw_vs_replay', 'different_values', False), ('candidate_call_ms', 'p95', float('nan')),
  ('candidate_call_ms', 'at_least_50_ms', False), ('static', 'frames', 8.),
])
def test_rejects_malformed_gpu_evidence(group, field, value):
  result = evidence()
  result[group][field] = value
  assert not fe.accepted(result, True)


@pytest.mark.parametrize('fault', ['none', 'raw', 'repeat', 'nan', 'shape', 'dtype'])
def test_reused_output_does_not_hide_single_bit(monkeypatch, fault):
  import numpy as np
  value = np.zeros((1, 2576), np.float16)
  target = np.zeros((1, 1), np.float16 if fault != 'dtype' else np.float32)
  calls = []

  def enqueue(raw=False):
    assert target[0, 0] == 2
    name = 'raw' if raw else 'repeat' if calls else 'first'
    calls.append(name)
    value[0, -1] = -0. if name == fault else np.nan if name == 'raw' and fault == 'nan' else 0.
    return {'outputs': value}

  def check(path, run, *, audit):
    feeds = dict(img=np.full((1, 2 if fault == 'shape' else 1), 2., np.float16))
    actual = run(feeds)
    report = dict(bit_exact=True)
    audit(report, feeds, actual)
    assert not np.signbit(actual['outputs'][0, -1])
    return report

  engine = SimpleNamespace(inputs={'img': target}, graph_exec=object(), host_input=lambda name: target, run=enqueue,
                           run_without_graph=lambda: enqueue(True))
  monkeypatch.setattr(fe, 'compare', check)
  if fault in ('nan', 'shape', 'dtype'):
    with pytest.raises(ValueError):
      fe.gpu_check({'source': 'test'}, engine)
    return
  report = fe.gpu_check({'source': 'test'}, engine)
  assert calls == ['first', 'raw', 'repeat']
  assert report['bit_exact'] == (fault == 'none')
  for group in ('raw', 'repeat'):
    row = report[group + '_vs_replay']
    assert row['different_values'] == int(group == fault)
    assert row['max_abs_error'] == 0
    assert row['first_difference'] == (1 if group == fault else None)


@pytest.mark.parametrize('error', ['fetch', 'digest', 'unknown', 'changed', 'after', 'not_registered', 'none'])
def test_only_verified_parked_script_invoked(error, monkeypatch):
  import hashlib
  import subprocess
  script = b'echo fixture'
  calls = []
  checks = iter([1, 0 if error == 'changed' else 1, 0 if error == 'after' else 1])
  monkeypatch.setattr(fe_check, 'link_identity', lambda: next(checks))
  monkeypatch.setattr(fe_check.os, 'geteuid', lambda: 1000)
  monkeypatch.setattr(Path, 'cwd', lambda: Path('/data/openpilot'))
  monkeypatch.setattr(fe_check, 'BOOT_SCRIPT_SHA', hashlib.sha256(script).hexdigest())

  def invoke(argv, **kw):
    calls.append(argv[0])
    assert kw['stdin'] == subprocess.DEVNULL and kw['env']['GIT_NO_REPLACE_OBJECTS'] == '1'
    if argv[0] == 'bash':
      assert argv[2:] == [fe_check.BOOT_COMMIT, '--check-persistent-bulk']
      assert Path(argv[1]).read_bytes() == script
      return SimpleNamespace(returncode=int(error == 'not_registered'))
    if argv[1] == 'fetch':
      if error == 'fetch':
        raise subprocess.CalledProcessError(1, argv)
      assert argv[-1] == 'refs/heads/research/nexo-fe-parked-shadow'
    else:
      assert argv == ['git', 'show', fe_check.BOOT_COMMIT+':openpilot/tools/nexo_usb/parked_check.sh']
      return SimpleNamespace(stdout=script if error != 'digest' else script+b'!')

  monkeypatch.setattr(subprocess, 'run', invoke)
  code = fe_check.persistent_bulk(None if error == 'unknown' else 1)
  assert code == (0 if error == 'none' else 1 if error == 'not_registered' else 2)
  assert ('bash' in calls) == (error in ('none', 'after', 'not_registered'))


def test_no_bulk_after_failed_parked_query(monkeypatch):
  monkeypatch.setattr(sys, 'argv', ['check', '--persistent-bulk'])
  monkeypatch.setattr(fe_check, 'link_identity', lambda: 1)
  monkeypatch.setattr(fe_check, 'observe', list)
  monkeypatch.setattr(fe_check, 'parked_ai', lambda: False)
  monkeypatch.setattr(fe_check, 'persistent_bulk', lambda before: pytest.fail('unconfirmed P'))
  assert fe_check.main() == 1


def test_fresh_display_only_required(monkeypatch):
  fields = dict(pid=11, connection_id='a', state='connected', updated=5., peer=dict(display_only=True),
                inference_enabled=False, hud_rx_confirmed=True)
  monkeypatch.setattr(fe_check, 'usb', lambda: ('11', '1', '4'))
  monkeypatch.setattr(fe_check, 'listeners', lambda: {'1234'})
  monkeypatch.setattr(fe_check, 'time', SimpleNamespace(monotonic=lambda: 5.2))
  monkeypatch.setattr(fe_check, 'ai_flags', lambda: ('0', '1', '없음'))
  monkeypatch.setattr(fe_check, 'status', lambda: fields)
  assert fe_check.link_identity() == (('11', '1', '4'), {'1234'}, 11, 'a')
  for key, bad in dict(state='retrying', updated=4., peer={}, inference_enabled=True, hud_rx_confirmed=False).items():
    with monkeypatch.context() as patch:
      patch.setitem(fields, key, bad)
      assert fe_check.link_identity() is None
