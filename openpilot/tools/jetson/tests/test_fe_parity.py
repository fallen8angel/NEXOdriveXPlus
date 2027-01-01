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
              reference_outputs_sha256='a'*64, candidate_outputs_sha256='a'*64,
              inputs_sha256='d'*64,
              reference=dict(backend='onnxruntime', provider='CPUExecutionProvider', graph_optimization='disabled', original_gpu_reference=False,
                             checked_uint8_to_fp16_images=[],
                             machine='aarch64', intra_op_threads=1, version='1.23.2', run_id='c'*32, inputs_sha256='d'*64,
                             interface_sha256='b5e7f8e89b548b3446d4840ad1fbac1d882293558d6c20aca4963079c751c8c9'),
              machine='aarch64', cuda_graph_captured=True, io_readbacks=444, raw_vs_replay=counts(148), repeat_vs_replay=counts(148),
              input_hash_ms=dict(samples=148, p95=1., maximum=2.), input_setup_ms=dict(samples=148, p95=1., maximum=3.),
              engine_sync_ms=dict(samples=148, p95=14., maximum=35.), readback_check_ms=dict(samples=148, p95=2., maximum=5.),
              backend_call_ms=dict(samples=148, p95=18., maximum=43.), output_check_ms=dict(samples=148, p95=.1, maximum=.5),
              jetlink_ms=dict(samples=140, p95=1., maximum=4.),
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
  assert trial['sha256'] == fe.CANDIDATE and trial['arithmetic_rewrite'] is False
  import onnx
  from openpilot.tools.jetson.onnx_inputs import head_plan
  original = onnx.load(str(path))
  _, _, casts = head_plan(original)
  candidate = onnx.load(trial['onnx'])
  for index, (before, after) in enumerate(zip(original.graph.node, candidate.graph.node, strict=True)):
    if index in casts:
      assert before.op_type == 'Cast' and after.op_type == 'Identity'
      assert before.input == after.input and before.output == after.output
    else:
      assert before == after
  assert original.graph.initializer == candidate.graph.initializer
  assert original.graph.output == candidate.graph.output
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
  monkeypatch.setattr(Path, 'read_text', lambda self: 'MemTotal: 8388608 kB\nMemAvailable:    2097151 kB')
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
    return t, t, 25., dict(updated=t, state='connected', pid=10, peer=dict(jetson_boot_id='boot', host_pid=6, hud_pipeline=pipeline))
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
      assert (host, port) == ('127.0.0.1', 7000)
      self.timeout = timeout
    def request(self, method, url, body=None, headers=None):
      assert self.timeout == (10 if method == 'GET' else 40)
      assert headers['Connection'] == 'close'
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
      payload = json.dumps(self.value).encode()
      return SimpleNamespace(status=self.code, length=len(payload), read=lambda n: payload)
    def close(self):
      calls.append('closed')
  monkeypatch.setattr(fe_check.http.client, 'HTTPConnection', Server)
  assert fe_check.parked_ai() == (mode == 'valid')
  text = capsys.readouterr().out
  assert token not in text and ('HUD_ONLY_RUNTIME' in text) == (mode == 'valid')
  assert calls[:2] == ['/api/jetson/status', 'closed']
  assert calls[2:] == ([] if mode in ('busy', 'redirect') else ['/api/jetson/engine-experiment', 'closed'])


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
    transfers.enqueue()
    assert target[0, 0] == 2
    name = 'raw' if raw else 'repeat' if calls else 'first'
    calls.append(name)
    value.fill(0)
    value[0, -1] = -0. if name == fault else np.nan if name == 'raw' and fault == 'nan' else 0.
    np.copyto(transfers.device_output, value)
    return {'outputs': value}

  def check(path, run, *, audit, timings=None, jetlink):
    assert jetlink is True
    feeds = dict(img=np.full((1, 2 if fault == 'shape' else 1), 2., np.float16))
    actual = run(feeds)
    report = dict(bit_exact=True)
    audit(report, feeds, actual)
    assert not np.signbit(actual['outputs'][0, -1])
    return report

  from openpilot.tools.jetson.tests.test_fe_gpu_outputs import InputTransfers
  output = SimpleNamespace(host=value, host_ptr=value.ctypes.data, device_ptr=1, nbytes=value.nbytes)
  image = SimpleNamespace(host=target, host_ptr=target.ctypes.data, device_ptr=2, nbytes=target.nbytes)
  engine = SimpleNamespace(inputs={'img': image}, graph_exec=object(), host_input=lambda name: target, run=enqueue,
                           context=SimpleNamespace(get_tensor_address=lambda name: 1 if name == 'outputs' else 2),
                           outputs={'outputs': output}, stream=7, run_without_graph=lambda: enqueue(True))
  transfers = InputTransfers(engine, lambda *_: None, monkeypatch)
  monkeypatch.setattr(fe, 'compare', check)
  if fault in ('nan', 'shape', 'dtype'):
    with pytest.raises(ValueError):
      fe.gpu_check({'source': 'test'}, engine, jetlink=True)
    return
  report = fe.gpu_check({'source': 'test'}, engine, jetlink=True)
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


@pytest.mark.parametrize('fault,label', [
  ('refused', 'ConnectionRefusedError'), ('timeout', '응답 시간 초과'), ('broken', 'RemoteDisconnected'),
  ('bad_json', 'JSON 해석 실패'), ('oversize', '1MiB'), ('short', '응답 길이'),
  ('park', 'PARK_NOT_VERIFIED'), ('ssh', 'READINESS_UNAVAILABLE'), ('untrusted', 'HTTP 502'),
])
def test_http_error_isolated_and_redacted(fault, label, monkeypatch, capsys):
  import json
  calls = []
  secret = 'private error with credential'
  token = 'a' * 64
  class Server:
    def __init__(self, *args, **kwargs):
      pass
    def request(self, method, url, **kwargs):
      self.method = method
      calls.append(method)
      if fault == 'refused':
        raise ConnectionRefusedError(secret)
    def getresponse(self):
      code = 200
      if self.method == 'GET':
        payload = json.dumps(dict(ok=True, csrf=token, management_busy=False)).encode()
      elif fault == 'timeout':
        raise TimeoutError(secret)
      elif fault == 'broken':
        raise fe_check.http.client.RemoteDisconnected(secret)
      elif fault == 'bad_json':
        payload = secret.encode()
      elif fault == 'oversize':
        payload = b'.' * (2**20 + 1)
      else:
        code = 409 if fault == 'park' else 502
        reason = {'park': 'PARK_NOT_VERIFIED', 'ssh': 'READINESS_UNAVAILABLE'}.get(fault, secret)
        payload = json.dumps(dict(code=reason, error=secret)).encode()
      length = len(payload) + int(fault == 'short' and self.method == 'POST')
      return SimpleNamespace(status=code, length=length, read=lambda n: payload[:n])
    def close(self):
      calls.append('close')
  monkeypatch.setattr(fe_check.http.client, 'HTTPConnection', Server)
  assert not fe_check.parked_ai()
  message = capsys.readouterr().out
  assert label in message and secret not in message and token not in message
  assert calls == (['GET', 'close'] if fault == 'refused' else ['GET', 'close', 'POST', 'close'])


def test_quick_read_skips_sampling_and_bulk(monkeypatch):
  monkeypatch.setattr(sys, 'argv', ['check', '--ai-status-only'])
  monkeypatch.setattr(fe_check, 'observe', lambda: pytest.fail('sampler ran'))
  monkeypatch.setattr(fe_check, 'parked_ai', lambda: True)
  monkeypatch.setattr(fe_check, 'persistent_bulk', lambda before: pytest.fail('unexpected bulk'))
  assert fe_check.main() == 0
  monkeypatch.setattr(sys, 'argv', ['check', '--ai-status-only', '--persistent-bulk'])
  with pytest.raises(SystemExit, match='2'):
    fe_check.main()


def test_legacy_panel_status_does_not_imply_fps(capsys):
  def sample(t, gap, send):
    pipeline = dict(renderer_running=True, renderer_pid=42, trace=dict(panel_gap_count=0), encoder_wait_ms=25.)
    return t, t, 66., dict(updated=t, state='connected', pid=12, hud_send_ms=send,
                           peer=dict(hud_pipeline=pipeline, hud_rx_gap_s=gap, hud_store_ms=2.1))
  fe_check.analyze([sample(1., .1035, 3.), sample(2., .05, 9.)])
  message = capsys.readouterr().out
  assert '완료 카운터가 없습니다' in message and '회/초' not in message
  assert '수신 간격 최대 103.5 ms' in message and "'송신': 3.0" in message
  assert '전송 최대 9.0 ms' in message


@pytest.mark.parametrize('options', [{}, {'require_gpu': True}, {'require_timing': True}])
def test_rejects_single_bit_change_to_pinned_fe_interface(options):
  report = evidence()
  assert fe.accepted(report, **options)
  ref = report['reference']
  ref['interface_sha256'] = f"{int(ref['interface_sha256'], 16) ^ 1:064x}"
  assert not fe.accepted(report, **options)


@pytest.mark.parametrize('key', ['reference_outputs_sha256', 'candidate_outputs_sha256'])
@pytest.mark.parametrize('fault', ['missing', 'mismatch', 'malformed', 'boolean'])
def test_no_parity_without_complete_matching_digests(key, fault):
  report = evidence()
  if fault == 'missing':
    del report[key]
  elif fault == 'mismatch':
    report[key] = 'b'*64
  else:
    report['reference_outputs_sha256'] = report['candidate_outputs_sha256'] = 'z'*64 if fault == 'malformed' else True
  assert not fe.accepted(report)
  assert not fe.accepted(report, require_timing=True)
  assert not fe.accepted(report, require_gpu=True)


@pytest.mark.parametrize('case', ['complete', 'different_pair', 'binding', 'memory', 'low', 'entry_drop', 'lost', 'absent', 'detached',
                                  'dip_2', 'dip_3', 'pre_spawn', 'invalid', 'disk', 'expired', 'timeout', 'late_finish', 'too_long', 'lost_after_window'])
def test_experiment_parent_checks_same_fe_proof_as_bench(tmp_path, monkeypatch, case):
  from openpilot.tools.jetson import prepare_engine as prep, nexo_n16_candidate_supervisor as supervisor
  from openpilot.tools.jetson import engine_experiments, fe_study
  from openpilot.tools.jetson.tests.test_fe_study import proof
  record = dict(proof(), phase='experiment_matrix')
  row = record['trials'][0]
  if case == 'different_pair':
    row['gpu_replay'].update(reference_outputs_sha256='b'*64, candidate_outputs_sha256='b'*64)
  elif case == 'binding':
    row['fe_bindings_verified'] = False
  elif case == 'memory':
    row['build_memory']['host_memavailable_min_bytes'] = (2 << 30) - 1

  started = []
  class Child:
    pid, exitcode = None, 0
    def __init__(self, target, args, kwargs=None):
      self.stage = args[2]
      self.options = kwargs
    def start(self):
      started.append(self.options)
      if case == 'late_finish':
        now[0] = 960.
      prep.store(self.stage / 'result.json', record)
    def is_alive(self):
      return False

  (tmp_path/'current').mkdir()
  (tmp_path/'updates').mkdir()
  (tmp_path/'updates/nexo-ncm.json').write_text('{"display_only":true,"transport":"ncm-tcp"}')
  monkeypatch.setattr(sys, 'path', sys.path.copy())
  monkeypatch.setattr(prep.multiprocessing, 'get_context', lambda _: SimpleNamespace(Process=Child))
  monkeypatch.setattr(prep.shutil, 'disk_usage', lambda _: SimpleNamespace(free=8 << 30))
  monkeypatch.setattr(prep, 'digest', lambda _: MODEL_SHA)
  monkeypatch.setattr(fe, 'require_reserve', lambda: None)
  admission = 6656 << 20
  now, reads = [0.], []
  def sleep(t):
    now[0] += t
  clock = SimpleNamespace(monotonic=lambda: now[0], monotonic_ns=lambda: int(now[0]*10**9), sleep=sleep)
  monkeypatch.setattr(prep, 'time', clock)
  monkeypatch.setattr(fe_study, 'time', clock)
  def sample():
    reads.append(now[0])
    dip = dict(low=1, detached=1, entry_drop=2, dip_2=3, dip_3=4, pre_spawn=5).get(case)
    if case == 'invalid' and len(reads) == 3:
      return {}
    if len(reads) == 5:
      if case == 'expired':
        now[0] = 2.
      if case == 'disk':
        monkeypatch.setattr(prep.shutil, 'disk_usage', lambda _: SimpleNamespace(free=(4 << 30) - 1))
    return dict(MemAvailable_bytes=admission - 1024*(len(reads) == dip), MemTotal_bytes=8 << 30)
  monkeypatch.setattr(supervisor, 'available', lambda: sample().get('MemAvailable_bytes'))
  monkeypatch.setattr(engine_experiments, 'fe_host_memory', sample)
  if case == 'too_long':
    with pytest.raises(ValueError, match='watchdog'):
      prep.prepare(tmp_path, lambda: True, experiment=True, trial=fe.TRIAL, timeout=961)
    assert not started
  elif case in ('timeout', 'late_finish'):
    with pytest.raises(TimeoutError):
      prep.prepare(tmp_path, lambda: True, experiment=True, trial=fe.TRIAL, timeout=960 if case == 'late_finish' else .4)
    assert bool(started) == (case == 'late_finish')
  elif case in ('disk', 'expired'):
    with pytest.raises(RuntimeError):
      prep.prepare(tmp_path, lambda: True, experiment=True, trial=fe.TRIAL)
    assert not started
  elif case in ('low', 'entry_drop', 'detached', 'dip_2', 'dip_3', 'pre_spawn', 'invalid'):
    monkeypatch.setattr(prep.os, 'fork', lambda: pytest.fail('low RAM must not detach'))
    with pytest.raises(MemoryError):
      prep.prepare(tmp_path, lambda: True, experiment=True, trial=fe.TRIAL, detach=case == 'detached')
    assert not started
  elif case in ('lost', 'lost_after_window'):
    checks = iter((True, False) if case == 'lost' else (True, True, False))
    with pytest.raises(RuntimeError, match='Offroad'):
      prep.prepare(tmp_path, lambda: next(checks), experiment=True, trial=fe.TRIAL)
    assert not started
  elif case == 'absent':
    monkeypatch.setitem(sys.modules, 'openpilot.tools.jetson.fe_study', None)
    with pytest.raises(ImportError):
      prep.prepare(tmp_path, lambda: True, experiment=True, trial=fe.TRIAL)
    assert not started
  elif case == 'complete':
    result = prep.prepare(tmp_path, lambda: True, experiment=True, trial=fe.TRIAL)
    assert result['state'] == 'experiment_complete' and result['production_cache_published'] is False
    assert reads == [0., 0., .2, .4, .4]
    assert started == [dict(fe_deadline_ns=960*10**9)]
  else:
    with pytest.raises(ValueError, match='Incomplete FE experiment evidence'):
      prep.prepare(tmp_path, lambda: True, experiment=True, trial=fe.TRIAL)
