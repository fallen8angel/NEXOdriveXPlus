"""FE private CPU handoff + terminal contract, no CUDA, display or vehicle required."""
import hashlib
import io
import json
import os
import sys
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import fe_gelu as fe, fe_study, hud, nexo_n16_parser_memory, prepare_engine
from openpilot.tools.jetson.tests.test_fe_study import proof
from openpilot.tools.nexo_usb import fe_bench, fe_check as check


@pytest.mark.parametrize('fault', ['ok', 'other', 'old', 'future', 'stale', 'ports', 'unknown', 'combined', 'legacy'])
def test_local_hud_gap_only(monkeypatch, capsys, fault):
  detail = "[Errno 2] file missing: '/dev/shm/nexo-jetson/hud.json.99.tmp' -> '/dev/shm/nexo-jetson/hud.json'"
  if fault == 'other':
    detail = detail.replace('hud.json.99.tmp', 'private.txt')
  host = dict(role='jetson_receiver', monotonic=225. if fault == 'future' else 224.050406944, local_port=5599, peer_port=45100)
  error = dict(error_type='FileNotFoundError', errno=2, detail=detail, close_evidence=host)
  gap = dict(jetson_boot_id='old' if fault == 'old' else 'a', jetson_mono=224.10590592, reason='tcp_interrupted', last_transport_error=error)
  peer = dict(jetson_boot_id='a', jetson_state_mono=227.36, hud_store_recoveries=1, hud_pipeline=dict(input_gap=gap))
  sender = dict(role='comma_sender', monotonic=244.292, peer_port=5599, local_port=45101 if fault == 'ports' else 45100)
  record = dict(updated=240. if fault == 'stale' else 249.9, peer=peer, last_transport_error=dict(close_evidence=sender))
  if fault == 'unknown':
    gap.clear()
  if fault == 'legacy':
    peer.pop('hud_store_recoveries')
    host.pop('peer_port')
  monkeypatch.setattr(check, 'time', SimpleNamespace(monotonic=lambda: 250.))
  monkeypatch.setattr(check, 'status', lambda: record)
  monkeypatch.setattr(check, 'query_7000', lambda **k: pytest.fail('unexpected network request'))
  monkeypatch.setattr(sys, 'argv', ['fe_check', '--hud-gap'] + (['--persistent-bulk'] if fault == 'combined' else []))
  if fault == 'combined':
    with pytest.raises(SystemExit):
      check.main()
    return
  assert check.main() == int(fault == 'stale')
  out = capsys.readouterr().out
  assert '/dev/shm' not in out and 'private.txt' not in out and '45100' not in out
  assert ('재저장 성공' in out) == (fault not in ('legacy', 'stale'))
  assert ('55.5 ms' in out) == (fault in ('ok', 'other', 'ports', 'legacy'))
  assert ('바꾸는 단계에서 실패' in out) == (fault in ('ok', 'ports', 'legacy'))
  assert ('포트 쌍 일치 True' in out) == (fault in ('ok', 'other'))
  assert ('포트 쌍 일치 False' in out) == (fault == 'ports')


@pytest.mark.parametrize('fault', ['ok', 'rotated', 'boundary', 'boot', 'other_renderer', 'wrong_kind', 'oversize',
                                   'secret', 'invalid', 'future', 'recovery', 'pid', 'late_state', 'bad_count', 'stale'])
def test_local_hud_panel_command_window(monkeypatch, capsys, fault):
  # Reproduce the reported interval with a synthetic command. Wall clocks are unrelated.
  gap = dict(start_mono=96.965, end_mono=97.1252, duration_s=.1602, evidence='completed_frame_gap', physical_hud_verified=False)
  command = dict(role='vehicle', kind='usb_command_requested', pid=1888, command='brightness', value=51,
                 at_mono=97.019, jetson_unix=123, detail='private-text')
  pipeline = dict(renderer_pid=1888, renderer_running=True, panel_events=[command],
                  jetson_last_panel_send_mono=220.9, trace=dict(panel_gap_count=2, last_gap=gap))
  value = dict(state='connected', updated=249.9, peer=dict(jetson_boot_id='one', host_pid=6, hud_pipeline=pipeline,
                                                        jetson_state_mono=221.019253568))
  if fault == 'rotated':
    pipeline['panel_events'] = []
  elif fault == 'boundary':
    command['at_mono'] = gap['start_mono']
  elif fault == 'boot':
    command['role'] = 'boot'
  elif fault == 'other_renderer':
    command['pid'] = 1889
  elif fault == 'wrong_kind':
    command['kind'] = 'private-text'
  elif fault == 'oversize':
    pipeline['panel_events'] *= 13
  elif fault == 'secret':
    command['command'] = 'private-text'
  elif fault == 'invalid':
    gap['duration_s'] = .35
  elif fault == 'future':
    pipeline['jetson_last_panel_send_mono'] = 222.
  elif fault == 'recovery':
    pipeline['renderer_running'] = None
  elif fault == 'pid':
    pipeline['renderer_pid'] = True
  elif fault == 'late_state':
    pipeline['jetson_last_panel_send_mono'] = 218.
  elif fault == 'bad_count':
    pipeline['trace']['panel_gap_count'] = True
  elif fault == 'stale':
    value['updated'] = 248.
  monkeypatch.setattr(check, 'time', SimpleNamespace(monotonic=lambda: 250.))
  monkeypatch.setattr(check, 'status', lambda: value)
  monkeypatch.setattr(check, 'query_7000', lambda **kw: pytest.fail('local evidence only'))
  monkeypatch.setattr(sys, 'argv', ['check', '--hud-gap'])
  assert check.main() == int(fault == 'stale')
  out = capsys.readouterr().out
  assert 'private-text' not in out
  assert ('96.9650~97.1252초 · 160.2ms' in out) == (fault in ('ok', 'rotated', 'boundary', 'boot', 'other_renderer',
                                                          'wrong_kind', 'oversize', 'secret'))
  assert ('밝기 명령 요청 97.0190초' in out) == (fault == 'ok')


@pytest.mark.parametrize('fault', ['ok', 'trim', 'open'])
def test_one_trim_after_loading_assets_only(monkeypatch, fault):
  events = []
  def start(obj, hidden=False):
    events.append(('assets', hidden))
    if fault == 'open':
      raise ValueError('graphics')
    return obj
  def trim():
    events.append('trim')
    if fault == 'trim':
      raise RuntimeError('not glibc')
    return 0

  monkeypatch.setattr(nexo_n16_parser_memory, 'trim_glibc_heap', trim)
  monkeypatch.setattr(hud, 'RENDER_TIMING', {})
  wrapper = hud.trim_after_assets(start)
  if fault == 'open':
    with pytest.raises(ValueError, match='graphics'):
      wrapper(5)
    assert events == [('assets', False)]
    return
  assert wrapper(8, hidden=True) == 8 and wrapper(7) == 7
  assert events == [('assets', True), 'trim', ('assets', False)]
  assert ('start_trim_before_kb' in hud.RENDER_TIMING) == (fault == 'ok')


@pytest.mark.parametrize('change', ['none', 'truncated', 'extra', 'digest', 'source', 'candidate', 'frame_skip', 'short_header', 'link', 'failed',
                                    'sidecar', 'no_load', 'wrong_version', 'foreign', 'no_arch', 'gpu_copy', 'converted',
                                    'other_input', 'other_shape', 'another_run', 'other_history', 'foreign_pair', 'stale_nonce',
                                    'thread_flag', 'original_flag', 'partial', 'rewrite', 'substituted_contract', 'no_wire', 'no_reset',
                                    'halve', 'precision', 'fp16', 'boolean', 'missing_precision', 'camera_dtype', 'output_width',
                                    'shape_flag', 'extra_profile', 'budget_lost', 'budget_flag', 'failed_zero'])
def test_private_cpu_record(monkeypatch, tmp_path, change):
  original = tmp_path/'original'
  original.write_bytes(b'original')
  path = tmp_path/(fe.TRIAL + '.onnx')
  path.write_bytes(b'candidate')
  monkeypatch.setattr(prepare_engine, 'digest', lambda p: fe.CANDIDATE if p == path else fe_bench.MODEL)
  fake = SimpleNamespace(from_dict=lambda d: SimpleNamespace(**d))
  monkeypatch.setitem(sys.modules, 'jetlink.spec', SimpleNamespace(ModelSpec=fake))
  body = bytes(148*2576*2)
  digest = hashlib.sha256(body).hexdigest()
  cpu = proof()['cpu_replay']
  monkeypatch.setattr(fe.platform, 'machine', lambda: 'aarch64')
  frames = ['1'*64] * 8 + ['2'*64] * 140
  cpu.update(reference_outputs_sha256=digest, candidate_outputs_sha256=digest, inputs_sha256=fe._history_hash(frames))
  contract = dict(sha256=fe_bench.MODEL, inputs=[dict(name='img', shape=[1, 6], dtype='UINT8')],
                  outputs=[dict(name='outputs', shape=[1, 2576], dtype='FLOAT16')])
  interface = dict(inputs={'img': dict(shape=[1, 6], dtype='FLOAT16')},
                   outputs={'outputs': dict(shape=[1, 2576], dtype='FLOAT16')})
  trial = dict(name=fe.TRIAL, onnx=str(path), source=str(original), sha256=fe.CANDIDATE, strict_fp32=True,
               fp16_flag=False, full_model=True, arithmetic_rewrite=False, interface=interface)
  record = dict(trial=trial, spec=dict(sha256=fe_bench.MODEL, frame_skip=4), contract=contract, cpu_replay=cpu)
  if change == 'halve':
    trial['halve_workspace'] = True
  elif change == 'precision':
    trial['strict_fp32'] = False
  elif change == 'fp16':
    trial['fp16_flag'] = True
  elif change == 'boolean':
    trial.update(strict_fp32=1, fp16_flag=0)
  elif change == 'missing_precision':
    del trial['strict_fp32']
  elif change == 'camera_dtype':
    interface['inputs']['img']['dtype'] = 'UINT8'
  elif change == 'output_width':
    interface['outputs']['outputs']['shape'][1] -= 1
  elif change == 'shape_flag':
    interface['outputs']['outputs']['shape'][0] = True
  elif change == 'extra_profile':
    trial['unknown_key'] = True
  if change == 'partial':
    record['trial']['full_model'] = False
  if change == 'rewrite':
    record['trial']['arithmetic_rewrite'] = True
  cpu['reference'].update(inputs_sha256=cpu['inputs_sha256'], interface_sha256=fe._interface_hash(record['contract'], record['spec']))
  if change != 'substituted_contract':
    monkeypatch.setattr(fe, 'INTERFACE_SHA256', cpu['reference']['interface_sha256'])
  run_id = cpu['reference']['run_id']
  sidecar = change in ('sidecar', 'no_load', 'wrong_version')
  if sidecar:
    record['ort_sidecar_loaded'] = change != 'no_load'
    cpu['reference']['version'] = '1.23.2' if change != 'wrong_version' else '1.22.2'
  if change == 'foreign_pair':
    cpu['reference']['machine'] = cpu['machine'] = 'x86_64'
  if change == 'stale_nonce':
    cpu['reference']['run_id'] = '0'*32
  if change == 'converted':
    cpu['reference']['checked_uint8_to_fp16_images'] = ['img', 'big_img']
  record['reference'] = dict(cpu['reference'], frame_hashes=frames)
  if change == 'no_wire':
    cpu.pop('jetlink_frames', None)
  elif change == 'no_reset':
    cpu['jetlink_resets'] = 0
  elif change == 'foreign':
    cpu['machine'] = 'x86_64'
  elif change == 'no_arch':
    del cpu['machine']
  elif change == 'gpu_copy':
    cpu.update(cuda_graph_captured=True, raw_vs_replay={}, repeat_vs_replay={})
  elif change == 'other_input':
    cpu['inputs_sha256'] = '0' * 64
  elif change == 'other_shape':
    record['spec']['input_shapes'] = {'img': [1]}
  elif change == 'another_run':
    record['reference']['run_id'] = '0' * 32
  elif change == 'thread_flag':
    record['reference']['intra_op_threads'] = True
  elif change == 'original_flag':
    record['reference']['original_gpu_reference'] = 0
  elif change == 'other_history':
    frames[7], frames[8] = frames[8], frames[7]
  elif change == 'truncated':
    body = body[:-1]
  elif change == 'extra':
    body += b'x'
  elif change == 'digest':
    body = b'x' + body[1:]
  elif change == 'source':
    record['trial']['source'] = 'another'
  elif change == 'candidate':
    record['trial']['sha256'] = 'f'*64
  elif change == 'frame_skip':
    record['spec']['frame_skip'] = 3
  elif change == 'link':
    os.link(path, tmp_path/'alias')
  elif change == 'failed':
    record['failed'] = True
  elif change in ('budget_lost', 'budget_flag'):
    record['continuous_budget_lost'] = True if change == 'budget_lost' else 1
  elif change == 'failed_zero':
    record['failed'] = 0
  class BoundedStream(io.BytesIO):
    def read(self, n=-1):
      assert 0 < n <= 2576 * 2, 'CPU handoff read more than one frame'
      return super().read(n)
  stream = BoundedStream(json.dumps(record).encode() + (b'' if change == 'short_header' else b'\n') + body)
  report = {}
  if change in ('none', 'sidecar'):
    trial, baseline = fe._consume_cpu(stream, original, tmp_path, report, sidecar=sidecar, run_id=run_id)
    assert report.get('ort_sidecar_loaded', False) is sidecar
    assert trial == record['trial'] and report['cpu_replay'] == cpu
    assert len(baseline[3]) == 148 and baseline[3][7][0] == 'static' and baseline[3][8][0] == 'recurrent'
  else:
    with pytest.raises(ValueError):
      fe._consume_cpu(stream, original, tmp_path, report, sidecar=sidecar, run_id=run_id)
    assert 'ort_sidecar_loaded' not in report


@pytest.mark.parametrize('change', ['slow', 'no_plan', 'no_link', 'oom', 'missing_handoff', 'workspace', 'raw', 'cleanup', 'passed'])
def test_timing_is_independent_of_bit_parity(change, capsys):
  result = proof()
  row = result['trials'][0]
  if change == 'slow':
    row.update(state='failed', failed_phase='fe_replay')
    result['state'] = 'failed'
    row['gpu_replay']['candidate_call_ms'].update(maximum=50, at_least_50_ms=1)
  elif change == 'no_plan':
    row['plan_sha256'] = 'private/path'
  elif change == 'no_link':
    del row['parser_link_released']
  elif change == 'oom':
    row.update(failed_phase='building', state='failed', failure_diagnosis=dict(category='memory_allocation_failed', text='private/path'))
    del row['gpu_replay']
  elif change == 'missing_handoff':
    del result['heap']['handoff']
  elif change == 'workspace':
    row['workspace_bytes'] *= 2
  elif change == 'raw':
    row['gpu_replay']['raw_vs_replay']['different_values'] = 1
  elif change == 'cleanup':
    row['cleanup_error'] = ''
  report = fe_study.verdict(result)
  assert report['synthetic_passed'] == (change == 'passed')
  assert report['gpu_bit_exact'] == (change in ('passed', 'slow'))
  if change == 'slow':
    assert report['reason'] == 'GPU_TIMING'
  if change == 'oom':
    assert report['build_diagnosis'] == 'memory_allocation_failed' and report['failed_phase'] == 'building'
  assert 'private/path' not in str(report)
  report.update(model_verified=True, display_only=True, reverse_offroad=True, missing=[], ram_mib=6800, required_mib=6656,
                entry_ram_stage='pre_fork', entry_ram_kib=6800 << 10,
                memory_samples=3, stable_samples=3, entry_min_mib=6656, entry_available_bytes=[6656 << 20]*3,
                min_ram_mib=2200, free_mib=4096, required_free_mib=4096, phase='complete', driving_approved=False,
                production_cache_published=False)
  if change == 'passed':
    fe_bench.summarize(report, True)
    with pytest.raises(fe_bench.Stop):
      fe_bench.summarize({k: v for k, v in report.items() if k != 'same_inputs'}, True)
    with pytest.raises(fe_bench.Stop):
      fe_bench.summarize({k: v for k, v in report.items() if k != 'fe_runtime_verified'}, True)
    report.pop('output_sha256')
  with pytest.raises(fe_bench.Stop):
    fe_bench.summarize(report, True)
  assert 'private/path' not in capsys.readouterr().out


@pytest.mark.parametrize('fault', ['normal', 'apt_stale', 'session', 'untrusted', 'renderer', 'clock', 'bool'])
def test_remote_fe_read_only(monkeypatch, capsys, fault):
  now = [2.]
  actions = []
  identity = ('usb', '7000', 2, 3)
  token = 'a'*64
  def local():
    return dict(pid=2, connection_id=3, updated=now[0], state='connected', peer=dict(host_pid=5, jetson_boot_id='x',
                hud_pipeline=dict(renderer_pid=7, renderer_running=True)))
  def observe():
    now[0] += 30
    yield 30, now[0], 50, local()
  def request(**kwargs):
    if not kwargs:
      return dict(ok=True, csrf=token, management_busy=False)
    assert kwargs['token'] == token
    action = kwargs['action']
    actions.append(action)
    if action == 'offroad_system_status':
      return dict(ok=True, read_only=fault != 'untrusted', apt_pressure=dict(age_s=80 if fault == 'apt_stale' else 22,
                  state='no_volatile_apt_cache', candidate_bytes=0, removed_bytes=0, error=token))
    if action == 'performance':
      last = now[0] > 30
      return dict(ok=True, performance=dict(read_only=True, sample_monotonic=2 if fault == 'clock' else now[0],
                  memory=dict(memtotal_kb=7802740, memavailable_kb=(6511 if last else 6540)*1024, cached_kb=800000),
                  processes=[dict(service='nexo-hud-renderer', pid=(8 if last and fault == 'renderer' else 7),
                                  pss_kb=True if fault == 'bool' else 217*1024)]))
    if action == 'hud_trace':
      from openpilot.tools.jetson.tests.test_fe_profile import trace
      return trace(now[0], int(10*now[0]))
    assert action == 'performance_history'
    return dict(ok=True, history=dict(available=True, fresh=True, read_only=True, age_s=1.,
                samples=[dict(jetson_mono_s=30, memavailable_kb=6511*1024)]))
  monkeypatch.setattr(check, 'link_identity', lambda: None if fault == 'session' and now[0] > 30 else identity)
  monkeypatch.setattr(check, 'time', SimpleNamespace(monotonic=lambda: now[0]))
  monkeypatch.setattr(check, 'observe', observe)
  monkeypatch.setattr(check, 'status', local)
  monkeypatch.setattr(check, 'query_7000', request)
  monkeypatch.setattr(sys, 'argv', ['fe_check', '--remote-fe'])
  assert check.main() == int(fault in ('session', 'untrusted'))
  output = capsys.readouterr().out
  assert token not in output
  if fault == 'apt_stale':
    assert '후보가 없습니다' not in output
  if fault == 'untrusted':
    assert actions == ['offroad_system_status']
  elif fault == 'session':
    assert actions == ['offroad_system_status', 'performance', 'hud_trace']
  else:
    assert actions == ['offroad_system_status', 'performance', 'hud_trace', 'hud_trace', 'performance', 'performance_history']
    assert ('6540.0 → 6511.0 (-29.0)' in output) == (fault not in ('renderer', 'clock'))
    assert '145 MiB' in output
    if fault == 'bool':
      assert '렌더러 PSS' not in output


@pytest.mark.parametrize('other', ['--persistent-bulk', '--ai-status-only', '--parked-ai', '--remote-status', '--remote-profile'])
def test_remote_fe_never_composes_with_active_modes(monkeypatch, other):
  monkeypatch.setattr(check, 'query_7000', lambda **kw: pytest.fail('unexpected network access'))
  monkeypatch.setattr(sys, 'argv', ['fe_check', '--remote-fe', other])
  with pytest.raises(SystemExit):
    check.main()


def test_registration_requires_installer_permissions(tmp_path, monkeypatch):
  demo = tmp_path/'nexo-fe-boot'
  demo.write_bytes(bytes(43229))
  demo.chmod(0o775)
  monkeypatch.setattr(check, 'GENERATOR', demo)
  assert '권한' in check.boot_file()
  assert fe_study.host_boot(demo) == 'unverified'


def test_cpu_child_failure_preserves_counts_and_does_not_start_trt():
  import subprocess
  code = """
import sys
from pathlib import Path
from openpilot.tools.jetson import fe_gelu as fe
def deny(source, path, result, *, run_id):
  result['cpu_replay'] = {'static': {'different_values': 1}}
  raise ValueError('untrusted path')
fe.prepare_comparison = deny
sys.modules['jetlink.spec'] = None
report = {}
try:
  fe.isolated_comparison(Path('source'), Path('output'), report)
except ValueError as exc:
  assert 'CPU preparation' in str(exc) and 'untrusted' not in str(exc)
else:
  raise AssertionError('CPU failure crossed the build boundary')
assert 0 < report.pop('cpu_peak_kib') <= 16 << 20
assert report == {'cpu_replay': {'static': {'different_values': 1}}}
assert 'tensorrt' not in sys.modules
"""
  subprocess.run([sys.executable, '-B', '-c', code], check=True, timeout=15)
