"""Parked-onroad AI readiness reads: no TensorRT build, vehicle writes or service changes."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from aiohttp import web

from openpilot.selfdrive.carrot.server.features import jetson as api


def request(action='parked_check', token='test-token'):
  async def read(_limit):
    return json.dumps({'action': action}).encode('utf-8')
  return SimpleNamespace(
    app={'jetson_status_state': {'csrf': 'test-token', 'action_lock': asyncio.Lock()}},
    headers={'X-Jetson-Token': token}, content_type='application/json',
    content=SimpleNamespace(read=read),
  )


def configure(monkeypatch, *, allowed=True, stages=('idle',), remote_ok=True, same_sha=True):
  calls = []
  park_calls = []
  statuses = iter(stages)
  monkeypatch.setattr(api, 'target', lambda: 'jetlink@192.168.100.250')
  monkeypatch.setattr(api, '_hud_update_status', lambda: {'stage': next(statuses, 'idle')})
  def parked():
    park_calls.append(True)
    return allowed, '실시간 P단·완전 정지·주행 제어 비활성 확인' if allowed else 'P단 확인 불가'
  monkeypatch.setattr(api.hud_updater, 'installation_ready', parked)
  async def ssh(target, action, *args, **kwargs):
    calls.append((target, action))
    if not remote_ok:
      return {'ok': False, 'error': 'SSH unavailable'}
    return {'ok': True, 'inference_readiness': {
      'installed_sha256': 'a' * 64 if same_sha else 'b' * 64,
      'model_file_ready': True, 'engine_file_present': False,
      'blockers': ['CURRENT_TRT_ENGINE_NOT_BUILT']}}
  monkeypatch.setattr(api, 'ssh_action', ssh)
  def identity(*, identity_only):
    assert identity_only is True
    return 'a' * 64, {}
  monkeypatch.setattr(api, 'comma_model', identity)
  return calls, park_calls


@pytest.mark.asyncio
async def test_parked_readonly_works_on_verified_p_without_reverse_ssh(monkeypatch):
  calls, park_calls = configure(monkeypatch)
  resp = await api.api_engine_experiment(request())
  data = json.loads(resp.body)
  assert resp.status == 200 and data['ok']
  assert data['mode'] == 'parked_read_only'
  assert data['model_sha_match'] is True
  assert data['engine_build_performed'] is False
  assert data['driving_activation_performed'] is False
  assert data['vehicle_inference_verified'] is False
  assert calls == [('jetlink@192.168.100.250', 'inference_readiness')]
  assert len(park_calls) == 2


@pytest.mark.asyncio
async def test_unverified_p_does_not_contact_jetson(monkeypatch):
  calls, _ = configure(monkeypatch, allowed=False)
  resp = await api.api_engine_experiment(request())
  assert resp.status == 409
  assert json.loads(resp.body)['code'] == 'PARK_NOT_VERIFIED'
  assert calls == []


@pytest.mark.asyncio
async def test_concurrent_hud_update_prevents_parked_check(monkeypatch):
  calls, _ = configure(monkeypatch, stages=('installing',))
  resp = await api.api_engine_experiment(request())
  assert resp.status == 409
  assert json.loads(resp.body)['code'] == 'HUD_UPDATE_BUSY'
  assert not calls


@pytest.mark.asyncio
async def test_ssh_failure_does_not_claim_ai_ready(monkeypatch):
  calls, _ = configure(monkeypatch, remote_ok=False)
  resp = await api.api_engine_experiment(request())
  assert resp.status == 502
  assert json.loads(resp.body)['code'] == 'READINESS_UNAVAILABLE'
  assert calls == [('jetlink@192.168.100.250', 'inference_readiness')]


@pytest.mark.asyncio
async def test_park_loss_during_read_does_not_report_success(monkeypatch):
  calls, _ = configure(monkeypatch)
  checks = iter([(True, 'P confirmed'), (False, 'Drive selected')])
  monkeypatch.setattr(api.hud_updater, 'installation_ready', lambda: next(checks))
  resp = await api.api_engine_experiment(request())
  assert resp.status == 409
  assert json.loads(resp.body)['code'] == 'PARK_STATE_CHANGED'
  assert calls == [('jetlink@192.168.100.250', 'inference_readiness')]


@pytest.mark.asyncio
async def test_sha_mismatch_explicit_and_no_build(monkeypatch):
  configure(monkeypatch, same_sha=False)
  resp = await api.api_engine_experiment(request())
  data = json.loads(resp.body)
  assert resp.status == 200
  assert data['model_sha_match'] is False
  assert data['engine_build_performed'] is False


@pytest.mark.asyncio
async def test_csrf_token_required(monkeypatch):
  calls, _ = configure(monkeypatch)
  with pytest.raises(web.HTTPForbidden):
    await api.api_engine_experiment(request(token='invalid'))
  assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize('selected', ['n16_precision_pair', 'n16_precision_off', 'n16_boundary_trace', 'n16_encoder_trace', 'n16_conv_isolated',
                                     'n16_conv_mixed', 'n16_layernorm', 'fe_gelu_replay'])
async def test_named_trial_start_needs_live_offroad_and_inactive_ai(monkeypatch, tmp_path, selected):
  req = request()
  async def read(_):
    return json.dumps({'action': 'start', 'confirm': True, 'trial': selected, 'comma_user': 'comma'}).encode()
  req.content.read = read
  monkeypatch.setattr(api, 'target', lambda: 'jetlink@jetson')
  monkeypatch.setattr(api, 'snapshot', lambda _: {})
  monkeypatch.setattr(api, '_hud_update_status', lambda: {'stage': 'idle'})
  enabled = tmp_path / 'enabled'
  monkeypatch.setattr(api, 'JETLINK_ENABLED', enabled)
  calls = []
  async def ssh(*args):
    calls.append(args)
    return {'ok': True, 'experiment': {'state': 'accepted'}}
  monkeypatch.setattr(api, 'ssh_action', ssh)
  monkeypatch.setattr(api.lte_share, 'offroad', lambda: False)
  assert (await api.api_engine_experiment(req)).status == 409
  monkeypatch.setattr(api.lte_share, 'offroad', lambda: True)
  enabled.touch()
  assert (await api.api_engine_experiment(req)).status == 409 and not calls
  enabled.unlink()
  assert (await api.api_engine_experiment(req)).status == 200
  assert calls == [('jetlink@jetson', 'start_engine_experiment', True, 'comma', selected)]


@pytest.mark.asyncio
async def test_short_status_read_never_launches_trial(monkeypatch):
  req = request()
  async def read(_):
    return b'{"action":"status","trial":"n16_precision_pair"}'
  req.content.read = read
  monkeypatch.setattr(api, 'target', lambda: 'jetlink@jetson')
  async def ssh(_, action):
    assert action == 'n16_partition_parity_status'
    return {'ok': True, 'offline_carrot_precision_pair': {'state': 'running', 'phase': 'gpu_plain'}}
  monkeypatch.setattr(api, 'ssh_action', ssh)
  data = json.loads((await api.api_engine_experiment(req)).body)
  assert data['experiment'] == {'state': 'running', 'phase': 'gpu_plain'}


@pytest.mark.asyncio
@pytest.mark.parametrize('same_sha', [True, False])
async def test_encoder_status_uses_separate_receipt_and_scopes_prior_conv(monkeypatch, same_sha):
  req = request()
  async def read(_):
    return b'{"action":"status","trial":"n16_encoder_trace"}'
  req.content.read = read
  monkeypatch.setattr(api, 'target', lambda: 'jetlink@jetson')
  async def ssh(_, action):
    assert action == 'n16_partition_parity_status'
    return {'ok': True, 'offline_carrot_encoder_trace': {'state': 'running', 'model_sha256': 'a'*64},
            'offline_carrot_left_trace': {'state': 'previous'},
            'offline_isolated_conv': {'model_sha256': ('a' if same_sha else 'b')*64,
                                      'isolated_conv_cpu': {'cases': [{'case': 0,
                                        'conv16_cpu_vs_rounded_oracle': {'max_abs_error': .1},
                                        'conv32_cpu_vs_oracle': {'max_abs_error': .001}}]}}}
  monkeypatch.setattr(api, 'ssh_action', ssh)
  receipt = json.loads((await api.api_engine_experiment(req)).body)['experiment']
  assert receipt['state'] == 'running'
  assert bool(receipt.get('prior_isolated_conv')) is same_sha

@pytest.mark.asyncio
async def test_managed_conv_partial_status_is_read_only_and_scopes_the_trace(monkeypatch):
  req = request()
  async def read(_):
    return b'{"action":"status","trial":"n16_conv_isolated"}'
  req.content.read = read
  monkeypatch.setattr(api, 'target', lambda: 'jetlink@jetson')
  async def ssh(_, action):
    assert action == 'n16_partition_parity_status'
    gpu = {'conv16': {'cases': [{'case': 0, 'gpu_vs_cpu': {'max_abs_error': .125, 'outside_tolerance': 5, 'elements': 10},
                                 'gpu_vs_fp64_oracle': {'max_abs_error': .25}}]}}
    return {'ok': True, 'offline_isolated_conv': {'state': 'previous'},
            'offline_managed_isolated_conv': {'state': 'failed', 'model_sha256': 'a'*64, 'isolated_conv_gpu': gpu},
            'offline_carrot_encoder_trace': {'model_sha256': 'a'*64, 'boundary_anchor_exact': False,
                                            'plain_to_instrumented_gpu_boundary_errors': {'Add27': 1.0}}}
  monkeypatch.setattr(api, 'ssh_action', ssh)
  receipt = json.loads((await api.api_engine_experiment(req)).body)['experiment']
  assert receipt['state'] == 'failed' and receipt['prior_trace_boundary_delta'] == {'Add27': 1.0}
  assert len(receipt['comparison']) == 1 and '5/10' in receipt['comparison'][0]

@pytest.mark.asyncio
async def test_mixed_status_reports_only_measured_control_and_original_reference(monkeypatch):
  req = request()
  async def read(_):
    return b'{"action":"status","trial":"n16_conv_mixed"}'
  req.content.read = read
  monkeypatch.setattr(api, 'target', lambda: 'jetlink@jetson')
  async def ssh(_, action):
    assert action == 'n16_partition_parity_status'
    return {'ok': True, 'offline_managed_isolated_conv': {'state': 'unrelated'},
            'offline_mixed_conv': {'state': 'partial', 'isolated_conv_cpu': {
                'original_graph_cpu_vs_fp64_oracle': {'max_abs_error': .22, 'outside_tolerance': 3, 'elements': 10}},
              'isolated_conv_gpu': {'convmixed': {'cases': [{'case': 0,
                'gpu_vs_rounded_fp32_gpu': {'max_abs_error': .01, 'outside_tolerance': 1, 'elements': 10}}]}}}}
  monkeypatch.setattr(api, 'ssh_action', ssh)
  result = json.loads((await api.api_engine_experiment(req)).body)['experiment']
  assert result['state'] == 'partial'
  assert '원본 그래프 CPU' in result['comparison'][0] and '3/10' in result['comparison'][0]
  assert 'FP32 GPU를 FP16' in result['comparison'][1] and '1/10' in result['comparison'][1]


@pytest.mark.asyncio
async def test_layernorm_status_separates_partial_receipt_from_old_conv(monkeypatch):
  req = request()
  async def read(_):
    return b'{"action":"status","trial":"n16_layernorm"}'
  req.content.read = read
  monkeypatch.setattr(api, 'target', lambda: 'jetlink@jetson')
  async def ssh(_, action):
    assert action == 'n16_partition_parity_status'
    metric = {'max_abs_error': .1, 'outside_tolerance': 2, 'elements': 256}
    return {'ok': True, 'offline_mixed_conv': {'state': 'complete'},
            'offline_layernorm': {'state': 'failed', 'isolated_norm_gpu': {'convmixed': {'propagated_delta_fp64': metric},
                                  'norm16': {'cases': {'gpu_conv': {'gpu_vs_cpu': metric}}}}}}
  monkeypatch.setattr(api, 'ssh_action', ssh)
  result = json.loads((await api.api_engine_experiment(req)).body)['experiment']
  assert result['state'] == 'failed'
  assert len(result['comparison']) == 2 and all('2/256' in line for line in result['comparison'])
  assert '전파' in result['comparison'][0] and 'GPU/CPU' in result['comparison'][1]


@pytest.mark.asyncio
async def test_changed_model_during_parked_hash_cannot_admit_readiness(monkeypatch):
  calls, _ = configure(monkeypatch)
  def changed(*, identity_only):
    assert identity_only is True
    raise ValueError('private path')
  monkeypatch.setattr(api, 'comma_model', changed)
  response = await api.api_engine_experiment(request())
  assert response.status == 409
  assert json.loads(response.body)['code'] == 'COMMA_MODEL_CHANGED'
  assert b'private path' not in response.body
  assert calls == [('jetlink@192.168.100.250', 'inference_readiness')]
