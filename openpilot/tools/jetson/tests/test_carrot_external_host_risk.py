from types import SimpleNamespace
import subprocess

import pytest

from openpilot.tools.jetson import carrot_external_host_risk as risk
from openpilot.tools.jetson.carrot_external_catalog import reset_evidence


@pytest.mark.parametrize('stdout,code,expected', [
  ('NV Power Mode: MAXN_SUPER\n2\n', 0, 'MAXN_SUPER'),
  ('NV Power Mode: 15W\n1\n', 0, '15W'),
  ('NV Power Mode: MAXN_SUPER\n2\n', 1, None),
  ('MAXN_SUPER', 0, None),
  ('NV Power Mode: MAXN_SUPER\n2\nextra', 0, None),
  ('x' * 4097, 0, None),
])
def test_power_query_is_read_only(stdout, code, expected):
  def run(argv, **kw):
    assert argv == ['/usr/sbin/nvpmodel', '-q']
    assert kw['timeout'] == 3 and kw['check'] is False
    return SimpleNamespace(stdout=stdout, returncode=code)
  result = risk.power_mode(run)
  assert result['mode_name'] == expected
  assert result['maxn_super_observed'] is (expected == 'MAXN_SUPER')
  assert result['power_mode_changed'] is False


def test_query_timeout_does_not_change_power():
  def run(*args, **kwargs):
    raise subprocess.TimeoutExpired(args[0], 3)
  assert risk.power_mode(run)['state'] == 'unavailable'


def test_prior_console_has_independent_markers(tmp_path):
  p = tmp_path / 'console-ramoops-0'
  assert reset_evidence(tmp_path)['available'] is False
  p.write_text('NvMapMemAllocInternalTagged: 1075072515 error 12\n'
               'nvgpu: PMU wait timeout expired\nreboot: Restarting system\n')
  result = reset_evidence(tmp_path)
  assert result['nvmap_error_12_observed'] and result['gpu_pmu_timeout_observed']
  assert result['pmu_precedes_restart_in_console'] and result['nvmap_precedes_restart_in_console']
  assert not result['kernel_oom_observed'] and not result['reboot_cause_confirmed']
  assert not result['same_cause_as_upstream_failure_verified']
  p.write_text('NvMapMemAllocInternalTagged: 1 error 120\nOut of memory: Killed process 42\n')
  result = reset_evidence(tmp_path)
  assert result['kernel_oom_observed'] and not result['nvmap_error_12_observed']
  p.unlink()
  p.symlink_to(tmp_path / 'missing')
  assert reset_evidence(tmp_path)['available'] is False


def test_upstream_risk_does_not_claim_cold_success_or_oom_cause():
  result = risk.upstream_risk()
  assert result['smallest_onnx'] == 'light-speed-2'
  assert result['model_onnx_bytes']['light-speed-2'] == 768749892
  assert result['fairy_tale']['interrupted_staged_plan_bytes'] == 534724608
  assert not result['fairy_tale']['completed_atomic_plan_verified']
  assert not result['upstream_fallback']['ported_to_vehicle_control']
  assert not result['minimum_build_peak_ram_model_verified']
  assert not result['retry_authorized']


def test_even_favorable_passive_evidence_does_not_authorize_gpu():
  seed = {'state': 'identity_observed'}
  memory = {'start_reserve_observed_at_both_endpoints': True}
  console = {'available': True}
  power = {'state': 'observed'}
  result = risk.next_diagnostic(seed, memory, console, power)
  assert result['observations_requiring_review'] == []
  assert not result['retry_authorized'] and not result['host_stability_verified']
  result = risk.next_diagnostic({}, {}, {'available': True, 'nvmap_error_12_observed': True}, {})
  assert len(result['observations_requiring_review']) == 4
  assert not result['automatic_power_or_service_change']
