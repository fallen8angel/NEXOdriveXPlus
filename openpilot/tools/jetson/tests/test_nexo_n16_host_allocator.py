from unittest.mock import Mock

import pytest

from openpilot.tools.jetson import nexo_n16_host_allocator as m


def test_arena_bound_is_explicit_and_requires_reuse():
  options = dict(reuse_checked_prepatch=True, no_compilation_cache=True,
                 whole_carrot_probe=True, parser_memory_probe=False, prepatch_only=False)
  m.validate_host_arena_mode(True, **options)
  for key in options:
    with pytest.raises(ValueError, match='Host arena bound'):
      m.validate_host_arena_mode(True, **{**options, key: not options[key]})
  m.validate_host_arena_mode(False, **{**options, 'reuse_checked_prepatch': False})


def test_glibc_policy_acceptance_is_not_memory_savings():
  libc = Mock()
  libc.gnu_get_libc_version.return_value = b'2.35'
  libc.mallopt.return_value = 1
  result = m.apply_arena_bound(libc)
  libc.mallopt.assert_called_once_with(-8, 1)
  assert result['mallopt_accepted'] is True
  assert result['memory_savings_proven'] is False
  assert result['actual_arena_count_measured'] is False
  libc.mallopt.return_value = 0
  with pytest.raises(RuntimeError, match='no fallback'):
    m.apply_arena_bound(libc)


def test_guard_failure_keeps_confirmed_reuse_but_not_activation():
  report = {'state': 'failed', 'checked_prepatch_reused': False, 'gpu_inference_verified': False,
            'production_activation_allowed': False}
  worker = {'state': 'running', 'checked_prepatch_reused': True, 'cpu_prepatch_skipped': True,
            'host_allocator': {'mallopt_accepted': True}, 'production_activation_allowed': True,
            'gpu_inference_verified': True}
  m.reconcile_worker_receipt(report, worker, reuse_requested=True, arena_requested=True)
  assert report['state'] == 'failed'
  assert report['checked_prepatch_reused'] and report['cpu_prepatch_skipped']
  assert report['host_allocator']['mallopt_accepted']
  assert not report['production_activation_allowed'] and not report['gpu_inference_verified']


def test_incomplete_worker_cannot_confirm_reuse():
  report = {'checked_prepatch_reused': False}
  m.reconcile_worker_receipt(report, {'checked_prepatch_reused': True},
                             reuse_requested=True, arena_requested=False)
  assert report['checked_prepatch_reused'] is False
