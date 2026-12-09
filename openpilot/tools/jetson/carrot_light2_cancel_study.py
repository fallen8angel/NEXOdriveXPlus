"""CPU-only cancellation protocol study; not a TensorRT or vehicle entry point.

The real vendor callback may be delayed. No runtime integration, cache writes,
GPU calls, service changes or authority to relax the independent hard guard.
"""
from dataclasses import dataclass
from threading import Lock
import re

from openpilot.tools.jetson.nexo_n16_memory_admission import START_MIN, RUNTIME_FLOOR

# Proposed research threshold only, not a measured safe cancellation margin.
EARLY_CANCEL = 3 * 1024**3
MAX_CACHE_BYTES = 32 << 20
_SHA = re.compile(r'[0-9a-f]{64}')


def _memory_valid(value):
  return type(value) is int and value > 0


class CancelStudy:
  """Thread-safe, latched decision logic for mocked progress callbacks."""

  def __init__(self, available_bytes):
    if not _memory_valid(available_bytes) or available_bytes < START_MIN:
      raise ValueError('Research start requires existing memory admission')
    self._lock = Lock()
    self._reason = None
    self._minimum = available_bytes
    self._hard_floor_seen = False
    self._guard_lost = False

  def step_complete(self, available_bytes, *, guards_ok):
    """False means request cancellation, not proof the builder has stopped."""
    with self._lock:
      if _memory_valid(available_bytes):
        self._minimum = min(self._minimum, available_bytes)
        if available_bytes < RUNTIME_FLOOR:
          self._hard_floor_seen = True
      if guards_ok is not True or not _memory_valid(available_bytes):
        self._guard_lost = True
      if self._reason is None:
        if guards_ok is not True or not _memory_valid(available_bytes):
          self._reason = 'invalid_or_lost_guard'
        elif available_bytes <= EARLY_CANCEL:
          self._reason = 'early_memory_cancel'
      return self._reason is None

  def snapshot(self):
    with self._lock:
      return {'cancel_requested': self._reason is not None,
              'reason': self._reason, 'minimum_available_bytes': self._minimum,
              'hard_floor_seen': self._hard_floor_seen, 'guard_lost': self._guard_lost}


@dataclass(frozen=True)
class CacheObservation:
  size: int
  sha256: str

  def valid(self):
    return (type(self.size) is int and 0 < self.size <= MAX_CACHE_BYTES
            and isinstance(self.sha256, str) and _SHA.fullmatch(self.sha256) is not None)


def assess_cancelled_return(study, *, returned_normally, plan_absent, hard_guard_triggered,
                            guards_ok, available_bytes):
  """Classify simulated post-return evidence; never authorize serialization."""
  s = study.snapshot()
  eligible = (s['reason'] == 'early_memory_cancel' and not s['hard_floor_seen'] and not s['guard_lost']
              and returned_normally is True and plan_absent is True
              and hard_guard_triggered is False and guards_ok is True
              and _memory_valid(available_bytes) and available_bytes > EARLY_CANCEL)
  return {**s, 'simulated_return_eligible': eligible,
          'serialization_authorized': False, 'gpu_build_authorized': False,
          'production_activation_allowed': False}


def assess_cache_observation(before, after, *, empty_bytes, strict_roundtrip_accepted):
  """Compare recorded metadata only; a changed blob is not a tactic hit."""
  valid = (isinstance(before, CacheObservation) and isinstance(after, CacheObservation)
           and before.valid() and after.valid()
           and type(empty_bytes) is int and 0 < empty_bytes <= before.size
           and after.size > empty_bytes and strict_roundtrip_accepted is True)
  return {'changed_accepted_payload_observed': bool(valid and before.sha256 != after.sha256),
          'size_increased': bool(valid and before.sha256 != after.sha256 and after.size > before.size),
          'tactic_hits_measured': False, 'build_memory_fit_proven': False,
          'seed_reuse_authorized': False, 'production_activation_allowed': False}
