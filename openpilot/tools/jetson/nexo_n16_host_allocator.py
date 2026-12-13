"""Opt-in host allocator experiment in the disposable N16 native builder.

glibc mallopt(3), M_ARENA_MAX=-8: fewer arenas can reduce fragmentation,
but accepted configuration is not evidence of lower RSS or a memory-fit result.
No GPU allocation, model arithmetic, system tuning or service changes here.
"""
from __future__ import annotations

M_ARENA_MAX = -8
ARENA_LIMIT = 1


def validate_host_arena_mode(enabled, *, reuse_checked_prepatch, no_compilation_cache,
                             whole_carrot_probe, parser_memory_probe, prepatch_only):
  if type(enabled) is not bool or (enabled and not (
      reuse_checked_prepatch is True and no_compilation_cache is True and whole_carrot_probe is True
      and parser_memory_probe is False and prepatch_only is False)):
    raise ValueError('Host arena bound requires isolated whole build with checked ONNX reuse')


def apply_arena_bound(libc=None):
  """Call only in the freshly spawned native builder, before importing TRT."""
  import ctypes
  if libc is None:
    libc = ctypes.CDLL('libc.so.6')
  version = libc.gnu_get_libc_version
  version.argtypes = []
  version.restype = ctypes.c_char_p
  glibc_version = version().decode('ascii')
  mallopt = libc.mallopt
  mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
  mallopt.restype = ctypes.c_int
  if mallopt(M_ARENA_MAX, ARENA_LIMIT) != 1:
    raise RuntimeError('glibc rejected M_ARENA_MAX=1; no fallback build')
  return {'allocator': 'glibc', 'version': glibc_version, 'arena_limit_requested': ARENA_LIMIT,
          'mallopt_accepted': True, 'actual_arena_count_measured': False,
          'memory_savings_proven': False, 'scope': 'isolated_native_builder_only'}


def reconcile_worker_receipt(report, worker, *, reuse_requested, arena_requested):
  """Retain factual progress even when the guardian aborts a native build.

  Never promote worker state, engine validity, accuracy or activation flags.
  """
  if not isinstance(worker, dict):
    return
  if reuse_requested and worker.get('checked_prepatch_reused') is True and worker.get('cpu_prepatch_skipped') is True:
    report.update(checked_prepatch_reused=True, cpu_prepatch_skipped=True)
  if arena_requested:
    receipt = worker.get('host_allocator')
    if isinstance(receipt, dict) and receipt.get('mallopt_accepted') is True:
      report['host_allocator'] = receipt


def glibc_sampler():
  """Resolve the read-only ABI once in the child. mallinfo2 cannot attribute CUDA allocations."""
  import ctypes

  class Mallinfo2(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in
                'arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost'.split()]

  try:
    read = ctypes.CDLL('libc.so.6').mallinfo2
  except (AttributeError, OSError):
    return None
  read.argtypes = []
  read.restype = Mallinfo2

  def sample():
    info = read()
    return {'glibc_in_use_bytes': info.uordblks, 'glibc_mmap_bytes': info.hblkhd,
            'glibc_free_arena_bytes': info.fordblks}
  return sample
