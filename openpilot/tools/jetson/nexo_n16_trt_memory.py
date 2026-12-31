"""Opt-in 8 GiB N16 experiment: lower TensorRT tactic memory, not live AI."""
from __future__ import annotations
from contextlib import contextmanager
import inspect

MIB = 1048576


def validate_tactic_dram_mib(value, *, allow_low_memory=False, allow_tighter_tactic=False):
  if value is None:
    return None
  allowed = (256, 512, 1024) if allow_low_memory is True else (512, 1024)
  if allow_low_memory is True and allow_tighter_tactic is True:
    allowed = (128, *allowed)
  if type(value) is not int or value not in allowed:
    raise ValueError('tactic_dram_mib must be an explicitly permitted pool limit')
  return value * MIB


class _BoundedBuilder:
  def __init__(self, native, trt, limit, no_compilation_cache=False, on_verified=None, verify_lean_level=None,
               on_returned=None, strip_refit=False, on_precision_verified=None, strong_precision=False):
    self._on_precision_verified = on_precision_verified
    self._strong_precision = strong_precision
    self._strip_refit = strip_refit
    self._verify_lean_level = verify_lean_level
    self._on_returned = on_returned
    self._native, self._trt, self._limit = native, trt, limit
    self._no_compilation_cache, self._on_verified = no_compilation_cache, on_verified
    if not hasattr(native, 'max_threads'):
      raise RuntimeError('TensorRT Builder.max_threads unavailable')
    native.max_threads = 1
    if native.max_threads != 1:
      raise RuntimeError('TensorRT did not accept single builder thread')

  def create_network(self, flags):
    if self._strong_precision:
      if flags != 0:
        raise ValueError('Unexpected pinned vendor network flags')
      flags = 1 << int(self._trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    return self._native.create_network(flags)

  def create_builder_config(self):
    config = self._native.create_builder_config()
    pool = getattr(getattr(self._trt, 'MemoryPoolType', None), 'TACTIC_DRAM', None)
    if pool is None:
      raise RuntimeError('TensorRT TACTIC_DRAM unavailable')
    if not callable(getattr(config, 'set_memory_pool_limit', None)) or not callable(getattr(config, 'get_memory_pool_limit', None)):
      raise RuntimeError('TensorRT memory pool API unavailable')
    config.set_memory_pool_limit(pool, self._limit)
    if config.get_memory_pool_limit(pool) != self._limit:
      raise RuntimeError('TensorRT rejected TACTIC_DRAM limit')
    if not hasattr(config, 'max_aux_streams'):
      raise RuntimeError('TensorRT max_aux_streams unavailable')
    config.max_aux_streams = 0
    if config.max_aux_streams != 0:
      raise RuntimeError('TensorRT rejected max_aux_streams=0')
    if self._no_compilation_cache:
      flag = getattr(getattr(self._trt, 'BuilderFlag', None), 'DISABLE_COMPILATION_CACHE', None)
      if flag is None or not callable(getattr(config, 'set_flag', None)) or not callable(getattr(config, 'get_flag', None)):
        raise RuntimeError('TensorRT compilation-cache flag API unavailable')
      config.set_flag(flag)
      if not config.get_flag(flag):
        raise RuntimeError('TensorRT rejected DISABLE_COMPILATION_CACHE')
    if self._on_precision_verified is not None:
      if self._strong_precision:
        from openpilot.tools.jetson import nexo_n16_candidate_strong_precision as precision
      else:
        from openpilot.tools.jetson import nexo_n16_candidate_precision as precision
      precision.configure(self._trt, config)
    return config

  def _verify_limits(self, config):
    # Vendor configuration follows create_builder_config(). Read back the
    # effective limits, including on the ordinary 512/1024 MiB paths.
    pools = self._trt.MemoryPoolType
    limits = ((self._native.max_threads, 1), (config.max_aux_streams, 0),
              (config.get_memory_pool_limit(pools.TACTIC_DRAM), self._limit))
    lean = self._verify_lean_level is not None
    tighter = self._limit == 128 * MIB
    if lean and self._limit != 256 * MIB:
      raise RuntimeError('Lean effective TensorRT settings changed before build')
    if lean or tighter:
      limits += ((config.get_memory_pool_limit(pools.WORKSPACE), 256 * MIB),
                 (config.builder_optimization_level, self._verify_lean_level if lean else 0))
    if any(type(value) is not int or value != expected for value, expected in limits):
      if tighter:
        raise RuntimeError('Tighter tactic experiment effective profile changed before build')
      raise RuntimeError('Bounded effective TensorRT settings changed before build')
    if self._no_compilation_cache:
      flags = self._trt.BuilderFlag
      if config.get_flag(flags.DISABLE_COMPILATION_CACHE) is not True:
        raise RuntimeError('Compilation-cache flag lost before build')
      timing_off = getattr(flags, 'DISABLE_TIMING_CACHE', None)
      if timing_off is None or config.get_flag(timing_off) is not False:
        raise RuntimeError('Timing-cache state unavailable or disabled; experiment must isolate compilation cache')
      expected_fp16 = not self._strong_precision
      if lean and config.get_flag(flags.FP16) is not expected_fp16:
        raise RuntimeError('Lean effective TensorRT settings changed before build')

  def build_serialized_network(self, network, config):
    self._verify_limits(config)
    if self._no_compilation_cache:
      if self._strip_refit:
        from openpilot.tools.jetson.nexo_n16_strip_refit import configure_strip
        configure_strip(self._trt, config)
      if self._on_verified is not None:
        self._on_verified()
    if self._on_precision_verified is not None:
      if self._strong_precision:
        from openpilot.tools.jetson import nexo_n16_candidate_strong_precision as precision
      else:
        from openpilot.tools.jetson import nexo_n16_candidate_precision as precision
      self._on_precision_verified(precision.constrain(self._trt, network, config))
    # Precision/refit setup and callbacks can run after the initial check.
    if self._strip_refit or self._on_verified is not None or self._on_precision_verified is not None:
      self._verify_limits(config)
    plan = self._native.build_serialized_network(network, config)
    if self._on_returned is not None:
      self._on_returned(plan is not None)
    return plan

  def __getattr__(self, name):
    return getattr(self._native, name)


class _TrtView:
  """Override only the pinned vendor module's TRT reference in this worker."""

  def __init__(self, module, limit, no_compilation_cache=False, on_verified=None, verify_lean_level=None,
               on_returned=None, strip_refit=False, on_precision_verified=None, strong_precision=False):
    self._on_precision_verified = on_precision_verified
    self._strong_precision = strong_precision
    self._strip_refit = strip_refit
    self._verify_lean_level = verify_lean_level
    self._on_returned = on_returned
    self._module, self._limit = module, limit
    self.allocator = None
    self._no_compilation_cache, self._on_verified = no_compilation_cache, on_verified

  def Builder(self, *args, **kwargs):
    builder = self._module.Builder(*args, **kwargs)
    if self.allocator is not None:
      builder.gpu_allocator = self.allocator
    return _BoundedBuilder(builder, self._module, self._limit,
                           self._no_compilation_cache, self._on_verified, self._verify_lean_level, self._on_returned, self._strip_refit,
                           self._on_precision_verified, self._strong_precision)

  def __getattr__(self, name):
    return getattr(self._module, name)


@contextmanager
def bounded_vendor_builder(vendor, tactic_dram_mib, *, allow_low_memory=False,
                           no_compilation_cache=False, on_verified=None, allow_tighter_tactic=False,
                           verify_lean_level=None, on_returned=None, strip_refit=False, allocator=None,
                           on_precision_verified=None, strong_precision=False):
  if type(strong_precision) is not bool or (strong_precision and on_precision_verified is None):
    raise ValueError('Strong precision requires explicit candidate callback')
  if on_precision_verified is not None and (not callable(on_precision_verified)
      or verify_lean_level != 3 or not no_compilation_cache or strip_refit or allocator is not None
      or allow_tighter_tactic):
    raise ValueError('Precision probe requires isolated lean Opt3 without refit or allocation tracing')
  if allocator is not None and strip_refit is not True:
    raise ValueError('Allocation tracing requires a private stripped plan')
  if type(strip_refit) is not bool or (strip_refit and (verify_lean_level != 3 or not callable(on_returned))):
    raise ValueError('Stripped plans require explicit monitored Opt3')
  if on_returned is not None and (verify_lean_level != 3 or not callable(on_returned)):
    raise ValueError('Native return observation requires the isolated lean Opt3 profile')
  if verify_lean_level is not None and (type(verify_lean_level) is not int or verify_lean_level not in (0, 3)
                                        or tactic_dram_mib != 256 or not no_compilation_cache or on_verified is None):
    raise ValueError('Invalid lean builder profile')
  if type(allow_tighter_tactic) is not bool or (allow_tighter_tactic and not (
      allow_low_memory is True and no_compilation_cache is True and tactic_dram_mib == 128)):
    raise ValueError('Tighter tactic experiment requires explicit isolated tactic128 and no compilation cache')
  if type(no_compilation_cache) is not bool or (no_compilation_cache and (
      allow_low_memory is not True or tactic_dram_mib != (128 if allow_tighter_tactic else 256))):
    raise ValueError('Compilation-cache experiment requires explicit low-memory tactic256')
  limit = validate_tactic_dram_mib(tactic_dram_mib, allow_low_memory=allow_low_memory,
                                   allow_tighter_tactic=allow_tighter_tactic)
  if limit is None:
    raise ValueError('Explicit tactic DRAM limit required')
  try:
    source = inspect.getsource(vendor.build_engine)
  except (OSError, TypeError) as e:
    raise RuntimeError('Pinned Carrot builder source unavailable') from e
  if not all(s in source for s in ('trt.Builder(', 'create_builder_config(', 'build_serialized_network(')):
    raise RuntimeError('Pinned Carrot builder contract changed')
  original = vendor.trt
  if getattr(original, '__version__', None) != '10.3.0':
    raise RuntimeError('Requires pinned TensorRT 10.3.0')
  if strip_refit:
    from openpilot.tools.jetson.nexo_n16_strip_refit import check_api
    check_api(original)
  vendor.trt = _TrtView(original, limit, no_compilation_cache, on_verified, verify_lean_level,
                        on_returned, strip_refit, on_precision_verified, strong_precision)
  vendor.trt.allocator = allocator
  try:
    yield
  finally:
    vendor.trt = original
