"""CPU-only bounded Carrot N16 builder isolation regression tests."""
from types import SimpleNamespace
import pytest
from openpilot.tools.jetson.nexo_n16_trt_memory import (
  MIB, bounded_vendor_builder, validate_tactic_dram_mib,
)


def test_profile_bounds():
  assert validate_tactic_dram_mib(None) is None
  assert validate_tactic_dram_mib(512) == 512*MIB
  assert validate_tactic_dram_mib(1024) == 1024*MIB
  for item in (-1, 0, 128, 256, 2048, True, '512', 512.0):
    with pytest.raises(ValueError):
      validate_tactic_dram_mib(item)


def fake_vendor(missing_pool=False, reject=False, version='10.3.0', reject_flag=False, lose_flag=False,
                lose_pool=False):
  class Config:
    max_aux_streams = 4
    builder_optimization_level = 0
    def __init__(self):
      self.pools = {}
      self.flags = set()
    def set_flag(self, flag):
      if not reject_flag:
        self.flags.add(flag)
    def get_flag(self, flag):
      return flag in self.flags
    def set_memory_pool_limit(self, pool, size):
      if not reject:
        self.pools[pool] = size
    def get_memory_pool_limit(self, pool):
      return self.pools.get(pool, 0)
  class Builder:
    max_threads = 8
    def __init__(self, logger):
      self.config = None
    def create_network(self, flags):
      return 'network'
    def create_builder_config(self):
      self.config = Config()
      return self.config
    def build_serialized_network(self, net, cfg):
      return {'threads': self.max_threads, 'pools': cfg.pools, 'aux': cfg.max_aux_streams}
  trt = SimpleNamespace(__version__=version, Builder=Builder,
                        MemoryPoolType=SimpleNamespace(TACTIC_DRAM=None if missing_pool else 99, WORKSPACE=98),
                        BuilderFlag=SimpleNamespace(DISABLE_COMPILATION_CACHE=17, DISABLE_TIMING_CACHE=18))
  vendor = SimpleNamespace(trt=trt)
  def build_engine():
    trt = vendor.trt
    builder = trt.Builder(None)
    network = builder.create_network(0)
    config = builder.create_builder_config()
    if lose_flag:
      config.flags.clear()
    if config.pools.get(99) == 128 * MIB:
      config.pools[98] = 256 * MIB
      if lose_pool:
        config.pools[99] = 256 * MIB
    return builder.build_serialized_network(network, config)
  vendor.build_engine = build_engine
  return vendor, trt


def test_native_carrot_builder_remains_unchanged_after_trial():
  vendor, original = fake_vendor()
  assert vendor.build_engine()['threads'] == 8
  with bounded_vendor_builder(vendor, 512):
    assert vendor.build_engine() == {'threads': 1, 'pools': {99: 512*MIB}, 'aux': 0}
  assert vendor.trt is original
  assert vendor.build_engine()['threads'] == 8


def test_rejected_pool_limit_restores_vendor():
  vendor, original = fake_vendor(reject=True)
  with pytest.raises(RuntimeError, match='rejected'):
    with bounded_vendor_builder(vendor, 512):
      vendor.build_engine()
  assert vendor.trt is original


def test_missing_tactic_dram_rejected():
  vendor, original = fake_vendor(missing_pool=True)
  with pytest.raises(RuntimeError, match='unavailable'):
    with bounded_vendor_builder(vendor, 1024):
      vendor.build_engine()
  assert vendor.trt is original


def test_unexpected_vendor_or_trt_version_rejected():
  vendor, original = fake_vendor(version='11.0.0')
  with pytest.raises(RuntimeError, match='10.3.0'):
    with bounded_vendor_builder(vendor, 512):
      pass
  assert vendor.trt is original
  vendor, original = fake_vendor()
  vendor.build_engine = lambda: None
  with pytest.raises(RuntimeError, match='source unavailable|contract changed'):
    with bounded_vendor_builder(vendor, 512):
      pass
  assert vendor.trt is original


def test_low_memory_pool_is_explicit_and_read_back():
  assert validate_tactic_dram_mib(256, allow_low_memory=True) == 256*MIB
  with pytest.raises(ValueError):
    validate_tactic_dram_mib(256)
  vendor, original = fake_vendor()
  with bounded_vendor_builder(vendor, 256, allow_low_memory=True):
    assert vendor.build_engine() == {'threads': 1, 'pools': {99: 256*MIB}, 'aux': 0}
  assert vendor.trt is original
  vendor, original = fake_vendor(reject=True)
  with pytest.raises(RuntimeError, match='rejected'):
    with bounded_vendor_builder(vendor, 256, allow_low_memory=True):
      vendor.build_engine()
  assert vendor.trt is original


def test_compilation_cache_profile_verified_at_build_and_restored():
  vendor, original = fake_vendor()
  verified = []
  with bounded_vendor_builder(vendor, 256, allow_low_memory=True, no_compilation_cache=True,
                              on_verified=lambda: verified.append(True)):
    assert vendor.build_engine()['threads'] == 1
  assert verified == [True]
  assert vendor.trt is original
  assert vendor.build_engine()['threads'] == 8


@pytest.mark.parametrize('options, reason', [({'reject_flag': True}, 'rejected DISABLE'),
                                              ({'lose_flag': True}, 'flag lost')])
def test_compilation_cache_flag_fail_closed(options, reason):
  vendor, original = fake_vendor(**options)
  with pytest.raises(RuntimeError, match=reason):
    with bounded_vendor_builder(vendor, 256, allow_low_memory=True, no_compilation_cache=True):
      vendor.build_engine()
  assert vendor.trt is original


def test_compilation_cache_not_available_in_ordinary_builder():
  vendor, original = fake_vendor()
  with pytest.raises(ValueError, match='explicit low-memory'):
    with bounded_vendor_builder(vendor, 512, no_compilation_cache=True):
      pass
  assert vendor.trt is original


def test_tactic128_requires_explicit_mode_and_effective_readback():
  vendor, original = fake_vendor()
  with pytest.raises(ValueError):
    validate_tactic_dram_mib(128, allow_low_memory=True)
  with pytest.raises(ValueError):
    with bounded_vendor_builder(vendor, 128, allow_low_memory=True, allow_tighter_tactic=True):
      pass
  observed = []
  with bounded_vendor_builder(vendor, 128, allow_low_memory=True, no_compilation_cache=True,
                              allow_tighter_tactic=True, on_verified=lambda: observed.append(True)):
    assert vendor.build_engine()['pools'][99] == 128 * MIB
  assert observed == [True]
  assert vendor.trt is original
  vendor, original = fake_vendor(lose_pool=True)
  with pytest.raises(RuntimeError, match='effective profile changed'):
    with bounded_vendor_builder(vendor, 128, allow_low_memory=True, no_compilation_cache=True,
                                allow_tighter_tactic=True):
      vendor.build_engine()
  assert vendor.trt is original


@pytest.mark.parametrize('tactic', [256, 512, 1024])
@pytest.mark.parametrize('drift', ['pool', 'float_pool', 'threads', 'bool_threads', 'streams', 'bool_streams'])
def test_bound_profiles_cannot_serialize_after_vendor_override(tactic, drift):
  vendor, original = fake_vendor()
  calls = []
  with bounded_vendor_builder(vendor, tactic, allow_low_memory=tactic == 256,
                              no_compilation_cache=tactic == 256, on_verified=lambda: calls.append('verified')):
    builder = vendor.trt.Builder(None)
    config = builder.create_builder_config()
    builder._native.build_serialized_network = lambda *_: calls.append('native')
    if drift.endswith('pool'):
      config.pools[99] = 2048 * MIB if drift == 'pool' else float(tactic * MIB)
    elif drift.endswith('threads'):
      builder._native.max_threads = 4 if drift == 'threads' else True
    else:
      config.max_aux_streams = 2 if drift == 'streams' else False
    with pytest.raises(RuntimeError, match='before build'):
      builder.build_serialized_network(None, config)
    assert not calls
  assert vendor.trt is original


@pytest.mark.parametrize('drift', ['pool', 'compilation', 'timing'])
def test_post_verification_override_cannot_reach_native_build(drift):
  vendor, original = fake_vendor()
  calls = []

  def checked():
    calls.append('verified')
    if drift == 'pool':
      config.pools[99] = 512 * MIB
    else:
      changed = getattr(original.BuilderFlag, f'DISABLE_{drift.upper()}_CACHE')
      config.get_flag = lambda flag: None if flag == changed else flag in config.flags

  with bounded_vendor_builder(vendor, 256, allow_low_memory=True, no_compilation_cache=True, on_verified=checked):
    builder = vendor.trt.Builder(None)
    config = builder.create_builder_config()
    builder._native.build_serialized_network = lambda *_: calls.append('native')
    with pytest.raises(RuntimeError):
      builder.build_serialized_network(None, config)
    assert calls == ['verified']
  assert vendor.trt is original


@pytest.mark.parametrize('level', [False, 0., 3.])
def test_lean_level_requires_an_explicit_integer(level):
  vendor, original = fake_vendor()
  with pytest.raises(ValueError, match='lean builder profile'):
    with bounded_vendor_builder(vendor, 256, allow_low_memory=True, no_compilation_cache=True,
                                verify_lean_level=level, on_verified=lambda: None):
      pytest.fail('invalid profile admitted')
  assert vendor.trt is original
