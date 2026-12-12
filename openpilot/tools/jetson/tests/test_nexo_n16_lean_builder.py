"""Exercise the isolated N16 builder handoff without CUDA or production artifacts."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from openpilot.tools.jetson import nexo_n16_prepatch_cache as cache
from openpilot.tools.jetson import nexo_n16_trt_trial as trial
from openpilot.tools.jetson.tests.test_nexo_n16_trt_memory import fake_vendor


@pytest.fixture
def checked(tmp_path, monkeypatch):
  source = tmp_path / 'source.onnx'
  source.write_bytes(b'original')
  model = tmp_path / 'n16-prepatched.onnx'
  model.write_bytes(b'checked')
  model.chmod(0o400)
  monkeypatch.setattr(trial, 'N16_SOURCE', source)
  monkeypatch.setattr(cache, 'PATCHED_BYTES', model.stat().st_size)
  monkeypatch.setattr(cache, 'PATCHED_SHA', trial.digest(model))
  monkeypatch.delitem(sys.modules, 'onnx', raising=False)
  monkeypatch.delitem(sys.modules, 'jetlink.onnx_patch', raising=False)
  return source, model


@pytest.mark.parametrize('fault', ['wrong_source', 'changed', 'duplicate', 'skipped', 'symlink', 'writable'])
def test_checked_handoff_rejects_invalid_inputs_and_restores_import(tmp_path, checked, fault):
  source, model = checked
  folder = tmp_path / 'private'
  folder.mkdir()
  destination = folder / 'patched.onnx'
  if fault == 'changed':
    model.chmod(0o600)
    model.write_bytes(b'changed')
    model.chmod(0o400)
  if fault == 'writable':
    model.chmod(0o600)
  if fault == 'symlink':
    model.unlink()
    model.symlink_to(source)
  with pytest.raises((RuntimeError, ValueError)):
    with trial._checked_builder_input(source, model, tmp_path, {}):
      link = sys.modules['jetlink.onnx_patch'].patch_file
      if fault != 'skipped':
        link(model if fault == 'wrong_source' else source, destination)
      if fault == 'duplicate':
        link(source, destination)
  assert 'jetlink.onnx_patch' not in sys.modules
  assert source.read_bytes() == b'original'


@pytest.mark.parametrize('override', [dict(whole_carrot_probe=False), dict(reuse_checked_prepatch=False),
  dict(no_compilation_cache=False), dict(host_arena_bound=True), dict(parser_memory_probe=True),
  dict(tactic_dram_mib=128), dict(optimization_level=3), dict(workspace_mib=512), dict(split_builder=False)])
def test_lean_profile_is_exclusive(override):
  options = dict(whole_carrot_probe=True, lean_builder=True, no_compilation_cache=True, reuse_checked_prepatch=True,
                 optimization_level=0, tactic_dram_mib=256, split_builder=True, workspace_mib=256)
  with pytest.raises(ValueError):
    trial.trial(lambda: pytest.fail('unexpected device access'), **(options | override))


def test_lean_builder_requires_fresh_offroad_state(monkeypatch):
  original = Path.is_file
  monkeypatch.setattr(Path, 'is_file', lambda path: path == Path('/etc/nv_tegra_release') or original(path))
  with pytest.raises(RuntimeError, match='Offroad'):
    trial.trial(lambda: False, whole_carrot_probe=True, lean_builder=True, no_compilation_cache=True,
                reuse_checked_prepatch=True, optimization_level=0, tactic_dram_mib=256,
                split_builder=True, workspace_mib=256)


@pytest.mark.parametrize('available', [trial.MEMORY_FLOOR - 1, trial.MEMORY_FLOOR])
def test_pinned_jetlink_build_with_fake_trt(tmp_path, monkeypatch, checked, available):
  """Run the real vendor build.py against fake TensorRT and a private tiny file."""
  from openpilot.tools.jetson import nexo_n16_parser_memory as memory
  from openpilot.tools.jetson.nexo_n16_upstream_audit import BLOBS, blob_id
  import importlib.util
  if not os.environ.get('CARROT_JETSON'):
    pytest.skip('Pinned Jetson vendor required')
  root = Path(os.environ['CARROT_JETSON']) / 'third_party/jetlink'
  file = root / 'jetlink/server/backends/trt/build.py'
  assert blob_id(file.read_bytes()) == BLOBS['server/backends/trt/build.py']
  _, trt = fake_vendor()
  trt.IProgressMonitor = object
  trt.BuilderFlag.FP16 = 42
  class Logger:
    WARNING = 1
    def __init__(self, severity):
      pass
  trt.Logger = Logger
  calls = []
  class Builder(trt.Builder):
    def build_serialized_network(self, network, config):
      assert self.max_threads == 1 and config.max_aux_streams == 0
      assert config.get_flag(trt.BuilderFlag.FP16)
      assert config.get_flag(trt.BuilderFlag.DISABLE_COMPILATION_CACHE)
      assert config.get_memory_pool_limit(trt.MemoryPoolType.WORKSPACE) == 256 << 20
      calls.append('serialize')
      return b'fake plan'
  trt.Builder = Builder
  def parse(path):
    assert os.path.samefile(checked[1], path)
    calls.append('parse')
    return True
  monkeypatch.setattr(Builder, 'create_network', lambda self, flags: SimpleNamespace(num_layers=1))
  trt.OnnxParser = lambda *args: SimpleNamespace(parse_from_file=parse)
  monkeypatch.setitem(sys.modules, 'tensorrt', trt)
  monkeypatch.syspath_prepend(str(root))
  spec = importlib.util.spec_from_file_location('test_native_builder', file)
  vendor = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(vendor)
  monkeypatch.setattr(vendor, 'device_tag', lambda: 'mock')
  monkeypatch.setattr(trial, '_vendor_builder', lambda release: vendor)
  monkeypatch.setattr(memory, 'builder_memory_snapshot', lambda: {'MemAvailable_bytes': available})
  status = {'lean_builder': True, 'checked_prepatch_reused': True}
  plan = tmp_path / 'test.plan'
  def build():
    trial._build_whole_plan(tmp_path, tmp_path, plan, checked[1], 256 << 20, 0, True, 256, status,
                            isolated=True, no_compilation_cache=True)
  if available < trial.MEMORY_FLOOR:
    with pytest.raises(RuntimeError, match='below 2 GiB'):
      build()
    assert calls == ['parse'] and not plan.exists()
  else:
    build()
    assert calls == ['parse', 'serialize']
    assert status['builder_input_sha256'] == cache.PATCHED_SHA
    assert status['serialization_entry_verified']
    assert status['after_build'] == status['before_serialization'] == status['before_parse'] == status['after_parse']
    trial.verify_whole_plan_receipt(plan, trial.read_report(tmp_path / 'whole-plan-result.json'))
  assert 'jetlink.onnx_patch' not in sys.modules and vendor.trt is trt
  assert checked[1].read_bytes() == b'checked'
