"""The isolated FE parser consumes an already checked export, but must still pin the supplier."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize('case', ['ok', 'abort', 'altered', 'bad_patch', 'preloaded', 'no_advice', 'extra_link'])
def test_parser_module_lifetime(case, tmp_path):
  vendor = Path(os.environ.get('CARROT_JETSON', '/missing')) / 'third_party/jetlink'
  if not (vendor/'jetlink/onnx_patch.py').is_file():
    pytest.skip('pinned Jetlink source unavailable')
  script = """
import hashlib, os, sys
from pathlib import Path
case, vendor, root = sys.argv[1:]
sys.path.insert(0, vendor)
import jetlink
from openpilot.tools.jetson import engine_experiments as experiments, fe_gelu, onnx_inputs
root = Path(root)
model, link = root/'source.onnx', root/'parser.onnx'
model.write_bytes(b'simulated verified export')
fe_gelu.CANDIDATE = hashlib.sha256(model.read_bytes()).hexdigest()
trial = dict(name=fe_gelu.TRIAL, sha256=fe_gelu.CANDIDATE, onnx=str(model))
advised = []
def advise(fd, offset, length, hint):
  assert (offset, length, hint) == (0, 0, os.POSIX_FADV_DONTNEED)
  assert not link.exists() and os.path.samestat(os.fstat(fd), model.stat()) and model.stat().st_nlink == 1
  advised.append(True)
  if case == 'no_advice':
    raise OSError('advisory hint unavailable')
os.posix_fadvise = advise
os.POSIX_FADV_DONTNEED = 4
if case == 'bad_patch':
  onnx_inputs.PINNED_PATCH_SHA256 = '0'*64
if case == 'altered':
  model.write_bytes(b'unverified')
if case == 'preloaded':
  from jetlink import onnx_patch as existing
  old = existing.patch_file
else:
  assert 'onnx' not in sys.modules
try:
  with experiments.checked_parser_input(trial) as cleanup:
    assert case != 'bad_patch'
    from jetlink.onnx_patch import patch_file
    patch_file(str(model), str(link))
    assert case != 'altered' and link.samefile(model)
    if case == 'abort':
      raise RuntimeError('simulated parser error')
    if case == 'extra_link':
      os.link(model, root/'extra')
    assert cleanup() is (case != 'no_advice')
    assert not link.exists()
except ValueError as error:
  assert case in ('bad_patch', 'altered', 'extra_link'), error
  assert link.exists() == (case == 'extra_link')
except RuntimeError as error:
  assert case == 'abort' and str(error) == 'simulated parser error'
assert len(advised) == int(case in ('ok', 'preloaded', 'no_advice'))
if case == 'preloaded':
  assert existing.patch_file is old
else:
  assert 'jetlink.onnx_patch' not in sys.modules and 'onnx_patch' not in vars(jetlink)
  assert 'onnx' not in sys.modules and 'onnxruntime' not in sys.modules
  from jetlink import onnx_patch
  assert onnx_patch.patch_file.__module__ == 'jetlink.onnx_patch'
"""
  subprocess.run([sys.executable, '-B', '-c', script, case, str(vendor.resolve()), str(tmp_path)], check=True, timeout=20)
