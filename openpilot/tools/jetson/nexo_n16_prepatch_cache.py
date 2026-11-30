"""Single-slot, opt-in offline N16 ONNX handoff; never an engine registry.

Identity is pinned to the successful fc072de0 CPU-only device receipt.
Different serialization, missing data or corruption is a hard failure.
Caller holds the shared preparation lock and validates Offroad and resources.
"""
from pathlib import Path
import os

from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json

SOURCE_SHA = '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a'
PATCHED_SHA = 'b68573e1c10d72850c227266070d5f0c82b5a1d937ab5392b8180c988deb9b6a'
PATCHED_BYTES = 814589179
SLOT = 'nexo-n16-checked-prepatch'
VENDOR = 'd0dc96fa32410403dfb2fefff3e2909c11ec109b'


def validate_options(retain, reuse, *, prepatch_only, no_compilation_cache):
  if (type(retain) is not bool or type(reuse) is not bool or (retain and reuse)
      or (retain and not prepatch_only) or (reuse and not no_compilation_cache)):
    raise ValueError('Checked prepatch retention requires CPU-only mode; reuse requires isolated no-compilation-cache mode')


def identity():
  return {'source_model_sha256': SOURCE_SHA, 'patched_sha256': PATCHED_SHA,
          'bytes': PATCHED_BYTES, 'vendor_commit': VENDOR, 'onnx_file_checked': True,
          'engine_build_attempted': False, 'production_activation_allowed': False,
          'production_engine_published': False, 'scope': 'offline_onnx_only'}


def verify_model(path, digest):
  if (path.is_symlink() or not path.is_file() or path.stat().st_size != PATCHED_BYTES
      or digest(path) != PATCHED_SHA):
    raise ValueError('Checked N16 ONNX does not match the measured CPU prepatch identity')


def verify_slot(cache, digest):
  slot = cache / SLOT
  if slot.is_symlink() or not slot.is_dir():
    raise ValueError('Checked N16 ONNX slot missing or unsafe')
  if read_report(slot / 'receipt.json', limit=16384) != identity():
    raise ValueError('Checked N16 ONNX receipt mismatch')
  model = slot / 'model.onnx'
  if model.is_symlink() or not model.is_file() or model.stat().st_mode & 0o222:
    raise ValueError('Checked N16 ONNX must be a read-only regular file')
  verify_model(model, digest)
  return model


def retain_checked(cache, stage, receipt, digest, final_guard):
  if (receipt.get('ok') is not True or receipt.get('onnx_file_checked') is not True
      or receipt.get('engine_build_attempted') is not False
      or any(receipt.get(k) != v for k, v in identity().items()
             if k in ('source_model_sha256', 'patched_sha256', 'bytes'))):
    raise ValueError('CPU prepatch receipt does not match the measured identity')
  destination = cache / SLOT
  if destination.exists() or destination.is_symlink():
    raise ValueError('Checked N16 ONNX slot already exists; refusing overwrite')
  source = stage / 'n16-prepatched.onnx'
  verify_model(source, digest)
  scratch = stage / 'checked-prepatch'
  scratch.mkdir(mode=0o700)
  model = scratch / 'model.onnx'
  os.link(source, model, follow_symlinks=False)
  model.chmod(0o400)
  save_json(scratch / 'receipt.json', identity())
  if final_guard() is not True:
    raise RuntimeError('Offroad or resource reserve lost before checked ONNX retention')
  if destination.exists() or destination.is_symlink():
    raise ValueError('Checked N16 ONNX slot appeared; refusing overwrite')
  os.rename(scratch, destination)
  return {**identity(), 'retained': True, 'slot': str(destination)}


def stage_checked(cache, stage, digest):
  model = verify_slot(cache, digest)
  output = stage / 'n16-prepatched.onnx'
  if output.exists() or output.is_symlink():
    raise ValueError('Checked ONNX staging destination exists')
  os.link(model, output, follow_symlinks=False)
  if output.is_symlink() or not output.is_file() or not os.path.samestat(model.stat(), output.stat()):
    raise ValueError('Checked ONNX staging identity changed')
  return output
