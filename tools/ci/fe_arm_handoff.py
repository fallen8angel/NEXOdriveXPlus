"""Exercise the FE worker and isolated CPython 3.10 CPU wheel on a hosted Arm64 runner."""
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import zipfile


def main():
  if (os.getenv('GITHUB_ACTIONS') != 'true' or platform.machine() != 'aarch64' or sys.version_info[:2] != (3, 10)
      or Path('/etc/nv_tegra_release').exists() or not sys.flags.isolated or not sys.dont_write_bytecode):
    raise RuntimeError('Expected an isolated hosted ARM CPU job')
  repo = Path(__file__).resolve().parents[2]
  tmp = Path(os.environ['RUNNER_TEMP']).resolve(strict=True)
  vendor = tmp/'fe-jetson/third_party/jetlink'
  sys.path[:0] = [str(repo), str(vendor)]
  from openpilot.tools.jetson import fe_ort, fe_gelu, nexo_n16_partition_cpu_parity as parity, prepare_engine
  from openpilot.tools.jetson.fe_study import verify_vendor_files
  verify_vendor_files(vendor/'jetlink')
  wheel, = (tmp/'fe-ort').glob('onnxruntime-*.whl')
  if prepare_engine.digest(wheel) != fe_ort.WHEEL_SHA256:
    raise RuntimeError('Unexpected ORT 1.23.2 Arm64 wheel')
  with tempfile.TemporaryDirectory(dir=tmp) as scratch:
    prepare_engine.ROOT = Path(scratch)
    cache = prepare_engine.ROOT/'cache'
    parity.ORT_VALIDATION_CACHE = cache/'nexo-ort-validation-deps'
    with zipfile.ZipFile(wheel) as archive:
      for name in fe_ort.FILES:
        archive.extract('onnxruntime/' + name, parity.ORT_VALIDATION_CACHE)
    stage = cache/'trial'
    stage.mkdir(mode=0o700)
    result = {}
    trial, baseline = fe_gelu.isolated_comparison(repo/prepare_engine.MODEL, stage/'models', result, sidecar=True)
    if (result.get('ort_sidecar_loaded') is not True or not fe_gelu.accepted(result['cpu_replay'])
        or len(baseline[3]) != 148 or trial['sha256'] != fe_gelu.CANDIDATE or list(stage.glob('cpu-*'))
        or any(k.split('.')[0] in ('onnxruntime', 'tensorrt') for k in sys.modules)):
      raise RuntimeError('Incomplete FE reference or leaked CPU runtime')
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
  main()
