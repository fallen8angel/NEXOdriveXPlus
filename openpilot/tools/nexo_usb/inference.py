"""Parked native inference trial. No camera, CAN, publication, model upload or engine preparation."""
import argparse
import json
import time

import numpy as np

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.modeld.jetlink import block_codec
from openpilot.selfdrive.modeld.jetlink.check_ncm import require_idle
from openpilot.selfdrive.modeld.jetlink.client import JetlinkClient
from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport, require_usb_route
from openpilot.selfdrive.modeld.jetlink.spec import ModelSpec, NATIVE_MODEL, sha256_file
from openpilot.selfdrive.modeld.jetlink.startup import RESIDENT_CAPABILITY
from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA
from openpilot.tools.nexo_usb.probe import guard


def native_contract():
  sha, size = sha256_file(NATIVE_MODEL)
  if sha != MODEL_SHA:
    raise ValueError('unexpected native ONNX')
  from openpilot.selfdrive.modeld.get_model_metadata import make_metadata_dict
  meta = make_metadata_dict(str(NATIVE_MODEL))
  skip = ModelConstants.MODEL_RUN_FREQ // ModelConstants.MODEL_CONTEXT_FREQ
  return ModelSpec(sha, size, skip, meta['input_shapes'], meta['output_shapes'], meta['output_slices'], meta.get('model_checkpoint'))


def photo_planes(path):
  from PIL import Image
  with Image.open(path) as source:
    y, u, v = source.convert('YCbCr').resize((512, 256)).split()
    return np.stack([np.asarray(y)[i::2, j::2] for i in range(2) for j in range(2)] +
                    [np.asarray(c.resize((256, 128))) for c in (u, v)])


def photo_frame(planes, i):
  return np.stack((np.roll(planes, i, 2), np.roll(planes[..., ::-1], -i, 1)))


def trial(client, spec, capability, planes, check, report):
  # A retry can reuse a report after a guard interrupted a partially sampled run.
  report.update(status='aborted', frames=[])
  for key in ('error', 'model_sha256', 'p95_ms', 'over_50ms'):
    report.pop(key, None)
  check()
  peer = client.hello(timeout=2)
  if (peer.get(RESIDENT_CAPABILITY) is not True or peer.get(capability) is not True or peer.get('backend') != 'trt'
      or peer.get('nexo_display_only_v1') or peer.get('loaded') != spec.sha256):
    raise RuntimeError('matching resident TensorRT bench with negotiated codec required')
  check()
  if client.state(timeout=1).get('loaded') != spec.sha256:
    raise RuntimeError('resident model changed')
  check()
  client.ensure_engine(spec, resident_only=True, timeout=2)
  packed = np.zeros(spec.packed_nelem, np.float32)
  packed[8] = 1
  for i in range(22):
    check()
    images = np.zeros(spec.warped_shape, np.uint8) if i < 2 else photo_frame(planes, i)
    started = time.monotonic()
    output = client.infer(images, packed, i + 1, reset=i <= 2)
    elapsed = time.monotonic() - started
    check()
    if i >= 2:
      packed[-spec.feat_dim:] = output[spec.output_slices['hidden_state']]
      gpu, queue, total = client.last_timings
      report['frames'].append(dict(request_bytes=client.t.last_send['bytes_written'], roundtrip_ms=elapsed*1000,
                                   gpu_us=gpu, queue_us=queue, server_us=total))
    time.sleep(max(0., .05 - (time.monotonic() - started)))
  check()
  times = [frame['roundtrip_ms'] for frame in report['frames']]
  report.update(status='complete', model_sha256=spec.sha256, p95_ms=float(np.percentile(times, 95)),
                over_50ms=sum(value > 50 for value in times))


def run(params, mode, report):
  def check():
    guard()
    require_idle(params)

  check()
  codec = block_codec.select(mode)
  if codec is None:
    raise RuntimeError('codec unavailable')
  spec = native_contract()
  photo = NATIVE_MODEL.parents[4] / 'tinygrad_repo/test/models/efficientnet/car.jpg'
  planes = photo_planes(photo)
  check()
  require_usb_route('usb0')
  transport = JetlinkNcmTcpTransport.connect(timeout=2)
  try:
    client = JetlinkClient(transport, name='nexo-parked-native-bench', input_codec=mode)
    trial(client, spec, codec.capability, planes, check, report)
    require_usb_route('usb0')
  finally:
    transport.close()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--parked-no-research', required=True, action='store_true')
  parser.add_argument('--codec', choices=['lz4', 'delta_zstd'], required=True)
  args = parser.parse_args()
  report = dict(status='aborted', codec=args.codec, frames=[], input='shifted_test_photo', driving_approved=False)
  try:
    from openpilot.common.params import Params
    run(Params(), args.codec, report)
  except (Exception, KeyboardInterrupt) as exc:
    report.update(status='aborted', error=f'{type(exc).__name__}: {exc}')
  print(json.dumps(report, indent=2, allow_nan=False))
  return int(report['status'] != 'complete')


if __name__ == '__main__':
  raise SystemExit(main())
