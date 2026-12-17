"""Offline, synthetic buffers only. Measure JLNK v2 framing without USB, GPU or inference."""
import json
import statistics
import time

from openpilot.selfdrive.modeld.jetlink import protocol as wire
from openpilot.selfdrive.modeld.jetlink.client import _as_bytes
from openpilot.selfdrive.modeld.jetlink.ncm_transport import JetlinkNcmTcpTransport
from openpilot.selfdrive.modeld.jetlink.spec import ModelSpec, NATIVE_MODEL, sha256_file


class Sink(JetlinkNcmTcpTransport):
  def __init__(self):
    self.size = 0

  def _write(self, bufs):
    self.size = sum(b.nbytes for b in bufs)
    return self.size


def measure():
  import onnx
  graph = onnx.load(NATIVE_MODEL, load_external_data=False).graph

  def shapes(nodes):
    return {x.name: tuple(d.dim_value for d in x.type.tensor_type.shape.dim) for x in nodes}

  spec = ModelSpec(*sha256_file(NATIVE_MODEL), 0, shapes(graph.input), shapes(graph.output), {})
  image, packed = bytes(spec.warped_nbytes), bytes(spec.packed_nbytes)
  sink = Sink()
  samples = []
  for i in range(1050):
    start = time.perf_counter_ns()
    parts = (wire.pack_infer_req(i), _as_bytes(image, spec.warped_nbytes, 'warped'),
             _as_bytes(packed, spec.packed_nbytes, 'packed'))
    sink.send(wire.Msg.INFER_REQ, i, parts, timeout=.15)
    samples.append((time.perf_counter_ns() - start)/1000)
  return dict(model_sha256=spec.sha256, warped=len(image), packed=len(packed), request_bytes=sink.size,
              response_min_bytes=wire.HEADER_SIZE + wire.INFER_RESP_SIZE + spec.output_nbytes,
              forward_mbps_20hz=sink.size*8*20/1e6, framing_only_median_us=statistics.median(samples[50:]),
              framing_only_p95_us=sorted(samples[50:])[949])


if __name__ == '__main__':
  print(json.dumps(measure(), indent=2))
