"""FE-only, opt-in numerical experiment. No model installation, control or USB access."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import platform
import tempfile
import time

TRIAL = 'fe_gelu_replay'
CANDIDATE = '259b210e6baeb571bba1c4ae624ca4e9ecfa515ee33cfb3228040ad78b78562d'
FRAMES = 140


def export(source, directory):
  """Preserve the FP32 operation order observed in the unfused ORT 1.23.2 CPU reference."""
  import numpy as np
  import onnx
  from onnx import helper, numpy_helper
  from openpilot.tools.jetson import onnx_inputs
  from openpilot.tools.jetson.engine_experiments import interfaces
  from openpilot.tools.jetson.trt_conv_gelu_experiment import GELU, make_candidate
  from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA
  if hashlib.sha256(source.read_bytes()).hexdigest() != MODEL_SHA:
    raise ValueError('Expected the original FE model')
  directory.mkdir(exist_ok=False)
  island = directory / 'island.onnx'
  make_candidate(source, island)
  model = onnx_inputs.adapt(onnx.load(island))
  graph = model.graph
  (index, node), = [(i, n) for i, n in enumerate(graph.node) if n.name == GELU]
  if node.op_type != 'Gelu' or {a.name: helper.get_attribute_value(a) for a in node.attribute} != {'approximate': b'tanh'}:
    raise ValueError('Unexpected FE GELU')
  x, = node.input
  y, = node.output
  prefix = 'offline_probe/'
  for suffix, value in [('c1', .5), ('c3', 3.), ('c5', .044715), ('c8', 2 / np.pi), ('c12', 1.)]:
    graph.initializer.append(numpy_helper.from_array(np.asarray(value, np.float32), name=prefix + suffix))
  # Pow(x,3) and sqrt(float32(2/pi)) deliberately keep intermediate rounding.
  operations = [('Mul', [prefix + 'c1', x]), ('Pow', [x, prefix + 'c3']), ('Mul', [prefix + 'c5', prefix + '1']),
                ('Sum', [x, prefix + '2']), ('Sqrt', [prefix + 'c8']), ('Mul', [prefix + '4', prefix + '3']),
                ('Tanh', [prefix + '5']), ('Sum', [prefix + 'c12', prefix + '6']), ('Mul', [prefix + '0', prefix + '7'])]
  del graph.node[index]
  for i, (op, inputs) in enumerate(operations):
    name = prefix + str(i)
    graph.node.insert(index + i, helper.make_node(op, inputs, [y if i == len(operations) - 1 else name], name=name))
  onnx.checker.check_model(model, full_check=True)
  data = model.SerializeToString()
  if hashlib.sha256(data).hexdigest() != CANDIDATE:
    raise ValueError('Unrecognized FE parser bytes')
  path = directory / (TRIAL + '.onnx')
  path.write_bytes(data)
  return dict(name=TRIAL, onnx=str(path), sha256=CANDIDATE, source=str(source), fp16_flag=False, strict_fp32=True,
              interface=interfaces(model), full_model=True, arithmetic_rewrite=True)


def compare(source, run):
  """Static cases followed by independent Jetlink histories, including hidden state."""
  import numpy as np
  from jetlink.queues import PolicyQueues
  from jetlink.spec import spec_from_onnx
  from openpilot.tools.jetson import model_accuracy as accuracy
  from openpilot.tools.jetson.onnx_contract import inspect_model
  from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA
  contract = inspect_model(source, MODEL_SHA)
  spec = spec_from_onnx(str(source), frame_skip=4)
  if spec.sha256 != MODEL_SHA:
    raise ValueError('Unexpected FE queue specification')
  report = dict(machine=platform.machine(), source_sha256=MODEL_SHA, candidate_sha256=CANDIDATE, synthetic=True,
                vehicle_approved=False, production_cache_published=False)
  durations = []
  with closing(accuracy.CPUReference(source, threads=1)) as original:
    report['reference'] = dict(original.evidence, intra_op_threads=1)

    def step(group, inputs, trial_inputs):
      expected = original.run(inputs)
      start = time.perf_counter_ns()
      actual = run(trial_inputs)
      durations.append((time.perf_counter_ns() - start) / 1e6)
      metrics = accuracy.comparison(actual, expected)['outputs']
      row = report.setdefault(group, dict(frames=0, elements=0, different_values=0, first_difference=None, max_abs_error=0.))
      row['frames'] += 1
      row['elements'] += metrics['elements']
      row['different_values'] += metrics['different_values']
      row['max_abs_error'] = max(row['max_abs_error'], metrics['max_abs_error'])
      if metrics['different_values'] and row['first_difference'] is None:
        row['first_difference'] = row['frames']
      return expected, actual

    for i in range(accuracy.CASES):
      feeds = accuracy.feeds_for_case(contract, i)
      step('static', feeds, {k: v.astype(np.float16) if k in ('img', 'big_img') else v for k, v in feeds.items()})
    # Same 2019 sequence as the disconnected level5 replay. Its source is
    # embedded in legacy remote workers and isn't part of the protected bundle.
    queues = [PolicyQueues(spec), PolicyQueues(spec)]
    states = np.zeros((2, spec.packed_nelem), np.float32)
    rng = np.random.default_rng(2019)
    for i in range(FRAMES):
      image = rng.integers(0, 256, spec.warped_shape, dtype=np.uint8)
      if i % 5 == 0:
        image.fill((i * 17) % 256)
      states[:, :8] = 0
      states[:, i % 8] = 1
      states[:, 8:12] = [1, 0, i / FRAMES, -.125]
      inputs = [q.step(image, s) for q, s in zip(queues, states, strict=True)]
      for name in ('img', 'big_img'):
        inputs[0][name] = inputs[0][name].astype(np.uint8)
      for k, values in enumerate(step('recurrent', *inputs)):
        states[k, -spec.feat_dim:] = values['outputs'][0, spec.output_slices['hidden_state']]
  report['candidate_call_ms'] = dict(samples=len(durations), maximum=max(durations), p95=float(np.percentile(durations, 95)),
                                     at_least_50_ms=sum(v >= 50 for v in durations))
  report['bit_exact'] = all(report[key]['different_values'] == 0 for key in ('static', 'recurrent'))
  return report


def cpu_check(trial):
  from openpilot.tools.jetson.model_accuracy import CPUReference
  path = Path(trial['onnx'])
  if hashlib.sha256(path.read_bytes()).hexdigest() != CANDIDATE:
    raise ValueError('FE candidate changed before reference check')
  with closing(CPUReference(path, threads=1)) as candidate:
    return compare(Path(trial['source']), candidate.run)


def require_reserve():
  # No CUDA initialization in the supervisor. Preserve headroom for the resident display.
  for line in Path('/proc/meminfo').read_text().splitlines():
    if line.startswith('MemAvailable:') and line.split()[2:] == ['kB'] and int(line.split()[1]) >= 2 * 1024**2:
      return
  raise MemoryError('FE experiment requires 2 GiB available host memory')


def gpu_check(trial, engine):
  def run(feeds):
    if set(feeds) != set(engine.inputs):
      raise ValueError('Incomplete FE GPU bindings')
    engine.load_inputs(feeds)
    return engine.run()
  return compare(Path(trial['source']), run)


def accepted(report, require_timing=False):
  from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA
  if (not isinstance(report, dict) or report.get('source_sha256') != MODEL_SHA or report.get('candidate_sha256') != CANDIDATE
      or report.get('bit_exact') is not True or report.get('vehicle_approved') is not False
      or report.get('production_cache_published') is not False or report.get('synthetic') is not True):
    return False
  for name, count in (('static', 8), ('recurrent', FRAMES)):
    row = report.get(name, {})
    if (not isinstance(row, dict) or row.get('frames') != count or row.get('elements') != count * 2576 or row.get('different_values') != 0
        or row.get('max_abs_error') != 0 or row.get('first_difference') is not None):
      return False
  clock = report.get('candidate_call_ms', {})
  return (not require_timing or (isinstance(clock, dict) and clock.get('samples') == 8 + FRAMES and clock.get('at_least_50_ms') == 0
                                 and type(clock.get('maximum')) in (int, float)
                                 and 0 < clock.get('maximum', 0) < 50))


def main():
  from openpilot.tools.jetson.prepare_engine import MODEL
  with tempfile.TemporaryDirectory() as tmp:
    trial = export(Path(__file__).resolve().parents[3] / MODEL, Path(tmp) / 'models')
    report = cpu_check(trial)
    print(json.dumps(report, allow_nan=False))
    return 0 if accepted(report) else 1


if __name__ == '__main__':
  raise SystemExit(main())
