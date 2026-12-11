"""Bounded read-only metadata from the exact offline TensorRT engine under test."""
import hashlib
import json
import re

PRESET = ('precision-inspect',)
# Original graph identifiers already used by the encoder and tail diagnostics.
CHECKPOINTS = ('node_conv2d', 'node_layer_norm', 'node_add_6', 'node_add_16',
               'node_conv2d_29', 'node_layer_norm_29', 'node_add_25',
               'node_add_26', 'node_mul_27', 'node_add_27', 'node_MatMul_407')
MAX_JSON_BYTES = 8 << 20
MAX_RECEIPT_BYTES = 80 << 10
MAX_MATCHES = 3
MAX_TARGETS = 20


def graph_targets(graph):
  """Map original ports and immediate tail producers without exporting extra tensors."""
  from openpilot.tools.jetson.nexo_n16_integrated_precision import graph_contract
  tail = graph_contract(graph, tail_only=True)
  nodes = {n.name: n for n in graph.node if n.name}
  producers = {o: n for n in graph.node for o in n.output if o}
  names = list(CHECKPOINTS)
  for row in tail:
    for operand in row['inputs']:
      parent = producers.get(operand['name'])
      if parent is not None and parent.name and parent.name not in names:
        names.append(parent.name)
  if len(names) > MAX_TARGETS or any(n not in nodes for n in CHECKPOINTS):
    raise ValueError('Unsupported inspector checkpoint graph')
  return [{'node': n, 'op': nodes[n].op_type, 'outputs': [o for o in nodes[n].output if o]}
          for n in names]


def short(value, limit=192):
  if value is None:
    return None
  return str(value)[:limit]


def port_summary(value):
  return {k: short(value[k]) for k in ('Name', 'Dimensions', 'Format/Datatype', 'Format', 'DataType')
          if k in value}


def summarize(raw, targets):
  """Fused layer names are hints, exact output ports are stronger evidence.

  TensorRT 10.x inspector descriptions are not a proof of accumulator precision.
  Never infer FP32 arithmetic from a float32 output alone.
  """
  if not isinstance(raw, str) or len(raw.encode('utf-8')) > MAX_JSON_BYTES:
    raise ValueError('Inspector JSON exceeds bounded receipt limit')
  parsed = json.loads(raw)
  layers = parsed.get('Layers') if isinstance(parsed, dict) else parsed
  if not isinstance(layers, list) or not layers or len(layers) > 4096:
    raise ValueError('Unsupported inspector layer list')
  if len(targets) > MAX_TARGETS or len({t['node'] for t in targets}) != len(targets):
    raise ValueError('Invalid inspector targets')
  if any(not isinstance(layer, dict) or not isinstance(layer.get('Name'), str) for layer in layers):
    raise ValueError('Inspector returned names-only or invalid layer metadata')

  def ports(layer, field):
    values = layer.get(field, [])
    return [v for v in values if isinstance(v, dict)] if isinstance(values, list) else []

  results = {}
  for target in targets:
    name = target['node']
    token = re.compile(r'(?<![A-Za-z0-9_])' + re.escape(name) + r'(?![A-Za-z0-9_])')
    found = []
    for index, layer in enumerate(layers):
      inputs, outputs = ports(layer, 'Inputs'), ports(layer, 'Outputs')
      exact = sorted(set(target['outputs']).intersection(str(p.get('Name')) for p in outputs))
      if not exact and not token.search(layer['Name']):
        continue
      found.append({'engine_layer_index': index, 'match': 'exact_output_port' if exact else 'name_hint',
                    'matched_outputs': [short(x) for x in exact[:4]],
                    'name': short(layer['Name'], 320), 'layer_type': short(layer.get('LayerType')),
                    'parameter_type': short(layer.get('ParameterType')),
                    'tactic_name': short(layer.get('TacticName'), 320), 'tactic_value': short(layer.get('TacticValue')),
                    'inputs': [port_summary(p) for p in inputs[:4]], 'outputs': [port_summary(p) for p in outputs[:4]],
                    'input_count': len(inputs), 'output_count': len(outputs)})
    found.sort(key=lambda x: x['match'] != 'exact_output_port')
    results[name] = {'op': target['op'], 'match_count': len(found), 'matches': found[:MAX_MATCHES],
                     'unresolved': not found}
  receipt = {'status': 'captured', 'layer_count': len(layers),
          'raw_json_sha256': hashlib.sha256(raw.encode('utf-8')).hexdigest(),
          'checkpoints': results, 'actual_kernel_precision_measured': False,
          'production_activation_allowed': False}
  if len(json.dumps(receipt).encode('utf-8')) > MAX_RECEIPT_BYTES:
    raise ValueError('Inspector summary exceeds bounded receipt limit')
  return receipt


def inspect_engine(engine, path, *, isolated_conv=False):
  import onnx
  import tensorrt as trt
  try:
    model = onnx.load(path, load_external_data=False)
    if isolated_conv:
      nodes = list(model.graph.node)
      if (len(nodes) != 1 or nodes[0].op_type != 'Conv' or nodes[0].domain
          or nodes[0].name != 'isolated_first_conv' or list(nodes[0].output) != ['conv_output']):
        raise ValueError('Unexpected isolated Conv inspector graph')
      targets = [{'node': nodes[0].name, 'op': 'Conv', 'outputs': list(nodes[0].output)}]
    else:
      targets = graph_targets(model.graph)
    inspector = engine.engine.create_engine_inspector()
    raw = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    return summarize(raw, targets)
  except (AttributeError, RuntimeError, TypeError, ValueError) as error:
    # A missing or unsupported inspector cannot turn into a precision claim.
    # Retain numerical A/B evidence even if metadata is unavailable.
    return {'status': 'unavailable', 'reason': str(error)[:240],
            'actual_kernel_precision_measured': False, 'production_activation_allowed': False}
