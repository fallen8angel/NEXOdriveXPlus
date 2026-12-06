"""Read-only topological cut survey, not a partitioner or a TensorRT memory estimate."""
from collections import Counter


def survey_graph(graph):
  nodes = list(graph.node)
  count = len(nodes)
  if count < 2 or len(graph.sparse_initializer) or any(a.type in (5, 10) for n in nodes for a in n.attribute):
    return {'state': 'unsupported_graph', 'partition_build_verified': False}
  # Serialized weight storage is a lower-level graph property, not runtime memory.
  weights = {t.name: t.ByteSize() for t in graph.initializer}
  if any(t.data_location != 0 or len(t.external_data) for t in graph.initializer):
    return {'state': 'external_weights_unmeasured', 'partition_build_verified': False}
  consumers = {}
  producers = {}
  for i, node in enumerate(nodes):
    for name in node.input:
      if name:
        consumers.setdefault(name, []).append(i)
    for name in node.output:
      if name:
        if name in producers:
          return {'state': 'duplicate_producer', 'partition_build_verified': False}
        producers[name] = i
  if any(any(j <= i for j in consumers.get(name, ())) for name, i in producers.items()):
    return {'state': 'non_topological_graph', 'partition_build_verified': False}
  # Count shared initializers on both sides and include graph outputs produced
  # on the left as outputs that a downstream stitching contract must preserve.
  outputs = {v.name for v in graph.output}
  inputs = {v.name for v in graph.input} - weights.keys()
  rows = []
  for cut in sorted({max(1, min(count - 1, count * p // 100)) for p in (25, 40, 50, 60, 75)}):
    left = {name for name in weights if any(i < cut for i in consumers.get(name, ()))}
    right = {name for name in weights if any(i >= cut for i in consumers.get(name, ()))}
    boundary = {name for name, i in producers.items() if i < cut and any(j >= cut for j in consumers.get(name, ()))}
    rows.append({'cut_after_nodes': cut, 'left_weight_serialized_bytes': sum(weights[n] for n in left),
                 'right_weight_serialized_bytes': sum(weights[n] for n in right),
                 'shared_weight_serialized_bytes': sum(weights[n] for n in left & right),
                 'crossing_tensor_count': len(boundary),
                 'left_final_output_count': sum(producers.get(n, count) < cut for n in outputs),
                 'right_original_input_count': sum(any(i >= cut for i in consumers.get(n, ())) for n in inputs)})
  return {'state': 'topological_survey_complete', 'nodes': count, 'operators': dict(Counter(n.op_type for n in nodes)),
          'initializer_serialized_bytes': sum(weights.values()), 'candidate_cuts': rows,
          'runtime_memory_estimated': False, 'partition_build_verified': False, 'parity_verified': False,
          'production_activation_allowed': False}


def survey_file(path):
  import onnx
  model = onnx.load(str(path), load_external_data=False)
  return survey_graph(model.graph)
