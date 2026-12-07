"""Read-only inventory of the reviewed upstream external models. No device selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpilot.tools.jetson.nexo_n16_registry import hash_matches, load_registry

SNAPSHOT = Path(__file__).with_name('carrot_external_catalog.json')


def read_catalog():
  catalog = json.loads(SNAPSHOT.read_text(encoding='utf-8'))
  n16, _ = load_registry()
  if catalog['contracts'][catalog['models']['n16']['onnx_sha256']] != n16:
    raise ValueError('Upstream N16 differs from the reviewed NEXO research contract')
  return catalog


def inventory():
  from openpilot.tools.jetson.manage import summarize_external_catalog
  return summarize_external_catalog(read_catalog())


def candidate(key):
  catalog = read_catalog()
  item = catalog['models'].get(key)
  if not item or item['retired']:
    raise ValueError('Unknown or retired upstream candidate')
  return catalog, catalog['contracts'][item['onnx_sha256']]


def upstream_comparison(root):
  """Read-only upstream-first evidence. No network download, CUDA load or activation."""
  from openpilot.tools.jetson.carrot_external_native import UPSTREAM, SOURCES, SOURCE_DIGEST, source_digest
  from openpilot.tools.jetson.carrot_external_plan import inventory
  from openpilot.tools.jetson.nexo_n16_parser_memory import host_fingerprint
  catalog, spec = candidate('light-speed-2')
  model = catalog['models']['light-speed-2']
  descriptor = json.loads((SOURCES.parent / 'light2-release.json').read_text(encoding='utf-8'))
  contract_match = (descriptor['source_commit'] == UPSTREAM == model['runtime_commit']
                    and descriptor['model']['sha256'] == spec['sha256']
                    and descriptor['model']['size'] == spec['nbytes']
                    and descriptor['model']['url'] == model['onnx_url']
                    and descriptor['runtime'] == model['runtime'])
  host = host_fingerprint()
  packages = host.get('system_packages', {})
  l4t = packages.get('nvidia-l4t-core')
  trt = packages.get('libnvinfer10')
  runtime = descriptor['runtime']
  matches = {'arch': host.get('machine') == runtime['arch'],
             'l4t_package': isinstance(l4t, str) and l4t.startswith(runtime['l4t'] + '-'),
             'tensorrt_package': isinstance(trt, str) and (trt == runtime['tensorrt'] or
                                                          trt.startswith(runtime['tensorrt'] + '.')
                                                          or trt.startswith(runtime['tensorrt'] + '-'))}
  try:
    source_match = source_digest(SOURCES) == SOURCE_DIGEST
  except (OSError, ValueError):
    source_match = False
  return {'strategy': 'upstream_first', 'upstream_model_commit': UPSTREAM,
          'release_descriptor': descriptor, 'descriptor_matches_catalog': contract_match,
          'descriptor_signature_verified_here': False, 'bundle_downloaded_or_inspected': False,
          'reviewed_native_source_matches': source_match, 'host': host, 'runtime_package_matches': matches,
          'existing_plan_inventory': inventory(root),
          'recommended_order': ['compare_native_runtime_and_host', 'verify_producer_attested_existing_plan_if_available',
                                'review_native_whole_builder_failure_before_retry',
                                'keep_split_research_as_fallback'],
          'production_activation_allowed': False, 'gpu_build_authorized': False,
          'read_only': True, 'hardware_compatibility_verified': False}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--candidate')
  parser.add_argument('--verify-model', type=Path)
  args = parser.parse_args()
  if bool(args.candidate) != bool(args.verify_model):
    parser.error('--candidate and --verify-model must be supplied together')
  if not args.candidate:
    print(json.dumps(inventory(), indent=2))
    return 0
  catalog, spec = candidate(args.candidate)
  verified = hash_matches(args.verify_model, sha256=spec['sha256'], nbytes=spec['nbytes'])
  print(json.dumps({'candidate': args.candidate, 'upstream_commit': catalog['commit'], 'expected_sha256': spec['sha256'],
                    'file_verified': verified, 'scope': 'local_file_identity_only'}))
  return int(not verified)


if __name__ == '__main__':
  raise SystemExit(main())
