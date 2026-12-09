"""Read-only comparison of historical imported engine metadata and reviewed Light2."""
import argparse
import json
from pathlib import Path
import re

from openpilot.tools.jetson.carrot_external_plan import directory, metadata, regular
from openpilot.tools.jetson.carrot_external_trial import trial_spec
from openpilot.tools.jetson.carrot_external_native import UPSTREAM

LEGACY_SHA = '09d080f36965bb2a0790500452bd328aa03c484d0222aa79d1ad9f021a522aec'
LEGACY_JETLINK = '194ff6dc71cd27282378fff155e94daa7770152b'
LEGACY_STEM = LEGACY_SHA[:16] + '.trt10.3.0.Orin-sm87'
MAX_PLAN = 2 << 30


def sha(value):
  return value if isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) else None


def positive(value):
  return value if type(value) is int and value > 0 else None


def summarize(meta, spec, plan_bytes):
  old = meta.get('spec')
  if not isinstance(old, dict):
    raise ValueError('Missing legacy model contract')
  if sha(meta.get('source_sha256')) != LEGACY_SHA or sha(old.get('sha256')) != LEGACY_SHA:
    raise ValueError('Legacy model identity mismatch')
  if sha(spec.get('sha256')) is None or spec['sha256'] == LEGACY_SHA:
    raise ValueError('Expected different reviewed candidate')
  if meta.get('backend') != 'trt' or meta.get('device') != 'Orin-sm87' or meta.get('trt_version') != '10.3.0':
    raise ValueError('Unexpected historical runtime metadata')
  external = meta.get('external_weights')
  return {
    'scope': 'historical_sidecar_claims_only',
    'legacy_model_sha256': LEGACY_SHA,
    'candidate_model_sha256': spec['sha256'],
    'same_model': False,
    'legacy_model_bytes_claimed': positive(old.get('nbytes')),
    'candidate_model_bytes': positive(spec.get('nbytes')),
    'legacy_plan_bytes_observed': positive(plan_bytes),
    'legacy_import_digest_claim': sha(meta.get('imported_plan_sha256')),
    'legacy_jetlink_commit_claim': meta.get('jetlink_commit') if meta.get('jetlink_commit') == LEGACY_JETLINK else None,
    'reviewed_carrot_commit': UPSTREAM,
    'legacy_external_weights_claim': external if type(external) is bool else None,
    'legacy_workspace_bytes_claim': positive(meta.get('workspace_bytes')),
    'legacy_fp16_claim': meta.get('fp16') is True,
    'legacy_opt3_claim': type(meta.get('optimization_level')) is int and meta['optimization_level'] == 3,
    'same_input_shapes': old.get('input_shapes') == spec.get('input_shapes') if isinstance(old.get('input_shapes'), dict) and isinstance(spec.get('input_shapes'), dict) else None,
    'same_output_shapes': old.get('output_shapes') == spec.get('output_shapes') if isinstance(old.get('output_shapes'), dict) and isinstance(spec.get('output_shapes'), dict) else None,
    'same_output_slices': old.get('output_slices') == spec.get('output_slices') if isinstance(old.get('output_slices'), dict) and isinstance(spec.get('output_slices'), dict) else None,
    'legacy_build_provenance_verified': False,
    'legacy_plan_digest_verified': False,
    'external_weight_layout_verified': False,
    'external_weight_memory_benefit_verified': False,
    'plan_deserialized': False,
    'seed_reuse_authorized': False,
    'production_activation_allowed': False,
  }


def audit(root, spec):
  # Reuse existing pinned DATA directory and bounded regular-file checks.
  # Do not read plan bytes, only the sidecar and file size.
  import os
  try:
    with directory(root, 'cache/engines') as fd:
      meta = metadata(fd, LEGACY_STEM + '.json')
      with regular(fd, LEGACY_STEM + '.plan', MAX_PLAN) as plan:
        size = os.fstat(plan.fileno()).st_size
      return {'status': 'observed', **summarize(meta, spec, size)}
  except FileNotFoundError:
    status = 'missing'
  except (OSError, ValueError, TypeError, RecursionError):
    status = 'unusable'
  return {'status': status, 'plan_deserialized': False, 'seed_reuse_authorized': False,
          'production_activation_allowed': False}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--root', type=Path, default=Path('/opt/carrot-jetlink'))
  args = parser.parse_args()
  _, spec = trial_spec()
  print(json.dumps(audit(args.root, spec), indent=2, allow_nan=False))


if __name__ == '__main__':
  main()
