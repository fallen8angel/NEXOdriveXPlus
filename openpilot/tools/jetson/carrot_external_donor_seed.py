"""Explicit private Light2 timing seed intake; never install or activate a cache."""
import hashlib
import os
from pathlib import Path
import re

SHA256 = re.compile(r'[0-9a-f]{64}')
COMMIT = re.compile(r'[0-9a-f]{40}')
RUNTIME_FIELDS = ('device', 'trt_version', 'device_model', 'l4t_package',
                  'multiprocessors', 'device_memory_bytes', 'cuda_runtime', 'cuda_driver')


def donor_directory(value):
  if not isinstance(value, str) or re.fullmatch(r'cache/engine-candidates/[A-Za-z0-9_-]{1,80}', value) is None:
    raise ValueError('Select one private donor directory under cache/engine-candidates')
  return Path(value)


def validate_proof(proof, *, model_sha, patched_sha, builder_commit, name, max_bytes):
  if (not isinstance(proof, dict) or type(proof.get('format')) is not int or proof['format'] != 1
      or proof.get('model_sha256') != model_sha or proof.get('patched_sha256') != patched_sha
      or proof.get('builder_commit') != builder_commit
      or COMMIT.fullmatch(str(proof.get('producer_commit'))) is None
      or proof.get('fp16') is not True or proof.get('strongly_typed') is not False
      or type(proof.get('optimization_level')) is not int or proof['optimization_level'] != 3
      or proof.get('name') != name or type(proof.get('bytes')) is not int
      or not 0 < proof['bytes'] <= max_bytes or SHA256.fullmatch(str(proof.get('sha256'))) is None):
    raise ValueError('Donor timing attestation differs from the reviewed Light2 contract')
  runtime = proof.get('runtime')
  if (not isinstance(runtime, dict) or set(runtime) != set(RUNTIME_FIELDS)
      or runtime['device'] != 'Orin-sm87' or runtime['trt_version'] != '10.3.0'
      or not isinstance(runtime['l4t_package'], str) or not runtime['l4t_package'].startswith('36.4.7-')
      or not isinstance(runtime['device_model'], str) or not runtime['device_model']
      or any(type(runtime[key]) is not int or runtime[key] <= 0 for key in RUNTIME_FIELDS[4:])):
    raise ValueError('Incomplete donor runtime identity')
  return {key: proof[key] for key in ('name', 'bytes', 'sha256', 'producer_commit', 'builder_commit', 'runtime')}


def check_runtime(receipt, runtime):
  if receipt.get('runtime') != runtime:
    raise ValueError('Donor timing cache runtime mismatch; no cold fallback')


def copy_verified(source, target, receipt):
  """Copy at most the reviewed seed length; caller owns the fresh scratch directory."""
  before = os.fstat(source.fileno())
  if before.st_size != receipt['bytes']:
    raise ValueError('Donor timing seed size mismatch')
  h = hashlib.sha256()
  remaining = before.st_size
  with target.open('xb') as out:
    try:
      while remaining:
        chunk = source.read(min(1 << 20, remaining))
        if not chunk:
          raise ValueError('Donor timing seed truncated')
        remaining -= len(chunk)
        h.update(chunk)
        out.write(chunk)
      after = os.fstat(source.fileno())
      identity = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
      if source.read(1) or identity(before) != identity(after) or h.hexdigest() != receipt['sha256']:
        raise ValueError('Donor timing seed changed or SHA256 mismatch')
    except BaseException:
      target.unlink(missing_ok=True)
      raise


def snapshot_donor_seed(root, stage, relative, pin, spec):
  from openpilot.tools.jetson.carrot_external_plan import PATCHED_SHA, directory, metadata, regular
  from openpilot.tools.jetson.carrot_external_native import UPSTREAM
  from openpilot.tools.jetson.carrot_external_timing import NAME, MAX_BYTES
  from openpilot.tools.jetson.nexo_n16_diagnostics import save_json
  if not isinstance(pin, str) or SHA256.fullmatch(pin) is None:
    raise ValueError('Independent trusted donor attestation SHA256 required')
  location = donor_directory(relative)
  with directory(root, location) as parent:
    proof = metadata(parent, 'timing-provenance.json', pin)
    receipt = validate_proof(proof, model_sha=spec['sha256'], patched_sha=PATCHED_SHA,
                             builder_commit=UPSTREAM, name=NAME, max_bytes=MAX_BYTES)
    with regular(parent, NAME, MAX_BYTES) as source:
      copy_verified(source, stage / NAME, receipt)
  receipt.update(origin='independent_donor', provenance_sha256=pin, accepted=False,
                 compatibility_verified=False, tactic_hits_measured=False)
  save_json(stage / 'timing-seed.json', receipt)
  return receipt
