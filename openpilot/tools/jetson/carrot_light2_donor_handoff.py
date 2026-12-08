"""Portable producer-side Light2 artifact handoff, offline and read-only.

Run on an explicitly authorized, quiescent copy of the producer cache, never on
an active cache. No CUDA imports, downloads, writes or activation. A manifest
is only as trustworthy as the independently reviewed producer evidence.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat

MODEL = '909a140019050a9d7f00db22dd4f4085928d2af9474a82244672ddab964f95a8'
PATCH = '9f6f01081942f93cd9175a51d69b98f44427d86f1461083e686496c21e766f96'
BUILDER = '7c6be06a5b67b49f48b4a68a5a73336ff199c529'
PLAN = MODEL[:16] + '.trt10.3.0.Orin-sm87.plan'
META = PLAN[:-5] + '.json'
TIMING = 'timing.trt10.3.0.Orin-sm87.cache'
RUNTIME = ('device', 'trt_version', 'device_model', 'l4t_package', 'multiprocessors',
           'device_memory_bytes', 'cuda_runtime', 'cuda_driver')
LIMITS = {PLAN: 2 << 30, META: 1 << 20, TIMING: 32 << 20}


def identity(st):
  return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def fingerprint(parent, name, limit, *, json_data=False):
  fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
  with os.fdopen(fd, 'rb') as stream:
    before = os.fstat(fd)
    if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= limit:
      raise ValueError('Unsafe artifact size or type: ' + name)
    h, chunks, remaining = hashlib.sha256(), [], before.st_size
    while remaining:
      chunk = stream.read(min(1 << 20, remaining))
      if not chunk:
        raise ValueError('Artifact truncated: ' + name)
      h.update(chunk)
      if json_data:
        chunks.append(chunk)
      remaining -= len(chunk)
    after = os.fstat(fd)
    current = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if stream.read(1) or identity(before) != identity(after) or identity(before) != identity(current):
      raise ValueError('Artifact changed: ' + name)
  row = {'name': name, 'bytes': before.st_size, 'sha256': h.hexdigest()}
  if json_data:
    value = json.loads(b''.join(chunks))
    if not isinstance(value, dict):
      raise ValueError('Expected JSON object: ' + name)
    return row, value
  return row


def inventory(snapshot):
  fd = os.open(snapshot, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
  try:
    before = identity(os.fstat(fd))
    rows = {}
    meta = None
    for name, limit in LIMITS.items():
      try:
        if name == META:
          rows[name], meta = fingerprint(fd, name, limit, json_data=True)
        else:
          rows[name] = fingerprint(fd, name, limit)
      except FileNotFoundError:
        rows[name] = None
    if identity(os.fstat(fd)) != before:
      raise ValueError('Snapshot directory changed while reading')
  finally:
    os.close(fd)
  return rows, meta


def manifests(rows, meta, evidence, kind):
  if not isinstance(evidence, dict) or evidence.get('state') != 'completed_build':
    raise ValueError('Actual completed producer build evidence required')
  runtime = evidence.get('runtime')
  if (evidence.get('model_sha256') != MODEL or evidence.get('patched_sha256') != PATCH
      or evidence.get('builder_commit') != BUILDER
      or not re.fullmatch(r'[a-f0-9]{40}', str(evidence.get('producer_commit')))
      or not isinstance(runtime, dict) or set(runtime) != set(RUNTIME)
      or runtime['device'] != 'Orin-sm87' or runtime['trt_version'] != '10.3.0'
      or not isinstance(runtime['device_model'], str) or not runtime['device_model']
      or not isinstance(runtime['l4t_package'], str) or not runtime['l4t_package'].startswith('36.4.7-')
      or any(type(runtime[k]) is not int or runtime[k] <= 0 for k in RUNTIME[4:])):
    raise ValueError('Producer evidence does not match reviewed Light2 build identity')
  if not isinstance(meta, dict):
    raise ValueError('Native engine sidecar required')
  spec = meta.get('spec')
  if (not isinstance(spec, dict) or spec.get('sha256') != MODEL or spec.get('nbytes') != 768749892
      or meta.get('source_sha256', MODEL) != MODEL or meta.get('backend') != 'trt'
      or meta.get('fp16') is not True or meta.get('strongly_typed') is not False
      or type(meta.get('optimization_level')) is not int or meta['optimization_level'] != 3
      or any(meta.get(k) != runtime[k] for k in ('device', 'trt_version'))):
    raise ValueError('Native engine sidecar differs from reviewed Light2 build')
  artifacts = evidence.get('artifacts')
  needed = (PLAN, META, TIMING) if kind == 'timing' else (PLAN, META)
  if (not isinstance(artifacts, dict) or any(rows.get(n) is None or artifacts.get(n) != rows[n] for n in needed)
      or meta.get('imported_plan_sha256', rows[PLAN]['sha256']) != rows[PLAN]['sha256']):
    raise ValueError('Snapshot differs from independently reviewed producer artifact identities')
  common = {k: evidence[k] for k in ('model_sha256', 'patched_sha256', 'producer_commit', 'builder_commit', 'runtime')}
  if kind == 'plan':
    return dict(common, plan_bytes=rows[PLAN]['bytes'], plan_sha256=rows[PLAN]['sha256'],
                metadata_sha256=rows[META]['sha256'])
  if kind == 'timing':
    return dict(common, format=1, fp16=True, strongly_typed=False, optimization_level=3, **rows[TIMING])
  raise ValueError('Unknown manifest type')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('snapshot', type=Path, help='Authorized quiescent copy of producer engines directory')
  parser.add_argument('--manifest', choices=('plan', 'timing'))
  parser.add_argument('--evidence', type=Path, help='Independently reviewed actual completed-build evidence JSON')
  args = parser.parse_args()
  if bool(args.manifest) != bool(args.evidence):
    parser.error('--manifest and --evidence are required together')
  rows, meta = inventory(args.snapshot)
  if args.manifest:
    parent = os.open(args.evidence.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
      _, evidence = fingerprint(parent, args.evidence.name, 1 << 20, json_data=True)
    finally:
      os.close(parent)
    print(json.dumps(manifests(rows, meta, evidence, args.manifest), sort_keys=True, indent=2))
  else:
    print(json.dumps({'scope': 'producer_snapshot_identity_only', 'artifacts': rows,
                      'native_sidecar': meta, 'producer_authenticated': False,
                      'runtime_verified': False, 'production_activation_allowed': False}, sort_keys=True, indent=2))


if __name__ == '__main__':
  main()
