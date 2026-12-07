"""Read-only discovery and isolated import of a producer-attested Light speed 2 plan.

Uses the pinned Jetlink spec, backend and device checks from prepare_cache.py.
A native TensorRT plan is executable; a neighboring, self-declared SHA is not provenance.
"""
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from openpilot.tools.jetson.carrot_external_trial import GPU_TRIAL_SHA

PATCHED_SHA = '9f6f01081942f93cd9175a51d69b98f44427d86f1461083e686496c21e766f96'
DIRECTORIES = ('cache/engines', 'cache/models', 'cache/nexo-carrot-research', 'cache/engine-candidates', 'nexo-ai-validation')
MAX_PLAN = 2 << 30
MAX_JSON = 1 << 20


def plan_path(value):
  path = Path(value)
  if (not any(path.is_relative_to(base) for base in DIRECTORIES) or '..' in path.parts
      or len(path.parts) > 10 or not re.fullmatch(r'[a-zA-Z0-9_.-]{1,190}\.(plan|engine)', path.name)):
    raise ValueError('Select a regular plan in a supported DATA inventory directory')
  return path


@contextmanager
def directory(root, relative):
  with ExitStack() as stack:
    fd = None
    for part in (root, *Path(relative).parts):
      fd = os.open(part, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=fd)
      stack.callback(os.close, fd)
      if os.fstat(fd).st_dev != root.stat().st_dev:
        raise ValueError('Engine path crosses the protected DATA filesystem')
    yield fd


@contextmanager
def regular(parent, name, limit):
  fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
  with os.fdopen(fd, 'rb') as stream:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_dev != os.fstat(parent).st_dev or not 0 < st.st_size <= limit:
      raise ValueError('Unsafe file type, size or filesystem: ' + name)
    yield stream


def metadata(fd, name, pin=None):
  with regular(fd, name, MAX_JSON) as stream:
    raw = stream.read(MAX_JSON + 1)
  if len(raw) > MAX_JSON or (pin is not None and hashlib.sha256(raw).hexdigest() != pin):
    raise ValueError('Research metadata digest mismatch: ' + name)
  value = json.loads(raw)
  if not isinstance(value, dict):
    raise ValueError('Expected object in ' + name)
  return value


def inventory(root):
  """List candidates without hashing huge files, importing CUDA or authorizing loads."""
  records, coverage = [], {}
  pending = list(DIRECTORIES)
  visited = 0
  while pending and visited < 128:
    location = pending.pop(0)
    visited += 1
    try:
      with directory(root, location) as fd, os.scandir(fd) as entries:
        coverage[location] = 'scanned'
        for index, entry in enumerate(entries):
          if index >= 4096 or len(records) >= 128:
            coverage[location] = 'partial'
            break
          p = Path(location) / entry.name
          if entry.is_dir(follow_symlinks=False):
            if len(p.parts) < 10 and len(pending) < 128:
              pending.append(str(p))
            else:
              coverage[location] = 'partial'
            continue
          if p.suffix not in ('.plan', '.engine') or not entry.is_file(follow_symlinks=False):
            continue
          row = {'path': str(p), 'model_identity': 'unknown', 'bytes': entry.stat(follow_symlinks=False).st_size,
                 'load_authorized': False}
          try:
            meta = metadata(fd, p.with_suffix('.json').name)
            sha = meta.get('source_sha256') or (meta.get('spec') or {}).get('sha256')
            if isinstance(sha, str) and re.fullmatch('[a-f0-9]{64}', sha):
              row['model_identity'] = 'claimed_match' if sha == GPU_TRIAL_SHA else 'other_model'
          except (ValueError, OSError, AttributeError, RecursionError):
            pass
          records.append(row)
    except FileNotFoundError:
      coverage[location] = 'absent'
    except (ValueError, OSError) as e:
      coverage[location] = str(e)
  coverage.update({p: 'unscanned' for p in pending})
  return {'directories': coverage, 'plans': records, 'deserialized': False,
          'claimed_model_matches': sum(r['model_identity'] == 'claimed_match' for r in records),
          'compatibility_verified': False, 'production_activation_allowed': False}


def runtime_identity():
  from jetlink.server.backends.trt import TrtBackend, cudart
  from openpilot.tools.jetson.nexo_n16_parser_memory import host_fingerprint
  host = host_fingerprint()
  backend = TrtBackend()
  props = cudart.check(cudart._rt.cudaGetDeviceProperties(0))
  result = {'multiprocessors': int(props.multiProcessorCount), 'device_memory_bytes': int(props.totalGlobalMem),
            'device': backend.describe()['device'], 'trt_version': backend.runtime_version,
            'device_model': host['device_model'], 'l4t_package': host['system_packages']['nvidia-l4t-core'],
            'cuda_runtime': int(cudart.check(cudart._rt.cudaRuntimeGetVersion())),
            'cuda_driver': int(cudart.check(cudart._rt.cudaDriverGetVersion()))}
  if (not all(result.values()) or result['device'] != 'Orin-sm87' or result['trt_version'] != '10.3.0'
      or not result['l4t_package'].startswith('36.4.7-') or host['machine'] != 'aarch64'):
    raise ValueError('Unsupported or unconfirmed Orin TRT runtime')
  return result


def checked_metadata(fd, p, spec, pin):
  """Shared upstream cache contract plus NEXO independent producer digest."""
  if not re.fullmatch('[a-f0-9]{64}', pin):
    raise ValueError('Independent trusted producer manifest SHA256 required')
  proof = metadata(fd, p.with_suffix('.provenance.json').name, pin)
  if (proof.get('model_sha256') != spec['sha256'] or spec['sha256'] != GPU_TRIAL_SHA
      or proof.get('patched_sha256') != PATCHED_SHA or not re.fullmatch('[a-f0-9]{40}', str(proof.get('producer_commit')))
      or not all(re.fullmatch('[a-f0-9]{64}', str(proof.get(k))) for k in ('metadata_sha256', 'plan_sha256'))):
    raise ValueError('Incomplete or incompatible authenticated build provenance')
  meta = metadata(fd, p.with_suffix('.json').name, proof['metadata_sha256'])
  if (meta.get('backend') != 'trt' or meta.get('spec', spec) != spec
      or ('source_sha256' not in meta and 'spec' not in meta)
      or meta.get('imported_plan_sha256', proof['plan_sha256']) != proof['plan_sha256']
      or meta.get('source_sha256', spec['sha256']) != spec['sha256']
      or meta.get('fp16') is not True or meta.get('strongly_typed') is not False):
    raise ValueError('Native engine metadata differs from the reviewed FP16 model contract')
  return proof, meta


def audit_reviewed(root, spec, relative, pin):
  """Read-only metadata admission check. The full guarded trial still hashes and loads separately."""
  p = plan_path(relative)
  with directory(root, p.parent) as fd:
    proof, meta = checked_metadata(fd, p, spec, pin)
    runtime = proof.get('runtime')
    if (not isinstance(runtime, dict) or runtime.get('device') != 'Orin-sm87'
        or runtime.get('trt_version') != '10.3.0'
        or not isinstance(runtime.get('l4t_package'), str) or not runtime['l4t_package'].startswith('36.4.7-')
        or not isinstance(runtime.get('device_model'), str) or not runtime['device_model']
        or any(type(runtime.get(k)) is not int or runtime[k] <= 0
               for k in ('multiprocessors', 'device_memory_bytes', 'cuda_runtime', 'cuda_driver'))
        or any(meta.get(k) != runtime[k] for k in ('device', 'trt_version'))):
      raise ValueError('Incomplete or inconsistent producer runtime metadata')
    with regular(fd, p.name, MAX_PLAN) as stream:
      size = os.fstat(stream.fileno()).st_size
      if size != proof.get('plan_bytes'):
        raise ValueError('Engine size mismatch')
  return {'state': 'metadata_checked', 'plan_bytes': size, 'model_sha256': spec['sha256'],
          'producer_commit': proof['producer_commit'], 'provenance_sha256': pin,
          'producer_runtime': proof.get('runtime'), 'sidecar_device': meta.get('device'),
          'sidecar_trt_version': meta.get('trt_version'),
          'independent_pin_trust_requires_operator': True,
          'plan_sha256_verified': False, 'runtime_compatibility_verified': False,
          'gpu_inference_verified': False, 'production_activation_allowed': False,
          'deserialized': False, 'read_only': True}


def import_reviewed(root, stage, source, spec, relative, pin):
  from jetlink.spec import spec_from_onnx
  p = plan_path(relative)
  with directory(root, p.parent) as fd:
    proof, meta = checked_metadata(fd, p, spec, pin)
    if spec_from_onnx(str(source), spec['frame_skip']).to_dict() != spec:
      raise ValueError('Original ONNX differs from the upstream model contract')
    host = runtime_identity()
    if host != proof.get('runtime') or any(meta.get(k) != host[k] for k in ('device', 'trt_version')):
      raise ValueError('Producer hardware, CUDA, L4T or TensorRT runtime mismatch')
    h = hashlib.sha256()
    with regular(fd, p.name, MAX_PLAN) as src, (stage / 'research.plan').open('xb') as dst:
      size = os.fstat(src.fileno()).st_size
      if size != proof.get('plan_bytes'):
        raise ValueError('Engine size mismatch')
      remaining = size
      while remaining:
        chunk = src.read(min(4 << 20, remaining))
        if not chunk:
          raise ValueError('Engine truncated while copying')
        h.update(chunk)
        dst.write(chunk)
        remaining -= len(chunk)
      if src.read(1) or h.hexdigest() != proof['plan_sha256']:
        raise ValueError('Engine SHA256 mismatch')
  return {'sha256': h.hexdigest(), 'bytes': size, 'producer_commit': proof['producer_commit'],
          'provenance_sha256': pin, 'runtime': host, 'origin': 'reviewed_existing_plan'}
