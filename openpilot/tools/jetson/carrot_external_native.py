"""Run the reviewed upstream builder in a disposable process on protected DATA."""
from contextlib import contextmanager, nullcontext
import hashlib
from importlib import metadata
import os
from pathlib import Path
import sys
import tempfile
import time

from openpilot.tools.jetson.carrot_external_plan import PATCHED_SHA, MAX_PLAN, directory
from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json

UPSTREAM = '7c6be06a5b67b49f48b4a68a5a73336ff199c529'
SOURCES = Path(__file__).parent / 'research_sources/light2'
SOURCE_DIGEST = 'd5a0160ec73f28863f52d6b44fb8d7be1b01cac408df3deec4f97c706efe0351'


def source_digest(root):
  digest = hashlib.sha256()
  for path in sorted([root / 'LICENSE', *(root / 'jetlink').rglob('*.py')]):
    if path.is_symlink() or not path.is_file():
      raise ValueError('Unverified native builder source')
    digest.update(str(path.relative_to(root)).encode() + b'\0' + hashlib.sha256(path.read_bytes()).digest())
  return digest.hexdigest()


def use_native_sources():
  if source_digest(SOURCES) != SOURCE_DIGEST or any(k == 'jetlink' or k.startswith('jetlink.') for k in sys.modules):
    raise ValueError('Native build requires a clean worker and the reviewed upstream source tree')
  sys.dont_write_bytecode = True
  sys.path.insert(0, str(SOURCES))


def native_backend():
  use_native_sources()
  from jetlink.server.backends.trt import TrtBackend
  from jetlink.server.cache import EngineCache
  return TrtBackend(), EngineCache


def prepatch(source, stage):
  """Run the reviewed upstream patch in a disposable child, not the TRT child."""
  from openpilot.tools.jetson.nexo_n16_trt_trial import digest
  use_native_sources()
  from jetlink.onnx_patch import patch_file
  patched = stage / 'patched.onnx'
  if patched.exists() or patched.is_symlink():
    raise ValueError('Native split requires a fresh private prepatch path')
  patch_file(str(source), str(patched))
  if patched.is_symlink() or not patched.is_file() or digest(patched) != PATCHED_SHA:
    raise ValueError('Native split prepatch differs from the reviewed parser input')
  patched.chmod(0o400)
  return {'sha256': PATCHED_SHA, 'builder_commit': UPSTREAM, 'prepatch_mode': 'separate_child'}


@contextmanager
def prepatched_input(source, stage):
  """Replace only the patch callback for this private builder invocation."""
  from openpilot.tools.jetson.nexo_n16_trt_trial import digest
  from jetlink import onnx_patch
  patched = stage / 'patched.onnx'
  receipt = read_report(stage / 'onnx_prepatch.json')
  if (receipt.get('sha256') != PATCHED_SHA or receipt.get('builder_commit') != UPSTREAM
      or receipt.get('prepatch_mode') != 'separate_child' or patched.is_symlink()
      or not patched.is_file() or digest(patched) != PATCHED_SHA):
    raise ValueError('Native split requires verified independent prepatch evidence')
  original = onnx_patch.patch_file
  called = False

  def link_checked(src, dst, check=True):
    nonlocal called
    target = Path(dst)
    if (called or check is not True or Path(src).resolve() != source.resolve()
        or not target.resolve().is_relative_to(stage.resolve()) or target.exists()
        or target.is_symlink() or digest(patched) != PATCHED_SHA):
      raise ValueError('Unexpected native split patch request')
    os.link(patched, target)
    if digest(target) != PATCHED_SHA:
      raise ValueError('Native split parser input changed')
    called = True
    return str(target)

  onnx_patch.patch_file = link_checked
  try:
    yield
    if not called:
      raise ValueError('Native builder did not consume the checked prepatch')
  finally:
    onnx_patch.patch_file = original


COLD_WORKSPACE = 512 << 20


def build(release, source, spec, stage, *, split=False, seeded=False, cold512=False):
  from openpilot.tools.jetson.nexo_n16_trt_trial import digest
  from openpilot.tools.jetson.nexo_n16_parser_memory import host_fingerprint, process_snapshot
  from openpilot.tools.jetson.carrot_external_plan import runtime_identity
  if (seeded or cold512) and not split or seeded and cold512:
    raise ValueError('Explicit native cache profiles require independent ONNX prepatch and cannot be combined')
  backend, engine_cache = native_backend()
  host = host_fingerprint()
  for name in ('cuda-python', 'cuda-bindings'):
    try:
      host['python_packages'][name] = metadata.version(name)
    except metadata.PackageNotFoundError:
      host['python_packages'][name] = None
  host['python'] = sys.version.split()[0]
  profile = {'upstream': UPSTREAM, 'source_digest': SOURCE_DIGEST, 'dependencies': host,
             'cache': 'private_verified_seed' if seeded else 'empty_private',
             'builder_options': 'upstream_fixed_512_mib_experiment' if cold512 else 'upstream_defaults',
             'prepatch_mode': 'separate_child' if split else 'same_process'}
  save_json(stage / 'builder-profile.json', profile)
  runtime = runtime_identity()
  profile['runtime'] = runtime
  save_json(stage / 'builder-profile.json', profile)
  cache = engine_cache(stage / 'native-cache', backend)
  entry = cache.entry(spec['sha256'])
  if any(cache.engines.iterdir()):
    raise ValueError('Native baseline requires a fresh private engine cache')
  events = []
  def report(phase, fraction, detail):
    if phase not in ('patch', 'parse', 'build') or fraction not in (0, 1):
      return
    if phase == 'build' and detail != 'building engine' and not detail.startswith('done in '):
      return  # Ignore internal TRT callback threads.
    if any(e['phase'] == phase and e['fraction'] == fraction for e in events):
      return
    events.append(dict(phase=phase, fraction=fraction, monotonic=time.monotonic(), **process_snapshot()))
    save_json(stage / 'builder-checkpoints.json', {'events': events})
    if phase == 'patch' and fraction == 1:
      files = list(cache.engines.glob('*/patched.onnx'))
      if len(files) != 1 or digest(files[0]) != PATCHED_SHA:
        raise ValueError('Native prepatch differs from the measured parser input')
      if not split:
        save_json(stage / 'onnx_prepatch.json', {'sha256': PATCHED_SHA})
  # Same backend call, builder settings and sidecar contract as the upstream EngineHost.
  with prepatched_input(source, stage) if split else nullcontext():
    if seeded:
      from jetlink.server.backends.trt import build as vendor
      from openpilot.tools.jetson.carrot_external_timing import NAME, MAX_BYTES, build_cached
      receipt = read_report(stage / 'timing-seed.json')
      seed = stage / NAME
      if (receipt.get('name') != NAME or type(receipt.get('bytes')) is not int
          or not 0 < receipt['bytes'] <= MAX_BYTES or seed.is_symlink()
          or not seed.is_file() or seed.stat().st_size != receipt['bytes']
          or digest(seed) != receipt.get('sha256')):
        raise ValueError('Missing verified private timing seed')
      if receipt.get('origin') == 'independent_donor':
        from openpilot.tools.jetson.carrot_external_donor_seed import check_runtime
        check_runtime(receipt, runtime)
        receipt['runtime_identity_matches'] = True
        save_json(stage / 'timing-seed.json', receipt)
      target = entry.path.parent / NAME
      if target.exists() or target.is_symlink():
        raise ValueError('Native timing seed destination is not fresh')
      os.rename(seed, target)
      workspace = vendor.workspace_bytes()
      if not 256 << 20 <= workspace <= 4 << 30:
        raise ValueError('Unexpected upstream workspace calculation')
      profile['workspace_bytes'] = workspace
      save_json(stage / 'builder-profile.json', profile)
      build_cached(vendor, source, entry.path, receipt, process_snapshot, verify_workspace=True,
                   receipt_dir=stage, report=report, fp16=True, optimization_level=3,
                   workspace=workspace, meta_extra={'spec': spec})
    elif cold512:
      from jetlink.server.backends.trt import build as vendor
      from openpilot.tools.jetson.carrot_external_timing import NAME, build_cached
      from openpilot.tools.jetson.carrot_external_trial import enable_phase_observation
      from openpilot.tools.jetson.nexo_n16_memory_admission import RUNTIME_FLOOR
      from openpilot.tools.jetson.nexo_n16_trt_trial import mem_available
      if (stage / NAME).exists() or (stage / NAME).is_symlink():
        raise ValueError('Cold 512 MiB profile requires an empty private cache')
      profile['workspace_bytes'] = COLD_WORKSPACE
      save_json(stage / 'builder-profile.json', profile)
      if mem_available() < RUNTIME_FLOOR:
        raise RuntimeError('Cold 512 MiB builder below existing 2 GiB reserve')
      enable_phase_observation(vendor, stage)
      build_cached(vendor, source, entry.path, None, process_snapshot, verify_workspace=True,
                   receipt_dir=stage, report=report, fp16=True, optimization_level=3,
                   workspace=COLD_WORKSPACE, meta_extra={'spec': spec, 'workspace_bytes': COLD_WORKSPACE})
    else:
      backend.build(source, entry.path, report=report, meta_extra={'spec': spec})
  if read_report(stage / 'onnx_prepatch.json').get('sha256') != PATCHED_SHA:
    raise ValueError('Missing native parser input evidence')
  meta = entry.meta()
  if (meta.get('spec') != spec or meta.get('device') != runtime['device']
      or meta.get('trt_version') != runtime['trt_version'] or meta.get('backend') != 'trt'
      or meta.get('fp16') is not True or meta.get('strongly_typed') is not False
      or meta.get('optimization_level') != 3 or not 0 < entry.path.stat().st_size <= MAX_PLAN):
    raise ValueError('Native engine or sidecar differs from the reviewed runtime')
  if cold512 and (meta.get('workspace_bytes') != COLD_WORKSPACE
      or read_report(stage / 'timing-cold.json').get('effective_workspace_bytes') != COLD_WORKSPACE
      or read_report(stage / 'timing-cold.json').get('accepted') is not True):
    raise ValueError('Missing cold 512 MiB workspace or empty-cache acceptance evidence')
  os.link(entry.path, stage / 'research.plan')
  checksum = digest(entry.path)
  proof = entry.path.with_suffix('.provenance.json')
  save_json(proof, {'model_sha256': spec['sha256'], 'patched_sha256': PATCHED_SHA, 'runtime': runtime,
                    'producer_commit': (release / 'SOURCE_COMMIT').read_text().strip(), 'builder_commit': UPSTREAM,
                    'plan_bytes': entry.path.stat().st_size, 'plan_sha256': checksum, 'metadata_sha256': digest(entry.meta_path),
                    'prepatch_mode': profile['prepatch_mode'],
                    'seeded_timing_cache': seeded, 'cold512_workspace_experiment': cold512})
  return {'bytes': entry.path.stat().st_size, 'sha256': checksum, 'filename': entry.path.name,
          'provenance_sha256': digest(proof), 'builder_commit': UPSTREAM}


def retain(cache, stage, result):
  """Called under the trial lock after the final live Offroad, disk and memory checks."""
  from openpilot.tools.jetson.carrot_external_trial import GPU_TRIAL_SHA
  from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import POLICY
  if result['state'] != 'candidate_parity_passed':
    return
  built = result['trt_build']
  name = GPU_TRIAL_SHA[:16] + '.trt10.3.0.Orin-sm87.plan'
  if (result.get('model_sha256') != GPU_TRIAL_SHA or result.get('gpu_parity_verified') is not True
      or result.get('gpu_inference_verified') is not True or built.get('filename') != name or built.get('builder_commit') != UPSTREAM
      or any(result[k].get('frames') != n or result[k].get('outside_tolerance') != 0 or result[k].get('policy') != POLICY
             for k, n in [('short_gpu', 3), ('gpu_replay', 140)])):
    raise ValueError('Incomplete native plan validation evidence')
  if result.get('cache_mode') == 'native-seeded':
    seed = read_report(stage / 'timing-seed.json')
    if seed.get('accepted') is not True or seed.get('initial_cache') != 'seeded':
      raise ValueError('Seeded native retention requires accepted timing cache evidence')
  if result.get('cache_mode') == 'native-cold512':
    cold = read_report(stage / 'timing-cold.json')
    if (cold.get('initial_cache') != 'empty' or cold.get('accepted') is not True
        or cold.get('effective_workspace_bytes') != COLD_WORKSPACE):
      raise ValueError('Cold 512 MiB retention requires verified workspace and cache evidence')
  validated = stage / 'native-cache/engines'
  save_json(validated / 'validation.json', {'model_sha256': result['model_sha256'], 'plan_sha256': built['sha256'],
              'provenance_sha256': built['provenance_sha256'], 'short_gpu': result['short_gpu'], 'gpu_replay': result['gpu_replay'],
              'scope': 'offline_synthetic', 'production_activation_allowed': False})
  parent = cache / 'engine-candidates'
  parent.mkdir(mode=0o700, exist_ok=True)
  with directory(cache, 'engine-candidates') as fd:
    # A unique destination owned by this invocation, even for a repeat with the same model.
    name_reservation = Path(tempfile.mkdtemp(prefix='light2-', dir=f'/proc/self/fd/{fd}')).name
    try:
      os.rename(validated, name_reservation, dst_dir_fd=fd)
    except OSError:
      os.rmdir(name_reservation, dir_fd=fd)
      raise
  result['research_candidate'] = {'path': f'cache/engine-candidates/{name_reservation}/{name}',
                                  'provenance_sha256': built['provenance_sha256']}
