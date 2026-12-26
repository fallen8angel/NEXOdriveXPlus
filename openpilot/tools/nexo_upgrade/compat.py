"""Read-only source preflight for the NEXO FE upgrade. Never import or run donor code."""
import argparse
import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

PINS = Path(__file__).with_name('refs.json')
MODEL = 'openpilot/selfdrive/modeld/'
SERVER = 'openpilot/selfdrive/carrot/server/'
TRT = 'third_party/jetlink/jetlink/'
FILES = {
  'model': MODEL+'models/driving_supercombo.onnx', 'local': MODEL+'modeld_local.py',
  'wrapper': MODEL+'modeld.py', 'fallback': MODEL+'jetlink/model.py', 'transport': MODEL+'jetlink/ncm_transport.py',
  'hud': 'openpilot/tools/jetson/ncm_display.py', 'api': SERVER+'features/jetson.py',
  'updater': SERVER+'services/auto_update.py', 'system_update': 'openpilot/system/updated/updated.py',
  'platform': 'opendbc_repo/opendbc/car/hyundai/values.py', 'controller': 'opendbc_repo/opendbc/car/hyundai/carcontroller.py',
  'parallax_wire': TRT+'parallax_wire.py', 'queues': TRT+'queues.py', 'engine': TRT+'server/backends/trt/engine.py', 'license': 'LICENSE',
  'additional_license': 'LICENSE.md', 'jetlink_license': 'third_party/jetlink/LICENSE',
}
PROCESSES = {'nexo_jetson_usb', 'nexo_jetlink_network', 'nexo_hud_ignition', 'nexo_jetson_ncm_hud'}
FE_EVENTS = {63: 'cameraOdometry:CameraOdometry', 75: 'modelV2:ModelDataV2', 107: 'carrotMan:Custom.CarrotMan',
             108: 'carrotNavi:Custom.CarrotNaviState', 109: 'carrotNaviMedia:Custom.CarrotNaviMedia', 128: 'drivingModelData:DrivingModelData',
             152: 'youtubeRoadEncodeData:EncodeData', 153: 'youtubeRoadEncodeIdx:EncodeIndex'}
FE_ACTION = {0: 'desiredCurvature:Float32', 1: 'desiredAcceleration:Float32', 2: 'shouldStop:Bool', 3: 'desiredVelocity:Float32'}


def fields(text, struct):
  """Read direct fields and anonymous unions only, ignoring nested declarations."""
  text = re.sub(r'#.*', '', text)
  match = re.search(r'^struct '+re.escape(struct)+r'\s*\{', text, re.MULTILINE)
  if not match:
    raise ValueError(f'Missing struct {struct}')
  result, scopes = {}, [True]
  for line in text[match.end():].splitlines():
    line = line.strip()
    if line == '}':
      scopes.pop()
      if not scopes:
        return result
    elif line.endswith('{'):
      scopes.append(scopes[-1] and line == 'union {')
    elif scopes[-1]:
      field = re.fullmatch(r'(\w+)\s+@(\d+)\s*:\s*([\w.()]+).*;', line)
      if field:
        name, number, kind = field.groups()
        if int(number) in result:
          raise ValueError(f'Duplicate {struct} @{number}')
        result[int(number)] = f'{name}:{kind}'
      elif '@' in line:
        raise ValueError(f'Unsupported field in {struct}')
  raise ValueError(f'Unterminated {struct}')


def action_fields(schema):
  body, = re.findall(r'^struct ModelDataV2\s*\{(.*?)^\}', re.sub(r'#.*', '', schema), re.M | re.S)
  action, = re.findall(r'^  struct Action\s*\{(.*?)^  \}', body, re.M | re.S)
  return fields('struct Action {' + action + '\n}', 'Action')


def model_api(source):
  state, = [node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == 'ModelState']
  methods = {n.name: n for n in state.body if isinstance(n, ast.FunctionDef)}
  return {name: [a.arg for a in methods[name].args.args[1:]] for name in ('__init__', 'run')}


def git(repo, *args):
  return subprocess.check_output(['git', '--no-replace-objects', '-C', str(repo), *args], timeout=60).decode()


def lfs_model(pointer):
  match = re.fullmatch(r'version https://git-lfs.github.com/spec/v1\noid sha256:([a-f0-9]{64})\nsize (\d+)\n?', pointer)
  if not match:
    raise ValueError('Unrecognized model pointer')
  return {'sha256': match[1], 'size': int(match[2]), 'evidence': 'lfs_pointer_only'}


def model_id(repo, blob, base=None):
  if not blob:
    raise ValueError('Missing model')
  if base and base['blobs']['model'] == blob:
    return dict(base['model_id'], evidence='same_git_blob_as_nexo')
  size = int(git(repo, 'cat-file', '-s', blob))
  if size <= 1024:
    return lfs_model(git(repo, 'cat-file', 'blob', blob))
  if size > 128 * 1024**2:
    raise ValueError('Model outside audit size budget')
  data = subprocess.check_output(['git', '--no-replace-objects', '-C', str(repo), 'cat-file', 'blob', blob], timeout=60)
  if len(data) != size:
    raise ValueError('Incomplete model')
  return {'sha256': hashlib.sha256(data).hexdigest(), 'size': size, 'evidence': 'hashed_git_blob'}


def snapshot(repo, pin, base=None):
  name, branch, sha = pin
  if not re.fullmatch('[0-9a-f]{40}', sha):
    raise ValueError('Expected a pinned commit')
  tree = {}
  for row in git(repo, 'ls-tree', '-rz', sha).split('\0'):
    if row:
      meta, path = row.split('\t', 1)
      tree[path] = meta.split()[2]

  def read(path):
    return git(repo, 'show', f'{sha}:{path}')

  blobs = {key: tree.get(path) for key, path in FILES.items()}
  version, = re.findall(r'^#define COMMA_VERSION "([^"]+)"', read('openpilot/common/version.h'), re.MULTILINE)
  if name == 'fallen8angel/carrot-jetson':
    if not all(blobs[k] for k in ('queues', 'engine', 'jetlink_license')):
      raise ValueError('Incomplete Jetson reference')
    return {'repository': name, 'branch': branch, 'sha': sha, 'version': version, 'blobs': blobs, 'scope': 'server_only'}
  model = model_id(repo, blobs['model'], base)
  launch = read('launch_env.sh')
  prefix = r'^[^\n]*\|c4\) +' if '|c4)' in launch else r'^[ \t]*'
  c4, = re.findall(prefix+r'export AGNOS_VERSION="([0-9][^"]*)"', launch, re.MULTILINE)
  schema = read('openpilot/cereal/log.capnp')
  events = fields(schema, 'Event')
  processes = ast.parse(read('openpilot/system/manager/process_config.py'))
  names = {n.args[0].value for n in ast.walk(processes) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
           and n.func.id in ('PythonProcess', 'NativeProcess') and n.args and isinstance(n.args[0], ast.Constant)}
  api = model_api(read(FILES['local' if blobs['local'] else 'wrapper']))
  return {'repository': name, 'branch': branch, 'sha': sha, 'version': version, 'model_id': model, 'c4_agnos': c4, 'model_state': api,
          'events': {str(i): events.get(i) for i in sorted(FE_EVENTS)}, 'model_v2_27': fields(schema, 'ModelDataV2').get(27),
          'driving_model_8': fields(schema, 'DrivingModelData').get(8), 'action': action_fields(schema),
          'missing_processes': sorted(PROCESSES-names), 'usb_param': '"NexoJetsonUsb"' in read('openpilot/common/params_keys.h'),
          'opendbc_gitlink': tree.get('opendbc_repo'),
          'nexo_fe': bool(re.search(r'^\s*HYUNDAI_NEXO_1ST_GEN\s*=', read(FILES['platform']), re.MULTILINE)) if blobs['platform'] else None,
          'blobs': blobs}


def compare(base, other):
  issues = []
  if base['model_id']['sha256'] != other['model_id']['sha256']:
    issues.append('model_sha256')
  for key in ('model_state', 'c4_agnos', 'usb_param', 'missing_processes', 'nexo_fe'):
    if base[key] != other[key]:
      issues.append(key)
  for i in sorted(set(base['action']) | set(other['action'])):
    if base['action'].get(i) != other['action'].get(i):
      issues.append(f'ModelDataV2.Action@{i}')
  if base['driving_model_8'] != other['driving_model_8']:
    issues.append('DrivingModelData@8')
  for i, field in base['events'].items():
    if other['events'][i] != field:
      issues.append('Event@'+i)
  for key in ('model', 'wrapper', 'local', 'fallback', 'transport', 'hud', 'api', 'updater', 'system_update', 'controller'):
    if base['blobs'][key] != other['blobs'][key]:
      issues.append('review:'+key)
  return issues


def audit(root):
  refs = json.loads(PINS.read_text())
  def collect(pin, base=None):
    return snapshot(root / pin[0].replace('/', '_'), pin, base)

  base = collect(refs.pop('nexo'))
  snapshots = {'nexo': base, **{key: collect(pin, base) for key, pin in refs.items()}}
  return evaluate(snapshots)


def evaluate(snapshots):
  base = snapshots['nexo']
  if (base['model_id']['sha256'] != 'f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'
      or not base['nexo_fe'] or base['missing_processes'] or not base['usb_param'] or None in base['events'].values()
      or base['model_state']['run'] != ['bufs', 'transforms', 'inputs', 'prepare_only']
      or base['events'] != {str(i): field for i, field in FE_EVENTS.items()} or base['action'] != FE_ACTION
      or base['model_v2_27'] is not None or base['driving_model_8'] is not None
      or any(not blob for key, blob in base['blobs'].items() if key not in ('additional_license', 'jetlink_license', 'engine', 'queues', 'parallax_wire'))):
    raise ValueError('Incomplete NEXO baseline')
  issues = {key: compare(base, row) for key, row in snapshots.items() if key not in ('nexo', 'jetson')}
  issues['jetson_runtime'] = [key for key in ('queues', 'engine', 'parallax_wire')
                              if snapshots['jetson']['blobs'][key] != snapshots['carrot']['blobs'][key]]
  # A slot can conflict between donors even if unused on NEXO.
  slot = {key: row['model_v2_27'] for key, row in snapshots.items() if row.get('model_v2_27')}
  if len(set(slot.values())) > 1:
    issues['ModelDataV2@27'] = slot
  return {'scope': 'selected_source_contracts_only', 'approved_for_driving': False, 'approved_for_merge': False,
          'snapshots': snapshots, 'review_required': issues, 'files': FILES}


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('root', type=Path, help='Directory containing owner_repository clones with all pinned commits')
  parser.add_argument('--check', action='store_true', help='Exit 2 on outstanding review items')
  args = parser.parse_args()
  report = audit(args.root)
  print(json.dumps(report, indent=2, sort_keys=True))
  if args.check and any(report['review_required'].values()):
    raise SystemExit(2)
