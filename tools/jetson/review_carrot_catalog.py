"""Emit a reviewable catalog from an exact Carrot Git commit, without running upstream code."""
import argparse
import ast
import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile

CATALOG = 'openpilot/selfdrive/modeld/model_catalog'
SELECTOR = 'openpilot/common/big_model_catalog.py'
KEY = 'tools/jetlink/release-signing-public.pem'
KEY_SHA256 = 'e14cd70f541fd3033c1005c6efcf18b5186e196cc02b36435075a08d34915e02'
TRACKED = (CATALOG, SELECTOR, 'openpilot/selfdrive/modeld/modeld.py', 'openpilot/selfdrive/modeld/jetlink',
           'openpilot/selfdrive/modeld/models/driving_supercombo.onnx', 'third_party/jetlink/jetlink',
           'tools/jetlink/update_host.py', 'tools/jetlink/power_setup.py', 'tools/jetlink/model_library.py', KEY)


def verify_release(release, key):
  if hashlib.sha256(key).hexdigest() != KEY_SHA256:
    raise ValueError('Unreviewed upstream signing key')
  payload = {k: v for k, v in release.items() if k != 'signature'}
  with tempfile.TemporaryDirectory() as directory:
    p = Path(directory)
    (p / 'key').write_bytes(key)
    (p / 'data').write_bytes(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode())
    (p / 'sig').write_bytes(base64.b64decode(release['signature'], validate=True))
    subprocess.run(['openssl', 'pkeyutl', '-verify', '-pubin', '-inkey', p / 'key', '-rawin',
                    '-in', p / 'data', '-sigfile', p / 'sig'], check=True, stdout=subprocess.DEVNULL)


def snapshot(repo, commit):
  if not re.fullmatch('[0-9a-f]{40}', commit):
    raise ValueError('Full reviewed upstream commit required')

  def git(*args):
    return subprocess.check_output(['git', '-C', repo, *args])

  def read(path):
    return git('show', f'{commit}:{path}')

  if git('cat-file', '-t', commit).strip() != b'commit':
    raise ValueError('Expected a commit object')
  tree = ast.parse(read(SELECTOR))
  default, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == 'DEFAULT' for t in node.targets)]
  key = read(KEY)
  models, contracts = {}, {}
  for name, item in json.loads(read(CATALOG + '/catalog.json')).items():
    spec_file, manifest = item['jetson_spec'], item['jetson_release']
    if not re.fullmatch(r'[a-z0-9-]+\.json', spec_file):
      raise ValueError('Unexpected spec path')
    if manifest == '../jetlink/host_release.json':
      path = 'openpilot/selfdrive/modeld/jetlink/host_release.json'
    elif re.fullmatch(r'[a-z0-9-]+\.json', manifest):
      path = str(PurePosixPath(CATALOG) / manifest)
    else:
      raise ValueError('Unexpected release path')
    spec = json.loads(read(CATALOG + '/' + spec_file))
    release = json.loads(read(path))
    verify_release(release, key)
    if (spec['sha256'], spec['nbytes']) != (release['model']['sha256'], release['model']['size']):
      raise ValueError('Catalog spec differs from signed model identity: ' + name)
    digest = spec['sha256']
    if digest in contracts and contracts[digest] != spec:
      raise ValueError('Inconsistent contracts for the same weights')
    contracts[digest] = spec
    models[name] = {'name': item['name'], 'retired': item.get('retired') is True,
                    'onnx_sha256': digest, 'egpu_sha256': item['egpu']['sha256'],
                    'egpu_bytes': item['egpu']['size'], 'jetson_release': path,
                    'onnx_url': release['model']['url'], 'runtime': release['runtime'], 'runtime_commit': release['source_commit']}
  if default not in models or models[default]['retired']:
    raise ValueError('Missing upstream default')
  sources = {path: git('rev-parse', f'{commit}:{path}').decode().strip() for path in TRACKED}
  return {'repository': 'ajouatom/openpilot', 'branch': 'carrot-wip', 'commit': commit,
          'external_default': default, 'sources': sources, 'models': models, 'contracts': contracts}


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('upstream_checkout', type=Path)
  parser.add_argument('commit')
  args = parser.parse_args()
  print(json.dumps(snapshot(args.upstream_checkout, args.commit), indent=2, sort_keys=True))
