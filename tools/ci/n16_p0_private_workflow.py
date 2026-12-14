"""One operator-invoked, private x86 CPU N16 preparation/transfer/verification.

Existing SSH route only; never install on a device, change SSH trust, build
an engine, authorize GPU work or activate a driving model. Local CI mode
exercises the same bundle/receipt/numeric path without a physical device.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import tempfile

from openpilot.tools.jetson import nexo_n16_candidate_transfer as transfer
from tools.ci import n16_candidate_cpu_equivalence as parity
from tools.ci import n16_native_patch_equivalence as patch

ROOT = Path(__file__).resolve().parents[2]
REMOTE_RUNTIME = '/opt/carrot-jetlink/current'
REMOTE_DATA = '/run/carrot-data/nexo-n16-candidate-research'
REMOTE_PYTHON = '/opt/carrot-jetlink/venv/bin/python'
COMMA = 'comma@192.168.100.127'
COMMA_IDENTITY = '/opt/carrot-jetlink/cache/nexo-ai-ssh/id_ed25519'
HOST = re.compile(r'jetlink@[A-Za-z0-9][A-Za-z0-9.-]{0,252}')
SHA = re.compile(r'[0-9a-f]{40}')
# Same already-reviewed public sources as official x86 CI. Downloads only.
SOURCES = (
  ('n16.onnx', 814591107,
   'https://upload.shind0.synology.me/models/comma4-big-nav-n16-96244b1f/big_driving_supercombo.onnx'),
  ('donor.py', 262144,
   'https://raw.githubusercontent.com/ajouatom/openpilot/abac23f644877876285a57631674ade5e901f77e/third_party/jetlink/jetlink/onnx_patch.py'),
  ('vendor.py', 262144,
   'https://raw.githubusercontent.com/ajouatom/carrot-jetson/d0dc96fa32410403dfb2fefff3e2909c11ec109b/third_party/jetlink/jetlink/onnx_patch.py'),
)


def private_workspace(path):
  if path.resolve().is_relative_to(transfer.candidates.LIVE_ROOT.resolve()):
    raise ValueError('Never use the installed runtime')
  path.mkdir(mode=0o700, exist_ok=False)
  if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
    raise ValueError('Owner-only new workspace required')
  return path


def download_sources(directory):
  paths = []
  for name, maximum, url in SOURCES:
    output = directory / name
    subprocess.run(['curl', '--fail', '--location', '--proto', '=https', '--proto-redir', '=https',
                    '--retry', '2', '--max-time', '240', '--max-filesize', str(maximum),
                    '--output', str(output), url], check=True, timeout=760)
    paths.append(output)
  return paths


def prepare(workspace, *, patched=None, model=None, donor=None, vendor=None, fetch=False):
  sender = workspace / 'sender'
  with tempfile.TemporaryDirectory(prefix='.prepare-', dir=workspace) as tmp:
    directory = Path(tmp)
    if fetch:
      model, donor, vendor = download_sources(directory)
    if patched is not None:
      transfer.candidates.export(patched, sender)
    else:
      if any(p is None or p.is_symlink() or not p.is_file() for p in (model, donor, vendor)):
        raise ValueError('Local official model and both reviewed patch files required')
      outputs, _ = patch.compare(model, directory, donor, vendor, official=True)
      transfer.candidates.export(outputs['nexo'], sender)
  return sender


def remote_command(folder, receipt, source_commit):
  if transfer.FOLDER.fullmatch(folder) is None or SHA.fullmatch(source_commit) is None:
    raise ValueError('Invalid fresh input folder or installed commit')
  digest, size = receipt['bundle_sha256'], receipt['bundle_bytes']
  if (re.fullmatch('[0-9a-f]{64}', digest) is None
      or type(size) is not int or not 0 < size <= transfer.MAX_BUNDLE):
    raise ValueError('Invalid sender receipt')
  # No interpolation of arbitrary shell fragments, paths or credentials.
  # Bounded staging outside runtime; existing receive is the only publisher.
  return '\n'.join([
    'set -eu',
    'umask 077',
    'test "$(id -u)" -ne 0',
    f'cd {REMOTE_RUNTIME}',
    f'test "$(cat SOURCE_COMMIT)" = {shlex.quote(source_commit)}',
    f'base={REMOTE_DATA}',
    'test ! -L "$base"',
    'test -d "$base"',
    'test -O "$base"',
    'test "$(stat -c %a "$base")" = 700',
    'test "$(stat -c %g "$base")" = "$(id -g)"',
    f'test ! -e "$base/{folder}"',
    f'test ! -L "$base/{folder}"',
    'tmp=$(mktemp -d "$base/.p0-transport-XXXXXXXX")',
    "trap 'rm -f -- \"$tmp/incoming.bundle\" \"$tmp/returned.bundle\"; rmdir -- \"$tmp\"' EXIT",
    f'timeout 120 head -c {size + 1} > "$tmp/incoming.bundle"',
    f'test "$(stat -c %s "$tmp/incoming.bundle")" = {size}',
    f'test "$(cat {REMOTE_RUNTIME}/SOURCE_COMMIT)" = {shlex.quote(source_commit)}',
    f'export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={REMOTE_RUNTIME}',
    f'{REMOTE_PYTHON} -m openpilot.tools.jetson.nexo_n16_candidate_transfer receive '
    f'"$tmp/incoming.bundle" --input {shlex.quote(folder)} --comma-ssh {COMMA} '
    f'--identity-file {COMMA_IDENTITY} --expected-bundle-sha256 {digest} >&2',
    f'{REMOTE_PYTHON} -m openpilot.tools.jetson.nexo_n16_candidate_transfer pack '
    f'"$base/{folder}" "$tmp/returned.bundle" >&2',
    f'test "$(cat {REMOTE_RUNTIME}/SOURCE_COMMIT)" = {shlex.quote(source_commit)}',
    'cat "$tmp/returned.bundle"',
  ])


def ssh_roundtrip(bundle, returned, receipt, target, folder, source_commit):
  if HOST.fullmatch(target) is None:
    raise ValueError('Use jetlink@host or a preconfigured trusted SSH host alias')
  command = remote_command(folder, receipt, source_commit)
  with bundle.open('rb') as source, returned.open('xb') as output:
    subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                    '-o', 'ForwardAgent=no', '-o', 'ClearAllForwardings=yes',
                    '-o', 'PermitLocalCommand=no', '-o', 'ConnectTimeout=10',
                    '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2',
                    '--', target, command], stdin=source, stdout=output, check=True, timeout=300)


def local_roundtrip(bundle, returned, receipt):
  # The CI receiver is intentionally NOT a real Jetson or protected intake.
  with tempfile.TemporaryDirectory(prefix='.local-receiver-', dir=bundle.parent) as tmp:
    receiver = Path(tmp) / 'receiver'
    receiver.mkdir(mode=0o700)
    transfer.unpack(bundle, receiver, expected_bundle_sha256=receipt['bundle_sha256'])
    transfer.pack(receiver, returned)


def validate_receipts(sender, returned):
  for key in ('inventory_sha256', 'bundle_sha256', 'bundle_bytes', 'candidate_count', 'total_artifact_bytes'):
    if sender[key] != returned[key]:
      raise ValueError('Returned bundle differs from sender: ' + key)
  if (sender['inventory_sha256'] != transfer.REVIEWED_PIN
      or sender['candidate_count'] != len(transfer.REVIEWED_INDICES)
      or sender['total_artifact_bytes'] != transfer.REVIEWED_BYTES):
    raise ValueError('Unexpected official N16 inventory')


def workflow(workspace, sender, *, local=False, target=None, folder=None, source_commit=None):
  bundle, returned = workspace / 'sender.bundle', workspace / 'received.bundle'
  transfer.pack(sender, bundle)
  receipt = transfer.audit_bundle(bundle)
  if local:
    local_roundtrip(bundle, returned, receipt)
  else:
    ssh_roundtrip(bundle, returned, receipt, target, folder, source_commit)
  returned_receipt = transfer.audit_bundle(returned)
  validate_receipts(receipt, returned_receipt)
  receiver = workspace / 'received'
  receiver.mkdir(mode=0o700)
  transfer.unpack(returned, receiver, expected_bundle_sha256=receipt['bundle_sha256'])
  numeric = parity.verify(sender, receiver)
  passed = (numeric['candidate_cpu_equivalence_verified'] is True
            and numeric['same_runtime_transfer_exact'] is True
            and numeric['failed_case_count'] == 0
            and numeric['case_count'] == 48)
  result = {'scope': 'private_n16_p0_workflow', 'transport': 'local_ci' if local else 'authenticated_ssh',
            'sender_receipt': receipt, 'returned_receipt': returned_receipt,
            'candidate_data_verified': passed, 'physical_jetson_transfer_verified': passed and not local,
            'input_folder': None if local else folder, 'installed_source_commit': None if local else source_commit,
            'numeric': numeric, 'full_model_equivalence_verified': False,
            'gpu_build_authorized': False, 'production_activation_allowed': False}
  with (workspace / 'p0-receipt.json').open('x') as stream:
    json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
    stream.write('\n')
  print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
  return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--workspace', required=True, type=Path, help='New owner-only directory on separate x86 Linux')
  source = parser.add_mutually_exclusive_group(required=True)
  source.add_argument('--fetch-official', action='store_true')
  source.add_argument('--patched-onnx', type=Path)
  source.add_argument('--model', type=Path)
  parser.add_argument('--donor', type=Path)
  parser.add_argument('--vendor', type=Path)
  mode = parser.add_mutually_exclusive_group(required=True)
  mode.add_argument('--local-roundtrip', action='store_true', help='CPU CI only; no physical device')
  mode.add_argument('--jetson-ssh', help='Existing trusted jetlink@host route')
  parser.add_argument('--input', help='New input-* folder on Jetson protected DATA')
  parser.add_argument('--confirm-offroad', action='store_true', help='Explicit parked Offroad bench with external AI OFF')
  args = parser.parse_args()
  if platform.system() != 'Linux' or platform.machine().lower() not in ('x86_64', 'amd64'):
    parser.error('Use a separate x86-64 Linux/WSL workstation, never Jetson')
  if (args.model is not None) != (args.donor is not None and args.vendor is not None) or (
      args.model is None and (args.donor is not None or args.vendor is not None)):
    parser.error('--model requires both --donor and --vendor; other sources do not')
  commit = None
  if not args.local_roundtrip:
    if (not args.confirm_offroad or args.input is None or transfer.FOLDER.fullmatch(args.input) is None
        or HOST.fullmatch(args.jetson_ssh) is None):
      parser.error('Remote mode requires trusted jetlink SSH, fresh --input and --confirm-offroad')
    commit = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True, timeout=5).strip()
    if SHA.fullmatch(commit) is None:
      parser.error('Cannot identify checked-out source commit')
  elif args.input is not None or args.confirm_offroad:
    parser.error('Local CI mode does not accept device options')
  workspace = private_workspace(args.workspace)
  sender = prepare(workspace, patched=args.patched_onnx, model=args.model, donor=args.donor,
                   vendor=args.vendor, fetch=args.fetch_official)
  result = workflow(workspace, sender, local=args.local_roundtrip, target=args.jetson_ssh,
                    folder=args.input, source_commit=commit)
  return 0 if result['candidate_data_verified'] else 1


if __name__ == '__main__':
  raise SystemExit(main())
