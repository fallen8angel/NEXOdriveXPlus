"""Parked, read-only native TensorRT history. Does not open the HUD/AI socket."""
import argparse
import inspect
import json
import os
from pathlib import Path
import re
import shlex

from openpilot.selfdrive.modeld.jetlink.spec import NATIVE_MODEL, sha256_file
from openpilot.tools.jetson.engine_experiments import TRIALS
from openpilot.tools.jetson.manage import build_failure_diagnosis, record
from openpilot.tools.jetson.trt_diagnostics import MODEL_SHA, classify_failure
from openpilot.tools.nexo_usb import probe


def scalar(value):
  if type(value) in (bool, int) and abs(value) < 2**63:
    return value
  if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.+-]{1,60}', value):
    return value
  return None


def summarize_build(details):
  diagnosis = build_failure_diagnosis(details)
  result = {key: scalar(details.get(key)) for key in
            ('state', 'trt_version', 'device', 'fp16', 'optimization_level', 'workspace_bytes', 'available_bytes', 'truncated')}
  result.update({key: diagnosis[key] for key in
                 ('category', 'reported_code_10', 'memory_failure_observed', 'workspace_warning_observed')})
  # The shared classifier sees the whole tail. Avoid attributing an unrelated
  # tactic rejection to this pair solely because both names occur somewhere.
  messages = [str(details.get('error') or '')[:4000]]
  for key in ('warning_error_tail', 'log_tail'):
    rows = details.get(key)
    if isinstance(rows, list):
      messages.extend(str(row.get('message', ''))[:2000] for row in rows[-2200:] if isinstance(row, dict))
  result['pair_rejection_same_line'] = any(
    'could not find any implementation' in line and re.search(r'\bnode_conv2d_1\b', line) and re.search(r'\bnode_gelu_1\b', line)
    for message in messages for line in message.lower().splitlines())
  return result


def history(cache):
  """Read bounded records, never a plan, model, timing cache or raw verbose log."""
  report = dict(builds=[], preparations=[], trials=[], unmatched=0, unreadable=0, limited=False, root_cause_confirmed=False,
                inference_performed=False, driving_approved=False)
  if cache.is_symlink() or not cache.is_dir():
    raise ValueError('cache unavailable')

  def files(parent, pattern, count, directories=False):
    if parent.is_symlink() or not parent.is_dir():
      report['unreadable'] += 1
      return []
    found = []
    with os.scandir(parent) as entries:
      for index, entry in enumerate(entries):
        if index >= 1024:
          report['limited'] = True
          break
        if re.fullmatch(pattern, entry.name):
          if not (entry.is_dir if directories else entry.is_file)(follow_symlinks=False):
            report['unreadable'] += 1
            continue
          found.append((entry.name.startswith(MODEL_SHA[:16] + '.'), entry.stat(follow_symlinks=False).st_mtime_ns, Path(entry.path)))
    if len(found) > count:
      report['limited'] = True
    return [path for _, _, path in sorted(found, reverse=True)[:count]]

  def read(path, limit):
    value = record(path, limit) if not path.is_symlink() and path.is_file() else {}
    if not value:
      report['unreadable'] += 1
    return value

  def same_source(result):
    model = result.get('model_sha256')
    if not isinstance(model, str) or not re.fullmatch('[0-9a-f]{64}', model):
      report['unreadable'] += 1
    elif model != MODEL_SHA:
      report['unmatched'] += 1
    else:
      return True
    return False

  def trial_evidence(row):
    evidence = {key: scalar(row.get(key)) for key in ('state', 'failed_phase', 'measured_runs', 'workspace_bytes', 'trt_version', 'device')}
    for key, fields in (('failure_diagnosis', ('category', 'memory_failure_observed', 'workspace_warning_observed')),
                        ('build_memory', ('host_memavailable_min_bytes',))):
      if isinstance(row.get(key), dict):
        evidence.update({k: scalar(row[key].get(k)) for k in fields if k in row[key]})
    return evidence

  # Prioritize current filenames within the bounded directory sample.
  for path in files(cache / 'engines', r'.+\.build\.json', 8):
    details = read(path, 8 << 20)
    if details.get('state') != 'failed':
      continue
    model = details.get('model')
    sha = model.get('model_sha256') if isinstance(model, dict) else None
    prefix = path.name.startswith(MODEL_SHA[:16] + '.')
    if sha is None and not prefix:
      report['unreadable'] += 1
      continue
    if sha == MODEL_SHA:
      match = 'full_sha' if prefix else 'filename_conflict'
    elif prefix:
      match = 'prefix_only' if sha is None else 'sha_conflict'
    else:
      report['unmatched'] += 1
      continue
    report['builds'].append(dict(match=match, **summarize_build(details)))

  # A protected preparation that failed before publication stays in its own stage.
  for stage in files(cache, r'nexo-engine-[A-Za-z0-9_-]+', 8, directories=True):
    result = read(stage / 'result.json', 1 << 20)
    if not result or not same_source(result):
      continue
    summary = {k: scalar(result.get(k)) for k in ('state', 'phase', 'artifact_origin', 'synthetic_inference')}
    diagnostics = result.get('builder_diagnostics')
    if isinstance(diagnostics, list):
      summary['builds'] = [trial_evidence(row) for row in diagnostics[:4] if isinstance(row, dict)]
    report['preparations'].append(summary)

  # The management snapshot covers the most recent run. A later single
  # experiment can otherwise hide earlier measurements for the same model.
  for index, stage in enumerate(files(cache, r'nexo-experiment-[A-Za-z0-9_-]+', 16, directories=True)):
    result = read(stage / 'result.json', 1 << 20)
    if not result or not same_source(result):
      continue
    rows = result.get('trials')
    if result.get('phase') != 'experiment_matrix' or not isinstance(rows, list):
      report['unreadable'] += 1
      continue
    report.setdefault('experiment_runs', []).append(dict(run=index, trt_version=scalar(result.get('trt_version')),
                                                         device=scalar(result.get('device')), state=scalar(result.get('state')),
                                                         current_trial=scalar(result.get('current_trial'))))
    for row in rows[:len(TRIALS)]:
      if not isinstance(row, dict) or row.get('name') not in TRIALS:
        report['unreadable'] += 1
        continue
      report['trials'].append(dict(run=index, name=row['name'], **trial_evidence(row)))
    if len(rows) > len(TRIALS):
      report['limited'] = True
  return report


def remote_source():
  source = 'import json, os, re\nfrom pathlib import Path\n'
  source += f'MODEL_SHA = {MODEL_SHA!r}\nTRIALS = {TRIALS!r}\n'
  for func in (record, classify_failure, build_failure_diagnosis, scalar, summarize_build, history):
    source += inspect.getsource(func) + '\n'
  return source + """if not Path('/etc/nv_tegra_release').is_file():
  raise RuntimeError('Jetson required')
print(json.dumps(history(Path('/opt/carrot-jetlink/cache')), allow_nan=False))
"""


def collect():
  probe.guard()
  probe.require_usb_route('usb0')
  if sha256_file(NATIVE_MODEL)[0] != MODEL_SHA:
    raise ValueError('unexpected Comma model')
  command = probe.ssh_command(None) + ['python3 -I -B -S -c ' + shlex.quote(remote_source())]
  probe.guard()
  with probe.child(command) as peer:
    report = probe.read_peer(peer, timeout=15)
  probe.guard()
  probe.require_usb_route('usb0')
  if not isinstance(report, dict) or report.keys() - {'builds', 'trials', 'preparations', 'experiment_runs', 'limited', 'unreadable',
                                                     'unmatched', 'root_cause_confirmed', 'inference_performed', 'driving_approved'}:
    raise ValueError('unexpected report')
  if any(not isinstance(report.get(k), list) for k in ('builds', 'trials', 'preparations')) or any(
      report.get(k) is not False for k in ('root_cause_confirmed', 'inference_performed', 'driving_approved')):
    raise ValueError('invalid history')
  return dict(status='collected', expected_model_sha256=MODEL_SHA, **report)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--parked-no-research', required=True, action='store_true')
  parser.parse_args()
  try:
    report = collect()
  except (Exception, KeyboardInterrupt) as exc:
    print(json.dumps(dict(status='aborted', error=f'{type(exc).__name__}: {exc}', driving_approved=False)))
    return 1
  print(json.dumps(report, indent=2, allow_nan=False))
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
