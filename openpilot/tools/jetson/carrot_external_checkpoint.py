"""Bounded CPU research receipt reuse. No saved engines, tensors or safety authorization."""
import hashlib
import json
import re

from openpilot.tools.jetson.nexo_n16_diagnostics import read_report, save_json
from openpilot.tools.jetson.nexo_n16_partition_cpu_parity import digest

LIMIT = 512 << 10
NAME = 'nexo-carrot-light-speed-2-split-three-checkpoint.json'


def canonical(value):
  return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def dependencies(role):
  common = ('ports.json', 'split-inferred.onnx', *(f'ref-{i}.npz' for i in range(3)),
            *(f'diag-input-{i}.npz' for i in range(3)))
  pair = ('refine-427-contract.json', 'refine-427-left.onnx', 'refine-427-right.onnx')
  probes = ('refine-427-anchor.npz', 'refine-base-340-whole.npz', 'refine-base-427-right.npz',
            'split_refine_anchor_427.json')
  middle = ('three-1.onnx', 'split_three_contract.json', 'split_three_anchor.json', 'three-anchor-0.npz')
  if role == 'split_refine_replay_427':
    return common + pair
  if re.fullmatch(r'split_refine_probe_427_[0-9]+', role) or role == 'split_focus_add437':
    return common + pair + probes
  if role == 'split_three_replay':
    return common + tuple(f'three-{i}.onnx' for i in range(3)) + ('split_three_contract.json', 'split_three_anchor.json',
             *(f'three-anchor-{i}.npz' for i in range(3)))
  if re.fullmatch(r'split_focus_middle_[0-9]+', role):
    return common + middle
  if role == 'split_refine_promote_replay_427':
    return common + pair + ('refine-promote-427.onnx',)
  return ()


class Checkpoint:
  def __init__(self, cache, release, stage, identity):
    self.stage, self.path = stage, cache / NAME
    self.identity = None
    self.entries = {}
    self.file_hashes = {}
    self.reused = []
    self.completed = []
    self.enabled = False
    self.identity_status = 'unavailable'
    self.loaded_roles = 0
    self.misses = {}
    try:
      commit = (release / 'SOURCE_COMMIT').read_text().strip()
      if not re.fullmatch('[0-9a-f]{40}', commit) or cache.is_symlink() or self.path.is_symlink():
        return
      self.identity = {**identity, 'source_commit': commit, 'format': 1}
      old = read_report(self.path, limit=LIMIT)
      if old.get('identity') == self.identity and isinstance(old.get('entries'), dict):
        self.entries = {k: v for k, v in old['entries'].items() if dependencies(k) and isinstance(v, dict)}
        self.identity_status = 'same_identity'
        self.loaded_roles = len(self.entries)
      else:
        self.identity_status = 'identity_mismatch' if old else 'no_previous_receipt'
      self.enabled = True
    except (OSError, ValueError):
      pass

  def key(self, role):
    if not self.enabled or not dependencies(role):
      return None
    runtime = read_report(self.stage / 'cpu_reference.json').get('cpu_runtime_identity')
    if not isinstance(runtime, dict) or not runtime.get('ort_binary_sha256'):
      return None
    values = {}
    try:
      for name in dependencies(role):
        path = self.stage / name
        if path.is_symlink() or not path.is_file():
          return None
        st = path.stat()
        identity = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        old = self.file_hashes.get(name)
        if old is None or old[0] != identity:
          if name.endswith('.json') and name.startswith('split_'):
            row = read_report(path)
            if not row:
              return None
            # Worker RSS is an observation, not dependency identity.
            sha = canonical({k: v for k, v in row.items() if k != 'process_peak_rss_bytes'})
          else:
            sha = digest(path)
          after = path.stat()
          if identity != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            return None
          self.file_hashes[name] = (identity, sha)
        values[name] = self.file_hashes[name][1]
      return canonical({'identity': self.identity, 'runtime': runtime, 'role': role, 'files': values})
    except (OSError, ValueError):
      return None

  @staticmethod
  def reusable(role, result):
    if (not isinstance(result, dict) or result.get('gpu_build_authorized') is not False
        or result.get('production_activation_allowed') is True or result.get('gpu_inference_verified') is True):
      return False
    if role == 'split_three_replay':
      return result.get('anchor_exact') is True and bool(result.get('same_input')) and bool(result.get('recurrent'))
    if role.startswith('split_focus_') or role.startswith('split_refine_probe_'):
      return result.get('state') == 'measured' and result.get('controls_exact') is True
    return result.get('state') == 'measured' and bool(result.get('same_input')) and bool(result.get('recurrent'))

  def get(self, role):
    key = self.key(role)
    entry = self.entries.get(role, {})
    result = entry.get('result')
    if not key or entry.get('key') != key or not isinstance(result, dict):
      if dependencies(role):
        self.misses[role] = ('dependency_key_unavailable' if not key else
                             'no_matching_receipt' if not entry else 'dependency_or_runtime_changed')
      return None
    try:
      if entry.get('sha256') != canonical(result) or not self.reusable(role, result):
        self.misses[role] = 'receipt_integrity_or_reuse_policy'
        return None
    except (TypeError, ValueError):
      self.misses[role] = 'receipt_integrity_or_reuse_policy'
      return None
    self.reused.append(role)
    return result

  def put(self, role, result):
    key = self.key(role)
    if not key or not self.reusable(role, result):
      return
    try:
      entry = {'key': key, 'result': result, 'sha256': canonical(result)}
      self.entries[role] = entry
      value = {'identity': self.identity, 'entries': self.entries, 'research_only': True,
               'production_activation_allowed': False}
      if len(json.dumps(value, ensure_ascii=False, indent=2).encode()) > LIMIT:
        self.entries.pop(role, None)
        return
      save_json(self.path, value)
      self.completed.append(role)
    except (OSError, ValueError, TypeError):
      self.entries.pop(role, None)

  def summary(self):
    return {'enabled': self.enabled, 'identity_status': self.identity_status, 'loaded_roles': self.loaded_roles,
            'reuse_misses': dict(self.misses), 'reused_roles': list(self.reused), 'new_saved_roles': list(self.completed),
            'dependency_artifacts_regenerated': True, 'requires_fresh_parent_safety_checks': True,
            'gpu_build_authorized': False, 'production_activation_allowed': False}
