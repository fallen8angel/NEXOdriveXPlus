"""Read-only Jetson memory observations shared with the isolated FE worker."""
from itertools import pairwise
import os
import re
from pathlib import Path
import time


_HUD_GROUPS = (('link', ''), ('hud', '-hud'), ('boot', '-boot-display'), ('xorg', '-xorg'))
_CURRENT_UNITS = tuple('carrot-jetlink' + suffix for _, suffix in _HUD_GROUPS)
_ALL_UNITS = _CURRENT_UNITS + ('nexo-jetlink-server', 'nexo-jetson-hud', 'nexo-jetson-host')


def service_memory(base=Path('/sys/fs/cgroup'), *, current_only=False):
  """Only fixed systemd groups. Unknown fields are omitted. Never sum overlapping counters."""
  result = {}
  unified = (base/'cgroup.controllers').is_file()
  parent = (base if unified else base/'memory')/'system.slice'
  for unit in _CURRENT_UNITS if current_only else _ALL_UNITS:
    try:
      with (parent/(unit+'.service')/'memory.stat').open('rb') as src:
        data = src.read(16385)
      if len(data) > 16384:
        continue
      fields = (b'anon', b'file', b'shmem') if unified else (b'total_rss', b'total_cache', b'total_shmem')
      values, seen = {}, set()
      for line in data.splitlines():
        key, _, value = line.partition(b' ')
        if key not in fields:
          continue
        # A repeated field is ambiguous even if only one value parses.
        # Keep independent charges from the same boot observation.
        name = key.decode()
        if name in seen:
          values.pop(name, None)
          continue
        seen.add(name)
        if value.isdigit() and len(value) <= 15:
          values[name] = int(value) >> 10
      if values:
        result[unit] = values
    except OSError:
      continue
  return result


def service_counters(base=Path('/sys/fs/cgroup')):
  """A service survives its renderer PID and includes the software encoder."""
  # The 25 ms boot sample reports only these four units. Leave legacy
  # cgroup lookups to the explicit resource snapshot.
  groups = service_memory(base, current_only=True)
  fields = {}
  for name, suffix in _HUD_GROUPS:
    row = groups.get('carrot-jetlink' + suffix, {})
    for key in ('anon', 'total_rss'):
      if key in row and 0 <= row[key] <= 16 << 20:
        fields[name + '_' + key + '_kb'] = row[key]
  return fields


def hud_members(base):
  parent = base if (base/'cgroup.controllers').is_file() else base/'memory'
  group = parent/'system.slice/carrot-jetlink-hud.service/cgroup.procs'
  with group.open('rb') as source:
    raw = source.read(257)
  pids = raw.split()
  if len(raw) > 256 or len(pids) > 12 or any(not re.fullmatch(rb'[1-9][0-9]{0,8}', pid) for pid in pids):
    return ()
  return tuple(sorted(set(pids)))


def hud_role(path):
  with (path/'cmdline').open('rb') as source:
    args = source.read(4097)
  if not args or len(args) > 4096:
    return None
  argv = args.split(b'\0')
  if argv[0].rsplit(b'/', 1)[-1] == b'ffmpeg':
    return 'encoder'
  elif argv[:2] == [b'/opt/carrot-jetlink/venv/bin/python', b'/opt/carrot-jetlink/current/tools/jetlink/hud.py']:
    return 'supervisor'
  elif argv[1:3] == [b'-m', b'openpilot.tools.jetson.hud']:
    return 'renderer' if b'--renderer-child' in argv else 'supervisor'
  else:
    return None


def start_ticks(directory):
  # Carrot host_performance.processes uses field 22; comm can contain ')' or spaces.
  try:
    with (directory/'stat').open('rb') as src:
      data = src.read(4097)
    if len(data) <= 4096 and data.startswith(directory.name.encode() + b' ('):
      tick = data.rsplit(b') ', 1)[1].split()[19]
      if tick.isdigit() and len(tick) <= 16:
        return int(tick)
  except (IndexError, OSError):
    pass
  return None


def start_bounds(ticks):
  # proc starttime uses BOOTTIME, while RAM samples use MONOTONIC. Bound
  # all possible earlier suspend time; omit an ambiguous or slow clock read.
  try:
    hz = os.sysconf('SC_CLK_TCK')
    before = time.monotonic()
    boot = time.clock_gettime(time.CLOCK_BOOTTIME)
    after = time.monotonic()
    if (type(ticks) is int and ticks > 0 and 0 < hz <= 100000
        and before <= boot <= before + .05 and before <= after <= before + .05 and ticks/hz <= boot):
      return [max(0., ticks/hz - (boot-before)), min(after, (ticks+1)/hz)]
  except (AttributeError, OSError, ValueError):
    pass
  return None


def boot_processes(base=Path('/sys/fs/cgroup'), proc=Path('/proc')):
  """Fixed HUD cgroup only. Read status, never smaps, in the boot sampler."""
  found, identities = {}, []
  try:
    members = hud_members(base)
    for pid in members:
      path = proc/pid.decode('ascii')
      birth = start_ticks(path)
      role = hud_role(path)
      # A forked helper can exec FFmpeg without changing PID or start tick.
      identities.append((path, role, birth))
      if role not in ('renderer', 'encoder'):
        continue
      if role in found or not birth:
        return {}
      with (path/'status').open('rb') as stream:
        raw = stream.read(16385)
      if len(raw) > 16384 or hud_role(path) != role or start_ticks(path) != birth:
        return {}
      fields = dict(pid=int(pid), ticks=birth)
      for line in raw.splitlines():
        name, _, value = line.partition(b':')
        if name in (b'RssAnon', b'RssFile'):
          key = 'anon_kb' if name == b'RssAnon' else 'file_kb'
          words = value.split()
          if (key in fields or len(words) != 2 or words[1] != b'kB' or not words[0].isdigit()
              or len(words[0]) > 8 or int(words[0]) > 16 << 20):
            return {}
          fields[key] = int(words[0])
      found[role] = fields
    # Bracket all process reads, not just each individual RSS. A second
    # child can start while the first execs FFmpeg under the same PID.
    if any(hud_role(path) != role or start_ticks(path) != birth for path, role, birth in identities):
      return {}
    if found and hud_members(base) == members:
      return {f'hud_{role}_{key}': value for role, fields in found.items() for key, value in fields.items()}
  except OSError:
    pass
  return {}


def boot_crossing(rows, now, *, pair=None):
  """Use a fresh timeline to bound a retained boot pair, never to extend its streak."""
  if not isinstance(rows, list) or not 1 <= len(rows) <= 48:
    return None
  end = None
  for row in rows:
    t = row.get('jetson_mono_s') if isinstance(row, dict) else None
    if type(t) not in (int, float) or not 0 <= t <= now or (end is not None and t <= end):
      return None
    end = t
  if now - end >= 20:
    return None
  # The optional first crossing survives rotation of the 48 general samples.
  # Its two passive measurements have their own, tighter continuity limit.
  if pair is not None:
    if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(r, dict) for r in pair):
      return None
    rows = pair
  # Match fe_check.history_summary for the 5 s monitor. A failed legacy
  # poll can leave a 10 s gap without an explicit missing row.
  for a, b in pairwise(rows):
    start, stop = a.get('jetson_mono_s'), b.get('jetson_mono_s')
    before, after = a.get('memavailable_kb'), b.get('memavailable_kb')
    if (type(start) in (int, float) and type(stop) in (int, float) and 0 <= start < stop <= min(90, end)
        and stop-start <= (.75 if pair is not None else 7.5)
        and type(before) is int and type(after) is int and 0 < after < 6656*1024 <= before <= 16 << 20):
      return [start, stop, before, after]
  return None
