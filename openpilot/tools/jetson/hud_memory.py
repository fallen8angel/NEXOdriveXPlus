"""Read-only Jetson memory observations shared with the isolated FE worker."""
import os
import re
from pathlib import Path
import time


def service_memory(base=Path('/sys/fs/cgroup')):
  """Only fixed systemd groups. Unknown fields are omitted. Never sum overlapping counters."""
  result = {}
  unified = (base/'cgroup.controllers').is_file()
  parent = (base if unified else base/'memory')/'system.slice'
  for unit in ('carrot-jetlink', 'carrot-jetlink-hud', 'carrot-jetlink-boot-display', 'carrot-jetlink-xorg',
               'nexo-jetlink-server', 'nexo-jetson-hud', 'nexo-jetson-host'):
    try:
      with (parent/(unit+'.service')/'memory.stat').open('rb') as src:
        data = src.read(16385)
      if len(data) > 16384:
        continue
      fields = (b'anon', b'file', b'shmem') if unified else (b'total_rss', b'total_cache', b'total_shmem')
      values = {}
      for line in data.splitlines():
        key, _, value = line.partition(b' ')
        if key in fields and value.isdigit() and len(value) <= 15:
          values[key.decode()] = int(value) >> 10
      if values:
        result[unit] = values
    except OSError:
      continue
  return result


def service_counters(base=Path('/sys/fs/cgroup')):
  """A service survives its renderer PID and includes the software encoder."""
  groups = service_memory(base)
  fields = {}
  for name, suffix in (('hud', '-hud'), ('boot', '-boot-display'), ('xorg', '-xorg'), ('link', '')):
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
  found = {}
  try:
    members = hud_members(base)
    for pid in members:
      path = proc/pid.decode('ascii')
      birth = start_ticks(path)
      role = hud_role(path)
      if role not in ('renderer', 'encoder'):
        continue
      if role in found or not birth:
        return {}
      with (path/'status').open('rb') as stream:
        raw = stream.read(16385)
      if len(raw) > 16384 or start_ticks(path) != birth:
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
    if found and hud_members(base) == members:
      return {f'hud_{role}_{key}': value for role, fields in found.items() for key, value in fields.items()}
  except OSError:
    pass
  return {}


def boot_crossing(rows, now):
  # Use only this boot's consecutive, fresh memory samples. Do not interpolate
  # the missing beginning of a rolling history or grant build admission.
  if not isinstance(rows, list) or not 2 <= len(rows) <= 48:
    return None
  last = result = None
  for row in rows:
    if not isinstance(row, dict):
      return None
    t, kb = row.get('jetson_mono_s'), row.get('memavailable_kb')
    if type(t) not in (int, float) or not 0 <= t <= now or (last and t <= last[0]):
      return None
    if type(kb) is not int or not 0 < kb <= 16 << 20:
      kb = None
    if (last and last[1] and kb and t <= 90 and t - last[0] <= 10
        and last[1] >= 6656*1024 > kb and result is None):
      result = [last[0], t, last[1], kb]
    last = t, kb
  return result if now - last[0] < 20 else None
