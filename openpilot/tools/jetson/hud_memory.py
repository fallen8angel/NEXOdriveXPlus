"""Read-only Jetson memory observations shared with the isolated FE worker."""
import os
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
