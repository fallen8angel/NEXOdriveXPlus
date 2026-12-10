"""Offline lsusb -t evidence; does not inspect or change live USB hardware."""
import re

ROOT = re.compile(r'^/:\s+Bus\s+(\d{1,3})\.Port\s+\d+:\s+Dev\s+\d+,\s+Class=root_hub,.*,\s+(\d{1,5})M\s*$')
CHILD = re.compile(r'^( +)\|__ Port\s+(\d{1,3}):\s+Dev\s+(\d{1,3}),\s+If\s+(\d{1,3}),\s+Class=([^,]+),\s+Driver=([^,]*),\s+(\d{1,5})M\s*$')


def summarize_usb_tree(lines):
  result = {'scope': 'operator_exported_usb_tree', 'state': 'unavailable',
            'root_bus_speeds_mbps': [], 'ncm_devices_observed': None,
            'ncm_negotiated_mbps': None, 'ncm_path_speeds_mbps': None,
            'upstream_bulk_reference_mbps': 5000,
            'super_speed_root_observed': None,
            'device_identity_verified': False, 'cable_limit_proven': False,
            'role_negotiation_cause_proven': False, 'throughput_measured': False,
            'transport_change_authorized': False}
  if not lines:
    return result
  roots = {}
  devices = {}
  ncm = set()
  stack = []
  bus = None
  for line in lines:
    if not line.strip():
      continue
    root = ROOT.fullmatch(line)
    if root:
      bus, speed = map(int, root.groups())
      if bus in roots or speed <= 0:
        return {**result, 'state': 'ambiguous'}
      roots[bus] = speed
      stack = []
      continue
    row = CHILD.fullmatch(line)
    if not row:
      # Ignore trailing shell text, but never silently accept an unknown tree row.
      if '|__' in line or line.startswith('/:'):
        return {**result, 'state': 'unrecognized_tree'}
      continue
    indent, port, dev, _iface, cls, driver, speed = row.groups()
    depth, port, dev, speed = len(indent), int(port), int(dev), int(speed)
    if bus is None or depth < 4 or depth % 4 or speed <= 0:
      return {**result, 'state': 'unrecognized_tree'}
    depth //= 4
    if depth > len(stack) + 1:
      return {**result, 'state': 'unrecognized_tree'}
    stack = stack[:depth - 1]
    if any(node[2] != 'Hub' for node in stack):
      return {**result, 'state': 'ambiguous'}
    parents = tuple(node[0] for node in stack)
    path_speeds = (roots[bus], *(node[1] for node in stack), speed)
    key = (bus, dev)
    signature = (parents, port, path_speeds)
    if key in devices and devices[key] != signature:
      return {**result, 'state': 'ambiguous'}
    devices[key] = signature
    stack.append((port, speed, cls))
    if driver.strip() == 'cdc_ncm':
      ncm.add(key)
  if not roots:
    return result
  result.update(state='observed', root_bus_speeds_mbps=sorted(roots.values()),
                super_speed_root_observed=any(v >= 5000 for v in roots.values()),
                ncm_devices_observed=len(ncm))
  if len(ncm) != 1:
    result['state'] = 'ambiguous_ncm' if ncm else 'no_ncm_row_observed'
    return result
  path = devices[next(iter(ncm))][2]
  result.update(ncm_negotiated_mbps=path[-1], ncm_path_speeds_mbps=list(path))
  return result
