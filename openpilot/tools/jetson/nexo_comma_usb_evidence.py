"""Offline interpretation of the comma USB sections of an exported transcript."""
import re

from openpilot.tools.jetson.nexo_usb_topology_evidence import summarize_usb_tree

SPEEDS = {'low-speed': 1.5, 'full-speed': 12, 'high-speed': 480,
          'super-speed': 5000, 'super-speed-plus': 10000}


def fields(lines, allowed):
  values = {}
  for line in lines:
    key, sep, value = line.strip().partition('=')
    if sep and key in allowed:
      if key in values:
        raise ValueError('Ambiguous USB field')
      values[key] = value.strip()
  return values


def controller(lines):
  names = [line.strip().rsplit('/', 1)[-1] for line in lines if line.strip().startswith('/sys/class/udc/')]
  if len(names) != 1:
    return None, {}
  return names[0], fields(lines, ('current_speed', 'maximum_speed', 'state'))


def gadget(lines, udc):
  blocks = []
  for line in lines:
    match = re.fullmatch(r'----- /sys/kernel/config/usb_gadget/([A-Za-z0-9_.-]+) -----', line.strip())
    if match:
      blocks.append((match[1], []))
    elif blocks:
      blocks[-1][1].append(line)
  owners = []
  for name, block in blocks:
    values = fields(block, ('UDC', 'bcdUSB', 'max_speed'))
    if udc and values.get('UDC') == udc:
      owners.append((name, values, block))
  if len(owners) != 1:
    return None, {}, None, None
  name, values, block = owners[0]
  links = [line for line in block if ' -> ' in line]
  return name, values, any('/ffs.adb -> ' in line for line in links), any('/ncm.0 -> ' in line for line in links)


def usb_counters(lines):
  # The command exports only usb0; refuse multiple or unexpected interfaces.
  interfaces = [line for line in lines if re.match(r'^\d+: \S+:', line.strip())]
  if len(interfaces) != 1 or not re.match(r'^\d+: usb0:', interfaces[0].strip()):
    return {}
  out = {}
  macs = [line.split()[1] for line in lines if line.strip().startswith('link/ether ') and len(line.split()) >= 2]
  if len(macs) != 1:
    return {}
  out['mac'] = macs[0]
  for i, line in enumerate(lines[:-1]):
    m = re.fullmatch(r'(RX|TX):\s+bytes packets errors dropped(?:\s+.*)?', line.strip())
    if m:
      values = lines[i+1].split()
      if len(values) < 4 or any(not re.fullmatch(r'\d{1,20}', v) for v in values[:4]) or m[1] in out:
        return {}
      out[m[1]] = [int(v) for v in values[:4]]
  return out if 'RX' in out and 'TX' in out else {}


def counter_delta(before, after):
  if not before or not after or before['mac'] != after['mac']:
    return None
  if any(b > a for k in ('RX', 'TX') for b, a in zip(before[k], after[k], strict=True)):
    return None
  return {direction.lower() + '_' + field: after[direction][i] - before[direction][i]
          for direction in ('RX', 'TX') for i, field in enumerate(('bytes', 'packets', 'errors', 'dropped'))}


def summarize_comma_usb(sections):
  get = lambda name: sections.get(name, [])
  udc, c = controller(get('USB CONTROLLER'))
  owner, g, adb, ncm = gadget(get('USB GADGET CONFIGURATION'), udc)
  tree = summarize_usb_tree(get('JETSON USB ROLE AND SPEED'))
  current, maximum = SPEEDS.get(c.get('current_speed')), SPEEDS.get(c.get('maximum_speed'))
  host = tree['ncm_negotiated_mbps']
  setting = SPEEDS.get(g.get('max_speed'))
  return {'scope': 'offline_exported_comma_usb_sections',
          'controller': udc, 'current_mbps': current, 'controller_maximum_mbps': maximum,
          'controller_state': c.get('state'), 'gadget_owner': owner,
          'gadget_bcdusb_reported': g.get('bcdUSB'), 'gadget_maximum_mbps_reported': setting,
          'adb_link_observed': adb, 'ncm_link_observed': ncm,
          'jetson_usb_tree': tree,
          'negotiated_speed_agrees': None if current is None or host is None else current == host,
          'below_controller_maximum': None if current is None or maximum is None else current < maximum,
          'gadget_setting_below_controller_maximum': None if setting is None or maximum is None else setting < maximum,
          'counter_delta': counter_delta(usb_counters(get('USB NETWORK BEFORE')), usb_counters(get('USB NETWORK AFTER'))),
          'same_boot_authenticated': False, 'bcdusb_proves_speed_cap': False,
          'physical_link_cause_confirmed': False, 'superspeed_ncm_verified': False,
          'transport_change_authorized': False, 'production_activation_allowed': False}
