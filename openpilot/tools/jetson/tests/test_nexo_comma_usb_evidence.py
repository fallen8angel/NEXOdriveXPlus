from openpilot.tools.jetson.nexo_host_transcript_audit import summarize

RAW = b"""===== 3. USB CONTROLLER =====
/sys/class/udc/a600000.dwc3
current_speed=high-speed
maximum_speed=super-speed
state=configured
===== 4. USB GADGET CONFIGURATION =====
----- /sys/kernel/config/usb_gadget/g1 -----
UDC=a600000.dwc3
bcdUSB=0x0210
Functions:
ffs.adb ncm.0
Configuration links:
 /sys/kernel/config/usb_gadget/g1/configs/c.1/ffs.adb -> ../../../../usb_gadget/g1/functions/ffs.adb
 /sys/kernel/config/usb_gadget/g1/configs/c.1/ncm.0 -> ../../../../usb_gadget/g1/functions/ncm.0
===== 13. USB NETWORK BEFORE =====
1
11: usb0: state UP
 link/ether a2:81:6e:c8:3f:fe
 RX: bytes packets errors dropped missed mcast
 100 10 0 0 0 0
 TX: bytes packets errors dropped carrier collsns
 200 20 0 11 0 0
===== 17. USB NETWORK AFTER =====
11: usb0: state UP
 link/ether a2:81:6e:c8:3f:fe
 RX: bytes packets errors dropped missed mcast
 200 12 0 0 0 0
 TX: bytes packets errors dropped carrier collsns
 400 24 0 11 0 0
===== 18. JETSON USB ROLE AND SPEED =====
/: Bus 02.Port 1: Dev 1, Class=root_hub, Driver=tegra-xusb/4p, 10000M
/: Bus 01.Port 1: Dev 1, Class=root_hub, Driver=tegra-xusb/4p, 480M
    |__ Port 2: Dev 2, If 0, Class=Hub, Driver=hub/4p, 480M
        |__ Port 2: Dev 5, If 1, Class=CDC Data, Driver=cdc_ncm, 480M
        |__ Port 2: Dev 5, If 0, Class=Communications, Driver=cdc_ncm, 480M
"""


def test_current_comma_transcript():
  r = summarize(RAW)['comma_usb']
  assert r['gadget_owner'] == 'g1'
  assert r['adb_link_observed'] and r['ncm_link_observed']
  assert r['current_mbps'] == 480
  assert r['controller_maximum_mbps'] == 5000
  assert r['negotiated_speed_agrees']
  assert r['gadget_maximum_mbps_reported'] is None
  assert r['counter_delta']['tx_dropped'] == 0
  assert r['counter_delta']['tx_packets'] == 4
  assert not r['bcdusb_proves_speed_cap']
  assert not r['physical_link_cause_confirmed']
  assert not r['transport_change_authorized']


def test_counter_reset_is_unknown():
  r = summarize(RAW.replace(b'400 24 0 11', b'40 2 0 0'))['comma_usb']
  assert r['counter_delta'] is None


def test_explicit_cap_is_reported_not_changed():
  r = summarize(RAW.replace(b'bcdUSB=0x0210', b'bcdUSB=0x0210\nmax_speed=high-speed'))['comma_usb']
  assert r['gadget_setting_below_controller_maximum'] is True
  assert not r['transport_change_authorized']
