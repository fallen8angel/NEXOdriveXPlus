import pytest

from openpilot.tools.jetson.nexo_host_transcript_audit import MAX_BYTES, summarize


def test_shutdown_proximity_is_not_causality():
  report = summarize(b"""===== 1. CRASH CONSOLE =====
[ 254.606999] nvgpu: [ERR] PMU wait timeout expired.
[ 254.607002] nvgpu: [ERR] PMU wait timeout expired.
[ 254.607357] nvgpu: [ERR] Pending TOP[0]: 0x4
[ 254.608633] reboot: Restarting system
===== 4. MEMORY ALLOCATION EVENTS =====
oom_kill 0
compact_fail 0
pgmajfault 1256
===== 5. MEMORY PRESSURE SUPPORT =====
# CONFIG_PSI is not set
===== 8. ACTIVE JETLINK CONNECTION =====
ESTAB 0 0 192.0.2.1:5599 192.0.2.2:43210
""")
  c = report['prior_console']
  assert c['event_counts']['pmu'] == 2
  assert c['event_counts']['interrupt'] == 1
  assert c['last_pmu_before_restart_seconds'] == pytest.approx(0.001631)
  assert c['near_restart_observed'] is True
  assert c['reboot_cause_confirmed'] is False
  assert report['vmstat_cumulative']['oom_kill'] == 0
  assert report['vmstat_cumulative']['allocstall_normal'] is None
  assert report['psi_kernel_config'] == 'disabled'
  assert report['jetlink_established_observed'] is True
  for key in ('same_boot_as_console_verified', 'live_inference_verified',
              'root_cause_confirmed', 'gpu_build_authorized',
              'automatic_retry_allowed', 'production_activation_allowed'):
    assert report[key] is False


def test_missing_and_measured_zero_are_distinct():
  r = summarize(b"""===== 2. NVMAP PAGEPOOL =====
-r--r--r-- 1 root root 0 page_pool_available_pages
/sys/kernel/debug/nvmap/pagepool/page_pool_available_big_pages:0
===== 8. ACTIVE JETLINK CONNECTION =====
""")
  assert r['nvmap_pool_raw']['page_pool_available_pages'] is None
  assert r['nvmap_pool_raw']['page_pool_available_big_pages'] == 0
  assert r['prior_console']['event_counts'] is None
  assert r['jetlink_established_observed'] is None
  assert r['psi_kernel_config'] == 'unknown'


def test_nonmonotonic_console_does_not_establish_proximity():
  r = summarize(b"""===== 1. CRASH CONSOLE =====
[ 20.0] nvgpu: PMU wait timeout expired.
[ 1.0] reboot: Restarting system
""")
  assert r['prior_console']['monotonic_order_observed'] is False
  assert r['prior_console']['near_restart_observed'] is None


def test_nonadjacent_pmu_is_not_shutdown_proximity():
  r = summarize(b"""===== 1. CRASH CONSOLE =====
[ 2.0] nvgpu: PMU wait timeout expired.
[ 20.0] reboot: Restarting system
""")
  assert r['prior_console']['near_restart_observed'] is False


@pytest.mark.parametrize('raw', [
  b'x' * (MAX_BYTES + 1), b'not a transcript',
  b'===== 4. MEMORY ALLOCATION EVENTS =====\noom_kill 0\noom_kill 1\n',
  b'===== 1. CRASH CONSOLE =====\n===== 1. CRASH CONSOLE =====\n',
  b'\xff',
])
def test_bad_input_rejected(raw):
  with pytest.raises((ValueError, UnicodeError)):
    summarize(raw)


def test_update_transcript_aliases_and_usb_tree():
  r = summarize(b"""===== 8. MEMORY ALLOCATION =====
oom_kill 0
===== 14. JETLINK CONNECTION =====
ESTAB 0 0 192.0.2.1:5599 192.0.2.2:43210
===== 15. USB SPEED =====
/:  Bus 02.Port 1: Dev 1, Class=root_hub, Driver=tegra-xusb/4p, 10000M
    |__ Port 1: Dev 2, If 0, Class=Hub, Driver=hub/4p, 10000M
/:  Bus 01.Port 1: Dev 1, Class=root_hub, Driver=tegra-xusb/4p, 480M
    |__ Port 2: Dev 2, If 0, Class=Hub, Driver=hub/4p, 480M
        |__ Port 1: Dev 4, If 0, Class=Vendor Specific Class, Driver=usbfs, 480M
        |__ Port 2: Dev 5, If 1, Class=CDC Data, Driver=cdc_ncm, 480M
        |__ Port 2: Dev 5, If 0, Class=Communications, Driver=cdc_ncm, 480M
===== 20. NVMAP PAGEPOOL =====
page_pool_available_big_pages: 32
page_pool_available_pages: 35
""")
  assert r['vmstat_cumulative']['oom_kill'] == 0
  assert r['jetlink_established_observed'] is True
  assert r['nvmap_pool_raw']['page_pool_available_pages'] == 35
  u = r['usb_topology']
  assert u['ncm_devices_observed'] == 1
  assert u['ncm_negotiated_mbps'] == 480
  assert u['ncm_path_speeds_mbps'] == [480, 480, 480]
  assert u['super_speed_root_observed'] is True
  assert u['device_identity_verified'] is False
  assert u['cable_limit_proven'] is False
  assert u['transport_change_authorized'] is False


def test_multiple_ncm_devices_not_selected():
  r = summarize(b"""===== 15. USB SPEED =====
/:  Bus 01.Port 1: Dev 1, Class=root_hub, Driver=xhci/4p, 5000M
    |__ Port 1: Dev 2, If 0, Class=Communications, Driver=cdc_ncm, 5000M
    |__ Port 2: Dev 3, If 0, Class=Communications, Driver=cdc_ncm, 480M
""")['usb_topology']
  assert r['state'] == 'ambiguous_ncm'
  assert r['ncm_negotiated_mbps'] is None


def test_malformed_usb_tree_not_interpreted_as_measurement():
  r = summarize(b"""===== 15. USB SPEED =====
/:  Bus 01.Port 1: Dev 1, Class=root_hub, Driver=xhci/4p, 5000M
        |__ Port 1: Dev 2, If 0, Class=Communications, Driver=cdc_ncm, 5000M
""")['usb_topology']
  assert r['state'] == 'unrecognized_tree'
  assert r['ncm_negotiated_mbps'] is None


def test_console_alias_and_missing_usb():
  r = summarize(b"""===== 1. PREVIOUS SHUTDOWN GPU EVIDENCE =====
[ 212.605000] nvgpu: PMU wait timeout expired.
[ 212.606631] reboot: Restarting system
""")
  assert r['prior_console']['last_pmu_before_restart_seconds'] == pytest.approx(0.001631)
  assert r['usb_topology']['state'] == 'unavailable'
  assert r['usb_topology']['ncm_negotiated_mbps'] is None


def test_conflicting_aliases_rejected():
  with pytest.raises(ValueError):
    summarize(b"""===== 1. CRASH CONSOLE =====
===== 2. PREVIOUS SHUTDOWN GPU EVIDENCE =====
""")
