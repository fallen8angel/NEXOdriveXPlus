# Light2 donor and operator memory evidence — follow-up

## Upstream-first decision (2026-12-08)

Rechecked the GitHub release asset lists (first ten releases per repository) of [Carrot openpilot](https://github.com/ajouatom/openpilot/releases) and [carrot-jetson](https://github.com/ajouatom/carrot-jetson/releases). No explicit Light2 TensorRT plan or timing cache was listed in those assets. This is not an exhaustive search of external images or NAS archives. The Light2 manifest lookup at current carrot-wip 40d6e529a8c6352b6ecbf15689f7b13499c74ae0 returned 404; no claim about deletion or new artifact content. The earlier pinned signed-runtime audit and stationary bench evidence remain the reviewed basis. No donor artifact or independent producer digest was obtained.

Reuse existing guarded inventory, build-environment audit, signed runtime bundle audit and reviewed-plan metadata audit before any replay. Do not add another engine importer, accept a neighboring self-declared hash, substitute the different N16 plan or bypass existing exact runtime identity checks. The local seeded builder already rejects empty or incompatible timing seeds. A future authenticated donor cache needs separately reviewed provenance and runtime compatibility before private use. Observed CUDA Python binding 12.9 and reported driver 12.6 are comparison fields, not proof of failure or a reason to replace packages. No new build or split experiment is authorized by this diagnostic change.

## Device evidence and manual read-only capture

The prior unprivileged memory audit returned null for protected debugfs data. Existing approved sudo reads showed that seven pagepool counter files exist, while three optional debug counters were not listed. A 4096-byte page size, configured 243835 pages, available pages 35, pending zero pages 0, and Xorg client total 19800 KiB were observed at idle. The configured size is not allocated memory and this post-reboot observation cannot explain the previous build's residual RAM. Do not alter debugfs access, add sudoers entries, change page pool size, clear pools or create a new CUDA context.

Run only on a disconnected bench in the trusted installed runtime. The operator separately invokes the already approved read-only cat commands; the Python program remains unprivileged. If any read is denied or absent it stays unknown. Do not change permissions to make it work.

```sh
cd /opt/carrot-jetlink/current || exit 1
{
  printf 'boot_before=%s\n' "$(cat /proc/sys/kernel/random/boot_id)"
  printf 'page_size=%s\n' "$(getconf PAGESIZE)"
  for key in page_pool_available_pages page_pool_pages_to_zero \
    page_pool_available_big_pages page_pool_big_page_size \
    total_big_page_allocs total_page_allocs page_pool_allocs page_pool_fills \
    page_pool_hits page_pool_misses; do
    value=$(sudo -n cat "/sys/kernel/debug/nvmap/pagepool/$key" 2>/dev/null) || value=unavailable
    printf '%s=%s\n' "$key" "$value"
  done
  value=$(sudo -n cat /sys/kernel/debug/nvmap/iovmm/clients 2>/dev/null |
    awk '$1 == "total" && NF == 2 && $2 ~ /^[0-9]+K$/ {n++; v=$2} END {if (n == 1) {sub(/K$/, "", v); print v} else print "unavailable"}')
  printf 'client_total_kib=%s\n' "$value"
  printf 'boot_after=%s\n' "$(cat /proc/sys/kernel/random/boot_id)"
} | /opt/carrot-jetlink/venv/bin/python -m openpilot.tools.jetson.nexo_nvmap_operator_audit
```

The bounded input parser rejects duplicate, unknown, malformed and cross-boot evidence. It preserves raw large-page counters and does not add them to the base-page count. The observed counters and local snapshot are not simultaneous or authenticated. Compare separately recorded same-boot samples only when a separately approved experiment exists; do not automatically retry cold512 to collect evidence. Actual occupancy and causality remain unverified. Existing safety guards, network, HUD, model activation, release selection and vehicle control are untouched.
