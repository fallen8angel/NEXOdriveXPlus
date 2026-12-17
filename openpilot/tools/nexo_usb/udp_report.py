"""Reconcile one saved UDP probe report without device access or test traffic."""
import argparse
import json
from pathlib import Path
import re

from openpilot.tools.jetson.bench_pressure import reject_constant
from openpilot.tools.nexo_usb.probe import udp_metrics, validate_udp


def analyze(text):
  # Accept one probe JSON block with optional shell prompts and fetch output.
  starts = list(re.finditer(r'(?m)^\{\s*"status"\s*:', text))
  if len(starts) != 1:
    raise ValueError('expected a single UDP probe report')
  source, _ = json.JSONDecoder(parse_constant=reject_constant).raw_decode(text, starts[0].start())
  rows = list(source['trials'])
  if 'partial_trial' in source:
    rows.append(source['partial_trial'])
  if len(rows) != 1 or rows[0]['case'] != 'udp30':
    raise ValueError('expected one UDP trial')
  row = rows[0]
  if row['iperf_exit_code'] != 0 or json.loads(row['iperf_raw_stdout'], parse_constant=reject_constant) != row['iperf_json']:
    raise ValueError('failed iperf or inconsistent saved evidence')
  metrics = udp_metrics(row['iperf_json'])
  try:
    validate_udp(metrics)
    consistent = True
  except RuntimeError:
    consistent = False
  # Never export the iperf cookie, device identity or raw terminal output.
  return dict(source_status=source['status'], counter_check_passed=consistent, root_cause_confirmed=False, metrics=metrics)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('log', type=Path)
  args = parser.parse_args()
  try:
    report = analyze(args.log.read_text())
  except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
    parser.error(f'unusable UDP report ({type(exc).__name__})')
  print(json.dumps(report, indent=2, allow_nan=False))
  return int(report['source_status'] != 'complete' or not report['counter_check_passed'])


if __name__ == '__main__':
  raise SystemExit(main())
