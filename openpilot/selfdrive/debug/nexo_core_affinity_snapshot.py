"""Read-only review evidence for CPU placement; never changes scheduling."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

MAX_PIDS = 32
MAX_THREADS = 256
CPU_LIST = re.compile(r"[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*")


def read_status(path):
  fields = dict(line.split(":", 1) for line in path.read_text().splitlines() if ":" in line)
  allowed = fields.get("Cpus_allowed_list", "").strip()
  if not CPU_LIST.fullmatch(allowed):
    raise ValueError("missing or invalid CPU affinity")
  return {"name": fields.get("Name", "").strip(), "allowed_cpus": allowed}


def read_schedstat(path):
  fields = path.read_text().split()
  if len(fields) != 3 or any(not field.isdecimal() for field in fields):
    raise ValueError("invalid schedstat")
  runtime, wait, slices = map(int, fields)
  return {"runtime_ns": runtime, "runqueue_wait_ns": wait, "timeslices": slices}


def snapshot(pids, proc=Path("/proc")):
  pids = list(dict.fromkeys(pids))
  if not 1 <= len(pids) <= MAX_PIDS or any(type(pid) is not int or pid <= 0 for pid in pids):
    raise ValueError("provide 1 to 32 positive process IDs")
  processes = []
  for pid in pids:
    row = {"pid": pid, "threads": [], "complete": False}
    processes.append(row)
    try:
      task_dir = proc / str(pid) / "task"
      tasks = sorted((p for p in task_dir.iterdir() if p.name.isdecimal()), key=lambda p: int(p.name))
    except OSError:
      row["reason"] = "task_list_unavailable"
      continue
    row["complete"] = bool(tasks) and len(tasks) <= MAX_THREADS
    if not row["complete"]:
      row["reason"] = "empty_or_truncated_task_list"
    for task in tasks[:MAX_THREADS]:
      thread = {"tid": int(task.name)}
      row["threads"].append(thread)
      try:
        thread.update(read_status(task / "status"))
      except (OSError, ValueError):
        thread["status_error"] = "unavailable_or_invalid"
        row["complete"] = False
      try:
        thread.update(read_schedstat(task / "schedstat"))
      except (OSError, ValueError):
        thread["schedstat_error"] = "unavailable_or_invalid"
        row["complete"] = False
  return {"read_only": True, "point_in_time_only": True,
          "hardware_acceptance": False, "processes": processes}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("pid", nargs="+", type=int)
  args = parser.parse_args()
  try:
    report = snapshot(args.pid)
  except ValueError as exc:
    parser.error(str(exc))
  print(json.dumps(report, indent=2))


if __name__ == "__main__":
  main()
