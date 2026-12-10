"""Offline checks: preserve reviewed Light2 source and diagnose CPU placement."""
import hashlib
import json
from pathlib import Path

import pytest

from openpilot.selfdrive.debug.nexo_core_affinity_snapshot import snapshot

JETSON = Path(__file__).resolve().parents[1]
SOURCES = JETSON / "research_sources/light2"
MODEL_SHA = "909a140019050a9d7f00db22dd4f4085928d2af9474a82244672ddab964f95a8"
# Reviewed against carrot-wip 9518ffdc5dff6e0a2c98123a93fffa33ec5b274d.
BLOBS = {
  "jetlink/__init__.py": "0290b141c4dfcd0ed198ceed1df843447e29f32d",
  "jetlink/onnx_patch.py": "9fdd469b27b4dc4595d3cccb79aa817c8c07a156",
  "jetlink/server/__init__.py": "9a60ff4fe4b00306c31ca29c3e108c8b03628100",
  "jetlink/server/backends/__init__.py": "d3834090d71766d5bb57d6f57e37067efaed72c0",
  "jetlink/server/backends/base.py": "57852c17e9296fbb54f743fbb7b09a5a0e5f524d",
  "jetlink/server/backends/trt/__init__.py": "a8d9fe21c47228512105ae6188b53d358d5feb49",
  "jetlink/server/backends/trt/build.py": "cd750be7aa5fa4639451d03346f1797950458270",
  "jetlink/server/backends/trt/cudart.py": "a65152a7448e4d2d0ef4fc401e887a915e70efc8",
  "jetlink/server/cache.py": "c64100e418fd1593a60e0fb83baa1efc117b4ecb",
  "jetlink/server/platform.py": "9d27fcc1a30efd665c3d16f7b8f1090a7c797ab6",
}


def git_blob(path):
  assert path.is_file() and not path.is_symlink()
  data = path.read_bytes()
  return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data, usedforsecurity=False).hexdigest()


def test_reviewed_upstream_blobs():
  assert {p.relative_to(SOURCES).as_posix() for p in (SOURCES / "jetlink").rglob("*.py")} == set(BLOBS)
  for name, digest in BLOBS.items():
    assert git_blob(SOURCES / name) == digest, name


def test_light2_release_and_catalog_agree():
  release_path = SOURCES.parent / "light2-release.json"
  assert git_blob(release_path) == "8627113c4fc9797f2f147667851334a46c2127eb"
  release = json.loads(release_path.read_bytes())
  catalog = json.loads((JETSON / "carrot_external_catalog.json").read_bytes())
  model = catalog["models"]["light-speed-2"]
  contract = catalog["contracts"][MODEL_SHA]
  assert model["runtime_commit"] == release["source_commit"]
  assert model["runtime"] == release["runtime"]
  assert model["onnx_sha256"] == release["model"]["sha256"] == contract["sha256"] == MODEL_SHA
  assert model["onnx_url"] == release["model"]["url"]
  assert contract["nbytes"] == release["model"]["size"] == 768749892
  assert catalog["external_default"] == "n16"
  assert "nav_map" not in contract["input_shapes"] and "navigation" not in contract["input_shapes"]


def make_task(root, pid, tid, allowed="0-3", schedstat="100 20 4"):
  task = root / str(pid) / "task" / str(tid)
  task.mkdir(parents=True)
  (task / "status").write_text(f"Name:\tfixture\nCpus_allowed_list:\t{allowed}\n")
  (task / "schedstat").write_text(schedstat)
  return task


def test_affinity_reports_each_thread_and_preserves_files(tmp_path):
  task = make_task(tmp_path, 10, 10)
  make_task(tmp_path, 10, 11, "7")
  before = (task / "status").read_bytes()
  report = snapshot([10, 10, 20], tmp_path)
  assert report["read_only"] and not report["hardware_acceptance"]
  first, missing = report["processes"]
  assert first["complete"]
  assert [t["allowed_cpus"] for t in first["threads"]] == ["0-3", "7"]
  assert first["threads"][0]["runqueue_wait_ns"] == 20
  assert not missing["complete"]
  assert (task / "status").read_bytes() == before


def test_affinity_does_not_treat_unavailable_as_zero(tmp_path):
  task = make_task(tmp_path, 1, 1, "bad", "0 0")
  report = snapshot([1], tmp_path)["processes"][0]
  thread = report["threads"][0]
  assert not report["complete"]
  assert "allowed_cpus" not in thread and "runtime_ns" not in thread
  (task / "status").unlink()
  assert not snapshot([1], tmp_path)["processes"][0]["complete"]


@pytest.mark.parametrize("pids", [[], [0], [-1], [True], list(range(1, 34))])
def test_affinity_rejects_invalid_request(pids, tmp_path):
  with pytest.raises(ValueError):
    snapshot(pids, tmp_path)
