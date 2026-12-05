import io
import sys
import tarfile

import pytest

from openpilot.tools.jetson import comma_tinygrad_smoke as smoke


def make_archive(path, name, data=b'test'):
  with tarfile.open(path, 'w') as archive:
    item = tarfile.TarInfo(name)
    item.size = len(data)
    archive.addfile(item, io.BytesIO(data))


def test_source_extraction(tmp_path):
  archive = tmp_path / 'source.tar'
  make_archive(archive, 'tinygrad/__init__.py')
  smoke.extract_source(archive, tmp_path)
  assert (tmp_path / 'tinygrad/__init__.py').read_bytes() == b'test'


@pytest.mark.parametrize('name', ['../outside', '/outside', 'tinygrad/../../outside', 'other/file'])
def test_source_traversal_rejected(tmp_path, name):
  archive = tmp_path / 'source.tar'
  make_archive(archive, name)
  with pytest.raises(ValueError):
    smoke.extract_source(archive, tmp_path)


def test_source_link_rejected(tmp_path):
  archive = tmp_path / 'source.tar'
  with tarfile.open(archive, 'w') as handle:
    entry = tarfile.TarInfo('tinygrad/link')
    entry.type = tarfile.SYMTYPE
    entry.linkname = '/etc/passwd'
    handle.addfile(entry)
  with pytest.raises(ValueError):
    smoke.extract_source(archive, tmp_path)


def test_inventory_is_not_execution(tmp_path):
  result = smoke.inventory(tmp_path)
  assert result['required_python'] == '>=3.11'
  assert result['installation_attempted'] is False
  assert result['cuda_arithmetic_verified'] is False
  assert result['gpu_inference_verified'] is False
  assert result['production_activation_allowed'] is False


def test_clean_child_environment(tmp_path, monkeypatch):
  monkeypatch.setenv('DEV', 'MOCK')
  monkeypatch.setenv('PYTHONPATH', '/unexpected')
  env = smoke.child_environment(tmp_path)
  assert env['DEV'] == 'CUDA'
  assert 'PYTHONPATH' not in env
  assert env['GIT_NO_REPLACE_OBJECTS'] == '1'
  assert env['HOME'] == str(tmp_path)


def test_worker_error_preserves_actual_exception(tmp_path):
  with pytest.raises(smoke.ChildFailure) as error:
    smoke.run_child([sys.executable, '-I', '-c',
                     "import sys; print('x'*10000, file=sys.stderr); raise RuntimeError('FINAL LLVM ERROR')"],
                    tmp_path / 'output', tmp_path, lambda: None)
  assert 'FINAL LLVM ERROR' in str(error.value)
  assert 'RuntimeError: FINAL LLVM ERROR' in error.value.stderr_tail
  assert len(error.value.stderr_tail.encode()) <= smoke.STDERR_TAIL_BYTES


def test_host_clang_profile_is_explicit(tmp_path, monkeypatch):
  monkeypatch.setattr(smoke, 'compiler_inventory', lambda: {'compiler_executables': {'clang': '/usr/bin/clang'}})
  default = smoke.child_environment(tmp_path)
  assert 'HCQ_RUNTIME_DEV' not in default
  env = smoke.child_environment(tmp_path, profile='host-clang', clang='/usr/bin/clang')
  assert env['DEV'] == 'CUDA;CPU:CLANG'
  assert env['HCQ_RUNTIME_DEV'] == 'CPU:CLANG'
  assert env['CC'] == '/usr/bin/clang'
  with pytest.raises(ValueError):
    smoke.child_environment(tmp_path, profile='host-clang', clang='/unreviewed/clang')
  with pytest.raises(ValueError):
    smoke.child_environment(tmp_path, profile='unknown')


def test_receipts_are_separate():
  assert smoke.RECEIPT != smoke.CLANG_RECEIPT
  assert smoke.COMPILER_PROFILES == ('upstream-default', 'host-clang')


def test_worker_python_syntax():
  compile(smoke.WORKER, '<worker>', 'exec')
