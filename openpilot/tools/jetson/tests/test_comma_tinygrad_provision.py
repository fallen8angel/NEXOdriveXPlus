import io
import tarfile

import pytest

from openpilot.tools.jetson import comma_tinygrad_provision as provision


def archive(path, entries):
  with tarfile.open(path, 'w:gz') as handle:
    for name, data, link in entries:
      item = tarfile.TarInfo(name)
      if link is not None:
        item.type = tarfile.SYMTYPE
        item.linkname = link
        handle.addfile(item)
      else:
        item.size = len(data)
        item.mode = 0o755
        handle.addfile(item, io.BytesIO(data))


def test_pinned_download_destinations():
  provision.check_url(provision.PYTHON_URL)
  provision.check_url('https://release-assets.githubusercontent.com/example')
  for url in ('http://github.com/example', 'https://github.com.evil.test/example',
              'https://user@github.com/example', 'https://github.com:8443/example'):
    with pytest.raises(ValueError):
      provision.check_url(url)


def test_python_private_extraction(tmp_path):
  source = tmp_path / 'python.tar.gz'
  archive(source, [('python/bin/python3.11', b'fixture', None),
                   ('python/bin/python3', None, 'python3.11')])
  provision.unpack_python(source, tmp_path, lambda: None)
  assert (tmp_path / 'python/bin/python3.11').read_bytes() == b'fixture'
  assert (tmp_path / 'python/bin/python3').resolve() == tmp_path / 'python/bin/python3.11'


@pytest.mark.parametrize('name', ['/outside', 'python/../../outside', 'outside'])
def test_python_rejects_unsafe_paths(tmp_path, name):
  source = tmp_path / 'python.tar.gz'
  archive(source, [(name, b'bad', None)])
  with pytest.raises(ValueError):
    provision.unpack_python(source, tmp_path, lambda: None)


def test_python_rejects_escaping_symlink(tmp_path):
  source = tmp_path / 'python.tar.gz'
  archive(source, [('python/bin/python3.11', b'fixture', None),
                   ('python/bin/escape', None, '/etc/passwd')])
  with pytest.raises(ValueError):
    provision.unpack_python(source, tmp_path, lambda: None)


def test_python_extraction_obeys_guard(tmp_path):
  source = tmp_path / 'python.tar.gz'
  archive(source, [('python/bin/python3.11', b'fixture', None)])
  def stopped():
    raise RuntimeError('guard')
  with pytest.raises(RuntimeError, match='guard'):
    provision.unpack_python(source, tmp_path, stopped)
  assert not (tmp_path / 'python').exists()
