"""Lossless native JLNK trial, adapted from ajouatom/openpilot d5727364 block_codec.py.

Copyright (c) 2026 Zeph Leggett. MIT, see openpilot/tools/jetson/LICENSE.jetlink.
The native queue contract adds a CRC32, so it has its own capability name.
"""
import ctypes
import ctypes.util
from functools import lru_cache
import struct
import zlib

from openpilot.selfdrive.modeld.jetlink import protocol as P

FLAG = 1 << 4
IMAGE_BYTES = 393216
MAX_BYTES = IMAGE_BYTES + 2096
_CRC = struct.Struct('<I')
_PREFIX = struct.Struct(P.INFER_REQ_FMT)


@lru_cache(maxsize=1)
def library():
  try:
    name = ctypes.util.find_library('lz4')
    if name is None:
      return None
    lib = ctypes.CDLL(name)
    lib.LZ4_compress_default.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.LZ4_compress_default.restype = ctypes.c_int
    lib.LZ4_decompress_safe.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.LZ4_decompress_safe.restype = ctypes.c_int
    return lib
  except (OSError, AttributeError):
    return None


class NativeBlock:
  def __init__(self, mode, lib):
    self.mode = mode
    self.lib = lib
    self.capability = f'nexo_native_{mode}_crc_v1'

  def encode(self, prefix, parts):
    if tuple(memoryview(p).nbytes for p in parts) != (IMAGE_BYTES, MAX_BYTES - IMAGE_BYTES):
      return None
    raw = b''.join(parts)
    limit = MAX_BYTES - 1024 - _CRC.size
    if self.mode == 'lz4':
      dest = ctypes.create_string_buffer(limit)
      written = self.lib.LZ4_compress_default(raw, dest, MAX_BYTES, limit)
      if written <= 0:
        return None
      block = dest[:written]
    else:
      # Independent horizontal uint8 differences. No reference to past frames,
      # no quantization, and no transformation of the float32 state bytes.
      import numpy as np
      rows = np.frombuffer(raw, np.uint8, IMAGE_BYTES).reshape(-1, 256)
      delta = bytearray(raw)
      np.subtract(rows[:, 1:], rows[:, :-1], out=np.frombuffer(delta, np.uint8, IMAGE_BYTES).reshape(rows.shape)[:, 1:])
      block = self.lib.ZstdCompressor(level=1).compress(delta)
      if len(block) > limit:
        return None
    frame_id, flags = _PREFIX.unpack(prefix)
    crc = zlib.crc32(raw, zlib.crc32(prefix))
    return P.pack_infer_req(frame_id, flags | FLAG), _CRC.pack(crc), block

  def decode(self, payload, expected):
    """Restore the exact original request before touching any recurrent queue."""
    if expected != MAX_BYTES or not _PREFIX.size + _CRC.size < len(payload) <= _PREFIX.size + expected - 1024:
      raise ValueError('invalid native block length or contract')
    frame_id, flags = _PREFIX.unpack_from(payload)
    if not flags & FLAG or flags & ~(FLAG | P.Flag.RESET_QUEUES | P.Flag.WANT_STATE):
      raise ValueError('invalid native block flags')
    prefix = P.pack_infer_req(frame_id, flags & ~FLAG)
    crc, = _CRC.unpack_from(payload, _PREFIX.size)
    block = payload[_PREFIX.size + _CRC.size:]
    if self.mode == 'lz4':
      dest = ctypes.create_string_buffer(expected)
      written = self.lib.LZ4_decompress_safe(bytes(block), dest, len(block), expected)
      if written != expected:
        raise ValueError('invalid native LZ4 contents')
      raw = dest.raw
    else:
      import numpy as np
      try:
        params = self.lib.get_frame_parameters(block)
        if params.content_size != expected or params.window_size > expected or params.dict_id:
          raise ValueError('invalid native Zstandard frame')
        raw = bytearray(self.lib.ZstdDecompressor().decompress(block, max_output_size=expected, allow_extra_data=False))
      except self.lib.ZstdError as exc:
        raise ValueError('invalid native Zstandard contents') from exc
      if len(raw) != expected:
        raise ValueError('invalid native Zstandard size')
      rows = np.frombuffer(raw, np.uint8, IMAGE_BYTES).reshape(-1, 256)
      np.add.accumulate(rows, axis=1, dtype=np.uint8, out=rows)
    if zlib.crc32(raw, zlib.crc32(prefix)) != crc:
      raise ValueError('native input checksum mismatch')
    return memoryview(prefix + raw)


def select(mode):
  if mode is None:
    return None
  if mode == 'lz4':
    lib = library()
    return NativeBlock(mode, lib) if lib is not None else None
  if mode == 'delta_zstd':
    try:
      import zstandard
    except (ImportError, OSError):
      return None
    return NativeBlock(mode, zstandard)
  raise ValueError('unknown native block codec')
