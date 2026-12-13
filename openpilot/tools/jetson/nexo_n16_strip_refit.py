"""Offline TensorRT 10.3 N16 experiment. Never serialize or publish the restored engine."""
from __future__ import annotations

import os
import time

from openpilot.tools.jetson import nexo_n16_prepatch_cache as prepatch


def check_api(trt):
  """Do not start an expensive build if this installation cannot restore the exact weights."""
  if trt.__version__ != '10.3.0':
    raise ValueError('N16 strip/refit requires TensorRT 10.3.0')
  for flag in ('REFIT_IDENTICAL', 'STRIP_PLAN', 'REFIT'):
    if not hasattr(trt.BuilderFlag, flag):
      raise RuntimeError('Missing TensorRT flag ' + flag)
  for name, methods in (('Refitter', ('get_all_weights', 'get_missing_weights', 'refit_cuda_engine')),
                        ('OnnxParserRefitter', ('refit_from_file',))):
    api = getattr(trt, name, None)
    if not callable(api) or not all(callable(getattr(api, method, None)) for method in methods):
      raise RuntimeError('Missing TensorRT refit API: ' + name)
  if not hasattr(trt.Refitter, 'weights_validation'):
    raise RuntimeError('Missing TensorRT weight validation')


def configure_strip(trt, config):
  flags = trt.BuilderFlag
  if config.get_flag(flags.REFIT):
    raise RuntimeError('Generic REFIT is not permitted for identical-weight replay')
  config.set_flag(flags.REFIT_IDENTICAL)
  config.set_flag(flags.STRIP_PLAN)
  if (not config.get_flag(flags.STRIP_PLAN) or not config.get_flag(flags.REFIT_IDENTICAL)
      or config.get_flag(flags.REFIT)):
    raise RuntimeError('TensorRT rejected the stripped identical-weight profile')


def restore_weights(trt, engine, model, plan_receipt, digest, available, floor):
  """Use Carrot's idle context only after builder exit. No inference until the synchronous refit succeeds."""
  check_api(trt)
  if (plan_receipt.get('strip_refit_verified') is not True
      or plan_receipt.get('builder_input_sha256') != prepatch.PATCHED_SHA
      or engine.engine.refittable is not True):
    raise ValueError('Missing refittable N16 plan or matching ONNX identity')

  samples = {}
  def reserve(stage):
    amount = available()
    if type(amount) is not int or amount < floor:
      raise RuntimeError('N16 trial memory reserve below 2 GiB or unknown during ' + stage)
    samples[stage] = amount

  def verify_immutable():
    prepatch.verify_model(model, digest)
    stat = model.stat()
    if stat.st_mode & 0o222:
      raise ValueError('Writable N16 refit model')
    return stat

  reserve('before_refit')
  original = verify_immutable()
  started = time.monotonic()
  refitter = trt.Refitter(engine.engine, engine.logger)
  refitter.weights_validation = True
  if refitter.weights_validation is not True:
    raise RuntimeError('TensorRT refit weight validation unavailable')
  count = len(refitter.get_all_weights())
  if not count:
    raise RuntimeError('No refittable weights in the trial plan')
  parser = trt.OnnxParserRefitter(refitter, engine.logger)
  reserve('before_refit_parse')
  if parser.refit_from_file(str(model)) is not True or parser.num_errors != 0:
    raise RuntimeError('TensorRT rejected the exact N16 prepatch during refit')
  reserve('after_refit_parse')
  if not os.path.samestat(original, verify_immutable()):
    raise ValueError('N16 prepatch replaced during refit')
  if refitter.get_missing_weights() != []:
    raise RuntimeError('Missing weights after N16 ONNX refit parse')
  reserve('before_apply')
  # The parser owns the host buffers. Keep it alive until the blocking call returns.
  if refitter.refit_cuda_engine() is not True or refitter.get_missing_weights() != []:
    raise RuntimeError('TensorRT failed to restore identical N16 weights')
  reserve('after_apply')
  return {'completed': True, 'prepatch_sha256': prepatch.PATCHED_SHA, 'refittable_weights': count,
          'missing_weights': 0, 'weights_validation': True, 'memory_available_bytes': samples,
          'elapsed_ms': round((time.monotonic() - started) * 1000, 2)}
