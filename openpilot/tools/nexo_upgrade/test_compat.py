import copy
import unittest  # noqa: TID251 - this preflight runs before CI installs project dependencies
from pathlib import Path

from openpilot.tools.nexo_upgrade import compat


class Contracts(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    root = Path(__file__).resolve().parents[3]
    head = compat.git(root, 'rev-parse', 'HEAD').strip()
    cls.base = compat.snapshot(root, ('local', 'HEAD', head))

  def test_checked_out_nexo(self):
    result = compat.evaluate({'nexo': self.base, 'jetson': self.base, 'carrot': self.base})
    self.assertFalse(result['approved_for_driving'] or result['approved_for_merge'])
    self.assertFalse(any(result['review_required'].values()))
    self.assertEqual(self.base['events']['75'], 'modelV2:ModelDataV2')
    self.assertEqual(self.base['events']['128'], 'drivingModelData:DrivingModelData')
    self.assertEqual(self.base['events']['63'], 'cameraOdometry:CameraOdometry')

  def test_event_and_model_conflicts(self):
    carrot = dict(self.base, model_v2_27='parallaxHead:Text')
    donor = copy.deepcopy(self.base)
    donor['events'].update({'107': 'customReserved0:Custom.CustomReserved0', '153': 'chestnutGpuState:ChestnutState'})
    donor['model_v2_27'] = 'big:Bool'
    donor['model_state']['run'][-1] = 'after_enqueue'
    donor['model_id']['sha256'] = 'a'*64
    donor['nexo_fe'] = None
    donor['blobs']['api'] = None
    result = compat.evaluate({'nexo': self.base, 'jetson': self.base, 'carrot': carrot, 'candidate': donor})
    self.assertIn('ModelDataV2@27', result['review_required'])
    self.assertCountEqual(result['review_required']['candidate'],
                          ['model_state', 'Event@107', 'Event@153', 'review:api', 'model_sha256', 'nexo_fe'])

  def test_incomplete_nexo_blocked(self):
    for key, value in [('usb_param', False), ('nexo_fe', None), ('missing_processes', ['nexo_jetson_ncm_hud'])]:
      with self.subTest(key=key), self.assertRaises(ValueError):
        compat.evaluate({'nexo': {**self.base, key: value}})

  def test_model_api_does_not_import_donor(self):
    source = """raise RuntimeError()
class ModelState:
  def __init__(self, w, h, chestnut): pass
  def run(self, bufs, transforms, inputs, after_enqueue=None): pass
"""
    self.assertEqual(compat.model_api(source)['run'][-1], 'after_enqueue')

  def test_schema_scope(self):
    text = """struct Event {
  struct Nested {
    unrelated @107 :Data;
  }
  union {
    carrotMan @107 :Custom.CarrotMan; # @153
  }
}
"""
    self.assertEqual(compat.fields(text, 'Event'), {107: 'carrotMan:Custom.CarrotMan'})
    for broken in (text.replace('union {', 'other @107 :Data;\n  union {'), text[:-2], ''):
      with self.assertRaises(ValueError):
        compat.fields(broken, 'Event')

  def test_pointer_is_not_verified_weights(self):
    pointer = 'version https://git-lfs.github.com/spec/v1\noid sha256:'+'1'*64+'\nsize 69699274\n'
    self.assertEqual(compat.lfs_model(pointer)['evidence'], 'lfs_pointer_only')
    with self.assertRaises(ValueError):
      compat.lfs_model(pointer.replace('sha256:', 'sha256:x'))

  def test_velocity_and_custom_slots_block_replacement(self):
    donor = copy.deepcopy(self.base)
    donor['action'].pop(3)
    donor['driving_model_8'] = 'big:Bool'
    donor['events'].update({'108': 'customReserved1:Custom.CustomReserved1', '109': 'customReserved2:Custom.CustomReserved2',
                            '152': 'chestnutState:ChestnutState'})
    self.assertCountEqual(compat.compare(self.base, donor),
                          ['ModelDataV2.Action@3', 'DrivingModelData@8', 'Event@108', 'Event@109', 'Event@152'])
    for key in ('events', 'action', 'driving_model_8'):
      with self.subTest(key=key), self.assertRaises(ValueError):
        compat.evaluate({'nexo': {**self.base, key: donor[key]}})
