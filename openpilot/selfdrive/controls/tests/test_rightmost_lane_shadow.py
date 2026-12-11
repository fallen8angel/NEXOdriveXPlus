import unittest
from types import SimpleNamespace as NS

from openpilot.selfdrive.controls.lib.rightmost_lane_shadow import RightmostLaneShadow, rightmost_evidence


def fixture():
  md = NS(laneLines=[NS(y=[v]) for v in (-5.1, -1.7, 1.7, 5.1)],
          roadEdges=[NS(y=[-6.0]), NS(y=[2.0])],
          roadEdgeStds=[.2, .2], laneLineProbs=[.8, .9, .55, .1],
          meta=NS(laneWidthLeft=3.4, laneWidthRight=.3))
  cs = NS(canValid=True, canTimeout=False, leftBlinker=False, rightBlinker=False,
          steeringPressed=False, leftLaneLine=10)
  return md, cs


class TestRightmostLaneShadow(unittest.TestCase):
  def test_strong_weak_and_below_threshold(self):
    md, cs = fixture()
    self.assertEqual(rightmost_evidence(md, cs, .9, .9), "strong")
    self.assertEqual(rightmost_evidence(md, cs, .9, .55), "weak")
    self.assertEqual(rightmost_evidence(md, cs, .9, .49), "unknown")

  def test_geometry_and_can_rejections(self):
    for field, value in (("roadEdgeStds", [.2, .55]), ("laneLineProbs", [.1, .9, .55, .1]),
                         ("laneLineProbs", [.8, .9, .55, .4]), ("roadEdges", []),
                         ("roadEdges", [NS(y=[-6.]), NS(y=[float("nan")])])):
      with self.subTest(field=field, value=value):
        md, cs = fixture()
        setattr(md, field, value)
        self.assertEqual(rightmost_evidence(md, cs, .9, .55), "unknown")
    for field, value in (("leftLaneLine", 0), ("leftLaneLine", 21), ("canValid", False),
                         ("canTimeout", True), ("leftBlinker", True),
                         ("rightBlinker", True), ("steeringPressed", True)):
      with self.subTest(field=field):
        md, cs = fixture()
        setattr(cs, field, value)
        self.assertEqual(rightmost_evidence(md, cs, .9, .55), "unknown")
    for field, value in (("laneWidthLeft", 1.0), ("laneWidthRight", 2.4), ("laneWidthRight", -1.0)):
      md, cs = fixture()
      setattr(md.meta, field, value)
      self.assertEqual(rightmost_evidence(md, cs, .9, .55), "unknown")

  def test_confirmation_and_loss(self):
    shadow = RightmostLaneShadow()
    for i in range(32):
      t = 10.0 + i * .05
      result = shadow.update("strong" if i < 20 else "weak", t, t + .01)
    self.assertEqual(result, "right-weak")
    self.assertEqual(shadow.update("unknown", 11.6, 11.61), "unknown")
    self.assertEqual(shadow.update("weak", 11.65, 11.66), "confirming")

  def test_duplicates_gaps_and_stale(self):
    shadow = RightmostLaneShadow()
    for _ in range(40):
      self.assertEqual(shadow.update("weak", 10., 10.1), "confirming")
    self.assertEqual(shadow.update("weak", 11.6, 11.61), "confirming")
    self.assertEqual(shadow.update("weak", 11.6, 12.2), "unknown")
    self.assertEqual(shadow.update("weak", 12.4, 12.3), "unknown")


if __name__ == "__main__":
  unittest.main()
