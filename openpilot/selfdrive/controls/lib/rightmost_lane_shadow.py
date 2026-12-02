"""Read-only rightmost-lane evidence; never changes a driving command.

Inspired by multikyd/openpilot KYD 0369b5c4 (2026-11-21).
"""
import math


def rightmost_evidence(md, cs, left_prob, right_prob):
  """Return strong/weak evidence or unknown; model probabilities are not certainty."""
  try:
    if not cs.canValid or cs.canTimeout or cs.leftBlinker or cs.rightBlinker or cs.steeringPressed:
      return "unknown"
    lanes, edges = md.laneLines, md.roadEdges
    left, right = lanes[1].y[0], lanes[2].y[0]
    edge_l, edge_r = edges[0].y[0], edges[1].y[0]
    std_l, std_r = md.roadEdgeStds[0], md.roadEdgeStds[1]
    outer_l, outer_r = md.laneLineProbs[0], md.laneLineProbs[3]
    width_l, width_r = md.meta.laneWidthLeft, md.meta.laneWidthRight
    vals = (left, right, edge_l, edge_r, std_l, std_r, outer_l, outer_r,
            width_l, width_r, left_prob, right_prob, cs.leftLaneLine)
    if not all(math.isfinite(v) for v in vals):
      return "unknown"
    if not all(0 <= p <= 1 for p in (outer_l, outer_r, left_prob, right_prob)):
      return "unknown"
    if min(std_l, std_r, width_l, width_r) < 0 or not edge_l < edge_r:
      return "unknown"
    left_close = std_l < .6 and -.1 <= left - edge_l <= 1.8
    right_close = std_r < .5 and -.1 <= edge_r - right <= 1.8
    if (2.6 < right - left < 4.2 and left_prob >= .75 and right_prob >= .50
        and width_l > 2.2 and outer_l > .3 and not left_close
        and right_close and width_r < 1.8 and outer_r < .2
        and 10 <= cs.leftLaneLine < 20):
      return "strong" if right_prob >= .75 else "weak"
  except (AttributeError, IndexError, TypeError, ValueError, OverflowError):
    return "unknown"
  return "unknown"


class RightmostLaneShadow:
  """Confirm consecutive fresh evidence for 1.5s; clear immediately on loss."""

  def __init__(self):
    self.reset()

  def reset(self):
    self.first = None
    self.last = None
    self.status = "unknown"

  def update(self, evidence, stamp, now):
    if (evidence not in ("strong", "weak") or not math.isfinite(stamp)
        or not math.isfinite(now) or stamp <= 0 or not 0 <= now - stamp <= .5):
      self.reset()
      return self.status
    if self.last is None or stamp < self.last or stamp - self.last > .25:
      self.first = stamp
      self.status = "confirming"
    if stamp != self.last:
      self.last = stamp
      self.status = ("right-" + evidence if stamp - self.first >= 1.5
                     else "confirming")
    return self.status
