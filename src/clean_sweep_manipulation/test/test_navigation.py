import math
import unittest

from clean_sweep_manipulation.navigation import approach_pose


class ApproachPoseTests(unittest.TestCase):
    def test_places_litter_at_the_right_side_grasp_offset(self):
        target = (2.0, 3.0)
        for base in ((0.0, 3.0), (4.0, 3.0), (2.0, 0.0), (2.0, 6.0)):
            with self.subTest(base=base):
                x, y, yaw = approach_pose(target, base, standoff=0.55, arm_x=0.08)
                dx, dy = target[0] - x, target[1] - y
                self.assertAlmostEqual(dx * math.cos(yaw) + dy * math.sin(yaw), 0.08)
                self.assertAlmostEqual(-dx * math.sin(yaw) + dy * math.cos(yaw), -0.55)
                self.assertLess(math.dist(base, (x, y)), math.dist(base, target))
