import unittest
from collections import deque

from infer_video import MOTION_SPEED_THRESHOLD, track_motion_speed


class TrackMotionSpeedTests(unittest.TestCase):
    def test_short_track_has_no_motion_estimate(self):
        speed = track_motion_speed(deque(), 0, [0, 0, 20, 100], 10)

        self.assertEqual(speed, 0)

    def test_stationary_detection_jitter_is_below_walking_threshold(self):
        history = deque()
        speed = 0
        for frame in range(16):
            x = frame % 2
            speed = track_motion_speed(history, frame, [x, 0, x + 20, 100], 10)

        self.assertLess(speed, MOTION_SPEED_THRESHOLD)

    def test_sustained_track_displacement_exceeds_walking_threshold(self):
        history = deque()
        speed = 0
        for frame in range(16):
            x = frame * 5
            speed = track_motion_speed(history, frame, [x, 0, x + 20, 100], 10)

        self.assertGreaterEqual(speed, MOTION_SPEED_THRESHOLD)


if __name__ == "__main__":
    unittest.main()
