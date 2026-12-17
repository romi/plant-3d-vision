import tempfile
import unittest
from pathlib import Path

from plant3dvision.colmap import angular_match_pairs
from plant3dvision.colmap import circular_match_pairs
from plant3dvision.colmap import write_match_list


def images_from_pans(pans):
    """Build an (name, pan) list with pan = 10*index degrees for `pans` entries."""
    return [(f"img_{i:04d}.jpg", pan) for i, pan in enumerate(pans)]


class TestAngularMatchPairs(unittest.TestCase):

    def test_full_circle_regular_spacing(self):
        # 36 images, 10 deg apart, 25 deg threshold -> 2 neighbours per side each
        imgs = images_from_pans([10 * i for i in range(36)])
        pairs = angular_match_pairs(imgs, angle_threshold=25.0)
        self.assertEqual(len(pairs), 72)  # 36 * 4 / 2

    def test_default_threshold_is_40_degrees(self):
        # 9 images, 10 deg apart, default 40 deg -> up to 4 neighbours per side.
        # Pairs with |i-j| <= 4: sum of (9-d) for d=1..4 = 8+7+6+5 = 26.
        imgs = images_from_pans([10 * i for i in range(9)])
        pairs = angular_match_pairs(imgs)
        self.assertEqual(len(pairs), 26)

    def test_adjacent_images_always_paired(self):
        # Any two consecutive 10-deg-spaced images are within 40 deg
        imgs = images_from_pans([10 * i for i in range(5)])
        pairs = angular_match_pairs(imgs)
        for i in range(len(imgs) - 1):
            self.assertIn((imgs[i][0], imgs[i + 1][0]), pairs)

    def test_distant_images_not_paired(self):
        # 0 and 90 deg are > 40 deg apart -> never paired
        imgs = images_from_pans([0.0, 90.0])
        pairs = angular_match_pairs(imgs)
        self.assertEqual(pairs, [])

    def test_boundary_threshold_inclusive(self):
        # Exactly 40 deg apart must be paired (inclusive comparison)
        imgs = images_from_pans([0.0, 40.0])
        pairs = angular_match_pairs(imgs, angle_threshold=40.0)
        self.assertEqual(pairs, [('img_0000.jpg', 'img_0001.jpg')])
        # Just past the threshold must not be paired
        pairs = angular_match_pairs(imgs, angle_threshold=39.9)
        self.assertEqual(pairs, [])

    def test_wraparound_at_zero_360(self):
        # 350 and 10 deg are only 20 deg apart across the wrap-around
        imgs = images_from_pans([350.0, 10.0])
        pairs = angular_match_pairs(imgs, angle_threshold=20.0)
        self.assertEqual(pairs, [('img_0000.jpg', 'img_0001.jpg')])
        # 300 and 10 are 70 deg apart -> not paired even though both are small-ish
        imgs = images_from_pans([300.0, 10.0])
        pairs = angular_match_pairs(imgs, angle_threshold=40.0)
        self.assertEqual(pairs, [])

    def test_pairs_are_deduplicated(self):
        # Every unordered pair appears exactly once
        imgs = images_from_pans([10 * i for i in range(6)])
        pairs = angular_match_pairs(imgs, angle_threshold=40.0)
        keys = [(a, b) for a, b in pairs]
        self.assertEqual(len(keys), len(set(keys)))
        for a, b in pairs:
            self.assertLess(a, b)

    def test_pairs_sorted(self):
        imgs = images_from_pans([10 * i for i in range(6)])
        pairs = angular_match_pairs(imgs, angle_threshold=40.0)
        self.assertEqual(pairs, sorted(pairs))

    def test_angle_order_irrelevant(self):
        imgs1 = images_from_pans([0.0, 10.0, 20.0])
        imgs2 = images_from_pans([20.0, 10.0, 0.0])
        pairs1 = set(angular_match_pairs(imgs1, angle_threshold=40.0))
        pairs2 = set(angular_match_pairs(imgs2, angle_threshold=40.0))
        self.assertEqual(pairs1, pairs2)

    def test_non_circular_scattered_pans(self):
        imgs = images_from_pans([0.0, 30.0, 100.0, 130.0])
        pairs = angular_match_pairs(imgs, angle_threshold=40.0)
        # 0-30 (30), 100-130 (30) paired; 30-100 (70), 0-100 (100), 0-130 (130) not
        self.assertEqual(pairs, [
            ('img_0000.jpg', 'img_0001.jpg'),
            ('img_0002.jpg', 'img_0003.jpg'),
        ])

    def test_less_than_two_images_raises(self):
        with self.assertRaises(ValueError):
            angular_match_pairs([("img_0000.jpg", 0.0)])
        with self.assertRaises(ValueError):
            angular_match_pairs([])

    def test_threshold_out_of_range_raises(self):
        imgs = images_from_pans([0.0, 10.0])
        with self.assertRaises(ValueError):
            angular_match_pairs(imgs, angle_threshold=-1.0)
        with self.assertRaises(ValueError):
            angular_match_pairs(imgs, angle_threshold=181.0)

    def test_threshold_zero(self):
        # Only identical pan angles are paired at threshold 0
        imgs = images_from_pans([0.0, 0.0, 10.0])
        pairs = angular_match_pairs(imgs, angle_threshold=0.0)
        self.assertEqual(pairs, [('img_0000.jpg', 'img_0001.jpg')])

    def test_negative_angles_normalized(self):
        # -10 and 10 are 20 deg apart (angular_distance normalises to [0,360))
        imgs = images_from_pans([-10.0, 10.0])
        pairs = angular_match_pairs(imgs, angle_threshold=20.0)
        self.assertEqual(pairs, [('img_0000.jpg', 'img_0001.jpg')])


class TestCircularMatchPairs(unittest.TestCase):

    def test_window_one(self):
        names = [f"img_{i:04d}.jpg" for i in range(5)]
        pairs = circular_match_pairs(names, window=1)
        expected = [
            ('img_0000.jpg', 'img_0001.jpg'),
            ('img_0000.jpg', 'img_0004.jpg'),
            ('img_0001.jpg', 'img_0002.jpg'),
            ('img_0002.jpg', 'img_0003.jpg'),
            ('img_0003.jpg', 'img_0004.jpg'),
        ]
        self.assertEqual(pairs, expected)

    def test_default_window_is_two(self):
        # 8 images, window 2, n >= 2w+1 -> each image pairs with 2 neighbours per side
        names = [f"img_{i:04d}.jpg" for i in range(8)]
        pairs = circular_match_pairs(names)
        self.assertEqual(len(pairs), len(names) * 2)

    def test_window_two_full_count(self):
        names = [f"img_{i:04d}.jpg" for i in range(8)]
        pairs = circular_match_pairs(names, window=2)
        self.assertEqual(len(pairs), 16)  # 8 * 4 / 2

    def test_small_scan_wraps_all_pairs(self):
        # 3 images, window 2: circular wrap saturates every image with every other
        names = [f"img_{i:04d}.jpg" for i in range(3)]
        pairs = circular_match_pairs(names, window=2)
        self.assertEqual(len(pairs), 3)  # 3*2/2, all unique pairs

    def test_deduplicated_no_reverse_pairs(self):
        names = [f"img_{i:04d}.jpg" for i in range(6)]
        pairs = circular_match_pairs(names, window=2)
        keys = {(a, b) for a, b in pairs}
        self.assertEqual(len(keys), len(pairs))
        for a, b in pairs:
            self.assertLess(a, b)

    def test_sorted(self):
        names = [f"img_{i:04d}.jpg" for i in range(6)]
        pairs = circular_match_pairs(names, window=2)
        self.assertEqual(pairs, sorted(pairs))

    def test_wrap_around_pairs_first_last(self):
        names = [f"img_{i:04d}.jpg" for i in range(6)]
        pairs = circular_match_pairs(names, window=1)
        # window 1 wraps: last image pairs with first
        self.assertIn(('img_0000.jpg', 'img_0005.jpg'), pairs)
        # second-nearest must not be paired with window 1
        self.assertNotIn(('img_0000.jpg', 'img_0004.jpg'), pairs)

    def test_less_than_two_images_raises(self):
        with self.assertRaises(ValueError):
            circular_match_pairs(["img_0000.jpg"])
        with self.assertRaises(ValueError):
            circular_match_pairs([])

    def test_invalid_window_raises(self):
        names = [f"img_{i:04d}.jpg" for i in range(3)]
        with self.assertRaises(ValueError):
            circular_match_pairs(names, window=0)


class TestWriteMatchList(unittest.TestCase):

    def test_writes_sorted_pairs_file(self):
        names = [f"img_{i:04d}.jpg" for i in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            pairs = circular_match_pairs(names, window=1)
            out = write_match_list(pairs, Path(tmp) / "match_list.txt")
            self.assertTrue(out.exists())
            lines = [ln.strip() for ln in out.read_text().splitlines()]
            expected = [f"{a} {b}" for a, b in pairs]
            self.assertEqual(lines, expected)

    def test_returns_resolved_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            pairs = [("img_0000.jpg", "img_0001.jpg")]
            out = write_match_list(pairs, Path(tmp) / "match_list.txt")
            self.assertEqual(out, (Path(tmp) / "match_list.txt").resolve())


if __name__ == '__main__':
    unittest.main()
