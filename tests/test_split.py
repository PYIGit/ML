import unittest

import numpy as np

from ml.data.split import count_groups_across, group_random_split, time_split


class TimeSplitTest(unittest.TestCase):
    def test_orders_by_time(self):
        times = np.array([5.0, 1.0, 3.0, 2.0, 4.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        out = time_split(times, [0.6, 0.2, 0.2])
        self.assertEqual(out.tolist(), [0, 0, 0, 0, 0, 0, 1, 1, 2, 2])

    def test_ties_stay_together(self):
        # 경계(6번째)에 걸친 시각 3.0이 네 개: 모두 같은 덩어리(뒤쪽)로 간다
        times = np.array([1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        out = time_split(times, [0.5, 0.5])
        self.assertEqual(len(set(out[2:6].tolist())), 1)
        self.assertEqual(out.tolist(), [0, 0, 1, 1, 1, 1, 1, 1, 1, 1])

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            time_split(np.array([1.0, np.nan]), [0.5, 0.5])


class GroupRandomSplitTest(unittest.TestCase):
    def test_groups_stay_together_and_reproducible(self):
        rng = np.random.default_rng(0)
        groups = np.where(rng.random(5000) < 0.3, rng.integers(0, 400, 5000), -1)
        a = group_random_split(groups, [0.6, 0.2, 0.2], seed=1)
        b = group_random_split(groups, [0.6, 0.2, 0.2], seed=1)
        self.assertEqual(a.tolist(), b.tolist())
        self.assertEqual(count_groups_across(groups, a), 0)
        share = np.bincount(a, minlength=3) / len(a)
        self.assertTrue(np.allclose(share, [0.6, 0.2, 0.2], atol=0.05))


class CountGroupsAcrossTest(unittest.TestCase):
    def test_counts_only_split_groups(self):
        groups = np.array([0, 0, 1, 1, 2, -1, -1])
        split = np.array([0, 0, 0, 1, 2, 0, 1])
        self.assertEqual(count_groups_across(groups, split), 1)

    def test_no_groups(self):
        self.assertEqual(count_groups_across(np.array([-1, -1]), np.array([0, 1])), 0)


if __name__ == "__main__":
    unittest.main()
