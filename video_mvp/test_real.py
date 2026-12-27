import unittest

import numpy as np
import torch

from real_eval import CONTEXT, LENGTH, folds, hits, masks_for, rho, summary


class RealVideoTests(unittest.TestCase):
    def test_source_holdout_and_no_crossing(self):
        # The thousands digit identifies the clip; the remainder identifies the tick.
        clips = {i: (i*1000+torch.arange(LENGTH))[:, None] for i in range(6)}
        for test in clips:
            x, y, vx, vy = folds(clips, test)
            self.assertTrue(torch.all(x//1000 != test))
            self.assertTrue(torch.all(y//1000 != test))
            self.assertTrue(torch.all(vx//1000 == test))
            self.assertTrue(torch.all(vy//1000 == test))
            for history, target in ((x, y), (vx, vy)):
                self.assertTrue(torch.all(target-history[:, -1] == 1))
                self.assertTrue(torch.all(target-history[:, 0] == CONTEXT))

    def test_retrieval_is_temporally_separated(self):
        values = [np.tile(row, (LENGTH,1)) for row in np.eye(2)]
        self.assertEqual(hits(values), [90,90])
        for clip in values:
            clip[90:-90] = 100
        self.assertEqual(hits(values), [90,90])
        for clip in values:
            clip[-90:] = 1 - clip[-90:]
        self.assertEqual(hits(values), [0,0])

    def test_repeats_ties_and_zero_error(self):
        self.assertAlmostEqual(rho(np.array([1,1,3]), np.array([3,3,1])), -1)
        rgb = np.zeros((LENGTH, 3))
        rgb[30:] = 5
        d, groups = masks_for(rgb)
        self.assertEqual(int(groups["changed"].sum()), 1)
        self.assertEqual(groups["top25"].sum(), (LENGTH-CONTEXT)//4)
        self.assertTrue(groups["top25"][30-CONTEXT])
        err = {k:d for k in ("copy","real","demo","mean8","repeat8")}
        self.assertIsNone(summary(err, groups["repeated"])["real_gain_pct"])
