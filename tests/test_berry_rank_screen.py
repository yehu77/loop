import unittest
from datetime import date, timedelta

import numpy as np

from diagnostics.berry_rank_screen import interval, mismatch


class RankScreen(unittest.TestCase):
    def test_monthly_mismatch_is_bijective(self):
        days = [date(2022,1,1)+timedelta(days=i) for i in range(364)]
        donor = mismatch(days)
        self.assertEqual(sorted(donor),list(range(364)))
        self.assertTrue(all(i != j and days[i].month == days[j].month for i,j in enumerate(donor)))
        np.testing.assert_array_equal(donor,mismatch(days))

    def test_bootstrap_averages_seeds_within_dates(self):
        x = np.arange(364.)
        draws = np.random.default_rng(702).integers(52,size=(100,52))
        result = interval([x,-x,np.ones_like(x)*3],draws)
        self.assertEqual(result["mean"],1.)
        self.assertEqual(result["ci95"],[1.,1.])
        self.assertEqual(result["per_seed"],[181.5,-181.5,3.])
