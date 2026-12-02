import unittest
from datetime import date
import numpy as np
from diagnostics.a50_base_ranks import transfer


class RankTransfer(unittest.TestCase):
    def test_preserves_row_identity_across_reversed_hours(self):
        values = np.broadcast_to(np.arange(50.)[:,None], (50,24))
        base = values.copy()
        base[:,1::2] = base[::-1,1::2]
        new, ties = transfer(2*values+5, base, date(2022,1,1))
        np.testing.assert_array_equal(new, 2*base+5)
        self.assertEqual(ties, 0)

    def test_ties_are_repeatable_and_hour_specific(self):
        values = np.broadcast_to(np.arange(50.)[:,None], (50,24))
        args = (values, np.zeros_like(values), date(2022,1,1))
        new, ties = transfer(*args)
        self.assertEqual(ties,24)
        np.testing.assert_array_equal(transfer(*args)[0],new)
        self.assertFalse(np.array_equal(new[:,0],new[:,1]))
