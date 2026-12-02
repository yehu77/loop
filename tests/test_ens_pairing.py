import unittest
from datetime import date

import numpy as np

from data_audit.dynamical.spread import features
from diagnostics.ens_pairing import couple, member_inputs, neighbors, structure


class PairingTests(unittest.TestCase):
    def test_member_weather_averages_to_central_features(self):
        wind = np.random.default_rng(9).normal(size=(4,50,9,4))
        center,_ = features(wind,date(2022,1,1))
        member = member_inputs(wind,center[:,24:])
        np.testing.assert_allclose(member.mean(0),center,atol=1e-12)
        # Swapping member IDs must permute the whole corresponding daily template.
        np.testing.assert_array_equal(member[::-1],member_inputs(wind[:,::-1],center[:,24:]))

    def test_neighbors_keep_chronological_cutoff_ties(self):
        train = np.repeat(np.arange(3.),40)[:,None]
        norm = (train*train).sum(1)
        queries = np.array([[1.],[.5]])
        np.testing.assert_array_equal(np.sort(neighbors(train,norm,queries),axis=1),
                                      np.sort(neighbors(train,norm,queries,full=True),axis=1))

    def test_rank_mapping_and_random_ties(self):
        day = date(2022,3,1)
        values = np.broadcast_to(np.arange(50.)[:,None],(50,24))
        panel = couple(values,-values,day,"ENS")
        np.testing.assert_array_equal(panel,values[::-1])
        tied = couple(values,np.zeros_like(values),day,"ENS")
        np.testing.assert_array_equal(np.sort(tied,axis=0),values)
        self.assertFalse(np.array_equal(tied[:,0],tied[:,1]))
        np.testing.assert_array_equal(tied,couple(values,np.zeros_like(values),day,"ENS"))

    def test_energy_is_daily_sum_and_constant_shift_cancels_increments(self):
        scores = structure(np.ones((50,24)),np.zeros(24))
        self.assertEqual(scores["energy_crps_MWh"],24.)
        self.assertEqual(scores["inc3_crps_MW"],0.)
