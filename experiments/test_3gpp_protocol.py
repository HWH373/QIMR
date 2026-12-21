"""Small deterministic checks independent of Sionna/CUDA installation."""
import unittest
import numpy as np
from channel3gpp_common import channel_diagnostics, cir_frequency_response, stable_seed
from benchmark_3gpp_v1 import build_observation
from H_Ising_ensemble_snr import spins_to_symbols


class ProtocolTests(unittest.TestCase):
    def test_rank_uses_the_full_bank(self):
        # The first 256 matrices have rank one. The other 257 have rank two.
        h = np.tile(np.eye(2, dtype=np.complex64), (513, 1, 1))
        h[:256, 1, 1] = 0
        stats = channel_diagnostics(h)
        self.assertEqual(stats["diagnostic_frames"], 513)
        self.assertAlmostEqual(stats["effective_rank_median"], 2.0)
        self.assertEqual(stats["numerical_rank_median"], 2.0)

    def test_effective_rank_uses_squared_singular_values(self):
        h = np.diag([1.0, 2.0])[None, :, :]
        expected = np.exp(-0.2 * np.log(0.2) - 0.8 * np.log(0.8))
        self.assertAlmostEqual(channel_diagnostics(h)["effective_rank_median"], expected)

    def test_single_user_axis_mapping(self):
        a=np.arange(2*3*4*2).reshape(2,1,3,1,4,2,1).astype(complex)
        tau=np.zeros((2,1,1,2))
        h=cir_frequency_response(a,tau,np.zeros(2),False)
        np.testing.assert_array_equal(h,a[:,0,:,0,:,:,0].sum(axis=-1))

    def test_multiuser_delay_phase(self):
        a=np.ones((2,1,3,4,1,2,1),complex)
        tau=np.zeros((2,1,4,2));tau[:,:,:,1]=.5
        h=cir_frequency_response(a,tau,np.array([0,1]),True)
        np.testing.assert_allclose(h[0],2.,atol=1e-6)
        np.testing.assert_allclose(h[1],0.,atol=1e-6)

    def test_paired_observations(self):
        h=np.ones((128,3,2),np.complex64)
        he,y0,q0,nv0=build_observation(h,64,10,123)
        _,y1,q1,nv1=build_observation(h,64,20,123)
        np.testing.assert_array_equal(q0,q1)
        x=np.stack([spins_to_symbols(q,2,64) for q in q0])
        signal=np.einsum('trn,tn->tr',h,x)
        np.testing.assert_allclose(y0-signal,(y1-signal)*np.sqrt(10),rtol=1e-5,atol=1e-5)
        self.assertAlmostEqual(nv0/nv1,10)
        np.testing.assert_array_equal(he,h)

    def test_seed_is_stable_and_scenario_specific(self):
        self.assertEqual(stable_seed(7,'su',16),stable_seed(7,'su',16))
        self.assertNotEqual(stable_seed(7,'su',16),stable_seed(7,'mu',16))

if __name__=='__main__':unittest.main()
