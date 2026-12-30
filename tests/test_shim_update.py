"""Terminal, symmetry and adjoint tests for the five shim targets."""
import unittest

import numpy as np

from cnnsimp.shim.physics import CENTERED, TWO_BANDS, NL, NZ, Problem, connectivity


class UpdatedShimTests(unittest.TestCase):
    def test_point_contact_is_insufficient(self):
        mask = np.zeros((NL, NZ), bool)
        mask[8:, -1] = True
        self.assertFalse(connectivity(mask)["source_ground_connected"])
        mask[7, -1] = True
        self.assertTrue(connectivity(mask)["source_ground_connected"])

    def test_mirror_pairs_and_gradient(self):
        for name in (CENTERED, TWO_BANDS):
            with self.subTest(name=name):
                problem = Problem(name)
                rng = np.random.default_rng(3)
                rho = problem.allowed*rng.uniform(.16, .24, (NL, NZ))
                mask = problem.discretize(rho)
                self.assertEqual(int(mask.sum()), 464)
                self.assertFalse((mask & ~problem.allowed).any())
                np.testing.assert_array_equal(mask, mask[::-1])
                if name == TWO_BANDS:
                    self.assertFalse(problem.allowed[:, 19].any())
                delta = rng.normal(size=rho.shape)*problem.allowed
                h = 1e-6
                fd = (problem.objective(rho+h*delta)[0]-problem.objective(rho-h*delta)[0])/(2*h)
                ad = np.sum(delta*problem.objective(rho)[1])
                np.testing.assert_allclose(fd, ad, rtol=1e-5)

    def test_two_independent_currents(self):
        problem = Problem(TWO_BANDS)
        mask = np.zeros((NL, NZ), bool)
        mask[:, 13:17] = True
        self.assertEqual(problem.evaluate_binary(mask)[0]["status"], "disconnected")
        mask[:, 23:26] = True
        metrics, data = problem.evaluate_binary(mask)
        self.assertEqual(metrics["status"], "evaluated")
        self.assertEqual(metrics["source_ground_copper_fraction"], 1.)
        amps = np.array(metrics["band_current_A"])
        self.assertEqual(amps.shape, (2,))
        self.assertAlmostEqual(metrics["dissipated_power_W"],
                               (amps**2) @ metrics["band_resistance_ohm"])
        self.assertEqual(data["prediction_T"].shape, (925,))

    def test_selection_rules(self):
        from cnnsimp.shim.network import settings
        self.assertEqual(settings("2xy", "main"), (1000, 0., "power"))
        self.assertEqual(settings("xz", "main"), (1000, 0., "sharp"))
        for name in ("2xy", "xz", "yz", CENTERED, TWO_BANDS):
            self.assertEqual(settings(name, "repeat"), settings(name, "main"))
        for name in ("yz", CENTERED, TWO_BANDS):
            self.assertEqual(settings(name, "main"), (800, .005, "last200"))
        self.assertEqual(settings("2xy", "common"), (800, .005, "last200"))


if __name__ == "__main__":
    unittest.main()
