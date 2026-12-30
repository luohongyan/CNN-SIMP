"""Numerical checks for the curved bilateral coil."""
import unittest

import numpy as np

from cnnsimp.breast.decoder import HoyerDecoder
from cnnsimp.breast.design import calibrate, optimize
from cnnsimp.breast.mapping import (
    area_binary,
    area_project,
    area_projection_pullback,
    normalized_area_weights,
    source_ground_connectivity,
)
from cnnsimp.breast.physics import BreastProblem, VF


class BreastTests(unittest.TestCase):
    def setUp(self):
        self.problem = BreastProblem(nphi=16, nth=8, n_roi=5)
        self.shape = self.problem.np_, self.problem.nt
        self.rng = np.random.default_rng(7)

    def test_copper_area_and_binary_tolerance(self):
        weights = normalized_area_weights(self.problem)
        density = area_project(self.rng.normal(size=self.shape), VF, weights)
        self.assertAlmostEqual(weights @ density.ravel(), VF, places=13)
        binary = area_binary(self.problem, density)
        self.assertTrue(np.isin(binary, [0.0, 1.0]).all())
        self.assertLessEqual(abs(weights @ binary.ravel() - VF), weights.max() / 2 + 1e-14)

    def test_projected_adjoint(self):
        p = self.problem
        p.evaluate(np.full(p.ne, VF), want_grad=False)
        w = normalized_area_weights(p)
        z = self.rng.normal(scale=0.15, size=p.ne)
        direction = self.rng.normal(size=p.ne)
        density = area_project(z, VF, w)
        _, gradient, _ = p.evaluate(density)
        derivative = area_projection_pullback(gradient, density, w) @ direction

        def f(h):
            return p.evaluate(area_project(z + h * direction, VF, w), want_grad=False)[0]

        h = 1e-5
        finite_difference = (f(h) - f(-h)) / (2 * h)
        np.testing.assert_allclose(derivative, finite_difference, rtol=2e-5, atol=1e-7)

    def test_decoder_latent_gradient(self):
        decoder = HoyerDecoder(*self.shape, seed=0)
        v = self.rng.normal(size=self.shape)
        decoder.forward()
        g = decoder.backward(v)["z"]
        z = decoder.params["z"].copy()
        direction = self.rng.normal(size=z.shape)

        def f(h):
            decoder.params["z"] = z + h * direction
            return np.sum(decoder.forward() * v)

        h = 1e-6
        np.testing.assert_allclose(g @ direction, (f(h) - f(-h)) / (2 * h), rtol=2e-5)

    def test_connectivity_and_calibration(self):
        layout = np.zeros(self.shape)
        layout[:-1, -1] = 1.0
        layout[-1, -2] = 1.0  # Only a corner contact.
        report, field = calibrate(self.problem, layout, binary=True)
        self.assertFalse(report["source_ground_connected"])
        self.assertIsNone(field)
        layout[-1, -1] = 1.0
        self.assertEqual(
            source_ground_connectivity(self.problem, layout)["connected_copper_fraction"], 1.0
        )
        report, field = calibrate(self.problem, layout, binary=True)
        self.assertTrue(report["valid"])
        self.assertAlmostEqual(field @ (field - self.problem.Bzobj), 0.0, places=14)
        power = report["current_A"] ** 2 * report["full_coil_resistance_mohm"] * 1e-3
        self.assertAlmostEqual(power, report["full_coil_power_W"])

    def test_two_updates(self):
        rho, history, _ = optimize(self.problem, steps=2, seed=0)
        self.assertEqual(rho.shape, self.shape)
        self.assertEqual(history[-1]["iteration"], 1)
        self.assertTrue(np.isfinite(history[-1]["objective"]))


if __name__ == "__main__":
    unittest.main()
