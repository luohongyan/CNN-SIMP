"""Regression checks for terminal contact and local Joule loss."""
import unittest

import numpy as np

from cnnsimp.breast.design import calibrate
from cnnsimp.breast.mapping import source_ground_connectivity
from cnnsimp.breast.physics import BreastProblem, VF


class BreastUpdateTests(unittest.TestCase):
    def test_terminal_must_share_an_edge(self):
        p = BreastProblem(nphi=16, nth=8, n_roi=5)
        layout = np.zeros((p.np_, p.nt))
        first = len(p.D1) - 1
        layout[first:, -1] = 1.0  # The first occupied edge starts at the feed endpoint.
        report, field = calibrate(p, layout, binary=True)
        self.assertEqual(report["components_at_0p5"], 1)
        self.assertFalse(report["source_ground_connected"])
        self.assertIsNone(field)
        layout[first - 1, -1] = 1.0
        report = source_ground_connectivity(p, layout)
        self.assertTrue(report["source_ground_connected"])
        self.assertEqual(report["connected_copper_fraction"], 1.0)

    def test_local_conductance_and_adjoint(self):
        p = BreastProblem(nphi=16, nth=8, n_roi=5, conductance="joule")
        p.evaluate(np.full(p.ne, VF), want_grad=False)
        rng = np.random.default_rng(731)
        rho = rng.uniform(0.2, 0.7, p.ne)
        _, grad, state = p.evaluate(rho)
        stiffness, voltage = p.solve_fem(p.sigma(rho))
        terminal_current = (stiffness @ voltage)[p.D1].sum()
        self.assertGreater(state["Q"], 0.0)
        np.testing.assert_allclose(state["Q"], terminal_current, rtol=1e-9)
        direction = rng.normal(size=p.ne)
        h = 1e-6
        up = p.evaluate(rho + h * direction, want_grad=False)[0]
        down = p.evaluate(rho - h * direction, want_grad=False)[0]
        np.testing.assert_allclose(grad @ direction, (up - down) / (2 * h), rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
