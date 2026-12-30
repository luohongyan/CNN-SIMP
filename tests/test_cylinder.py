"""Check the cylindrical FEM, its adjoint, symmetry and postprocessing."""

import unittest

import numpy as np

from cnnsimp.cylinder.physics import GEOMETRIES, Problem, SIGMA_CU


class CylinderTest(unittest.TestCase):
    def test_adjoint(self):
        rng = np.random.default_rng(41)
        rho = rng.uniform(0.22, 0.47, size=80)
        direction = rng.normal(size=80)
        direction /= np.linalg.norm(direction)
        h = 1e-5
        for axis in "xyz":
            with self.subTest(axis=axis):
                problem = Problem(axis, GEOMETRIES["compact"], 10, 8, 5)
                _, grad, _ = problem.evaluate(rho)
                plus = problem.evaluate(rho + h * direction, want_grad=False)[0]
                minus = problem.evaluate(rho - h * direction, want_grad=False)[0]
                np.testing.assert_allclose(
                    grad @ direction, (plus - minus) / (2 * h), rtol=1e-5, atol=1e-7
                )

    def test_connectivity(self):
        problem = Problem("z", GEOMETRIES["compact"], 8, 8, 5)
        mask = np.zeros((8, 8), dtype=bool)
        self.assertEqual(problem.connectivity(mask), (0, 0))
        mask[:4, 2] = True
        mask[4:, 3] = True
        self.assertEqual(problem.connectivity(mask), (2, 0))
        mask[4:, 2] = True
        mask[6, 6] = True
        self.assertEqual(problem.connectivity(mask), (2, 12 / 13))

    def test_sheet_resistance_and_power(self):
        for name, geometry in GEOMETRIES.items():
            with self.subTest(scale=name):
                problem = Problem("z", geometry, 16, 8, 7)
                metrics, fields = problem.metrics(np.ones((16, 8)), grid=9)
                # Unit aspect ratio in radius-normalized axial coordinates.
                expected = np.pi / (2 * SIGMA_CU * geometry.thickness_m)
                self.assertAlmostEqual(metrics["resistance_octant_ohm"] / expected, 1.0)
                self.assertAlmostEqual(
                    metrics["power_W"]
                    / (8 * metrics["current_octant_A"] ** 2 * expected),
                    1.0,
                )
                field = fields["field_T"]
                np.testing.assert_allclose(field, -field[::-1], atol=1e-14)

    def test_projection(self):
        import tensorflow as tf
        from cnnsimp.cylinder.network import fixed_volume_elements, cone_filter

        logits = tf.Variable(tf.linspace(-2.0, 2.0, 64))
        with tf.GradientTape() as tape:
            density = fixed_volume_elements(logits, 0.1, beta=2.0)
            loss = tf.reduce_sum(density**2)
        grad = tape.gradient(loss, logits)
        self.assertAlmostEqual(float(tf.reduce_mean(density)), 0.1, places=6)
        self.assertAlmostEqual(float(tf.reduce_sum(grad)), 0.0, places=5)
        np.testing.assert_allclose(cone_filter(tf.ones((8, 8)), 2.0).numpy(), 1.0)


if __name__ == "__main__":
    unittest.main()
