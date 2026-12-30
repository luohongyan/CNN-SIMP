"""Invariants of the perforated-cylinder design, adjoint and output metrics."""
import unittest

import numpy as np

from cnnsimp.shim.physics import (
    NL, NZ, PEAK, ROI_RADIUS, TARGETS, VF, Problem, connectivity, design_mask,
    discretize, roi_points, target_field,
)


class ShimTests(unittest.TestCase):
    def test_targets_and_sampling(self):
        self.assertEqual((len(roi_points(9)), len(roi_points(13))), (257, 925))
        points = ROI_RADIUS * np.vstack((np.eye(3), (1 - np.eye(3))/np.sqrt(2)))
        for name, (signs, _) in TARGETS.items():
            bz = target_field(name, points)
            self.assertAlmostEqual(np.abs(bz).max(), PEAK)
            for axis, parity in enumerate((-signs[0], -signs[1], signs[2])):
                reflected = points.copy()
                reflected[:, axis] *= -1
                np.testing.assert_allclose(target_field(name, reflected), parity*bz)

    def test_window_and_volume(self):
        allowed = design_mask()
        self.assertEqual(int(allowed.sum()), 2320)
        density = np.random.default_rng(4).random((NL, NZ))
        binary = discretize(density, allowed)
        self.assertEqual(int(binary.sum()), 464)
        self.assertFalse(np.any(binary & ~allowed))
        self.assertGreaterEqual(density[binary].min(), density[allowed & ~binary].max())

    def test_connectivity_requires_shared_edges(self):
        mask = np.zeros((NL, NZ), bool)
        mask[:NL//2, -1] = True
        mask[NL//2:, -2] = True
        self.assertFalse(connectivity(mask)["source_ground_connected"])
        mask[NL//2, -1] = True
        mask[0, 0] = True
        self.assertAlmostEqual(connectivity(mask)["source_ground_copper_fraction"],
                               (NL+1)/(NL+2))

    def test_adjoint_and_calibration(self):
        problem = Problem("2xy")
        rng = np.random.default_rng(12)
        density = rng.uniform(0.17, 0.25, (NL, NZ))*problem.allowed
        direction = rng.normal(size=density.shape)*problem.allowed
        step = 1e-6
        grad = problem.objective(density)[1]
        plus = problem.objective(density + step*direction)[0]
        minus = problem.objective(density - step*direction)[0]
        np.testing.assert_allclose((plus-minus)/(2*step), np.sum(grad*direction), rtol=1e-5)
        binary = np.zeros((NL, NZ), bool)
        metrics, _ = problem.evaluate_binary(binary)
        self.assertEqual(metrics["status"], "disconnected")
        binary[:, -3:] = True
        metrics, arrays = problem.evaluate_binary(binary)
        self.assertEqual(metrics["status"], "evaluated")
        self.assertAlmostEqual(metrics["dissipated_power_W"],
                               metrics["current_A"]**2*metrics["resistance_ohm"])
        peak = np.max(np.abs(arrays["target_T"]))
        residual = np.max(np.abs(arrays["prediction_T"]-arrays["target_T"]))
        self.assertAlmostEqual(metrics["max_field_residual_percent"], 100*residual/peak)

    def test_projection_and_implicit_gradient(self):
        import tensorflow as tf
        from cnnsimp.shim.network import project

        allowed = tf.constant(design_mask(), tf.float32)
        x = tf.constant(np.random.default_rng(9).normal(size=(NL, NZ)), tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(x)
            rho = project(x, allowed, 8.)
            mean = tf.reduce_sum(rho)/tf.reduce_sum(allowed)
        self.assertAlmostEqual(float(mean), VF, places=6)
        self.assertTrue(np.all(rho.numpy()[~design_mask()] == 0.))
        np.testing.assert_allclose(tape.gradient(mean, x).numpy(), 0., atol=1e-7)


if __name__ == "__main__":
    unittest.main()
