"""Regression checks for the cylindrical coil study protocols and sheet energy."""
import unittest
from itertools import product

import numpy as np
from scipy.spatial.distance import cdist

from cnnsimp.cylinder.__main__ import settings
from cnnsimp.cylinder.physics import GEOMETRIES, Problem, WIRING


def direct_inductance(problem, mask, info):
    """Independent Cartesian double sum over a small test surface."""
    m = problem.mesh
    sheet = problem.thickness * problem.sigma(mask.ravel())[:, None]
    sheet = sheet * (info["V"][m.elem] @ problem.Bl.T) * info["Vin"]
    area = m.Ae / 9
    points, vectors = [], []
    for i in np.flatnonzero(mask):
        for di, dj in product((-1, 0, 1), repeat=2):
            theta = (m.el_l[i] + di * m.dl / 3) / m.radius
            if problem.axis == "x":
                theta -= np.pi / 2
            x, y = np.cos(theta), np.sin(theta)
            pos = np.array([m.radius * x, m.radius * y, m.el_z[i] + dj * m.dz / 3])
            jl, jz = sheet[i]
            vec = np.array([-y * jl, x * jl, jz]) * area
            for flip in product((1, -1), repeat=3):
                sign = np.prod([w for w, f in zip(WIRING[problem.axis], flip) if f < 0])
                points.append(pos * flip)
                vectors.append(vec * flip * sign)
    v = np.array(vectors)
    distance = np.sqrt(cdist(points, points, "sqeuclidean") + area / np.pi)
    return 1e-7 * np.sum((v @ v.T) / distance) / info["current"]**2


class CylinderUpdateTest(unittest.TestCase):
    def test_protocols(self):
        for scale, axis in product(("large", "compact"), "xyz"):
            with self.subTest(scale=scale, axis=axis):
                args = ["--scale", scale, "--axis", axis]
                main = settings(args)
                repeat = settings(args + ["--protocol", "repeat"])
                expected = ("nodal", 24, .01) if scale == "large" else (
                    "element", 40 if axis == "z" else 16, .001
                )
                self.assertEqual((main.decoder, main.channels, main.learning_rate), expected)
                self.assertEqual((main.steps, main.seed, repeat.seed), (480, 13, 2))
                self.assertEqual(vars(repeat), dict(vars(main), protocol="repeat", seed=2))

    def test_adam_selection(self):
        from cnnsimp.cylinder.network import optimize

        class Trials:
            axis = "x"
            volume_fraction = 0.10

            def __init__(self, values):
                self.values = iter(values)

            def evaluate(self, density, *, optimization_trial):
                value = next(self.values)
                return value, np.zeros_like(density), {"Q": np.sign(value)}

        args = settings(["--protocol", "repeat", "--smoke", "--steps", "4"])
        _, trace, info = optimize(Trials([2., -1., .5, 1.]), args)
        self.assertEqual(trace, [("Adam", v) for v in (2., -1., .5, 1.)])
        self.assertEqual(info["excluded_indices"], [1])
        self.assertEqual(info["best_index"], 2)
        self.assertEqual(info["evaluations"], args.steps)
        self.assertIsNone(info["numerical_stop"])
        with self.assertWarnsRegex(RuntimeWarning, "Nonfinite"):
            _, _, stopped = optimize(Trials([1., np.nan]), args)
        self.assertEqual(stopped["best_index"], 0)
        self.assertIsNotNone(stopped["numerical_stop"])
        with self.assertRaisesRegex(ArithmeticError, "No finite positive"):
            optimize(Trials([-1.] * args.steps), args)

    def test_edge_contact(self):
        p = Problem("x", GEOMETRIES["large"], 8, 4, 5)
        mask = np.zeros((8, 4), dtype=bool)
        mask[1:, -1] = True
        self.assertEqual(p.connectivity(mask), (1, 0.0))
        mask[0, -1] = True
        self.assertEqual(p.connectivity(mask), (1, 1.0))

    def test_neumann_sum(self):
        for axis in "xyz":
            with self.subTest(axis=axis):
                p = Problem(axis, GEOMETRIES["compact"], 4, 3, 5)
                mask = np.ones((4, 3))
                mask[1, 1] = 0
                info = p.evaluate(mask.ravel(), want_grad=False)[2]
                reference = direct_inductance(p, mask, info)
                metrics, _ = p.metrics(mask, grid=7, electrical=True)
                np.testing.assert_allclose(metrics["inductance_uH"], 1e6 * reference, rtol=1e-10)
                expected = p.geometry.gradient_T_m**2 / (2 * metrics["magnetic_energy_J"])
                np.testing.assert_allclose(metrics["FoM_T2_m2_J"], expected, rtol=1e-12)

    def test_nodal_projection(self):
        import tensorflow as tf
        from cnnsimp.cylinder.network import fixed_volume_nodes, element_density

        logits = tf.Variable(tf.reshape(tf.linspace(-1., 1., 45), (9, 5)))
        with tf.GradientTape() as tape:
            elements = element_density(fixed_volume_nodes(logits, 0.1, 2.))
            value = tf.reduce_sum(elements**2)
        grad = tape.gradient(value, logits)
        self.assertAlmostEqual(float(tf.reduce_mean(elements)), 0.1, places=6)
        self.assertAlmostEqual(float(tf.reduce_sum(grad)), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
