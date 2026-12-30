"""The shared plotter reads stored surface coordinates and masks cutouts."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cnnsimp.plot import read_run, render


class PlotTest(unittest.TestCase):
    def test_layout_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            density = np.array([[0.0, 0.8, 0.2], [0.6, 0.3, 0.1]])
            np.savez_compressed(run / "result.npz", density=density,
                                binary=density >= 0.5, allowed=density > 0)
            (run / "metrics.json").write_text(json.dumps({"target": "2xy"}), encoding="utf-8")
            title, grids = read_run(run)
            self.assertIn("2xy", title)
            self.assertEqual(grids[0].shape, (3, 2))
            self.assertTrue(grids[0].mask[0, 0])
            self.assertAlmostEqual(grids[0][1, 0], 0.8)
            self.assertTrue(grids[1][1, 0])
            render([run], run / "preview.png")
            self.assertEqual((run / "preview.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
