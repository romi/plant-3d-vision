import os
import tempfile
import unittest

import matplotlib

matplotlib.use("Agg")
import numpy as np
import matplotlib.pyplot as plt

from plant3dvision.plots3d import (
    plot_cameras,
    plot_sparse_pointcloud,
    points_and_colors_from_points_dict,
)


class TestPointsAndColors(unittest.TestCase):
    def test_roundtrip(self):
        points = np.array([[1.0, 2.0, 3.0], [-1.0, 0.0, 5.0]], dtype=np.float32)
        colors = np.array([[10, 20, 30], [200, 210, 220]], dtype=np.uint8)
        d = {str(i): {"xyz": points[i].tolist(), "rgb": colors[i].tolist()} for i in range(len(points))}

        out_points, out_colors = points_and_colors_from_points_dict(d)

        np.testing.assert_allclose(out_points, points)
        np.testing.assert_array_equal(out_colors, colors)
        self.assertEqual(out_points.dtype, np.float32)
        self.assertEqual(out_colors.dtype, np.uint8)


class TestPlotCameras(unittest.TestCase):
    def setUp(self):
        self.fig, self.ax = plt.subplots(subplot_kw={"projection": "3d"})

    def tearDown(self):
        plt.close(self.fig)

    def test_centres_and_directions(self):
        # Identity rotation, camera at +2 on z looking along +z:
        images = {"img0": {"rotmat": np.eye(3).tolist(), "tvec": [0.0, 0.0, -2.0]}}
        centres = plot_cameras(self.ax, images, scale=1.0)

        self.assertEqual(centres.shape, (1, 3))
        np.testing.assert_allclose(centres[0], [0.0, 0.0, 2.0])


class TestPlotSparsePointcloud(unittest.TestCase):
    def test_with_cameras_saves_figure_and_covers_centre(self):
        rng = np.random.default_rng(0)
        points = rng.normal(scale=0.1, size=(50, 3)).astype(np.float32)
        colors = rng.integers(0, 256, size=(50, 3), dtype=np.uint8)
        # Camera far from the cloud so the union extent is dominated by the centre.
        images = {"img0": {"rotmat": np.eye(3).tolist(), "tvec": [0.0, 0.0, -10.0]}}

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sparse.png")
            fig = plot_sparse_pointcloud(points, colors, images=images, save_path=path)

            self.assertGreater(os.path.getsize(path), 1000)
            ax = fig.axes[0]
            centre = -np.eye(3) @ np.array([0.0, 0.0, -10.0])
            self.assertLessEqual(ax.get_zlim()[0], centre[2])
            self.assertGreaterEqual(ax.get_zlim()[1], centre[2])
            plt.close(fig)

    def test_without_cameras(self):
        points = np.zeros((3, 3), dtype=np.float32)
        colors = np.full((3, 3), 128, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sparse.png")
            fig = plot_sparse_pointcloud(points, colors, save_path=path)
            self.assertGreater(os.path.getsize(path), 1000)
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
