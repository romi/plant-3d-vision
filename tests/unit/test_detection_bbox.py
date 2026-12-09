#!/usr/bin/env python3
"""Unit tests for the YOLO-detection bounding-box carve logic.

Synthesises a vertical cylinder surrounded by pinhole cameras, projects its 2D
bounding boxes, and checks that the visual-hull carve recovers the cylinder's
axis-aligned bounding box. Uses the CUDA ``Backprojection`` (skipped if no GPU).
"""
import unittest

import numpy as np

from plant3dvision.voxel_cuda import Backprojection


def camera_looking_at(eye, target):
    """Return (rotmat, tvec) of a pinhole camera located at ``eye`` looking at ``target``."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    rot = np.vstack([right, up, forward])  # world -> camera
    tvec = -rot @ eye
    return rot.astype(np.float32), tvec.astype(np.float32)


def project_points(points, intrinsics, rot, tvec):
    """Project 3D points (N,3) to 2D pixels using a pinhole model."""
    cam = points @ rot.T + tvec
    fx, fy, cx, cy = intrinsics
    u = fx * cam[:, 0] / cam[:, 2] + cx
    v = fy * cam[:, 1] / cam[:, 2] + cy
    return np.column_stack([u, v])


def carve_bbox(masks, camera_metadata, origin, shape, voxel_size, threshold=0.85):
    """Replicate the volume step of ``bounding_box_from_detection``.

    Back-projects the masks with the ``averaging`` method, remaps the result to
    ``[0, 1]`` and returns the world-space bounds of the voxels above ``threshold``.
    """
    from plant3dvision.tasks.voxel_reconstruction import remap_averaging
    from plant3dvision.voxel_cuda import Backprojection

    bp = Backprojection(shape=list(shape), origin=list(origin),
                        voxel_size=float(voxel_size), method="averaging", log=True)
    vol = bp.process_fileset(masks, camera_metadata, invert=False)
    vol = remap_averaging(vol)
    occupied = np.argwhere(np.asarray(vol) >= threshold)
    mins = origin + (occupied.min(axis=0) * voxel_size)
    maxs = origin + ((occupied.max(axis=0) + 1) * voxel_size)
    return np.array([mins, maxs])  # shape (2, 3) -> (min, max) per axis


class TestDetectionBBox(unittest.TestCase):

    def _cylinder(self, radius, height, n_pts=4000):
        rng = np.random.default_rng(0)
        zs = rng.uniform(0, height, n_pts)
        thetas = rng.uniform(0, 2 * np.pi, n_pts)
        return np.column_stack([radius * np.cos(thetas), radius * np.sin(thetas), zs])

    def test_visual_hull_recovery(self):
        radius, height = 40.0, 150.0
        pts = self._cylinder(radius, height)

        img_w = img_h = 1000
        cx = cy = 500.0
        fx = fy = 1200.0
        intrinsics = np.array([fx, fy, cx, cy], dtype=np.float32)

        cam_radius = 500.0
        n_views = 12
        masks, camera_metadata = {}, {}
        for i in range(n_views):
            ang = 2 * np.pi * i / n_views
            eye = [cam_radius * np.cos(ang), cam_radius * np.sin(ang), height / 2]
            rot, tvec = camera_looking_at(eye, [0, 0, height / 2])
            uv = project_points(pts, intrinsics, rot, tvec)
            u0, u1 = int(uv[:, 0].min()), int(uv[:, 0].max())
            v0, v1 = int(uv[:, 1].min()), int(uv[:, 1].max())
            mask = np.zeros((img_h, img_w), dtype=np.uint8)
            mask[v0:v1 + 1, u0:u1 + 1] = 255
            masks[f"img_{i}"] = mask
            camera_metadata[f"img_{i}"] = {
                "intrinsics": intrinsics, "rotmat": rot, "tvec": tvec,
            }

        # Carve grid spanning the cylinder with margins.
        voxel_size = 5.0
        origin = np.array([-radius - 60, -radius - 60, -60], dtype=np.float32)
        shape = [int((2 * (radius + 60)) / voxel_size),
                 int((2 * (radius + 60)) / voxel_size),
                 int((height + 120) / voxel_size)]
        bbox = carve_bbox(masks, camera_metadata, origin, shape, voxel_size)

        expected_min = np.array([-radius, -radius, 0.0])
        expected_max = np.array([radius, radius, height])
        # Occupied voxel centres are offset by half a voxel from the true surface.
        tol = voxel_size
        np.testing.assert_allclose(bbox[0], expected_min, atol=2 * tol)
        np.testing.assert_allclose(bbox[1], expected_max, atol=2 * tol)


if __name__ == '__main__':
    unittest.main()
