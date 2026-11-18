#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
3D point-cloud plotting helpers.

This module is deliberately independent of ``plant3dvision.tasks`` so that both
the ``Voxels`` and ``Colmap`` tasks can use it without creating an import cycle.

It relies only on ``numpy`` and ``matplotlib``.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers the "3d" projection)

# Type aliases
Points3D = np.ndarray[tuple[int, int], np.dtype[np.float32]]  # (n_points, 3)
Colors = np.ndarray[tuple[int, int], np.dtype[np.uint8]]  # (n_points, 3)


def points_and_colors_from_points_dict(points_dict: dict) -> tuple[Points3D, Colors]:
    """
    Extracts 3D points and their corresponding RGB colors from a dictionary and returns them as separate arrays.

    This function processes a dictionary where each key-value pair represents a 3D point. The value contains coordinates
    and color information in specified fields. It parses the inputs, converts them to appropriate numpy arrays, and splits
    the data into two outputs: 3D coordinates and RGB color values.

    Parameters
    ----------
    points_dict : dict
        A dictionary containing 3D points information. Each key-value pair represents a point where the value is a
        dictionary with the following keys:
        - "xyz" : list of 3 floats
            The (x, y, z) coordinates of the point in 3D space.
        - "rgb" : list of 3 integers
            The corresponding RGB color of the point, where each value is in the range [0, 255].

    Returns
    -------
    tuple of (ndarray, ndarray)
        A tuple containing the following two numpy arrays:
        - ndarray of shape (n_points, 3) and dtype np.float32
            Array of 3D points where each row corresponds to the (x, y, z) coordinates of a point.
        - ndarray of shape (n_points, 3) and dtype np.uint8
            Array of RGB values where each row corresponds to the (r, g, b) color of a point.
    """
    n_points = len(points_dict)
    points3d = np.zeros((n_points, 3), dtype=np.float32)
    colors = np.zeros((n_points, 3), dtype=np.uint8)

    for i, point_info in enumerate(points_dict.values()):
        xyz = np.array(point_info["xyz"], dtype=np.float32)
        rgb = np.array(point_info["rgb"], dtype=np.uint8)
        points3d[i, :] = xyz[:]
        colors[i, :] = rgb[:]
    return points3d, colors


def make_pointcloud_figure(
        points: Points3D,
        colors: Colors,
        *,
        figsize: tuple[int, int] = (10, 8),
        elev: float = 30,
        azim: float = 45,
        point_size: float = 1.0,
        marker: str = "s",
        title: str | None = None,
) -> tuple[plt.Figure, Axes3D]:
    """Create a 3D figure and axes, and fill it with a coloured point cloud.

    Parameters
    ----------
    points : numpy.ndarray
        3D coordinates of the points, array of shape ``(n, 3)``.
    colors : numpy.ndarray
        Corresponding RGB colours (0-255), array of shape ``(n, 3)`` and dtype uint8.
    figsize : tuple, optional
        Size of the generated figure ``(width, height)`` in inches.
    elev, azim : float, optional
        Elevation and azimuth angles that define the **isometric** view.
    point_size : float, optional
        Marker size for the scatter plot.
    marker : str, optional
        Marker style for the scatter plot.
    title : str or None, optional
        Optional axes title.

    Returns
    -------
    tuple
        The created ``(figure, axes)`` pair.
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=colors.astype(np.float32) / 255.0,
        s=point_size,
        marker=marker,
        depthshade=False,
    )
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    if title is not None:
        ax.set_title(title)
    return fig, ax


def set_equal_limits(
        ax,
        points,
        *,
        extra=None,
        center="auto",
        factor: float = 0.5,
) -> None:
    """Set equal-length limits on the three axes so the scene is not distorted.

    Parameters
    ----------
    ax : mpl_toolkits.mplot3d.Axes3D
        The 3D axes to update.
    points : numpy.ndarray
        Reference point cloud, array of shape ``(n, 3)``.
    extra : numpy.ndarray or None, optional
        Additional points (e.g. camera centres) to include in the extent.
    center : str or array-like, optional
        ``"auto"`` centers on the midpoint of the point bounding box; otherwise an
        explicit ``(x, y, z)`` center.
    factor : float, optional
        Half-width of each axis as a fraction of the maximum point extent.
    """
    pts = np.asarray(points) if extra is None else np.vstack([points, np.asarray(extra)])
    extent = float(np.ptp(pts, axis=0).max()) or 1.0
    if isinstance(center, str) and center == "auto":
        c = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
    else:
        c = np.asarray(center, dtype=float)
    half_range = factor * extent
    ax.set_xlim(c[0] - half_range, c[0] + half_range)
    ax.set_ylim(c[1] - half_range, c[1] + half_range)
    ax.set_zlim(c[2] - half_range, c[2] + half_range)


def _save_or_show(fig: plt.Figure, save_path: str | None) -> None:
    """Finalise the figure layout, then save it or show it."""
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    else:
        plt.show()


def plot_pointcloud_with_bbox(
        points: Points3D,
        colors: Colors,
        bbox: dict,
        *,
        figsize: tuple[int, int] = (10, 8),
        elev: float = 30,  # elevation angle for isometric view
        azim: float = 45,  # azimuth angle for isometric view
        point_size: float = 0.1,
        save_path: str | None = None,
) -> plt.Figure:
    """
    Plot a coloured 3-D point cloud together with a semi-transparent bounding box.

    Parameters
    ----------
    points : numpy.ndarray
        3-D coordinates of the points, array of shape ``(n, 3)``.
    colors : numpy.ndarray
        Corresponding RGB colours (0-255), array of shape ``(n, 3)`` and dtype uint8.
        They will be normalised to ``[0, 1]`` for Matplotlib.
    bbox : dict
        Dictionary with keys ``'x'``, ``'y'``, ``'z'``.  Each value is a two-element tuple
        ``(min, max)`` that defines the extents of the box along that axis.
    figsize : tuple, optional
        Size of the generated figure ``(width, height)`` in inches.
    elev, azim : float, optional
        Elevation and azimuth angles that define the **isometric** view.
    point_size : float, optional
        Marker size for the scatter plot.
    save_path : str or None, optional
        If provided, the figure is saved to this path (e.g. ``"scene.png"``).

    Returns
    -------
    matplotlib.figure.Figure
        The created figure
    """
    fig, ax = make_pointcloud_figure(
        points, colors, figsize=figsize, elev=elev, azim=azim, point_size=point_size
    )

    # Build the 8 corners of the bounding box
    x0, x1 = bbox["x"]
    y0, y1 = bbox["y"]
    z0, z1 = bbox["z"]
    corners = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ]
    )

    # Plot the 12 edges of the box (wire-frame) with alpha=0.5
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # bottom rectangle
        (4, 5), (5, 6), (6, 7), (7, 4),  # top rectangle
        (0, 4), (1, 5), (2, 6), (3, 7),  # vertical edges
    ]
    for i, j in edges:
        xs, ys, zs = zip(corners[i], corners[j])
        ax.plot(xs, ys, zs, color="k", linewidth=1.5, alpha=0.5)

    set_equal_limits(
        ax, points,
        center=[(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2],
        factor=0.5,
    )
    _save_or_show(fig, save_path)
    return fig


def plot_pointcloud_with_clusters(
        points: Points3D,
        labels: np.ndarray,
        centroids: np.ndarray,
        centre: np.ndarray,
        *,
        figsize: tuple[int, int] = (10, 8),
        elev: float = 30,  # elevation angle for isometric view
        azim: float = 45,  # azimuth angle for isometric view
        point_size: float = 1.0,
        centroid_size: float = 80.0,
        centre_size: float = 150.0,
        save_path: str | None = None,
) -> plt.Figure:
    """
    Visualise a 3-D point-cloud coloured by clustering labels.

    Parameters
    ----------
    points : numpy.ndarray
        XYZ coordinates of the point cloud, array of shape ``(N, 3)``.
    labels : numpy.ndarray
        Integer cluster labels for each point (``-1`` denotes noise), array of shape ``(N,)``.
    centroids : numpy.ndarray
        XYZ coordinates of the computed cluster centroids, array of shape ``(K, 3)``, where
        ``K`` is the number of clusters.
    centre : numpy.ndarray
        Global centre point (e.g. the mean of the whole cloud), array of shape ``(3,)``.
    figsize : tuple, optional
        Size of the generated figure (width, height) in inches.
    elev, azim : float, optional
        Elevation and azimuth angles that define the **isometric** view.
    point_size : float, optional
        Marker size for the cloud points.
    centroid_size : float, optional
        Marker size for the centroids.
    centre_size : float, optional
        Marker size for the global centre.
    save_path : str or None, optional
        If provided, the figure is saved to this path (e.g. ``"scene.png"``).

    Returns
    -------
    matplotlib.figure.Figure
        The created figure
    """
    # Colormap - tab20 provides 20 distinct colours
    cmap = plt.get_cmap("tab20")

    # Determine the set of valid (non-noise) labels
    unique_labels = np.unique(labels[labels != -1])
    # Map each label to a colour index in the colormap
    label_to_color = {lbl: cmap(i % 20) for i, lbl in enumerate(sorted(unique_labels))}

    # Build a per-point RGB array (noise in light gray)
    rgb = np.zeros((len(points), 3), dtype=np.uint8)
    noise_mask = labels == -1
    rgb[noise_mask] = 211
    for lbl in unique_labels:
        rgb[labels == lbl] = (np.array(label_to_color[lbl][:3]) * 255).astype(np.uint8)

    fig, ax = make_pointcloud_figure(
        points, rgb,
        figsize=figsize, elev=elev, azim=azim, point_size=point_size, marker="o",
        title="Point-cloud coloured by cluster labels",
    )

    # Plot centroids - same colour as the cluster but with a distinct marker
    for i, lbl in enumerate(sorted(unique_labels)):
        centroid = centroids[i]
        ax.scatter(
            centroid[0],
            centroid[1],
            centroid[2],
            c=[label_to_color[lbl]],
            s=centroid_size,
            edgecolor="k",
            linewidth=1.0,
            marker="^",
        )

    # Plot the global centre point
    ax.scatter(
        centre[0],
        centre[1],
        centre[2],
        c="k",
        s=centre_size,
        edgecolor="w",
        linewidth=1.0,
        marker="o",
    )

    # Add a vertical dashed line through the centre spanning the Z-range
    z_min, z_max = points[:, 2].min(), points[:, 2].max()
    ax.plot(
        [centre[0], centre[0]],
        [centre[1], centre[1]],
        [z_min, z_max],
        color="k",
        linestyle="--",
        linewidth=1,
    )

    set_equal_limits(ax, points, center=(0, 0, 0), factor=0.6)
    _save_or_show(fig, save_path)
    return fig


def plot_cameras(ax, images: dict, scale: float, up_scale: float = 0.4) -> np.ndarray:
    """Draw one arrow (view direction), one up-tick and one centre dot per camera.

    COLMAP's camera frame is x-right, y-down, z-forward, so the view direction is
    ``R[2, :]`` and the up direction is ``-R[1, :]``.

    Parameters
    ----------
    ax : mpl_toolkits.mplot3d.Axes3D
        The 3D axes to draw on.
    images : dict
        COLMAP images dictionary; each value must hold ``rotmat`` and ``tvec``.
    scale : float
        Length of the view-direction arrow.
    up_scale : float, optional
        Length of the up-tick as a fraction of ``scale``.

    Returns
    -------
    numpy.ndarray
        Camera centres, array of shape ``(n, 3)``.
    """
    centres = []
    for im in images.values():
        rotmat = np.asarray(im["rotmat"], dtype=float)
        centre = -rotmat.T @ np.asarray(im["tvec"], dtype=float)
        centres.append(centre)
        forward = rotmat[2, :] * scale
        up = -rotmat[1, :] * scale * up_scale
        ax.quiver(
            centre[0], centre[1], centre[2],
            forward[0], forward[1], forward[2],
            color="k", linewidth=1.2, arrow_length_ratio=0.3,
        )
        ax.plot(
            [centre[0], centre[0] + up[0]],
            [centre[1], centre[1] + up[1]],
            [centre[2], centre[2] + up[2]],
            color="k", linewidth=0.6,
        )
        ax.scatter(centre[0], centre[1], centre[2], c="k", s=8, depthshade=False)
    return np.asarray(centres).reshape(-1, 3)


def plot_sparse_pointcloud(
        points: Points3D,
        colors: Colors,
        *,
        images: dict | None = None,
        camera_scale: float | None = None,
        up_scale: float = 0.4,
        figsize: tuple[int, int] = (10, 8),
        elev: float = 30,
        azim: float = 45,
        point_size: float = 1.0,
        title: str | None = "Sparse point cloud (COLMAP)",
        save_path: str | None = None,
) -> plt.Figure:
    """3D scatter of a sparse point cloud, with an optional camera-pose overlay.

    Unlike :func:`plot_pointcloud_with_bbox`, no bounding box is drawn. Axis limits
    include the camera centres when ``images`` is given, otherwise the scanner ring
    (outside the plant) would clip the arrows out of frame.

    Parameters
    ----------
    points : numpy.ndarray
        3D coordinates of the points, array of shape ``(n, 3)``.
    colors : numpy.ndarray
        Corresponding RGB colours (0-255), array of shape ``(n, 3)`` and dtype uint8.
    images : dict or None, optional
        COLMAP images dictionary; when provided, camera poses are overlaid.
    camera_scale : float or None, optional
        Arrow length. Defaults to ``0.1 * max point extent``.
    up_scale : float, optional
        Up-tick length as a fraction of ``camera_scale``.
    figsize, elev, azim, point_size, title : optional
        Forwarded to :func:`make_pointcloud_figure`.
    save_path : str or None, optional
        If provided, the figure is saved to this path.

    Returns
    -------
    matplotlib.figure.Figure
        The created figure
    """
    fig, ax = make_pointcloud_figure(
        points, colors, figsize=figsize, elev=elev, azim=azim,
        point_size=point_size, title=title,
    )
    extra = None
    if images:
        if camera_scale is None:
            camera_scale = 0.1 * (float(np.ptp(points, axis=0).max()) or 1.0)
        extra = plot_cameras(ax, images, camera_scale, up_scale=up_scale)
    set_equal_limits(ax, points, extra=extra, center="auto", factor=0.5)
    _save_or_show(fig, save_path)
    return fig
