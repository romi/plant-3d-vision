#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import Slider


def plt_image_carousel(image_files, height=7, width=8, scan_name="Carousel"):
    """An image carousel based on matplotlib.

    Parameters
    ----------
    image_files : list of plantdb.FSDB.File
        The list of image File to represent.
    height : float, optional
        The height of the figure to create, in inches.
        Defaults to ``7``.
    width : float, optional
        The width of the figure to create, in inches.
        Defaults to ``8``.
    scan_name : str, optional
        The name to give to the dataset.
        Defaults to ``"Carousel"``.

    Returns
    -------
    IPython.display.DisplayHandle
        The carousel to display.

    """
    import ipywidgets as widgets
    from plantdb.commons.io import read_image
    from IPython.display import display

    scan_name = image_files[0].get_filset().get_scan().id
    play = widgets.Play(interval=1500, value=0, min=0, max=len(image_files) - 1, step=1,
                        description="Press play")
    slider = widgets.IntSlider(min=0, max=len(image_files) - 1, step=1,
                               description="Image")
    slider.style.handle_color = 'lightblue'
    widgets.jslink((play, 'value'), (slider, 'value'))
    ui = widgets.HBox([play, slider])

    def get_img(im_id):
        return read_image(image_files[im_id]), image_files[im_id].id

    def f(im_id):
        fig, axe = plt.subplots(figsize=(width, height))
        im, fname = get_img(im_id)
        axe.imshow(im)
        axe.set_axis_off()
        axe.set_title(f"{scan_name} - Image '{fname}'")
        plt.show()

    output = widgets.interactive_output(f, {'im_id': slider})
    return display(ui, output)


def _slider(label, mini, maxi, init, step=1, fmt="%1.0f"):
    """Matplotlib slider creation.

    Parameters
    ----------
    label : str
        Name of the slider
    mini : int
        Min value of the slider
    maxi : int
        Max value of the slider
    init : int
        Initial value of the slider
    step : int, optional
        Step value of the slider
    fmt : str, optional
        Formatting of the displayed value selected by the slider

    Notes
    -----
    The parameter `step` is not accessible for matplotlib version before 2.2.2.

    Returns
    -------
    matplotlib.widgets.Slider
        A matplotlib slider to use in figures to select values

    """
    from matplotlib import __version__
    from packaging import version

    axcolor = 'lightgoldenrodyellow'
    rect = [0.25, 0.1, 0.65, 0.03]  # [left, bottom, width, height]
    if version.parse(__version__) >= version.parse("2.2"):
        axz = plt.axes(rect, facecolor=axcolor)
        zs = Slider(axz, label=label, valmin=mini, valmax=maxi, valstep=step,
                    closedmax=True, valinit=init, valfmt=fmt)
    else:
        axz = plt.axes(rect, axisbg=axcolor)
        zs = Slider(axz, label=label, valmin=mini, valmax=maxi, valstep=step,
                    closedmax=True, valinit=init, valfmt=fmt)

    return zs


def _volume_slice_view(ax, arr, vmin, vmax, **kwargs):
    """View a slice of the volume array.

    Parameters
    ----------
    axe : matplotlib.axes.Axes
        The `Axes` instance to update.
    arr : numpy.ndarray
        A 2D array to show.
    vmin : float, optional
        Global minimum value for colormap normalization.
    vmax : float, optional
        Global maximum value for colormap normalization.

    Returns
    -------
    matplotlib.axes.Axes
        The updated `Axes` instance.
    matplotlib.image.AxesImage
        The `AxesImage` instance.

    """
    fig_img = ax.imshow(arr, interpolation='none', origin='upper', vmin=vmin, vmax=vmax, **kwargs)
    ax.xaxis.tick_top()  # move the x-axis to the top
    return ax, fig_img


def plt_volume_slice_viewer(array, cmap="viridis", **kwargs):
    """Volume viewer.

    Parameters
    ----------
    array : numpy.ndarray
        The volume array to slide through.
    cmap : str
        A valid matplotlib colormap.

    Returns
    -------
    matplotlib.widgets.Slider
        The slider instance.

    """
    fig, ax = plt.subplots()
    plt.subplots_adjust(bottom=0.25)  # save some space for the slider

    # Compute the global min/max for the entire volume.
    vmin, vmax = array.min(), array.max()
    init_slice = kwargs.get('init_slice', 0)
    dataset = kwargs.get('dataset', "")

    ax, img_obj = _volume_slice_view(ax, array[:, :, init_slice], vmin, vmax, cmap=cmap)
    if dataset != "":
        plt.title(f"Volume viewer for '{dataset}'.")
    else:
        plt.title("Volume viewer.")

    fig.colorbar(img_obj, ax=ax)

    max_slice = array.shape[-1] - 1
    zs = _slider(label='z-slice', mini=0, maxi=max_slice, init=init_slice, step=1)

    def update(val):
        slice_id = int(zs.val)
        img_obj.set_data(array[:, :, slice_id])
        fig.canvas.draw_idle()

    zs.on_changed(update)

    plt.show()
    return zs


def _plt_base_ax(ax, elev=18, azim=-60, nticks=5):
    """Style a 3D axes with an equal scale and reduced tick density.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        A 3D `Axes` instance to style.
    elev : float, optional
        The elevation angle of the camera view, default to `18`.
    azim : float, optional
        The azimuth angle of the camera view, default to `-60`.
    nticks : int, optional
        The maximum number of ticks to display on the x and y axes, default to `5`.

    Returns
    -------
    matplotlib.axes.Axes
        The styled 3D `Axes` instance.

    """
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("z (mm)")
    ax.view_init(elev=elev, azim=azim)
    # Reduce the number of x and y ticks so the labels remain readable.
    ax.xaxis.set_major_locator(MaxNLocator(nbins=nticks))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=nticks))
    return ax


def _plt_aspect_data(ax, lims=None):
    """Set the x, y and z limits of a 3D axes to the same bounding box.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        A 3D `Axes` instance to update.
    lims : list of tuple of float or None, optional
        The list of (min, max) limits to apply to the x, y and z axes.
        If `None` (default), the limits are read from `ax`.

    Returns
    -------
    matplotlib.axes.Axes
        The updated 3D `Axes` instance.

    """
    if lims is None:
        lims = [ax.get_xlim(), ax.get_ylim(), ax.get_zlim()]
    else:
        ax.set_xlim(lims[0])
        ax.set_ylim(lims[1])
        ax.set_zlim(lims[2])
    # Equal scale in x, y and z: box aspect proportional to the data extent.
    dx, dy, dz = (lims[i][1] - lims[i][0] for i in range(3))
    maxr = max(dx, dy, dz)
    ax.set_box_aspect((dx / maxr, dy / maxr, dz / maxr))
    return ax


def _subsample(arr, n, rng_seed=0):
    """Randomly subsample the rows of a 2D array.

    Parameters
    ----------
    arr : numpy.ndarray
        The 2D array to subsample.
    n : int
        The number of rows to keep.
    rng_seed : int, optional
        The seed of the random generator, default to `0`.

    Returns
    -------
    numpy.ndarray
        The subsampled 2D array.

    """
    rng = np.random.default_rng(rng_seed)
    if n is None or len(arr) <= n:
        return arr
    idx = rng.choice(len(arr), n, replace=False)
    return arr[idx]


def _base_figure(width=7., height=8.5, ncols=1, nrows=1, projection="3d"):
    """Create a figure and a grid of 3D axes.

    Parameters
    ----------
    width : float, optional
        The width of the figure, in inches, default to `7`.
    height : float, optional
        The height of the figure, in inches, default to `8.5`.
    ncols : int, optional
        The number of columns of the subplot grid, default to `1`.
    nrows : int, optional
        The number of rows of the subplot grid, default to `1`.
    projection : str, optional
        The projection of the axes, default to `"3d"`.

    Returns
    -------
    matplotlib.figure.Figure
        The created figure.
    list of matplotlib.axes.Axes
        The list of created axes.

    """
    fig = plt.figure(figsize=(width, height), constrained_layout=True)
    axes = [fig.add_subplot(nrows, ncols, i + 1, projection=projection) for i in range(nrows * ncols)]
    return fig, axes


def plt_volume(vol, origin=None, spacing=1.0, downsample_factor=1, ax=None, fname=None, **kwargs):
    """A 3D Matplotlib representation of a voxel volume.

    Renders the volume as a 3D point cloud of the (optionally downsampled) voxel
    grid, colored with a ``viridis`` colormap and alpha-driven by the same
    piecewise opacity transfer function used by the pyvista reference
    (:func:`plant3dvision.visu.pyvista.volume_to_imagedata`): opaque only in a
    band between the 99th percentile and the data maximum, transparent elsewhere.

    Parameters
    ----------
    vol : numpy.ndarray
        The 3D voxel volume array to render.
    origin : tuple of float or None, optional
        Physical origin ``(x, y, z)`` of the voxel grid, default to ``(0., 0., 0.)``.
    spacing : float or tuple of float, optional
        Voxel size along each axis, default to ``1.``. A single float is
        interpreted as isotropic spacing.
    downsample_factor : int, optional
        Factor by which to downsample the volume (keeps every ``downsample_factor``
        voxel along each axis), default to ``1`` (no downsampling).
    ax : matplotlib.axes.Axes, optional
        A 3D `Axes` instance to plot into. If not given, a new figure is created.
    fname : str, optional
        If given, the figure is saved to this filename instead of shown.
    title : str, optional
        Title to display on the 3D axes, default to ``None`` (no title).

    Returns
    -------
    matplotlib.figure.Figure or matplotlib.axes.Axes
        The created figure (when `ax` is not given) or the `Axes` instance (otherwise).

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from plant3dvision.visu.matplotlib import plt_volume
    >>> from plant3dvision.tasks.voxel_reconstruction import remap_averaging
    >>> from plant3dvision.tasks.voxel_reconstruction import origin_from_bounding_box
    >>> from plant3dvision.tasks.voxel_reconstruction import shape_from_bounding_box
    >>> from plant3dvision.tasks.voxel_reconstruction import camera_metadata_from_colmap
    >>> from plant3dvision.voxel_cuda import Backprojection
    >>> from plantdb.commons.test_database import test_database
    >>> from plantdb.server.core.utils import compute_fileset_matches
    >>> db = test_database(no_auth=True)
    >>> db.connect()
    >>> scan = db.get_scan("real_plant_analyzed")
    >>> mask_fs_id = compute_fileset_matches(scan)["Masks"]
    >>> mask_fs = scan.get_fileset(mask_fs_id)
    >>> # List of input mask files (2D images) to process
    >>> mask_files = mask_fs.get_files(query={"channel": "rgb"})
    >>> mask_fp = {mask.id: mask.path() for mask in mask_files}
    >>> camera_md = "colmap_camera"  # The camera metadata key in the fileset that provides intrinsic & pose data
    >>> mask_md = {mask.id: camera_metadata_from_colmap(mask.get_metadata(camera_md)) for mask in mask_files}
    >>> bounding_box = {"x": [300, 435], "y": [300, 435], "z": [-200, 100]}
    >>> voxel_size = 0.6
    >>> shape = shape_from_bounding_box(bounding_box, voxel_size)
    >>> origin = origin_from_bounding_box(bounding_box)
    >>> bp = Backprojection(shape, origin, voxel_size, method="averaging", log=True)
    >>> volume = bp.process_fileset(mask_fp, mask_md, False)
    >>> volume = remap_averaging(volume)
    >>> _ = plt_volume(volume, origin=origin, spacing=voxel_size, downsample_factor=3)
    >>> plt.show()
    >>> db.disconnect()
    """
    dpi = kwargs.pop("dpi", 300)

    vol = np.asarray(vol)
    if vol.ndim != 3:
        raise ValueError("Input 'vol' must be a 3D array.")
    if origin is None:
        origin = (0.0, 0.0, 0.0)
    if isinstance(spacing, (int, float)):
        spacing = (spacing,) * 3

    # Downsample by keeping every `downsample_factor` voxel along each axis.
    k = int(downsample_factor)
    if k > 1:
        vol = vol[::k, ::k, ::k]

    # Opacity transfer / color normalization, following the pyvista reference:
    # opaque in a band between the 99th percentile and the data maximum.
    mask = vol > 0
    if not np.any(mask):
        # Volume is entirely empty
        if ax is None:
            fig, (ax,) = _base_figure()
            own_fig = True
        else:
            own_fig = False
        if own_fig:
            _plt_aspect_data(ax)
            _plt_base_ax(ax)
        if own_fig and fname:
            ax.get_figure().savefig(fname, dpi=dpi)
        return ax.get_figure() if own_fig else ax

    vol_vals = vol[mask]
    data_min, data_max = float(vol_vals.min()), float(vol_vals.max())
    # Using a lower percentile for the floor so the plant is visible in sparse volumes
    lo = np.percentile(vol_vals, kwargs.pop("low_pc", 50))
    lo = max(data_min, min(lo, data_max))
    hi = data_max

    # 3D coordinates of only the non-zero voxels, in physical units.
    dims = np.indices(vol.shape) * np.asarray(spacing).reshape(3, 1, 1, 1)
    xs, ys, zs = (dims[i] + origin[i] for i in range(3))
    xs_plot, ys_plot, zs_plot = xs[mask], ys[mask], zs[mask]

    if ax is None:
        fig, (ax,) = _base_figure()
        own_fig = True
    else:
        own_fig = False

    cmap = plt.get_cmap(kwargs.pop("cmap", "viridis"))
    norm_vals = np.clip((vol_vals - lo) / (hi - lo), 0.0, 1.0) if hi > lo else np.ones_like(vol_vals)
    colors = cmap(norm_vals)
    colors[..., 3] = norm_vals  # alpha ramp: 0 at `lo`, 1 at `hi`

    size = kwargs.pop("size", 0.35)
    alpha = kwargs.pop("alpha", None)
    title = kwargs.pop("title", None)
    sc = ax.scatter(xs_plot.ravel(), ys_plot.ravel(), zs_plot.ravel(),
                    c=colors.reshape(-1, 4), s=size, alpha=alpha, **kwargs)
    if own_fig:
        if title:
            ax.set_title(title)
        ax.figure.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi)), ax=ax, shrink=0.6)
        _plt_aspect_data(ax)
        _plt_base_ax(ax)

    if own_fig and fname:
        ax.get_figure().savefig(fname, dpi=dpi)
    return ax.get_figure() if own_fig else ax


def plt_point_cloud(pcd, n_pts=4000, ax=None, fname=None, rng_seed=0, **kwargs):
    """A Matplotlib representation of a point cloud.

    Parameters
    ----------
    pcd : open3d.geometry.PointCloud or numpy.ndarray
        The point cloud to render, an Open3D point cloud or a `(N, 3)` array of points.
    n_pts : int, optional
        The number of points to display (randomly subsampled), default to `4000`.
    ax : matplotlib.axes.Axes, optional
        A 3D `Axes` instance to plot into. If not given, a new figure is created.
    fname : str, optional
        If given, the figure is saved to this filename instead of shown.
    rng_seed : int, optional
        The seed of the random generator used for subsampling, default to `0`.

    Returns
    -------
    matplotlib.figure.Figure or matplotlib.axes.Axes
        The created figure (when `ax` is not given) or the `Axes` instance (otherwise).

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from plant3dvision.visu.matplotlib import _base_figure, _plt_aspect_data, plt_point_cloud
    >>> from plantdb.commons.io import read_point_cloud
    >>> from plantdb.commons.test_database import test_database
    >>> from plantdb.server.core.utils import compute_fileset_matches
    >>> db = test_database(no_auth=True)
    >>> db.connect()
    >>> scan = db.get_scan("real_plant_analyzed")
    >>> pcd_fs_id = compute_fileset_matches(scan)["PointCloud"]
    >>> pcd_fs = scan.get_fileset(pcd_fs_id)
    >>> pcd = read_point_cloud(pcd_fs.get_file("PointCloud"))
    >>> _ = plt_point_cloud(pcd)
    >>> plt.show()
    >>> # Zoomed/cropped view of the branching region:
    >>> import numpy as np
    >>> zc = ((395, 420), (365, 390), (-67, -31))
    >>> pc = np.asarray(pcd.points)
    >>> mask = np.ones(pc.shape[0], dtype=bool)
    >>> for i, (lo, hi) in enumerate(zc): mask &= (pc[:, i] >= lo) & (pc[:, i] <= hi)
    >>> fig, (ax,) = _base_figure()
    >>> _ = plt_point_cloud(pc[mask], ax=ax, n_pts=None, size=1, alpha=0.75)
    >>> _ = _plt_aspect_data(ax, zc)
    >>> plt.show()
    >>> db.disconnect()
    """
    import open3d as o3d

    if isinstance(pcd, o3d.geometry.PointCloud):
        points = np.asarray(pcd.points)
    else:
        points = np.asarray(pcd)
    points = _subsample(points, n_pts, rng_seed)

    if ax is None:
        fig, (ax,) = _base_figure()
        own_fig = True
    else:
        own_fig = False

    title = kwargs.pop("title", None)
    ax.scatter(points[:, 0], points[:, 1], points[:, 2],
               s=kwargs.pop("size", 0.8), c=kwargs.pop("color", "#7f7f7f"),
               alpha=kwargs.pop("alpha", 0.85))
    if own_fig:
        if title:
            ax.set_title(title)
        _plt_aspect_data(ax, [(points[:, i].min(), points[:, i].max()) for i in range(3)])
        _plt_base_ax(ax)

    if own_fig and fname:
        ax.get_figure().savefig(fname, dpi=kwargs.pop("dpi", 300))
    return ax.get_figure() if own_fig else ax


def plt_mesh(mesh, max_faces=20000, ax=None, fname=None, rng_seed=0, **kwargs):
    """A Matplotlib representation of a triangular mesh.

    Parameters
    ----------
    mesh : open3d.geometry.TriangleMesh or tuple of numpy.ndarray
        The mesh to render, an Open3D triangular mesh or a `(vertices, triangles)` tuple.
    max_faces : int, optional
        The maximum number of faces to display (randomly subsampled), default to `20000`.
    ax : matplotlib.axes.Axes, optional
        A 3D `Axes` instance to plot into. If not given, a new figure is created.
    fname : str, optional
        If given, the figure is saved to this filename instead of shown.
    rng_seed : int, optional
        The seed of the random generator used for subsampling, default to `0`.

    Returns
    -------
    matplotlib.figure.Figure or matplotlib.axes.Axes
        The created figure (when `ax` is not given) or the `Axes` instance (otherwise).

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from plant3dvision.visu.matplotlib import _base_figure, _plt_aspect_data, plt_mesh
    >>> from plantdb.commons.io import read_triangle_mesh
    >>> from plantdb.commons.test_database import test_database
    >>> from plantdb.server.core.utils import compute_fileset_matches
    >>> db = test_database(no_auth=True)
    >>> db.connect()
    >>> scan = db.get_scan("real_plant_analyzed")
    >>> mesh_fs_id = compute_fileset_matches(scan)["TriangleMesh"]
    >>> mesh_fs = scan.get_fileset(mesh_fs_id)
    >>> mesh = read_triangle_mesh(mesh_fs.get_file("TriangleMesh"))
    >>> _ = plt_mesh(mesh)
    >>> plt.show()
    >>> # Zoomed/cropped view of the branching region:
    >>> import numpy as np
    >>> zc = ((395, 420), (365, 390), (-67, -31))
    >>> mv, mt = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    >>> mkeep = np.ones(mv.shape[0], dtype=bool)
    >>> for i, (lo, hi) in enumerate(zc): mkeep &= (mv[:, i] >= lo) & (mv[:, i] <= hi)
    >>> tkeep = mkeep[mt].all(axis=1)
    >>> old_to_new = np.full(mv.shape[0], -1, dtype=int)
    >>> old_to_new[mkeep.nonzero()[0]] = np.arange(mkeep.sum())
    >>> mv_z, mt_z = mv[mkeep], old_to_new[mt[tkeep]]
    >>> fig, (ax,) = _base_figure()
    >>> _ = plt_mesh((mv_z, mt_z), ax=ax, max_faces=None, alpha=0.75, edgecolors="#5a4a6e")
    >>> _ = _plt_aspect_data(ax, zc)
    >>> plt.show()
    >>> db.disconnect()
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    if isinstance(mesh, (tuple, list)):
        vertices, triangles = mesh
    else:
        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)
    triangles = _subsample(triangles, max_faces, rng_seed)

    if ax is None:
        fig, (ax,) = _base_figure()
        own_fig = True
    else:
        own_fig = False

    title = kwargs.pop("title", None)
    tris = vertices[triangles]
    poly = Poly3DCollection(tris,
                            facecolors=kwargs.pop("color", "#c9a9e0"),
                            edgecolors=kwargs.pop("edgecolors", "none"),
                            linewidths=kwargs.pop("linewidths", 0.5),
                            alpha=kwargs.pop("alpha", 0.85))
    ax.add_collection3d(poly)
    if own_fig:
        if title:
            ax.set_title(title)
        _plt_aspect_data(ax, [(vertices[:, i].min(), vertices[:, i].max()) for i in range(3)])
        _plt_base_ax(ax)

    if own_fig and fname:
        ax.get_figure().savefig(fname, dpi=kwargs.pop("dpi", 300))
    return ax.get_figure() if own_fig else ax


def plt_skeleton(skel, coords_order="xyz", ax=None, fname=None, **kwargs):
    """A Matplotlib representation of a curve skeleton.

    Parameters
    ----------
    skel : dict or tuple of numpy.ndarray
        The skeleton to render, a dictionary with keys ``"points"`` and ``"lines"``
        or a ``(points, lines)`` tuple.
    coords_order : str, optional
        Order of the coordinates in ``skel["points"]``. Either ``"xyz"`` or
        ``"zyx"`` (voxel coordinates). The output is always plotted in ``(x, y, z)``
        order, default to ``"xyz"``.
    ax : matplotlib.axes.Axes, optional
        A 3D `Axes` instance to plot into. If not given, a new figure is created.
    fname : str, optional
        If given, the figure is saved to this filename instead of shown.

    Returns
    -------
    matplotlib.figure.Figure or matplotlib.axes.Axes
        The created figure (when `ax` is not given) or the `Axes` instance (otherwise).

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from plant3dvision.visu.matplotlib import _base_figure, _plt_aspect_data, plt_skeleton
    >>> from plantdb.commons.io import read_json
    >>> from plantdb.commons.test_database import test_database
    >>> from plantdb.server.core.utils import compute_fileset_matches
    >>> db = test_database(no_auth=True)
    >>> db.connect()
    >>> scan = db.get_scan("real_plant_analyzed")
    >>> skel_fs_id = compute_fileset_matches(scan)["CurveSkeleton"]
    >>> fs = scan.get_fileset(skel_fs_id)
    >>> f = fs.get_file('CurveSkeleton')
    >>> skel = read_json(f)
    >>> _ = plt_skeleton(skel, coords_order='zyx')
    >>> plt.show()
    >>> # Zoomed/cropped view of the branching region:
    >>> import numpy as np
    >>> zc = ((395, 420), (365, 390), (-67, -31))
    >>> sk_p, sk_l = np.asarray(skel["points"]), np.asarray(skel["lines"])
    >>> sk_pkeep = np.ones(sk_p.shape[0], dtype=bool)
    >>> for i, (lo, hi) in enumerate(zc): sk_pkeep &= (sk_p[:, i] >= lo) & (sk_p[:, i] <= hi)
    >>> sk_lkeep = sk_pkeep[sk_l[:, 0]] & sk_pkeep[sk_l[:, 1]]
    >>> sk_old_to_new = np.full(sk_p.shape[0], -1, dtype=int)
    >>> sk_old_to_new[sk_pkeep.nonzero()[0]] = np.arange(sk_pkeep.sum())
    >>> sk_z = {"points": sk_p[sk_pkeep], "lines": sk_old_to_new[sk_l[sk_lkeep]]}
    >>> fig, (ax,) = _base_figure()
    >>> _ = plt_skeleton(sk_z, ax=ax, size=15)
    >>> _ = _plt_aspect_data(ax, zc)
    >>> plt.show()
    >>> db.disconnect()
    """
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    if isinstance(skel, dict):
        points = np.asarray(skel["points"])
        lines = np.asarray(skel["lines"])
    else:
        points, lines = skel
        points = np.asarray(points)
        lines = np.asarray(lines)
    if coords_order == "zyx":
        z, y, x = points.T
        points = np.column_stack([x, y, z])

    if ax is None:
        fig, (ax,) = _base_figure()
        own_fig = True
    else:
        own_fig = False

    seg = np.stack([points[lines[:, 0]], points[lines[:, 1]]], axis=1)
    ax.add_collection3d(Line3DCollection(seg,
                                         colors=kwargs.pop("line_color", "#333333"),
                                         linewidths=kwargs.pop("line_width", 1.0),
                                         alpha=kwargs.pop("line_alpha", 0.9)))
    title = kwargs.pop("title", None)
    ax.scatter(points[:, 0], points[:, 1], points[:, 2],
               s=kwargs.pop("size", 2), c=kwargs.pop("color", "#111111"))
    if own_fig:
        if title:
            ax.set_title(title)
        _plt_aspect_data(ax, [(points[:, i].min(), points[:, i].max()) for i in range(3)])
        _plt_base_ax(ax)

    if own_fig and fname:
        ax.get_figure().savefig(fname, dpi=kwargs.pop("dpi", 300))
    return ax.get_figure() if own_fig else ax


def plt_treegraph(tree, ax=None, fname=None, **kwargs):
    """A Matplotlib representation of a segmented tree graph.

    The stem and fruit nodes are rendered as points, while the branching points
    are emphasized with larger markers, mirroring the figure script styling.

    Parameters
    ----------
    tree : networkx.Graph
        The tree graph to render.
    ax : matplotlib.axes.Axes, optional
        A 3D `Axes` instance to plot into. If not given, a new figure is created.
    fname : str, optional
        If given, the figure is saved to this filename instead of shown.

    Returns
    -------
    matplotlib.figure.Figure or matplotlib.axes.Axes
        The created figure (when `ax` is not given) or the `Axes` instance (otherwise).

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import networkx as nx
    >>> from plant3dvision.visu.matplotlib import _base_figure, _plt_aspect_data, plt_treegraph
    >>> from plantdb.commons.io import read_graph
    >>> from plantdb.commons.test_database import test_database
    >>> from plantdb.server.core.utils import compute_fileset_matches
    >>> db = test_database(no_auth=True)
    >>> db.connect()
    >>> scan = db.get_scan("real_plant_analyzed")
    >>> tree_fs_id = compute_fileset_matches(scan)["TreeGraph"]
    >>> tree_fs = scan.get_fileset(tree_fs_id)
    >>> tree = read_graph(tree_fs.get_file('TreeGraph'))
    >>> _ = plt_treegraph(tree)
    >>> plt.show()
    >>> # Zoomed/cropped view of the branching region:
    >>> import numpy as np
    >>> zc = ((395, 420), (365, 390), (-67, -31))
    >>> gpos = np.array([tree.nodes[n]["position"] for n in tree.nodes()])
    >>> gnodes = list(tree.nodes())
    >>> gkeep = np.ones(gpos.shape[0], dtype=bool)
    >>> for i, (lo, hi) in enumerate(zc): gkeep &= (gpos[:, i] >= lo) & (gpos[:, i] <= hi)
    >>> gz = tree.subgraph([gnodes[i] for i in np.where(gkeep)[0]]).copy()
    >>> gz = nx.convert_node_labels_to_integers(gz)
    >>> fig, (ax,) = _base_figure()
    >>> _ = plt_treegraph(gz, ax=ax, stem_size=15, fruit_size=15, branch_size=30)
    >>> _ = _plt_aspect_data(ax, zc)
    >>> plt.show()
    >>> db.disconnect()
    """
    gpos = np.array([d["position"] for n, d in tree.nodes(data=True)])
    stem_idx = [n for n, d in tree.nodes(data=True) if "stem" in d.get("labels", [])]
    branch_idx = [n for n, d in tree.nodes(data=True) if "node" in d.get("labels", [])]
    fruit_idx = [n for n, d in tree.nodes(data=True) if "fruit" in d.get("labels", [])]

    if ax is None:
        fig, (ax,) = _base_figure()
        own_fig = True
    else:
        own_fig = False

    sp_, fr_, br_ = gpos[stem_idx], gpos[fruit_idx], gpos[branch_idx]
    title = kwargs.pop("title", None)
    ax.scatter(sp_[:, 0], sp_[:, 1], sp_[:, 2],
               s=kwargs.pop("stem_size", 5), c=kwargs.pop("stem_color", "#2ca02c"),
               alpha=kwargs.pop("stem_alpha", 0.75), label=kwargs.pop("stem_label", "stem"))
    if len(fr_) > 0:
        ax.scatter(fr_[:, 0], fr_[:, 1], fr_[:, 2],
                   s=kwargs.pop("fruit_size", 5), c=kwargs.pop("fruit_color", "#d62728"),
                   alpha=kwargs.pop("fruit_alpha", 0.75), label=kwargs.pop("fruit_label", "fruit"))
    if len(br_) > 0:
        ax.scatter(br_[:, 0], br_[:, 1], br_[:, 2],
                   s=kwargs.pop("branch_size", 30), c=kwargs.pop("branch_color", "#1f77b4"),
                   marker=kwargs.pop("branch_marker", "o"), edgecolors=kwargs.pop("branch_edgecolors", "black"),
                   linewidths=kwargs.pop("branch_linewidths", 0.6), label=kwargs.pop("branch_label", "branching point"))
    if own_fig:
        if title:
            ax.set_title(title)
        _plt_aspect_data(ax, [(gpos[:, i].min(), gpos[:, i].max()) for i in range(3)])
        _plt_base_ax(ax)
    ax.legend(loc=kwargs.pop("legend_loc", "upper left"), fontsize=kwargs.pop("legend_fontsize", 6.5),
              frameon=kwargs.pop("legend_frameon", False), markerscale=kwargs.pop("legend_markerscale", 0.9))

    if own_fig and fname:
        ax.get_figure().savefig(fname, dpi=kwargs.pop("dpi", 300))
    return ax.get_figure() if own_fig else ax

def plt_fruit_directions(vectors, origins, label=None, ax=None, fname=None,
                       line_kwargs=None, marker_kwargs=None, **kwargs):
    """A Matplotlib representation of the vector directions.

    Parameters
    ----------
    vectors : dict or list or tuple
        An iterable instance with 3D vectors.
    origins : dict or list or tuple
        An iterable instance with 3D coordinates.
    label : str, optional
        The name to use to describe the vector in the legend, default to `'vector'`.
    ax : matplotlib.axes.Axes, optional
        A 3D `Axes` instance to plot into. If not given, a new figure is created.
    fname : str, optional
        If given, the figure is saved to this filename instead of shown.
    line_kwargs : dict, optional
        Line styling dictionary, default to ``{"width": 4}``.
    marker_kwargs : dict, optional
        Marker styling dictionary, default to ``{'size': 3, 'alpha': 0.8, 'marker': 'D'}``.

    Returns
    -------
    matplotlib.figure.Figure or matplotlib.axes.Axes
        The created figure (when `ax` is not given) or the `Axes` instance (otherwise).

    See Also
    --------
    matplotlib.axes.Axes.plot

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from plant3dvision.visu.matplotlib import _base_figure, _plt_aspect_data, plt_fruit_directions, plt_treegraph
    >>> from plant3dvision.arabidopsis import compute_stem_and_fruit_directions
    >>> from plantdb.commons.io import read_graph
    >>> from plantdb.commons.test_database import test_database
    >>> from plantdb.server.core.utils import compute_fileset_matches
    >>> db = test_database(no_auth=True)
    >>> db.connect()
    >>> scan = db.get_scan("real_plant_analyzed")
    >>> tree_fs_id = compute_fileset_matches(scan)["TreeGraph"]
    >>> tree_fs = scan.get_fileset(tree_fs_id)
    >>> tree = read_graph(tree_fs.get_file('TreeGraph'))
    >>> fruit_dirs, stem_dirs, bp_coords, fruit_pts = compute_stem_and_fruit_directions(tree)
    >>> fig, (ax,) = _base_figure()
    >>> _ = plt_treegraph(tree, ax=ax)
    >>> _ = plt_fruit_directions(fruit_dirs, bp_coords, ax=ax)
    >>> _ = _plt_aspect_data(ax)
    >>> plt.show()
    >>> # Zoomed/cropped view of the branching region:
    >>> import numpy as np
    >>> import networkx as nx
    >>> zc = ((395, 420), (365, 390), (-67, -31))
    >>> ## Crop the fruit directions
    >>> bp = np.array(bp_coords)
    >>> keep = np.ones(bp.shape[0], dtype=bool)
    >>> for i, (lo, hi) in enumerate(zc): keep &= (bp[:, i] >= lo) & (bp[:, i] <= hi)
    >>> ## Crop the tree graph:
    >>> gpos = np.array([tree.nodes[n]["position"] for n in tree.nodes()])
    >>> gnodes = list(tree.nodes())
    >>> gkeep = np.ones(gpos.shape[0], dtype=bool)
    >>> for i, (lo, hi) in enumerate(zc): gkeep &= (gpos[:, i] >= lo) & (gpos[:, i] <= hi)
    >>> gz = tree.subgraph([gnodes[i] for i in np.where(gkeep)[0]]).copy()
    >>> gz = nx.convert_node_labels_to_integers(gz)
    >>> ## Pass dicts keyed by the original index to preserve it in the legend
    >>> fruit_dirs_c = {i: d for i, (d, k) in enumerate(zip(fruit_dirs, keep)) if k}
    >>> bp_c = {i: b for i, (b, k) in enumerate(zip(bp, keep)) if k}
    >>> ## Visualize the cropped tree graph & fruit directions:
    >>> fig, (ax,) = _base_figure()
    >>> _ = plt_treegraph(gz, ax=ax, stem_size=15, fruit_size=15, branch_size=30)
    >>> _ = plt_fruit_directions(fruit_dirs_c, bp_c, ax=ax)
    >>> _ = _plt_aspect_data(ax, zc)
    >>> plt.show()
    >>> db.disconnect()
    """
    if label is None:
        label = "fruit"

    if isinstance(vectors, (list, tuple)) and isinstance(origins, (list, tuple)):
        vectors = dict(enumerate(vectors))
        origins = dict(enumerate(origins))
    else:
        if not (isinstance(vectors, dict) and isinstance(origins, dict)):
            raise TypeError("Input `vectors`& `origins` type is wrong, read the documentation!")

    marker_style = {'size': 3, 'alpha': 0.8, 'marker': 'D'}
    if isinstance(marker_kwargs, dict):
        marker_style.update(marker_kwargs)
    line_style = {"width": 4}
    if isinstance(line_kwargs, dict):
        line_style.update(line_kwargs)
    dpi = kwargs.pop("dpi", 300)
    title = kwargs.pop("title", None)

    if ax is None:
        fig, (ax,) = _base_figure()
        own_fig = True
    else:
        own_fig = False

    linepts = np.empty((len(vectors), 2, 3))
    for i, (n, vector) in enumerate(vectors.items()):
        linepts[i] = vector * np.mgrid[0:10:2j][:, np.newaxis] + origins[n]
        x, y, z = linepts[i].T
        ax.plot(x, y, z, linewidth=line_style["width"],
                label=f"{label} {n}", **kwargs)
        ax.scatter(x, y, z, s=marker_style["size"], c=kwargs.pop("color", None),
                   alpha=marker_style["alpha"], marker=marker_style["marker"],
                   **kwargs)
    if own_fig:
        if title:
            ax.set_title(title)
        _plt_aspect_data(ax, [(linepts[:, :, i].min(), linepts[:, :, i].max()) for i in range(3)])
        _plt_base_ax(ax)
    ax.legend(loc=kwargs.pop("legend_loc", "upper left"), fontsize=kwargs.pop("legend_fontsize", 6.5),
              frameon=kwargs.pop("legend_frameon", False), markerscale=kwargs.pop("legend_markerscale", 0.9))

    if own_fig and fname:
        ax.get_figure().savefig(fname, dpi=dpi)
    return ax.get_figure() if own_fig else ax
