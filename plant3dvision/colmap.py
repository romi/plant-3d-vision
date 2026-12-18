#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Python wrapper around COLMAP.

You can use multiple sources of colmap executable by setting the ``COLMAP_EXE`` environment variable:
  - use local installation (from sources) of colmap with ``export COLMAP_EXE='colmap'``
  - use a docker image with COLMAP 3.6 with ``export COLMAP_EXE='geki/colmap'``
  - use a docker image with COLMAP 3.8+ with ``export COLMAP_EXE='roboticsmicrofarms/colmap'``

Using docker image requires the docker engine to be available on your system and the docker SDK.
"""
import os
import pathlib
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any
from typing import Literal
from typing import get_args
from weakref import finalize

import numpy as np
import open3d as o3d
import requests
from packaging import version
from plant3dvision import proc3d
from plant3dvision.thirdparty import read_model
from plant3dvision.utils import _CAM_RE
from plant3dvision.utils import _LEGACY_RE
from plant3dvision.utils import _is_rootless
from plant3dvision.utils import angular_distance
from plant3dvision.utils import camera_name_and_id_from_filename
from plant3dvision.utils import docker_pull
from plantdb.commons import io
from plantdb.commons.fsdb.core import File
from romitask.log import get_logger

logger = get_logger(__name__)

#: Default colmap executable:
DEFAULT_COLMAP = 'colmap/colmap:20251107.4118'  # 3.13.0
#: List of valid colmap executable values:
COLMAP_DOCKER = ['geki/colmap', 'colmap/colmap', 'roboticsmicrofarms/colmap']
# - Try to get colmap executable to use from '$COLMAP_EXE' environment variable, or set it to use docker container by default:
COLMAP_EXE = os.environ.get('COLMAP_EXE', DEFAULT_COLMAP)

#: Image names inside COLMAP's per-camera directories, e.g. ``picamera/image00024.jpeg``:
_COLMAP_CAM_IMAGE_RE = re.compile(r"(.+)/image([0-9]{5})\.(jpe?g|png)", re.IGNORECASE)


def _has_nvidia_gpu():
    """Returns ``True`` if an NVIDIA GPU is reachable, else ``False``."""
    try:
        out = subprocess.run('nvidia-smi', capture_output=True)
    except FileNotFoundError:
        logger.warning("nvidia-smi is not installed on your system!")
        return False
    else:
        # `nvidia-smi` utility might be installed but GPU or driver unreachable!
        if 'failed' in out.stdout.decode() or 'not found' in out.stdout.decode():
            return False
        else:
            return True


def colmap_cameras_to_dict(cameras_bin):
    """Convert COLMAP ``cameras.bin`` binary file to a dictionary of camera model.

    Parameters
    ----------
    cameras_bin : str or pathlib.Path
        Path to the COLMAP cameras binary file ``cameras.bin``.

    Returns
    -------
    dict
        Dictionary of camera model.

    Examples
    --------
    >>> from plant3dvision.colmap import colmap_cameras_to_dict
    >>> from plant3dvision.colmap import test_runner
    >>> colmap = test_runner()
    >>> colmap.feature_extractor()  #1 - Extract features from images
    >>> colmap.matcher()  #2 - Match extracted features from images, requires `feature_extractor()`
    >>> colmap.mapper()  #3 - Sparse point cloud reconstruction, requires `matcher()`
    >>> intrinsics = colmap_cameras_to_dict(f"{colmap.sparse_dir}/0/cameras.bin")
    >>> print(intrinsics)
    {1: {'id': 1,
      'model': 'SIMPLE_RADIAL',
      'width': 1440,
      'height': 1080,
      'params': [1163.6854403549555, 720.0, 540.0, -0.0027575417518382324]}}
    """
    # - Read computed binary camera models:
    cameras = read_model.read_cameras_binary(cameras_bin)
    res = {}
    for key in cameras.keys():
        cam = cameras[key]
        res[key] = {
            'id': cam.id,
            'model': cam.model,
            'width': cam.width,
            'height': cam.height,
            'params': cam.params.tolist()
        }
    return res


def colmap_points_to_dict(points_bin):
    """Convert COLMAP 3D points binary file to a dictionary of points id with metadata.

    Parameters
    ----------
    points_bin : str
        Path to the COLMAP points binary file ``points3D.bin``.

    Returns
    -------
    dict
        Dictionary of points with metadata.

    Examples
    --------
    >>> from plant3dvision.colmap import colmap_points_to_dict
    >>> from plant3dvision.colmap import test_runner
    >>> colmap = test_runner()
    >>> colmap.feature_extractor()  #1 - Extract features from images
    >>> colmap.matcher()  #2 - Match extracted features from images, requires `feature_extractor()`
    >>> colmap.mapper()  #3 - Sparse point cloud reconstruction, requires `matcher()`
    >>> colmap_pts = colmap_points_to_dict(f"{colmap.sparse_dir}/0/points3D.bin")
    """
    # - Read reconstructed binary sparse model:
    points = read_model.read_points3d_binary(points_bin)
    res = {}
    for key in points.keys():
        pt = points[key]
        res[key] = {
            'id': pt.id,
            'xyz': pt.xyz.tolist(),
            'rgb': pt.rgb.tolist(),
            'error': pt.error.tolist(),
            'image_ids': pt.image_ids.tolist(),
            'point2D_idxs': pt.point2D_idxs.tolist()
        }
    return res


def colmap_points_to_pcd(points_bin):
    """Convert COLMAP 3D points binary file to an Open3D PointCloud object.

    Parameters
    ----------
    points_bin : str or pathlib.Path
        Path to the COLMAP points binary file ``points3D.bin``.

    Returns
    -------
    open3d.geometry.PointCloud
        Colored point cloud object.

    Examples
    --------
    >>> from plant3dvision.colmap import colmap_points_to_pcd
    >>> from plant3dvision.colmap import test_runner
    >>> colmap = test_runner()
    >>> colmap.feature_extractor()  #1 - Extract features from images
    >>> colmap.matcher()  #2 - Match extracted features from images, requires `feature_extractor()`
    >>> colmap.mapper()  #3 - Sparse point cloud reconstruction, requires `matcher()`
    >>> sparse_pcd = colmap_points_to_pcd(f"{colmap.sparse_dir}/0/points3D.bin")
    >>> import open3d as o3d
    >>> o3d.visualization.draw(sparse_pcd)
    """
    # - Read reconstructed binary sparse model:
    points = read_model.read_points3d_binary(points_bin)
    n_points = len(points.keys())
    points_array = np.zeros((n_points, 3))
    colors_array = np.zeros((n_points, 3))
    for i, key in enumerate(points.keys()):
        points_array[i, :] = points[key].xyz
        colors_array[i, :] = points[key].rgb
    pass
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_array)
    pcd.colors = o3d.utility.Vector3dVector(colors_array / 255.0)
    return pcd


def colmap_images_to_dict(images_bin):
    """Convert COLMAP ``images.bin`` binary file to a dictionary of images with metadata.

    Parameters
    ----------
    images_bin : str or pathlib.Path
        Path to the COLMAP images binary file ``images.bin``.

    Returns
    -------
    dict
        Image id indexed dictionary of extrinsics metadata.

    Examples
    --------
    >>> from plant3dvision.colmap import colmap_images_to_dict
    >>> from plant3dvision.colmap import test_runner
    >>> colmap = test_runner()
    >>> colmap.feature_extractor()  #1 - Extract features from images
    >>> colmap.matcher()  #2 - Match extracted features from images, requires `feature_extractor()`
    >>> colmap.mapper()  #3 - Sparse point cloud reconstruction, requires `matcher()`
    >>> extrinsics = colmap_images_to_dict(f"{colmap.sparse_dir}/0/images.bin")
    >>> print(list(extrinsics.keys()))

    """
    # - Read image binary model:
    images = read_model.read_images_binary(images_bin)
    res = {}
    for _, im in images.items():
        res[im.name] = {
            'id': im.id,
            'qvec': im.qvec.tolist(),
            'tvec': im.tvec.tolist(),
            'rotmat': im.qvec2rotmat().tolist(),
            'camera_id': im.camera_id,
            'name': im.name,
            'xys': im.xys.tolist(),
            'point3D_ids': im.point3D_ids.tolist()
        }
    return res


def cameras_model_to_opencv_model(cameras):
    """Convert a dictionary of cameras model to a dictionary of OpenCV cameras model.

    Parameters
    ----------
    cameras : dict
        Dictionary of cameras model to convert.

    Returns
    -------
    dict
        Dictionary of OpenCV cameras model.

    Examples
    --------
    >>> from plant3dvision.colmap import cameras_model_to_opencv_model
    >>> from plant3dvision.colmap import colmap_cameras_to_dict
    >>> from plant3dvision.colmap import test_runner
    >>> colmap = test_runner()
    >>> colmap.feature_extractor()  #1 - Extract features from images
    >>> colmap.matcher()  #2 - Match extracted features from images, requires `feature_extractor()`
    >>> colmap.mapper()  #3 - Sparse point cloud reconstruction, requires `matcher()`
    >>> intrinsics = colmap_cameras_to_dict(f"{colmap.sparse_dir}/0/cameras.bin")
    >>> cameras_model_to_opencv_model(intrinsics)
    {1: {'id': 1,
      'model': 'OPENCV',
      'width': 1440,
      'height': 1080,
      'params': [1163.6854403549555, 1163.6854403549555, 720.0, 540.0, -0.0027575417518382324, -0.0027575417518382324, 0.0, 0.0]}}

    Raises
    ------
    Exception
        If camera model to convert is not in ['SIMPLE_RADIAL', 'RADIAL', 'OPENCV'].
    """
    for k in cameras.keys():
        cam = cameras[k]
        if cam['model'] == 'SIMPLE_RADIAL':
            cam['model'] = 'OPENCV'
            cam['params'] = [cam['params'][0],
                             cam['params'][0],
                             cam['params'][1],
                             cam['params'][2],
                             cam['params'][3],
                             cam['params'][3],
                             0.,
                             0.]
        elif cam['model'] == 'RADIAL':
            cam['model'] = 'OPENCV'
            cam['params'] = [cam['params'][0],
                             cam['params'][0],
                             cam['params'][1],
                             cam['params'][2],
                             cam['params'][3],
                             cam['params'][4],
                             0.,
                             0.]
        elif cam['model'] == 'OPENCV':
            pass
        else:
            raise Exception('Cannot convert cam model to opencv')
        # break  # this would break the loop and only convert the first camera model...
    return cameras


def estimate_camera_pose(rot_matrix, tvec):
    """Estimate camera pose (position & orientation) from COLMAP rotation and translation matrix.

    Parameters
    ----------
    rot_matrix : numpy.ndarray
        Rotation matrix, should be of shape `(3, 3)`.
    tvec : numpy.ndarray
        Translation vector, should be of shape `(3,)`.

    Returns
    -------
    list
        Estimated camera pose (position & orientation) by colmap.
        That is the X, Y & Z coordinates as well as the pan, tilt & roll angles.

    References
    ----------
    https://eecs.qmul.ac.uk/~gslabaugh/publications/euler.pdf
    https://en.wikipedia.org/wiki/Euler_angles#Definition_by_intrinsic_rotations
    https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html

    Examples
    --------
    >>> import numpy as np
    >>> from plant3dvision.colmap import estimate_camera_pose
    >>> # Sample rotation matrix (3x3) and translation vector (3x1)
    >>> rot_matrix = np.array([[0.04537058362671326, -0.998725595306853, 0.022106456530704977], [-0.5123537456733758, -0.042261105904542295, -0.8577340136791751], [0.8575751567272887, 0.027589566990035286, -0.5136182106949377]])
    >>> t_vec = np.array([370.51956102391097, 121.97435769625103, 24.928062162932385])
    >>> x, y, z, pan, tilt, roll = estimate_camera_pose(rot_matrix, t_vec)
    >>> print([x, y, z])
    [24.305643496725597, 374.51438596370315, 109.2341875074113]
    >>> print(pan, tilt, roll)
    265.2846760236354 59.063102235084784 177.53547406846363
    """
    from scipy.spatial.transform import Rotation as R
    # Compute the camera position in world coordinates
    camera_position = -np.transpose(rot_matrix) @ tvec
    # Extract Euler angles (ZXY) from rotation matrix
    # rotation = R.from_matrix(rot_matrix)
    # pan, tilt, roll = rotation.inv().as_euler('zxy', degrees=True)
    cRw = R.from_matrix(rot_matrix)  # see https://colmap.github.io/pycolmap/pycolmap.html#pycolmap.Rotation3d.quat
    cpRc = R.from_euler("YZY", (90, -90, 0), degrees=True)
    wRcp = cRw.inv() * cpRc.inv()
    pan, tilt, roll = wRcp.as_euler("ZYX", degrees=True)
    pan = pan % 360  # change rotation orientation and range from [-180, 180] to [0, 360]
    return list(camera_position) + [pan, tilt, roll]


def estimate_rotation_translation_mat(x, y, z, pan, tilt, roll):
    """Estimate the rotation (3×3) and translation (3,) matrices from the camera pose (position & orientation).

    Parameters
    ----------
    x, y, z : float
        Camera center in world coordinates.
    pan, tilt, roll : float
        Angles (in degrees) in world coordinates, passed exactly as returned by
        `estimate_camera_pose` (i.e. *pan* in the ``[0, 360)`` range).

    Returns
    -------
    rot_matrix : np.ndarray, shape (3, 3)
        COLMAP rotation matrix.
    tvec : np.ndarray, shape (3,)
        COLMAP translation vector.

    Notes
    -----
    This does the exact opposite of `estimate_camera_pose`.

    Examples
    --------
    >>> import numpy as np
    >>> from plant3dvision.colmap import estimate_rotation_translation_mat
    >>> from plant3dvision.colmap import estimate_camera_pose
    >>> # Sample rotation matrix (3x3) and translation vector (3x1)
    >>> rot_matrix = np.array([[0.04537058362671326, -0.998725595306853, 0.022106456530704977], [-0.5123537456733758, -0.042261105904542295, -0.8577340136791751], [0.8575751567272887, 0.027589566990035286, -0.5136182106949377]])
    >>> tvec = np.array([370.51956102391097, 121.97435769625103, 24.928062162932385])
    >>> x, y, z, pan, tilt, roll = estimate_camera_pose(rot_matrix, tvec)
    >>> rot_rec, tvec_rec = estimate_rotation_translation_mat(x, y, z, pan, tilt, roll)
    >>> print("rot diff  :", np.max(np.abs(rot_matrix - rot_rec)))   # ≈ 0
    >>> print("tvec diff :", np.max(np.abs(tvec - tvec_rec)))       # ≈ 0
    """
    from scipy.spatial.transform import Rotation as R
    # Build the rotation matrix from the (pan, tilt, roll)
    # rot = R.from_euler('zxy', [pan, tilt, roll], degrees=True)
    # rot_matrix = rot.as_matrix()                     # shape (3, 3)
    wRcp = R.from_euler("ZYX", (pan, tilt, roll), degrees=True)
    cpRc = R.from_euler("YZY", (90, -90, 0), degrees=True)
    cRw = cpRc.inv() * wRcp.inv()
    rot_matrix = cRw.as_matrix()

    # Recover the translation vector (COLMAP’s “tvec”)
    #    camera_position = -R.T @ tvec -> tvec = -R @ camera_position
    camera_position = np.array([x, y, z], dtype=float)
    tvec = -rot_matrix @ camera_position  # shape (3,)

    return rot_matrix, tvec


def export_camera_parameters(image_files, intrinsics, extrinsics, name_mapping: dict[str, str] = None):
    """Export camera intrinsics and extrinsic to images metadata.

    Parameters
    ----------
    image_files : list of plantdb.commons.db.File
        The list of image `File` to set metadata.
    intrinsics : dict
        An OPENCV intrinsics camera parameter dictionary.
    extrinsics : dict
        A dictionary of images.
    name_mapping : dict[str, str], optional
        A mapping of original file names to new file names in the colmap temp directory.

    See Also
    --------
    plant3dvision.colmap.colmap_cameras_to_dict
    plant3dvision.colmap.colmap_images_to_dict

    Returns
    -------
    list of plantdb.commons.db.File
        The ist of image files with metadata.


    Examples
    --------
    >>> from plant3dvision.colmap import export_camera_parameters
    >>> from plant3dvision.colmap import ColmapRunner
    >>> from plantdb.commons.test_database import test_database
    >>> db = test_database('real_plant')
    >>> db.connect()
    >>> # - Select the dataset to reconstruct:
    >>> dataset = db.get_scan("real_plant")
    >>> # - Get the corresponding 'images' fileset:
    >>> images_fileset = dataset.get_fileset('images')
    >>> image_files = images_fileset.get_files()
    >>> args = {"feature_extractor": {"--ImageReader.single_camera": "1"}}
    >>> colmap = ColmapRunner(image_files, all_cli_args=args, colmap_exe="roboticsmicrofarms/colmap:3.8")
    >>> colmap.feature_extractor()  #1 - Extract features from images
    >>> colmap.matcher()  #2 - Match extracted features from images, requires `feature_extractor()`
    >>> colmap.mapper()  #3 - Sparse point cloud reconstruction, requires `matcher()`
    >>> intrinsics = colmap.get_intrinsics()
    >>> extrinsics = colmap.get_extrinsics()
    >>> image_files = export_camera_parameters(image_files, intrinsics, extrinsics)

    >>> img = images_fileset.get_file(list(extrinsics.keys())[0].split('.')[0])
    >>> img.get_metadata()
    """
    # -- Export computed intrinsics ('camera_model') & extrinsic ('rotmat', 'tvec' & 'estimated_pose') to metadata:
    logger.info(f"Exporting estimated camera intrinsics and extrinsic parameters to images metadata...")
    for fi in image_files:
        associated_name = name_mapping[fi.filename] if name_mapping else fi.filename
        try:
            assert associated_name in extrinsics
        except AssertionError:
            logger.error(f"No pose & camera model defined by COLMAP for image '{fi.filename}' !'!")
        else:
            camera = {
                "rotmat": extrinsics[associated_name]["rotmat"],
                "tvec": extrinsics[associated_name]["tvec"],
                "camera_model": intrinsics[extrinsics[associated_name]['camera_id']]
            }
            # - Add a 'colmap_camera' entry to the file metadata:
            fi.set_metadata("colmap_camera", camera)
            # - Add an 'estimated_pose' [x, y, z, pan, tilt, roll] entry to the file metadata:
            estimated_pose = estimate_camera_pose(np.array(extrinsics[associated_name]["rotmat"]),
                                                  np.array(extrinsics[associated_name]["tvec"]))
            fi.set_metadata("estimated_pose", estimated_pose)

    return image_files


def circular_match_pairs(image_names: list[str], window: int = 2) -> list[tuple[str, str]]:
    """Return all unique image pairs for circular sequential matching.

    Each image at index i is paired with the `window` images before it
    and the `window` images after it, wrapping around (circular path).
    Pairs are deduplicated so that (A, B) and (B, A) appear only once.

    Parameters
    ----------
    image_names : list[str]
        Ordered list of image filenames (relative paths inside the COLMAP
        image folder), e.g. ["img_0000.jpg", "img_0001.jpg", ...].
    window : int
        Number of neighbours to match on each side (default = 2).

    Returns
    -------
    list[tuple[str, str]]
        Sorted list of unique (imageA, imageB) pairs.

    Example
    -------
    >>> from plant3dvision.colmap import circular_match_pairs
    >>> imgs = [f"img_{i:04d}.jpg" for i in range(36)]  # 36 images (10 deg apart)
    >>> pairs = circular_match_pairs(imgs, window=1)
    >>> for p in pairs[:5]: print(' '.join(p))
    img_0000.jpg img_0001.jpg
    img_0000.jpg img_0035.jpg
    img_0001.jpg img_0002.jpg
    img_0002.jpg img_0003.jpg
    img_0003.jpg img_0004.jpg
    """
    n = len(image_names)
    if n < 2:
        raise ValueError("Need at least 2 images to form pairs.")
    if window < 1:
        raise ValueError("window must be >= 1.")

    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[str, str]] = []

    for i in range(n):
        for delta in range(1, window + 1):
            j = (i + delta) % n  # forward neighbour (circular)
            key = (min(i, j), max(i, j))
            if key not in seen:
                seen.add(key)
                pairs.append((image_names[key[0]], image_names[key[1]]))

    pairs.sort()
    return pairs


def angular_match_pairs(images: list[tuple[str, float]], angle_threshold: float = 40.0) -> list[tuple[str, str]]:
    """Return all unique image pairs whose pan angles are within an angular distance.

    Each image is paired with every other image whose pan angle lies within
    ``angle_threshold`` degrees of its own. The circular wrap-around (e.g.
    pan = 355 and pan = 5) is handled by :func:`plant3dvision.utils.angular_distance`.

    Parameters
    ----------
    images : list[tuple[str, float]]
        Ordered list of ``(image_name, pan_angle)`` where ``pan_angle`` is in
        degrees within ``[0, 360)``.
    angle_threshold : float
        Maximum angular distance (in degrees) between two images for them to
        be paired. Defaults to ``40.0``.

    Returns
    -------
    list[tuple[str, str]]
        Sorted list of unique ``(imageA, imageB)`` pairs.

    Raises
    ------
    ValueError
        If fewer than 2 images are given or ``angle_threshold`` is outside
        ``[0, 180]``.

    Example
    -------
    >>> from plant3dvision.colmap import angular_match_pairs
    >>> imgs = [(f"img_{i:04d}.jpg", 10 * i) for i in range(36)]  # 36 images, 10 deg apart
    >>> pairs = angular_match_pairs(imgs, angle_threshold=25.0)
    >>> len(pairs)  # each image matches ~2 neighbours per side -> 36*2
    72
    >>> # Wrap-around across 0/360 is honoured:
    >>> ('img_0000.jpg', 'img_0035.jpg') in pairs
    True
    >>> for p in pairs[:5]: print(' '.join(p))
    img_0000.jpg img_0001.jpg
    img_0000.jpg img_0002.jpg
    img_0000.jpg img_0034.jpg
    img_0000.jpg img_0035.jpg
    img_0001.jpg img_0002.jpg
    """
    n = len(images)
    if n < 2:
        raise ValueError("Need at least 2 images to form pairs.")
    if not 0.0 <= angle_threshold <= 180.0:
        raise ValueError("angle_threshold must be within [0, 180] degrees.")

    pairs: list[tuple[str, str]] = []
    for i in range(n):
        name_i, pan_i = images[i]
        for j in range(i + 1, n):
            name_j, pan_j = images[j]
            if angular_distance(pan_i, pan_j) <= angle_threshold:
                pairs.append((name_i, name_j))

    pairs.sort()
    return pairs


def write_match_list(pairs: list[tuple[str, str]], output_path: str | Path) -> Path:
    """Write image pairs to a text file suitable for COLMAP's ``matches_importer``.

    Each line of the file contains two image filenames separated by a space: `image1.jpg image2.jpg`

    Parameters
    ----------
    pairs : list[tuple[str, str]]
        Ordered list of image filenames relative to the COLMAP image folder.
    output_path : str or Path
        Destination file path (e.g. ``"match_list.txt"``).

    Returns
    -------
    Path
        Resolved path to the written file.
    """
    output_path = Path(output_path).resolve()
    with output_path.open("w") as f:
        for a, b in pairs:
            f.write(f"{a} {b}\n")
    logger.info(f"Exported {len(pairs)} image pairs to {output_path}")
    return output_path


def colmap_keypoints_per_image(db_path: str | bytes | Path) -> dict[str, int]:
    """Retrieve the number of COLMAP keypoints for each image stored in a COLMAP database.

    Parameters
    ----------
    db_path : str | bytes | pathlib.Path
        The path to the SQLite COLMAP database file.

    Returns
    -------
    dict[str, int]
        Mapping from image name to the number of keypoints detected for that image.

    Raises
    ------
    sqlite3.Error
        If an error occurs while connecting to or querying the database.

    Notes
    -----
    The function opens a read‑only connection to the SQLite database, extracts the
    image identifiers and their corresponding filenames from the ``images`` table,
    and then retrieves the keypoint row counts from the ``keypoints`` table. The
    connection is closed before the result is returned.

    References
    ----------
    https://colmap.github.io/database.html#keypoints-and-descriptors

    Examples
    --------
    >>> from plant3dvision.colmap import colmap_keypoints_per_image
    >>> from pathlib import Path
    >>> from plant3dvision.colmap import ColmapRunner
    >>> from plantdb.commons.test_database import test_database
    >>> db = test_database('real_plant', no_auth=True)
    >>> db.connect()
    >>> # - Select the dataset to reconstruct:
    >>> dataset = db.get_scan("real_plant")
    >>> # - Get the corresponding 'images' fileset:
    >>> images_fileset = dataset.get_fileset('images')
    >>> image_files = images_fileset.get_files()
    >>> args = {"feature_extractor": {"--ImageReader.single_camera": "1"}}
    >>> colmap = ColmapRunner(image_files, matcher_method="exhaustive", align_pcd=True, all_cli_args=args, colmap_exe="roboticsmicrofarms/colmap:3.8")
    >>> colmap.feature_extractor()  #1 - Extract features from images
    >>> db_file = Path(colmap.colmap_workdir) / "database.db"
    >>> kp_counts = colmap_keypoints_per_image(db_file)
    >>> print(kp_counts['00000_rgb.jpg'])
    1277
    >>> import matplotlib.pyplot as plt
    >>> counts = list(kp_counts.values())
    >>> fig, ax = plt.subplots(figsize=(9, 3))
    >>> ax.boxplot(counts, vert=False, patch_artist=True, boxprops=dict(facecolor="#8da0cb"), medianprops=dict(color="red"))
    >>> ax.set_xlabel("Number of keypoints")
    >>> ax.set_title("Distribution of COLMAP keypoints per image")
    >>> ax.grid(True, linestyle="--", alpha=0.5)
    >>> plt.tight_layout()
    >>> plt.show()
    """
    con = sqlite3.connect(db_path)
    cur = con.cursor()

    cur.execute("SELECT name, rows FROM images INNER JOIN keypoints ON images.image_id==keypoints.image_id")
    kp_counts = {row[0]: row[1] for row in cur.fetchall()}

    con.close()
    return kp_counts


def _pair_id_to_image_ids(pair_id: int) -> tuple[int, int]:
    """Decode COLMAP's linear `pair_id` back to the two image IDs.

    The constant 2147483647 (``=2^31‑1``) is the maximum signed 32‑bit int.

    Returns
    -------
    tuple[int, int]
        The decoded image ID pair.

    References
    ----------
    https://colmap.github.io/database.html#matches-and-two-view-geometries
    """
    max_id = 2147483647
    img_id2 = pair_id % max_id
    img_id1 = (pair_id - img_id2) // max_id
    return int(img_id1), int(img_id2)


def colmap_matches_per_pair(db_path: str | bytes | Path) -> dict[tuple[str, str], tuple[int, float, float]]:
    """Compute the number of matches and the average descriptor distance for each image pair in a COLMAP SQLite database.

    Returns {(img_a, img_b): (num_matches, avg_descriptor_distance)}.

    Parameters
    ----------
    db_path : str | bytes | pathlib.Path
        The path to the SQLite COLMAP database file.

    Returns
    -------
    pair_stats : dict of tuple(str, str) to tuple(int, float, float)
        Mapping from image name pairs ``(img_a, img_b)`` to a tuple containing

        * ``num_matches``: the number of raw matches (`rows` column of the ``matches`` table).
        * ``avg_descriptor_distance``: mean L2 distance between the paired descriptors.
          If descriptors cannot be read (e.g., missing table) the value is `nan`.
        * ``median_descriptor_distance``: median L2 distance between the paired descriptors.
          If descriptors cannot be read (e.g., missing table) the value is `nan`.

    Raises
    ------
    RuntimeError
        If the required columns ``pair_id``, ``rows``, ``cols`` and ``data`` are missing from the ``matches`` table.

    Notes
    -----
    * The function expects the standard COLMAP schema (tables ``images``, ``matches`` and ``descriptors``).
    * Descriptor blobs are interpreted as ``uint8`` (e.g., SIFT) or ``float32`` (e.g., ALIKED) based on their size.
    * Out‑of‑range match indices are ignored; such a case usually indicates a corrupted database.

    See Also
    --------
    plant3dvision.colmap._pair_id_to_image_ids

    References
    ----------
    https://colmap.github.io/database.html#keypoints-and-descriptors
    https://github.com/colmap/colmap/blob/main/src/colmap/estimators/two_view_geometry.h
    https://github.com/colmap/colmap/blob/main/src/colmap/feature/types.h

    Examples
    --------
    >>> from plant3dvision.colmap import colmap_matches_per_pair
    >>> from pathlib import Path
    >>> from plant3dvision.colmap import ColmapRunner
    >>> from plantdb.commons.test_database import test_database
    >>> db = test_database('real_plant', no_auth=True)
    >>> db.connect()
    >>> # - Select the dataset to reconstruct:
    >>> dataset = db.get_scan("real_plant")
    >>> # - Get the corresponding 'images' fileset:
    >>> images_fileset = dataset.get_fileset('images')
    >>> image_files = images_fileset.get_files()
    >>> args = {"feature_extractor": {"--ImageReader.single_camera": "1"}}
    >>> colmap = ColmapRunner(image_files, matcher_method="exhaustive", align_pcd=True, all_cli_args=args, colmap_exe="roboticsmicrofarms/colmap:3.8")
    >>> colmap.feature_extractor()  #1 - Extract features from images
    >>> colmap.matcher()  #2 - Match extracted features from images, requires `feature_extractor()`
    >>> db_file = Path(colmap.colmap_workdir) / "database.db"
    >>> stats = colmap_matches_per_pair(db_file)
    >>> for (img1, img2), (n_matches, avg_dist, _) in stats.items(): print(f"{img1} - {img2}: {n_matches} matches, avg L2 distance = {avg_dist:.2f}")
    00000_rgb.jpg - 00001_rgb.jpg: 330 matches, avg L2 distance = 117.95
    >>> # Build a pairwise distance matrix from the stats ---
    >>> import pandas as pd
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> # Gather the unique image names
    >>> imgs = sorted({img for pair in stats.keys() for img in pair})
    >>> # Initialise a matrix filled with NaN
    >>> n_match_matrix = pd.DataFrame(np.nan, index=imgs, columns=imgs, dtype=float)
    >>> dist_matrix = pd.DataFrame(np.nan, index=imgs, columns=imgs, dtype=float)
    >>> mdist_matrix = pd.DataFrame(np.nan, index=imgs, columns=imgs, dtype=float)
    >>> # Populate the matrix with average descriptor distances
    >>> for (img_a, img_b), (n_match, avg_dist, m_dist) in stats.items():
    ...     n_match_matrix.loc[img_a, img_b] = n_match
    ...     n_match_matrix.loc[img_b, img_a] = n_match  # symmetric
    ...     dist_matrix.loc[img_a, img_b] = avg_dist
    ...     dist_matrix.loc[img_b, img_a] = avg_dist  # symmetric
    ...     mdist_matrix.loc[img_a, img_b] = m_dist
    ...     mdist_matrix.loc[img_b, img_a] = m_dist  # symmetric
    >>> # Plot the Number of Matches matrix as a heat‑map
    >>> fig, ax = plt.subplots(figsize=(9, 8))
    >>> im = ax.imshow(n_match_matrix, cmap="viridis")
    >>> fig.colorbar(im, ax=ax)
    >>> plt.title("Pairwise Number of Matches")
    >>> plt.tight_layout()
    >>> plt.show()
    >>> # Plot the Average Descriptor Distance matrix as a heat‑map
    >>> fig, ax = plt.subplots(figsize=(9, 8))
    >>> im = ax.imshow(dist_matrix, cmap="viridis")
    >>> fig.colorbar(im, ax=ax)
    >>> plt.title("Pairwise Average Descriptor Distance")
    >>> plt.tight_layout()
    >>> plt.show()
    >>> # Plot the Median Descriptor Distance matrix as a heat‑map
    >>> fig, ax = plt.subplots(figsize=(9, 8))
    >>> im = ax.imshow(mdist_matrix, cmap="viridis")
    >>> fig.colorbar(im, ax=ax)
    >>> plt.title("Pairwise Median Descriptor Distance")
    >>> plt.tight_layout()
    >>> plt.show()
    """
    import sqlite3, numpy as np

    con = sqlite3.connect(db_path)
    cur = con.cursor()

    # 1. Map image_id → name (used for the final dict keys)
    cur.execute("SELECT image_id, name FROM images")
    id2name = {row[0]: row[1] for row in cur.fetchall()}

    # 2. Gather raw match statistics from the ``matches`` table
    cur.execute("PRAGMA table_info(matches)")
    match_cols = {info[1] for info in cur.fetchall()}

    required_match_cols = {"pair_id", "rows", "cols", "data"}
    if not required_match_cols.issubset(match_cols):
        raise RuntimeError("Missing required columns in 'matches' table.")

    cur.execute("SELECT pair_id, rows, cols, data FROM matches")
    match_rows = cur.fetchall()

    # 3. Helper to decode a BLOB of uint32 pairs
    def decode_match_blob(blob: bytes, cols: int) -> np.ndarray:
        """Return a (N, cols) uint32 array."""
        if not blob:
            return np.empty((0, cols), dtype=np.uint32)
        return np.frombuffer(blob, dtype=np.uint32).reshape(-1, cols)

    # 4. Helper to load descriptors for a given image_id
    def load_descriptors(img_id: int) -> np.ndarray | None:
        cur.execute("SELECT rows, cols, data FROM descriptors WHERE image_id=?", (img_id,))
        row = cur.fetchone()
        if row is None:
            return None
        rows, cols, blob = row
        if rows == 0 or cols == 0 or not blob:
            return None
        # Descriptors are stored as uint8 (SIFT) or float32 (ALIKED, etc.), we can infer the dtype from the size:
        if blob.__len__() == rows * cols:  # uint8
            dtype = np.uint8
        elif blob.__len__() == rows * cols * 4:  # float32
            dtype = np.float32
        else:
            # Fallback: assume uint8 (most common)
            dtype = np.uint8
        return np.frombuffer(blob, dtype=dtype).reshape(rows, cols)

    # 5. Process each pair
    pair_stats: dict[tuple[str, str], tuple[int, float]] = {}
    for pair_id, num_matches, cols, match_blob in match_rows:
        img_id1, img_id2 = _pair_id_to_image_ids(pair_id)
        name1 = id2name.get(img_id1, f"<unknown-{img_id1}>")
        name2 = id2name.get(img_id2, f"<unknown-{img_id2}>")

        # Decode the match index list (uint32, 2 columns)
        matches_idx = decode_match_blob(match_blob, cols)
        if matches_idx.shape[0] == 0:
            continue

        # Load descriptors for both images
        desc1 = load_descriptors(img_id1)
        desc2 = load_descriptors(img_id2)
        if desc1 is None or desc2 is None:
            pair_stats[(name1, name2)] = (int(num_matches), float("nan"))
            continue

        # Compute L2 distance for each matched pair
        idx1 = matches_idx[:, 0]
        idx2 = matches_idx[:, 1]
        # Guard against out‑of‑range indices (should not happen in a valid DB)
        valid = (idx1 < desc1.shape[0]) & (idx2 < desc2.shape[0])
        if not np.all(valid):
            idx1, idx2 = idx1[valid], idx2[valid]

        # Cast to float for distance computation (necessary if uint8)
        d1 = desc1[idx1].astype(np.float32)
        d2 = desc2[idx2].astype(np.float32)

        # Euclidean distance (L2)
        dists = np.linalg.norm(d1 - d2, axis=1)
        avg_dist = float(dists.mean()) if dists.size > 0 else float("nan")
        med_dist = float(np.nanmedian(dists)) if dists.size > 0 else float("nan")
        pair_stats[(name1, name2)] = (int(num_matches), avg_dist, med_dist)

    con.close()
    return pair_stats


def colmap_matches_fig(kp_match, scan_id, filepath=None, cmap='viridis', vmin=None, vmax=None):
    """Plot a circular‑ordered heat‑map of pairwise image matches.

    The function builds an ``N×N`` matrix of the number of feature matches
    between every pair of images contained in a COLMAP matches dataframe.
    For each reference image (row) the columns are reordered so that the
    reference image appears in the centre and its neighbours are displayed
    with increasing offset to the left and right, yielding a “circular”
    ordering that is convenient for visual inspection of match consistency
    across a scan.

    Parameters
    ----------
    kp_match : pandas.DataFrame
        DataFrame produced by COLMAP containing at least the columns ``'Image_ID'``, ``'Image_ID.1'``
        and ``'Nb_Matches'``. Each row represents a match between two images and the number of feature
        matches between them.
    scan_id : str or int
        Identifier of the scan (or scene) that is shown in the plot title.
    filepath : str, optional
        Path where the generated figure should be saved.
        If ``None`` (default) the figure is only displayed and not written to disk.
    cmap : str, optional
        Matplotlib colormap name used for the heat‑map. Defaults to ``'viridis'``.
    vmin : float, optional
        Minimum data value that maps to the colormap start.
        If ``None`` the minimum of the data is used.
    vmax : float, optional
        Maximum data value that maps to the colormap end.
        If ``None`` the maximum of the data is used.

    Returns
    -------
    matplotlib.figure.Figure
        The created Matplotlib figure object, allowing further customization or saving by the caller.

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> from plant3dvision.colmap import colmap_matches_fig
    >>> # Construct a minimal example dataframe
    >>> data = {
    ...     'Image_ID':   ['00001_rgb.png', '00002_rgb.png', '00001_rgb.png'],
    ...     'Image_ID.1': ['00002_rgb.png', '00003_rgb.png', '00003_rgb.png'],
    ...     'Nb_Matches': [120, 85, 30]
    ... }
    >>> df = pd.DataFrame(data)
    >>> fig = colmap_matches_fig(df, scan_id='scan_001')
    >>> # The figure can be shown inline in a notebook
    >>> fig.show()
    """
    import matplotlib.pyplot as plt
    # Build the full NxN matches matrix

    # Sort by camera name then by the numeric image index. Two conventions are accepted,
    # as produced by `ColmapRunner._init_temp_dir`: “picamera/image00044.jpeg” (camera
    # directories) and “00044_rgb.png” (legacy, single camera).
    def img_key(fname: str) -> tuple[str, int]:
        if match := _COLMAP_CAM_IMAGE_RE.fullmatch(fname):
            return match.group(1), int(match.group(2))
        if match := _LEGACY_RE.fullmatch(fname):
            return "", int(match.group(1))
        raise ValueError(f"Image name {fname!r} matches neither the camera "
                         f"({_COLMAP_CAM_IMAGE_RE.pattern}) nor the legacy ({_LEGACY_RE.pattern}) convention!")

    # Sorted list of unique images (circular order)
    imgs = sorted(
        set(kp_match["Image_ID"]).union(kp_match["Image_ID.1"]),
        key=img_key,
    )
    N = len(imgs)

    # Mapping image name / index
    idx = {img: i for i, img in enumerate(imgs)}

    # Empty matrix – we’ll fill only the upper-triangle and mirror it
    matches = np.full((N, N), np.nan, dtype=float)

    # Fill with Nb_Matches (symmetrical)
    for _, row in kp_match.iterrows():
        i, j = idx[row["Image_ID"]], idx[row["Image_ID.1"]]
        matches[i, j] = row["Nb_Matches"]
        matches[j, i] = row["Nb_Matches"]  # make it symmetric

    # Re-order columns *per row* so the “image of interest” is centred

    half = N // 2  # number of neighbours on each side
    circular = np.empty_like(matches)  # will hold the reordered rows

    for i in range(N):
        # column order for row i :   (i-half) ... (i-1) , i , (i+1) ... (i+half-1)
        col_order = [(i - half + k) % N for k in range(N)]
        circular[i, :] = matches[i, col_order]

    fig = plt.figure(figsize=(10, 8), dpi=150)
    # Plot the heat-map
    im = plt.imshow(circular, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax)
    # Hide x-tick labels
    plt.xticks([])
    # Show y-tick labels (image names)
    plt.yticks(ticks=np.arange(N), labels=[imgs[i] for i in range(N)])
    # Add a colour bar with the same label as Seaborn
    cbar = plt.colorbar(im, label="Nb. Matches")

    plt.title(f"Circular-ordered match heat-map - {scan_id}")
    plt.ylabel("Reference image (row-wise)")
    plt.xlabel("Neighbour offset (left ← → right)")
    plt.tight_layout()
    if filepath is not None:
        plt.savefig(filepath)

    return fig


#: List of valid COLMAP matcher methods:
MatcherMethods = Literal['exhaustive', 'sequential', 'spatial', 'custom']
MATCHER_METHODS = get_args(MatcherMethods)
#: Default COLMAP matcher method:
DEF_MATCHER_METHOD = 'exhaustive'


def search_closest_tag(available_images, requested_tag):
    """Find the closest matching tag from available Docker images.

    Parameters
    ----------
    available_images : list
        List of Docker image objects from `docker.images.list()`.
    requested_tag : str
        String of the requested tag (e.g. 'latest' or '3.8')

    Returns
    -------
    str
        The closest matching tag from available images.

    Examples
    --------
    >>> import docker
    >>> from plant3dvision.colmap import search_closest_tag
    >>> client = docker.from_env()
    >>> colmap_exe='roboticsmicrofarms/colmap'
    >>> available_images = client.images.list(colmap_exe)
    >>> closest_tag = search_closest_tag(available_images, '3.8-cuda_cc')
    >>> print(closest_tag)

    """
    # Collect all available tags
    available_tags = []
    for image in available_images:
        if image.tags:  # Ensure image has tags
            available_tags.append(image.tags[0].split(':')[-1])

    # If exact match exists, return it
    if requested_tag in available_tags:
        return requested_tag

    # Split the requested tag into components
    requested_parts = requested_tag.split('-')
    base_version = requested_parts[0]  # e.g., '3.8'

    # First, try to find tags with matching base version and similar pattern
    matching_base = [tag for tag in available_tags if tag.startswith(base_version)]
    if matching_base:
        # If we have tags with same base version, prefer ones with similar pattern
        if len(requested_parts) > 1:
            # Look for tags containing similar components (e.g., 'cuda')
            pattern_matches = [tag for tag in matching_base
                               if any(part.split('_')[0] in tag
                                      for part in requested_parts[1:])]
            if pattern_matches:
                return pattern_matches[0]
        return matching_base[0]

    # If no matching base version, return 'latest' if available, otherwise first tag
    if 'latest' in available_tags:
        return 'latest'

    return available_tags[0] if available_tags else requested_tag


class ColmapRunner(object):
    """COLMAP SfM methods wrapper, to apply to an 'image' fileset.

    Attributes
    ----------
    image_files : list of plantdb.commons.db.File
        The list of image ``File`` to use for reconstruction.
    matcher_method : MatcherMethods
        Method to use to perform feature matching operation.
    compute_dense : bool
        If ``True``, it will compute the dense point cloud.
    all_cli_args : dict
        Dictionary of arguments to pass to COLMAP CLI.
    align_pcd : bool
        If ``True``, it will align spare (& dense) point cloud(s) coordinate system of given camera centers.
    use_calibration : bool
        If ``True``, it will use the "calibrated_poses" metadata from the 'images' `fileset` as camera poses (XYZ).
        Else, it will use the "pose" metadata (exact poses) if they exist or the "approximate_pose" if they do not.
        This is used when initializing the `poses.txt` file for COLMAP.
    bounding_box : dict or None
        If set, should contain the cropping boundaries for each axis.
        This is applied to the sparse (and dense) point cloud.
        If not set, an automatic guess using the dense (if any) or sparse point cloud is performed.
    colmap_workdir : str
        COLMAP working directory.
        Can be defined with an environment variable named `COLMAP_WS`.
        Else will be automatically created in the temporary directory.
    imgs_dir : str
        Path to COLMAP 'images' directory.
    sparse_dir : str
        Path to COLMAP 'sparse' directory.
    dense_dir : str
        Path to COLMAP 'dense' directory.
    log_file : str
        Path to the file used to log some of COLMAP stdout.
    circular_match_window : int
        Number of neighbors to match on each side when manually defining image pairs for circular matching.

    Notes
    -----
    In general, the GPU version is favorable as it has a customized feature detection mode that often produces higher quality features in the case of high contrast images.

    **Exhaustive Matching**: If the number of images in your dataset is relatively low (up to several hundreds), this matching mode should be fast enough and leads to the best reconstruction results.
    Here, every image is matched against every other image, while the block size determines how many images are loaded from disk into memory at the same time.

    **Sequential Matching**: This mode is useful if the images are acquired in sequential order, e.g., by a video camera.
    In this case, consecutive frames have visual overlap and there is no need to match all image pairs exhaustively.
    Instead, consecutively captured images are matched against each other.
    This matching mode has built-in loop detection based on a vocabulary tree, where every N-th image (loop_detection_period) is matched against its visually most similar images (loop_detection_num_images).
    Note that image file names must be ordered sequentially (e.g., image0001.jpg, image0002.jpg, etc.).
    The order in the database is not relevant since the images are explicitly ordered according to their file names.
    Note that loop detection requires a pre-trained vocabulary tree, that can be downloaded from https://demuc.de/colmap/.

    **Custom Matching**: This mode is useful to save time when the image sequence has been acquired on a circular path
    and you want to limit the number of images to pair. Use ``circular_match_window`` to define how many left and right
    image you want to pair with.

    References
    ----------
    .. [#] `COLMAP official tutorial. <https://colmap.github.io/tutorial.html>`_
    """

    def __init__(self,
                 img_files: list[File],
                 matcher_method: MatcherMethods = DEF_MATCHER_METHOD,
                 compute_dense: bool = False,
                 all_cli_args: dict[str, dict[str, str]] = {},
                 align_pcd: bool = False,
                 use_calibration: bool = False,
                 bounding_box: dict[str, list[float]] | None = None,
                 multiple_cameras=False, **kwargs: Any) -> None:
        """ColmapRunner constructor.

        Parameters
        ----------
        img_files : list of plantdb.commons.db.File
            The list of image ``File`` to use for reconstruction.
        matcher_method : MatcherMethods, optional
            Method to use to perform feature matching operation, default is 'exhaustive'.
        compute_dense : bool, optional
            If ``True`` (default ``False``), compute dense point cloud.
            This is time consuming & requires a lot of memory resources.
        all_cli_args : dict, optional
            Dictionary of arguments to pass to colmap command lines, empty by default.
        align_pcd : bool, optional
            If ``True`` (default ``False``), align spare (& dense) point cloud(s) coordinate system of given camera centers.
        use_calibration : bool, optional
            If ``True`` (default ``False``), use "calibrated_pose" instead of "pose" metadata for point cloud alignment.
        bounding_box : dict, optional
            If specified (default ``None``), crop the sparse (& dense) point cloud(s) with the given volume dictionary.
            Specifications: {"x": [xmin, xmax], "y": [ymin, ymax], "z": [zmin, zmax]}.
        multiple_cameras : bool, optional
            If ``True``, colmap will assume there are multiple cameras and that all images with
            the same prefix are from the same camera.

        Other Parameters
        ----------------
        colmap_exe : {'colmap', 'geki/colmap', 'roboticsmicrofarms/colmap'}
            The executable to use to run the colmap reconstruction steps.
            'colmap' requires that you compile and install it from sources, see [colmap]_.
            The others use pre-built docker images, available from docker hub.
        circular_match_window : int
            Number of neighbors to match on each side when manually defining image pairs for circular matching.
            Used when `matcher_method='custom'`. Defaults to ``2``.

        References
        ----------
        .. [colmap] Install instruction on `colmap.github.io <https://colmap.github.io/install.html>`_.
        .. [geki_colmap] Colmap docker image on `geki <https://hub.docker.com/r/geki/colmap>`_'s docker hub.
        .. [roboticsmicrofarms_colmap] Colmap docker image on `roboticsmicrofarms <https://hub.docker.com/repository/docker/roboticsmicrofarms/colmap>`_' docker hub.

        Examples
        --------
        >>> import numpy as np
        >>> from plant3dvision.colmap import ColmapRunner
        >>> from plantdb.commons.test_database import test_database
        >>> db = test_database('real_plant', no_auth=True)
        >>> db.connect()
        >>> # - Select the dataset to reconstruct:
        >>> dataset = db.get_scan("real_plant")
        >>> # - Get the corresponding 'images' fileset:
        >>> images_fileset = dataset.get_fileset('images')
        >>> image_files = images_fileset.get_files()

        >>> # -- Example of Colmap reconstruction with the custom circular image pair matcher
        >>> args = {"feature_extractor": {"--ImageReader.single_camera": "1"}}
        >>> colmap = ColmapRunner(image_files, matcher_method="custom", align_pcd=True, all_cli_args=args, colmap_exe="roboticsmicrofarms/colmap:3.8")
        >>> print(colmap.colmap_workdir)  # print Colmap temporary working directory
        >>> # Perform the steps necessary to the estimation of the camera poses (extrinsics)
        >>> colmap.feature_extractor()  #1 - Extract features from images
        >>> colmap.matcher()  #2 - Match extracted features from images, requires `feature_extractor()`
        >>> colmap.mapper()  #3 - Sparse point cloud reconstruction, requires `matcher()`
        >>> colmap.model_aligner()  #4 - OPTIONAL, align sparse point cloud to coordinate system of given camera centers
        >>> colmap.export_camera_parameters()  # Export estimated camera parameters to the images' metadata
        >>> # Retrieve the estimated camera parameters from the images' metadata
        >>> colmap_poses = {im.id: list(map(float, im.get_metadata("estimated_pose"))) for im in images_fileset.get_files()}
        >>> print(np.round(colmap_poses['00000_rgb'], 2))  # x, y, z, pan, tilt, roll
        [ 74.92 379.    77.84   2.77  20.    -2.28]
        >>> # Create and Visualize the Sparse Point cloud:
        >>> from plant3dvision.colmap import colmap_points_to_pcd
        >>> sparse_pcd = colmap_points_to_pcd(f'{colmap.sparse_dir}/0/points3D.bin')
        >>> import open3d as o3d
        >>> o3d.visualization.draw(sparse_pcd)

        >>> import time
        >>> # -- Example comparing the CPU vs. GPU performances (requires a CUDA capable NVIDIA GPU):
        >>> # - Creates a ColmapRunner with GPU features enabled:
        >>> gpu_args = {"feature_extractor": {"--ImageReader.single_camera": "1"}}
        >>> gpu_colmap = ColmapRunner(image_files, all_cli_args=gpu_args,align_pcd=True)
        >>> # - Creates a ColmapRunner with CPU features enabled:
        >>> cpu_args = {"feature_extractor": {"--ImageReader.single_camera": "1", "--SiftExtraction.use_gpu": "0"}, "exhaustive_matcher": {"--SiftMatching.use_gpu": "0"}}
        >>> cpu_colmap = ColmapRunner(image_files, all_cli_args=cpu_args,align_pcd=True)
        >>> # Time the "feature extraction" step on GPU:
        >>> t_start = time.time()
        >>> gpu_colmap.feature_extractor()
        >>> print(f"Feature extraction - Elapsed time on GPU: {round(time.time() - t_start, 2)}s")
        >>> # Time the "feature extraction" step on CPU:
        >>> t_start = time.time()
        >>> cpu_colmap.feature_extractor()
        >>> print(f"Feature extraction - Elapsed time on CPU: {round(time.time() - t_start, 2)}s")
        >>> # Time the "feature matching" step on GPU:
        >>> t_start = time.time()
        >>> gpu_colmap.matcher()
        >>> print(f"Feature matching - Elapsed time on GPU: {round(time.time() - t_start, 2)}s")
        >>> # Time the "feature matching" step on GPU:
        >>> t_start = time.time()
        >>> cpu_colmap.matcher()
        >>> print(f"Feature matching - Elapsed time on CPU: {round(time.time() - t_start, 2)}s")

        >>> # -- Examples of a step-by-step SfM reconstruction:
        >>> from plant3dvision.colmap import colmap_cameras_to_dict, colmap_images_to_dict, colmap_points_to_pcd
        >>> args = {"feature_extractor": {"--ImageReader.single_camera": "1"}}
        >>> colmap = ColmapRunner(image_files, align_pcd=True, all_cli_args=args)
        >>> colmap.feature_extractor()  #1 - Extract features from images
        >>> colmap.matcher()  #2 - Match extracted features from images, requires `feature_extractor()`
        >>> colmap.mapper()  #3 - Sparse point cloud reconstruction, requires `matcher()`
        >>> colmap.model_aligner()  #4 - OPTIONAL, align sparse point cloud to coordinate system of given camera centers
        >>> colmap.image_undistorter()  #5 - OPTIONAL, undistort images, required by `patch_match_stereo()`
        >>> colmap.patch_match_stereo()  #6 - OPTIONAL, dense point cloud reconstruction
        >>> colmap.stereo_fusion()  #7 - OPTIONAL, dense point cloud coloring, requires `patch_match_stereo()`
        >>> import open3d as o3d
        >>> # After step #3, you can access the generated cameras model:
        >>> cameras = colmap_cameras_to_dict(f'{colmap.sparse_dir}/0/cameras.bin')
        >>> # After step #3, you can access the generated images model:
        >>> images = colmap_images_to_dict(f'{colmap.sparse_dir}/0/images.bin')
        >>> # After step #3, you can access the generated sparse point cloud model:
        >>> sparse_pcd = colmap_points_to_pcd(f'{colmap.sparse_dir}/0/points3D.bin')
        >>> o3d.visualization.draw(sparse_pcd)
        >>> # After step #7, you can access the generated dense colored point cloud model:
        >>> dense_pcd = o3d.io.read_point_cloud(f'{colmap.dense_dir}/fused.ply')

        >>> # -- Example of a one-line COLMAP SfM reconstruction based on instance initialization:
        >>> points, images, cameras, sparse_pcd, dense_pcd, bounding_box = colmap.run()

        >>> # -- Examples of bounding-box definition:
        >>> bbox = {"x" : [200, 600], "y" : [200, 600], "z" : [-200, 200]}
        >>> # - Try to get a manually defined 'bounding_box' from the fileset metadata
        >>> bbox = fs.get_metadata("bounding_box")
        >>> # - Try to get a defined 'workspace' from the fileset metadata (typically from a ROMI ``Scan`` task)
        >>> bbox = fs.scan.get_metadata('workspace')

        >>> # -- Examples of WRONG bounding-box definition:
        >>> bbox = {"x" : [2200, 2600], "y" : [2200, 2600], "z" : [-2200, 2200]}
        >>> args = {"feature_extractor": {"--ImageReader.single_camera": "1"}, 'model_aligner': {"--alignment_max_error": "10000"}}
        >>> colmap = ColmapRunner(image_files, align_pcd=True, all_cli_args=args, bounding_box=bbox)
        >>> points, images, cameras, sparse_pcd, dense_pcd, bounding_box = colmap.run()
        >>> o3d.io.write_point_cloud(f"{colmap.colmap_workdir}/pointcloud.ply", sparse_pcd)

        """
        # -- Initialize attributes:
        self.image_files: list[File] = img_files  # list of plantdb.commons.fsdb.File
        self.matcher_method = matcher_method if matcher_method in MATCHER_METHODS else DEF_MATCHER_METHOD
        self.compute_dense = compute_dense
        self.all_cli_args = all_cli_args
        self.align_pcd = align_pcd
        self.use_calibration = use_calibration
        self.bounding_box = bounding_box
        self.single_cam_per_directory = multiple_cameras
        self.custom_method = kwargs.get('custom_method', 'angular')
        self.circular_match_window = kwargs.get('circular_match_window', 6)
        self.angular_match_threshold = kwargs.get('angular_match_threshold', 40)

        # -- Initialize COLMAP directories, poses file & log file:
        # - Get / create a temporary COLMAP working directory
        self.colmap_workdir = Path(os.environ.get("COLMAP_WD", tempfile.mkdtemp(prefix='colmap_')))
        response = requests.get(
            "https://github.com/colmap/colmap/releases/download/3.11.1/vocab_tree_faiss_flickr100K_words32K.bin")
        with open(self.colmap_workdir / "vocab_tree_faiss_flickr100K_words32K.bin", "wb") as f:
            f.write(response.content)
        if self.single_cam_per_directory:
            self.imgs_dir = self.colmap_workdir / 'images'
        else:
            self.imgs_dir = self.colmap_workdir / 'images'  # COLMAP's 'images' directory
        self.sparse_dir: Path = self.colmap_workdir / 'sparse'  # COLMAP's 'sparse reconstruction' directory
        self.dense_dir: Path = self.colmap_workdir / 'dense'  # COLMAP's 'dense reconstruction' directory
        # - Make sure those directories exist & create them otherwise:
        self.camera_names: list[str] = []  # list of camera names, initialized by `self._init_temp_dir`
        self.image_names: dict[str, str] = self._init_temp_dir(self.imgs_dir, [f.path() for f in img_files])
        # - Initialize the `poses.txt` file required by COLMAP:
        self._init_poses(excluded_ids=kwargs.get('excluded_ids'))
        # - Initialize a log file to gather COLMAP outputs:
        self.log_file = f"{self.colmap_workdir}/colmap.log"
        logger.info(f"See {self.log_file} for a detailed log about COLMAP jobs...")
        # - Check the COLMAP executable to use:
        self.colmap_exe: str = None
        self.colmap_version: str = None
        self._header: str = None
        self._init_exe(kwargs.get('colmap_exe', COLMAP_EXE))

        if not kwargs.get('no_final_clean_up', False):
            finalize(self, self.clean_up)

    def _image_pattern(self, image_files):
        # Get an image file path to test the patterns:
        image_file = image_files[0]

        camera_name, legacy_id = camera_name_and_id_from_filename(image_file.name)
        if camera_name is not None:
            return True, _CAM_RE.pattern
        logger.warning("Image pattern based on camera ID not found!")

        if legacy_id is not None:
            return False, _LEGACY_RE.pattern
        logger.warning("Legacy image pattern based on camera ID not found!")

        raise Exception("Could not determine image pattern to use!")

    def _init_temp_dir_legacy(self, image_dir: pathlib.Path, image_files: list[pathlib.Path]) -> dict[str, str]:
        """Initialize COLMAP's 'images' directory.

        It is required by COLMAP to perform its magic!
        """
        n_rgb_im = 0  # Count the number of RGB images
        n_cp_im = 0  # Count the number of copied RGB images
        self.camera_names = ["legacy"]
        image_names = {}
        for img_f in sorted(image_files, key=lambda p: p.name):
            # Check the image file exists in COLMAP's 'images' directory, if not create it:
            filepath = os.path.join(image_dir, img_f.name)
            image_exists = os.path.isfile(filepath)
            if not image_exists:
                # im = io.read_image(img_f)  # load the image (from DB)
                # im = im[:, :, :3]  # remove the alpha channel, if any
                # imageio.imwrite(filepath, im)  # write the image to COLMAP's 'images' directory
                shutil.copy(img_f, image_dir / img_f.name)
                image_names[img_f.name] = img_f.name
                n_cp_im += 1
        logger.info(f"Copied {n_cp_im} images out of {n_rgb_im} RGB images found in the 'images' Fileset!")

        # - Check that COLMAP's 'images' directory is not EMPTY!
        n_img_workdir = [os.path.isfile(f) for f in os.listdir(image_dir)]
        if n_img_workdir == 0:
            logger.critical("No image could be found in COLMAP's 'images' directory after initialization!")
            sys.exit("Check you have a set of images with an 'rgb' value for metadata 'channel'!")

        return image_names

    def _init_temp_dir_cam_id(self, image_dir: pathlib.Path, image_files: list[pathlib.Path]) -> dict[str, str]:
        """
        Initializes a temporary directory for organizing and renaming image files based on
        a specified naming pattern.

        This function creates a structure of directories and renames input image files
        according to their camera name and an incremental counter. The renamed images are
        stored in the specified directory. The function supports grouping of images by camera
        name extracted from their filenames. It also validates and enforces a specific naming
        pattern for the input image files.

        Parameters
        ----------
        image_dir : pathlib.Path
            Directory where the organized images and folder structure will be created.
        image_files : list of pathlib.Path
            A list of image file paths to be processed and organized.

        Returns
        -------
        dict of str
            A dictionary mapping the original file names to their corresponding new file names.
        """
        camera_names = (camera_name_and_id_from_filename(f.name)[0] for f in image_files)
        self.camera_names = sorted({cam for cam in camera_names if cam is not None})
        for cam_name in self.camera_names:
            cam_dir = image_dir / cam_name
            cam_dir.mkdir(parents=True, exist_ok=True)
        # generating names for images
        image_counters = {cam_name: 0 for cam_name in self.camera_names}
        image_names = {}  # original name -> new name
        for path in sorted(image_files, key=lambda p: p.name):
            camera, _ = camera_name_and_id_from_filename(path.name)
            if camera is None:
                raise ValueError(f"Image file name {path.name} does not match the expected pattern {_CAM_RE.pattern}")
            counter = image_counters[camera]
            new_name = f"{camera}/image{counter:0>5}.{path.suffix.lstrip('.')}"
            image_counters[camera] += 1
            image_names[path.name] = new_name
            shutil.copy(path, image_dir / new_name)
        return image_names

    def _init_temp_dir(self, image_dir: pathlib.Path, image_files: list[pathlib.Path]) -> dict[str, str]:
        """
        Initializes a temporary directory for organizing and renaming image files based on
        a specified naming pattern.

        This function creates a structure of directories and renames input image files
        according to their camera name and an incremental counter. The renamed images are
        stored in the specified directory. The function supports grouping of images by camera
        name extracted from their filenames. It also validates and enforces a specific naming
        pattern for the input image files.

        Parameters
        ----------
        image_dir : pathlib.Path
            Directory where the organized images and folder structure will be created.
        image_files : list of pathlib.Path
            A list of image file paths to be processed and organized.

        Returns
        -------
        dict of str
            A dictionary mapping the original file names to their corresponding new file names.
        """
        image_dir.mkdir(parents=True, exist_ok=True)
        has_cam_id, image_pattern = self._image_pattern(image_files)
        # Determines camera identifiers, creates per‑camera directories, defaults to single camera
        if has_cam_id:
            image_names = self._init_temp_dir_cam_id(image_dir, image_files)
        else:
            image_names = self._init_temp_dir_legacy(image_dir, image_files)

        self.sparse_dir.mkdir(parents=True, exist_ok=True)
        self.dense_dir.mkdir(parents=True, exist_ok=True)
        return image_names

    def _pose_metadata_key(self) -> str:
        """Return the metadata key holding ``[x, y, z, pan, tilt, roll]`` for each image."""
        exact_poses = all([f.get_metadata('pose', default=None) is not None for f in self.image_files])
        if self.use_calibration:
            return 'calibrated_pose'  # usage of a previous ``ExtrinsicCalibration``
        elif exact_poses:
            return 'pose'  # ``VirtualScan`` case
        else:
            return 'approximate_pose'  # ``CalibrationScan`` & ``Scan`` cases

    def _init_poses(self, excluded_ids: list[str] | None = None):
        """Initialize the ``poses.txt`` file for COLMAP.

        If the use of an "extrinsic calibration" is requested, this will try to get the "calibrated_poses" from the 'images' fileset metadata.
        This obviously requires performing such "extrinsic calibration" (``ExtrinsicCalibration``) task prior to reconstructing this set of images.
        Else, if the "pose" metadata is found in all files from the 'images' fileset, we are in the case of images obtained from a ``VirtualScan`` task.
        Else (try) to use "approximate poses".

        Notes
        -----
        This ``poses.txt`` file is used by the ``model_aligner`` method.
        Some image files may be missing from the returned ``poses.txt`` file if they don't have the required metadata!

        In the case of images obtained from a ``VirtualScan`` task, poses should be exact and thus there is no need to perform this task.
        You may use the ``Voxels`` task directly.

        """
        # - Defines "where" (which metadata) to get the "camera pose" from:
        pose_md = self._pose_metadata_key()
        if pose_md == 'pose':
            logger.info(f"You are using a set of images with 'exact poses'!")
            logger.info(f"There is no need to perform the 'Colmap' task, use the 'Voxel' task directly!")

        if excluded_ids is None:
            excluded_ids = []

        # - Create the ``poses.txt`` file required by COLMAP's ``model_aligner`` to estimate camera poses:
        with open(f"{self.colmap_workdir}/poses.txt", mode='w') as pose_file:
            # - Try to get the camera pose from each image File metadata:
            missing_pose = []
            for img_f in self.image_files:
                if img_f.id in excluded_ids:
                    continue  # skip if in the list of image ids to exclude
                # - Try to get the pose metadata, may be `None`:
                p = img_f.get_metadata(pose_md, default=None)
                # - If a pose metadata was found for the file, add it to COLMAP's 'poses.txt' file:
                if p is not None:
                    image_name = self.image_names[img_f.filename]
                    camera_name = image_name.split('/')[0]
                    if camera_name == self.camera_names[0]:
                        # Pattern with camera ID in image filename
                        s = f"{image_name} {p[0]} {p[1]} {p[2]}\n"
                        pose_file.write(s)
                    elif self.camera_names[0] == 'legacy':
                        # Legacy pattern without camera ID in image filename
                        s = f"{image_name} {p[0]} {p[1]} {p[2]}\n"
                        pose_file.write(s)
                else:
                    missing_pose.append(img_f.id)

        if missing_pose != []:
            logger.warning(f"Missing '{pose_md}' metadata for {len(missing_pose)} image files!")
            logger.warning(f"List of images with missing '{pose_md}' metadata: {[', '.join(missing_pose)]}")

        return

    def _init_exe(self, colmap_exe):
        """Test if given COLMAP executable exists prior to try to use it.

        Parameters
        ----------
        colmap_exe : {'colmap', 'geki/colmap', 'roboticsmicrofarms/colmap'}
            The executable to use to run the colmap reconstruction steps.
            'colmap' requires that you compile and install it from sources, see [colmap]_.
            The others use pre-built docker images, available from docker hub.
            'geki/colmap' is colmap 3.6 with Ubuntu 18.04 and CUDA 10.1, see [geki_colmap]_
            'roboticsmicrofarms/colmap' is colmap 3.7 with Ubuntu 18.04 and CUDA 10.2, see [roboticsmicrofarms_colmap]_

        Raises
        ------
        ValueError
            If `colmap_exe` is not in the list of valid executable sources.

        References
        ----------
        .. [roboticsmicrofarms_colmap] Colmap docker image on `roboticsmicrofarms <https://hub.docker.com/repository/docker/roboticsmicrofarms/colmap>`_' docker hub.

        """
        logger.info(f"Initializing ColmapRunner with '{colmap_exe}' executable!")

        def _parse_colmap_version(out):
            return out.split(' ')[1].split('-')[0]

        # - Performs some verifications prior to using system install of COLMAP:
        if colmap_exe == 'colmap':
            # Check `colmap` is available system-wide:
            try:
                out = subprocess.getoutput(['colmap', '-h'])
            except FileNotFoundError:
                raise ValueError("Colmap is not installed on your system!")
            else:
                self.colmap_exe = colmap_exe
                colmap_version = _parse_colmap_version(out)
        # - Performs some verifications prior to using docker image with COLMAP:
        elif colmap_exe.split(":")[0] in COLMAP_DOCKER:
            import docker
            from docker.errors import ImageNotFound
            client = docker.from_env()
            # Try to get the tag of the docker image or set it to 'latest' by default:
            try:
                tag = colmap_exe.split(":")[1]
            except IndexError:
                logger.error(f"Could not get docker image tag from {colmap_exe}!")
                tag = 'latest'
                logger.info(f"Using default tag '{tag}' with docker image {colmap_exe}!...")
            else:
                colmap_exe, tag = colmap_exe.split(":")
                logger.info(f"Requested usage of docker image {colmap_exe}:{tag}...")

            # Try to pull the docker image (nothing will happen if locally found)
            docker_pull(colmap_exe, tag=tag)

            # Try to find the closest matching tag from available Docker images, if any
            # This is done because cuda compute capability may vary depending on available hardware
            # Locally built image may have a different 'cuda_cc' value than the default.
            available_images = client.images.list(colmap_exe)
            if len(available_images) != 0:
                new_tag = search_closest_tag(available_images, tag)
                if new_tag != tag:
                    logger.info(f"Using docker image {colmap_exe}:{new_tag} instead of {colmap_exe}:{tag}...")
                    tag = new_tag

            self.colmap_exe = f"{colmap_exe}:{tag}"
            # Check the image exists locally or download it:
            try:
                client.images.get(self.colmap_exe)
            except ImageNotFound:
                logger.warning(f"Could not find '{self.colmap_exe}' image locally...")
                docker_pull(colmap_exe, tag=tag)
            else:
                logger.info(f"Found '{self.colmap_exe}' image locally...")

            # Get the 'default output' (banner, license or header) when starting a container:
            default_out = client.containers.run(self.colmap_exe, "", stdout=True, stderr=True)
            self._header = default_out.decode("utf-8")
            # Get the output of the `colmap -h` command:
            out = client.containers.run(self.colmap_exe, "colmap -h", stdout=True, stderr=True)
            out = out.decode("utf-8")
            # Remove the 'default output' (banner, license or header) to get only the output of `colmap -h` command:
            out = out.replace(self._header, "")
            colmap_version = _parse_colmap_version(out)
            # Remove unsused container:
            client.containers.prune()
        else:
            raise ValueError(f"Unknown COLMAP executable '{colmap_exe}'!")

        self.colmap_version = version.parse(colmap_version)
        try:
            assert version.parse("3.6") <= self.colmap_version
        except AssertionError:
            raise ValueError(f"Colmap >=3.6 is required, found {self.colmap_version}!")
        else:
            logger.info(f"Using Colmap {self.colmap_version} from '{self.colmap_exe}'.")

        return

    def _colmap_cmd(self, method, args, cli_args, to_log=True):
        """Create & call the COLMAP command to execute.

        Parameters
        ----------
        method : str
            COLMAP method to use, _e.g._ 'feature_extractor'.
        args : list
            A list of arguments to use with COLMAP, usually from the parent function.
        cli_args : dict
            A dictionary of arguments to use with COLMAP, usually from TOML configuration.
        to_log : bool, optional
            If ``True`` (default) append the output of the COLMAP command to the log file (``self.log_file``).
            Else, return it as a string.

        Raises
        ------
        ValueError
            If `colmap_exe` is not in ``ALL_COLMAP_EXE``.

        Notes
        -----
        Adapt the COLMAP command to local COLMAP install or use of docker container.
        Automatically deactivate GPU usage if not available.

        See Also
        --------
        plant3dvision.colmap.ALL_COLMAP_EXE
        plant3dvision.colmap._has_nvidia_gpu

        Examples
        --------
        >>> from plant3dvision.colmap import ColmapRunner
        >>> from plantdb.commons.fsdb.core import FSDB
        >>> # - Connect to a ROMI databse to access an 'images' fileset to reconstruct with COLMAP:
        >>> db = FSDB("/data/ROMI/DB")
        >>> db.connect()
        >>> # - Select the dataset to reconstruct:
        >>> dataset = db.get_scan("arabido_test4")
        >>> # - Get the corresponding 'images' fileset:
        >>> fs = dataset.get_fileset('images')

        >>> # -- Examples of a step-by-step SfM reconstruction:
        >>> from plant3dvision.colmap import ColmapRunner
        >>> from plant3dvision.colmap import colmap_cameras_to_dict, colmap_images_to_dict, colmap_points_to_pcd
        >>> cli_args = {"feature_extractor": {"--ImageReader.single_camera": "1"}}
        >>> colmap = ColmapRunner(fs, all_cli_args=cli_args)

        >>> method = 'feature_extractor'
        >>> process = ['colmap', method]
        >>> args = ['--database_path', f'{colmap.colmap_workdir}/database.db', '--image_path', f'{colmap.colmap_workdir}/images']
        >>> cmd.extend(args)
        >>> for x in cli_args[method].keys(): cmd.extend([x, cli_args[method][x]])

        >>> import docker
        >>> client = docker.from_env()
        >>> varenv = {'PYOPENCL_CTX': os.environ.get('PYOPENCL_CTX', '0')}
        >>> mount = docker.types.Mount(colmap.colmap_workdir, colmap.colmap_workdir, type='bind')
        >>> cmd = " ".join(cmd)
        >>> print('Docker subprocess: ' + cmd)
        >>> # Remove stopped container:
        >>> client.containers.prune()
        >>> gpu_device = docker.types.DeviceRequest(count=-1, capabilities=[['gpu']])
        >>> out = client.containers.run('geki/colmap', cmd, environment=varenv, mounts=[mount], device_requests=[gpu_device])

        """
        # - Initialize the COLMAP command to execute with the name of the method to call for:
        cmd = ['colmap', method]
        # - Then extend the COLMAP command to execute with the method's arguments list:
        cmd.extend(args)

        # -- Check the method's command-line arguments dict:
        if not isinstance(cli_args, dict):
            cli_args = cli_args.get_wrapped()  # Convert luigi FrozenOrderedDict to a Dict instance
        # - Finally, extend the COLMAP command to execute with the method's command-line arguments dict:
        for x in cli_args.keys():
            cmd.extend([x, str(cli_args[x])])

        # - Call this command in docker or subprocess:
        if self.colmap_exe.split(":")[0] in COLMAP_DOCKER:
            out = self._colmap_docker(cmd, to_log)
        else:
            out = self._colmap_sources(cmd, to_log)
        return out

    def _colmap_docker(self, process, to_log):
        """Call COLMAP using docker image.

        Parameters
        ----------
        process : list
            COLMAP process to start.
        to_log : bool
            If ``True`` write the outputs of the COLMAP process to the log file.
            Else, return it.

        Returns
        -------
        str
            The outputs of the COLMAP process, they may be empty if ``to_log=True``.
        """
        import docker
        # Initialize docker client manager:
        client = docker.from_env()
        # Defines environment variables:
        varenv = {}
        varenv.update({'PYOPENCL_CTX': os.environ.get('PYOPENCL_CTX', '0')})

        # Get the GID and UID from the workdir
        workdir_stat = os.stat(self.colmap_workdir)
        workdir_gid = str(workdir_stat.st_gid)
        workdir_uid = str(workdir_stat.st_uid)
        # In rootless Docker the host user is mapped to container root, so the
        # workdir (owned by the host user) appears as root inside the container
        # and running with the host UID would not match that owner. Run as root.
        user = None if _is_rootless() else workdir_uid
        # Volume to bind mount
        volumes = {
            str(self.colmap_workdir): {
                'bind': str(self.colmap_workdir),
                'mode': 'rw',
                'uid': workdir_uid,
                'gid': workdir_gid
            }
        }

        # Create the bash command called inside the docker container
        cmd = " ".join(process)
        logger.debug('Docker subprocess: ' + cmd)
        # Remove stopped container:
        client.containers.prune()
        # Run the command & catch the output:
        if _has_nvidia_gpu():
            gpu_device = docker.types.DeviceRequest(count=-1, capabilities=[['gpu']])
            container = client.containers.run(self.colmap_exe, cmd,
                                              user=user,
                                              # group_add=["colmap_users"],
                                              environment=varenv, volumes=volumes,
                                              stdout=True, stderr=True,
                                              stream=True, detach=True,
                                              device_requests=[gpu_device], working_dir=str(self.colmap_workdir))
        else:
            container = client.containers.run(self.colmap_exe, cmd,
                                              user=user,
                                              # group_add=["colmap_users"],
                                              environment=varenv, volumes=volumes,
                                              stdout=True, stderr=True,
                                              stream=True, detach=True, working_dir=str(self.colmap_workdir))
        # Return the container logs decoded:
        out = ""
        try:
            if to_log:
                with open(self.log_file, mode="a") as f:
                    for line in container.logs(stream=True, follow=True):
                        line = line.decode("utf-8")
                        sys.stdout.write(line)
                        sys.stdout.flush()
                        out += line
                        if self._header is not None:
                            line = line.replace(self._header, "")
                        f.write(line)
                        f.flush()
            else:
                for line in container.logs(stream=True, follow=True):
                    line = line.decode("utf-8")
                    sys.stdout.write(line)
                    sys.stdout.flush()
            wait_result = container.wait()
            exit_code = wait_result if isinstance(wait_result, int) else wait_result.get('StatusCode')
            if exit_code != 0:
                logger.error("COLMAP docker command failed with exit code %s:\n  %s", exit_code, cmd)
                if out:
                    logger.error("COLMAP output:\n%s", out)
                raise subprocess.CalledProcessError(exit_code, process, output=out)
        finally:
            container.remove(force=True)
        # Remove any header from the container:
        if self._header is not None:
            out = out.replace(self._header, "")
        return out

    def _colmap_sources(self, process, to_log):
        """Call COLMAP installed from sources.

        Parameters
        ----------
        process : list
            COLMAP process to start.
        to_log : bool
            If ``True`` write the outputs of the COLMAP process to the log file.
            Else, return it.

        Returns
        -------
        str
            The outputs of the COLMAP process, they may be empty if ``to_log=True``.
        """
        logger.debug('Running subprocess: ' + ' '.join(process))
        if to_log:
            out = ''
            # Append the output of the COLMAP process to the log file:
            with open(self.log_file, mode="a") as f:
                result = subprocess.run(process, stdout=f, stderr=subprocess.PIPE)
            if result.returncode != 0:
                self._log_colmap_failure(process, result)
                raise subprocess.CalledProcessError(
                    result.returncode, process, stderr=result.stderr
                )
        else:
            # Run the subprocess and catch its output to return it decoded
            out = subprocess.run(process, capture_output=True)
            out = out.stdout.decode('utf8')
        return out

    def _log_colmap_failure(self, process, result):
        """Log a failed COLMAP subprocess with its command, stderr and log tail."""
        stderr = result.stderr.decode('utf8', errors='replace') if result.stderr else ''
        logger.error("COLMAP command failed with exit code %s:\n  %s", result.returncode, ' '.join(process))
        if stderr:
            logger.error("COLMAP stderr:\n%s", stderr)
        # - Dump the tail of the COLMAP log file, where the failing step's output was appended:
        if os.path.exists(self.log_file):
            with open(self.log_file) as f:
                lines = f.read().splitlines()
            logger.error("COLMAP log output (last %d lines):\n%s", 200, '\n'.join(lines[-200:]))

    def feature_extractor(self):
        """Perform feature extraction for a set of images."""
        args = [
            '--database_path', f'{self.colmap_workdir}/database.db',
            '--image_path', f'{self.colmap_workdir}/images'
        ]
        cli_args = self.all_cli_args.get('feature_extractor', {})

        # - Check if GPU is available:
        if _has_nvidia_gpu():
            use_gpu_opt = {"--FeatureExtraction.use_gpu": '1'}
        else:
            use_gpu_opt = {"--FeatureExtraction.use_gpu": '0'}
        cli_args = self.all_cli_args.get('feature_extractor', use_gpu_opt)
        logger.info("Running colmap 'feature_extractor'...")
        logger.debug(f"args: {args}")
        logger.debug(f"cli_args: {cli_args}")
        _ = self._colmap_cmd('feature_extractor', args, cli_args)
        return

    def matcher(self, matcher_method=None, **cli_args):
        """Perform feature matching after performing feature extraction."""
        # If a matcher method is not manually defined, use attribute method and cli arguments:
        if matcher_method is None:
            matcher_method = self.matcher_method

        cli_args.update(**self.all_cli_args.get(f"{matcher_method}_matcher", {}))

        args = ['--database_path', f'{self.colmap_workdir}/database.db']

        # - Check if GPU is available, as a default unless the user explicitly set it:
        if '--FeatureMatching.use_gpu' not in cli_args:
            if _has_nvidia_gpu():
                use_gpu_opt = {"--FeatureMatching.use_gpu": '1'}
            else:
                use_gpu_opt = {"--FeatureMatching.use_gpu": '0'}
            cli_args.update(**use_gpu_opt)

        if matcher_method == 'sequential':
            cli_args["--SequentialMatching.loop_detection"] = "1"
            cli_args[
                "--SequentialMatching.vocab_tree_path"] = f"{self.colmap_workdir}/vocab_tree_faiss_flickr100K_words32K.bin"

        logger.info(f"Running colmap '{matcher_method}_matcher'...")
        logger.debug(f"args: {args}")
        logger.debug(f"cli_args: {cli_args}")

        if matcher_method == 'exhaustive':
            _ = self._colmap_cmd('exhaustive_matcher', args, cli_args)
        elif matcher_method == 'sequential':
            _ = self._colmap_cmd('sequential_matcher', args, cli_args)
        elif matcher_method == 'spatial':
            spatial_opt = {
                # Forcefully deactivate "is_gps" as we have cartesian coordinates in our case
                "--SpatialMatching.is_gps": "0"
            }
            cli_args.update(**spatial_opt)
            _ = self._colmap_cmd('spatial_matcher', args, cli_args)
        elif matcher_method == 'transitive':
            _ = self._colmap_cmd('transitive_matcher', args, cli_args)
        elif matcher_method == 'custom':
            images = [im_f.path().name for im_f in self.image_files]
            if self.custom_method == "circular":
                pairs = circular_match_pairs(images, window=self.circular_match_window)
            else:
                pose_md = self._pose_metadata_key()
                missing = [im_f.id for im_f in self.image_files
                           if im_f.get_metadata(pose_md, default=None) is None]
                if missing:
                    logger.warning(f"Missing '{pose_md}' metadata for {len(missing)} image files, "
                                   f"falling back to uniform angular spacing!")
                    angular_step = 360. / len(images)
                    images = [(img, angular_step * i) for i, img in enumerate(images)]
                else:
                    images = [(im_f.path().name, im_f.get_metadata(pose_md)[3])
                              for im_f in self.image_files]
                pairs = angular_match_pairs(images, angle_threshold=self.angular_match_threshold)

            match_list_path = f'{self.colmap_workdir}/match_list.txt'
            write_match_list(pairs, match_list_path)
            args.extend(["--match_list_path", match_list_path])
            args.extend(["--match_type", "pairs"])
            custom_opt = {
                # Forcefully deactivate "guided_matching" as it breaks the matching in our case
                "--FeatureMatching.guided_matching": 0,
            }
            cli_args.update(**custom_opt)
            _ = self._colmap_cmd('matches_importer', args, cli_args)
        else:
            raise ValueError(f"Unknown matcher '{matcher_method}'!")
        return

    def mapper(self):
        """Sparse 3D reconstruction / mapping of the dataset using SfM after performing feature extraction and matching."""
        args = [
            '--database_path', f'{self.colmap_workdir}/database.db',
            '--image_path', f'{self.colmap_workdir}/images',
            '--output_path', f'{self.colmap_workdir}/sparse',
            # '--Mapper.init_image_id1', "10",
            # '--Mapper.init_image_id2', "11",
            # "--Mapper.multiple_models", "0",
        ]
        cli_args = self.all_cli_args.get('mapper', {})
        logger.info("Running colmap 'mapper'...")
        logger.debug(f"args: {args}")
        logger.debug(f"cli_args: {cli_args}")
        _ = self._colmap_cmd('mapper', args, cli_args)
        return

    def model_aligner(self):
        """Align/geo-register model to coordinate system of given camera centers."""
        args = [
            '--input_path', f'{self.colmap_workdir}/sparse/0',
            '--output_path', f'{self.colmap_workdir}/sparse/0',
            '--ref_images_path', f'{self.colmap_workdir}/poses.txt',
            '--ref_is_gps', '0',
        ]
        # "alignment_max_error" is required for `model_aligner`!
        cli_args = self.all_cli_args.get('model_aligner', {"--alignment_max_error": "10.0"})
        # In version earlier than 3.9, it was named "robust_alignment_max_error":
        if self.colmap_version <= version.parse("3.9"):
            cli_args["--robust_alignment_max_error"] = cli_args.pop("--alignment_max_error")
        logger.info("Running colmap 'model_aligner'...")
        logger.debug(f"args: {args}")
        logger.debug(f"cli_args: {cli_args}")
        _ = self._colmap_cmd('model_aligner', args, cli_args)
        return

    def model_analyzer(self):
        """Print statistics about reconstructions."""
        args = [
            '--path', f'{self.colmap_workdir}/sparse/0'
        ]
        logger.info("Running colmap 'model_analyzer'...")
        logger.debug(f"args: {args}")
        out = self._colmap_cmd('model_analyzer', args, {}, to_log=False)
        logger.info(f"Reconstruction statistics: " + out.replace('\n', ', '))
        # Save it as a log file:
        with open(f'{self.colmap_workdir}/model_analyzer.log', 'w') as f:
            f.writelines(out)
        return

    def image_undistorter(self):
        """Undistort images and export them for MVS or to external dense reconstruction software."""
        args = [
            '--input_path', f'{self.colmap_workdir}/sparse/0',
            '--image_path', f'{self.colmap_workdir}/images',
            '--output_path', f'{self.colmap_workdir}/dense'
        ]
        cli_args = self.all_cli_args.get('image_undistorter', {})
        logger.info("Running colmap 'image_undistorter'...")
        logger.debug(f"args: {args}")
        logger.debug(f"cli_args: {cli_args}")
        _ = self._colmap_cmd('image_undistorter', args, cli_args)
        return

    def patch_match_stereo(self):
        """Dense 3D reconstruction / mapping using MVS after running the `image_undistorter` to initialize the workspace."""
        args = ['--workspace_path', f'{self.colmap_workdir}/dense']
        cli_args = self.all_cli_args.get('patch_match_stereo', {})
        logger.info("Running colmap 'patch_match_stereo'...")
        logger.debug(f"args: {args}")
        logger.debug(f"cli_args: {cli_args}")
        _ = self._colmap_cmd('patch_match_stereo', args, cli_args)
        return

    def stereo_fusion(self):
        """Fusion of `patch_match_stereo` results into to a colored point cloud."""
        args = [
            '--workspace_path', f'{self.colmap_workdir}/dense',
            '--output_path', f'{self.colmap_workdir}/dense/fused.ply'
        ]
        cli_args = self.all_cli_args.get('stereo_fusion', {})
        logger.info("Running colmap 'stereo_fusion'...")
        logger.debug(f"args: {args}")
        logger.debug(f"cli_args: {cli_args}")
        _ = self._colmap_cmd('stereo_fusion', args, cli_args)
        return

    def get_intrinsics(self):
        """Get the camera intrinsic dictionary."""
        # Defines the path to the COLMAP image binary file and make sure it exists:
        cam_bin = Path(f'{self.sparse_dir}/0/cameras.bin')
        try:
            assert cam_bin.is_file()
        except:
            logger.error(f"Could not find '{cam_bin}' file!")
            logger.info("Call the `mapper` method first!")
            return None
        # - Read COLMAP 'cameras' binary and convert it to dictionary:
        intrinsics = colmap_cameras_to_dict(cam_bin)
        # - Convert 'cameras' dictionary to OpenCV cameras dictionary:
        intrinsics = cameras_model_to_opencv_model(intrinsics)
        return intrinsics

    def get_extrinsics(self):
        """Get the camera extrinsic dictionary."""
        # Defines a path to COLMAP `images.bin` binary file and make sure it exists:
        img_bin = Path(f'{self.sparse_dir}/0/images.bin')
        try:
            assert img_bin.is_file()
        except:
            logger.error(f"Could not find '{img_bin}' file!")
            logger.info("Call the `mapper` method first!")
            return None
        # - Read COLMAP 'cameras' binary and convert it to dictionary:
        extrinsics = colmap_images_to_dict(img_bin)
        return extrinsics

    def export_camera_parameters(self):
        """Export camera intrinsics and extrinsics to images metadata."""
        intrinsics = self.get_intrinsics()
        extrinsics = self.get_extrinsics()
        if intrinsics is not None and extrinsics is not None:
            self.image_files = export_camera_parameters(self.image_files, intrinsics, extrinsics, self.image_names)
        return None

    def get_sparse_pcd(self):
        """Return the sparse point-cloud.

        Returns
        -------
        open3d.geometry.PointCloud
            Colored point cloud object.
        """
        pts_bin = Path(f'{self.sparse_dir}/0/points3D.bin')
        try:
            assert pts_bin.is_file()
        except:
            logger.error(f"Could not find '{pts_bin}' file!")
            logger.info("Call the `mapper` method first!")
            return None
        # - Read COLMAP 'points3D' binary and convert to point cloud:
        sparse_pcd = colmap_points_to_pcd(pts_bin)
        return sparse_pcd

    def clean_up(self):
        """Removes the temporary working directory and its contents."""
        try:
            shutil.rmtree(self.colmap_workdir)
        except PermissionError as e:
            logger.error(f"Permission denied while removing {self.colmap_workdir}: {e}")
        except FileNotFoundError as e:
            logger.debug(f"Directory {self.colmap_workdir} already removed or not found: {e}")
        except OSError as e:
            logger.error(f"Failed to remove directory {self.colmap_workdir}: {e}")
        else:
            logger.info(f"Removed COLMAP's temporary working directory: `{self.colmap_workdir}`.")
        return

    def run(self):
        """Run a COLMAP SfM (& MVS) reconstruction.

        Notes
        -----
        If a bounding-box was specified at object instantiation, and it leads to an empty sparse point cloud, we return
         the non-cropped version.
        The same goes for dense (colored) point cloud.

        Returns
        -------
        dict
            Dictionary of point ids (as keys) from sparse reconstruction with following keys:
                'id': int
                    id of the point, same as key of higher level
                'xyz': list
                    list of 3D coordinates
                'rgb': list
                    color of the point
                'error': float
                    error associated with the point
                'image_ids': list
                    list of image ids where the point is extracted from
                'point2D_idxs': list
                    ???
        dict
            Dictionary of image ids (as keys) with following keys:
            'id': int
                id of the image, same as key of higher level
            'qvec': list
                ???
            'tvec': list
                ???
            'rotmat': list
                Rotation matrix, defines the orientation of the image in 3D ?
            'camera_id': int
                ???
            'name': str
                filename of the image
            'xys': list
                ???
            'point3D_ids': list
                ???
        dict
            Dictionary of cameras by id, defines used model & other parameters.
        open3d.geometry.PointCloud
            Point-cloud obtained by sparse reconstruction.
        open3d.geometry.PointCloud
            Point-cloud obtained by dense reconstruction, can be `None` if not
            required.
        dict
            Dictionary of min/max point positions in 'x', 'y' & 'z' directions.
            Defines a bounding box of object position in space.

        Raises
        ------
        Exception
            If the reconstructed sparse point-cloud is empty.

        """
        # -- Sparse point cloud reconstruction by COLMAP:
        # - Performs image features extraction:
        self.feature_extractor()
        # - Performs image features matching:
        self.matcher()
        # - Performs sparse point cloud reconstruction:
        self.mapper()
        # - If required, align sparse point cloud to coordinate system of given camera centers:
        if self.align_pcd:
            self.model_aligner()
        # - Print statistics about reconstruction.
        self.model_analyzer()

        # -- Convert COLMAP binaries (cameras, images & points) to more accessible formats:
        intrinsics = self.get_intrinsics()
        extrinsics = self.get_extrinsics()
        # - Read COLMAP 'points3D' binary and convert to point cloud:
        sparse_pcd = self.get_sparse_pcd()
        # - Read COLMAP 'points3D' binary and convert to dictionary:
        points = colmap_points_to_dict(f'{self.sparse_dir}/0/points3D.bin')
        # - Raise an error if the sparse point cloud is empty:
        if len(sparse_pcd.points) == 0:
            raise Exception("Reconstructed sparse point cloud is EMPTY!")

        self.image_files = export_camera_parameters(self.image_files, intrinsics, extrinsics, self.image_names)

        # -- If required, performs dense point cloud reconstruction:
        dense_pcd = None
        if self.compute_dense:
            # - Undistort images prior to dense reconstruction & initialize workspace:
            self.image_undistorter()
            # - Dense 3D point cloud reconstruction:
            self.patch_match_stereo()
            # - Performs coloring of the dense point cloud:
            self.stereo_fusion()
            # - Read the colored dense point cloud:
            dense_pcd = o3d.io.read_point_cloud(f'{self.dense_dir}/fused.ply')
            # Print statistics about reconstruction.
            self.model_analyzer()

        # -- PointCloud(s) cropping by bounding-box & minimal bounding-box estimation:
        # WARNING: We try to crop the DENSE point cloud first as it should contain info missing from the sparse!
        # - Try to crop the dense point cloud (if any) by bounding-box (if any):
        if self.bounding_box is not None and self.compute_dense:
            crop_dense_pcd = proc3d.crop_point_cloud(dense_pcd, self.bounding_box)
            # - Replace the dense point cloud with a cropped version only if it is not empty:
            if len(crop_dense_pcd.points) == 0:
                logger.critical("Empty dense point cloud after cropping by bounding box!")
                logger.info(f"Used bounding box: {self.bounding_box}")
                logger.info("Using non-cropped version")
                self.bounding_box = None
            else:
                dense_pcd = crop_dense_pcd
        # - Try to crop the sparse point cloud by bounding-box (if any):
        if self.bounding_box is not None:
            crop_sparse_pcd = proc3d.crop_point_cloud(sparse_pcd, self.bounding_box)
            # - Replace the sparse point cloud with a cropped version only if it is not empty:
            if len(crop_sparse_pcd.points) == 0:
                logger.critical("Empty sparse point cloud after cropping by bounding box!")
                logger.info(f"Used bounding box: {self.bounding_box}")
                logger.info("Using non-cropped version")
                # Check if we have a DENSE pcd that may contain points inside the bounding-box...
                # else set to `None` to try automatic
                if dense_pcd is None:
                    self.bounding_box = None
            else:
                sparse_pcd = crop_sparse_pcd

        # - AUTOMATIC estimation of bounding-box from dense (if any) or sparse point cloud if not manually defined:
        if self.bounding_box is None:
            if dense_pcd is not None:
                points_array = np.asarray(dense_pcd.points)
            else:
                points_array = np.asarray(sparse_pcd.points)
            # Get the bounding-box using min & max in each direction +/- 5% of the range in each direction
            x_min, y_min, z_min = points_array.min(axis=0)
            x_max, y_max, z_max = points_array.max(axis=0)
            x_margin = (x_max - x_min) * 0.05  # to give a margin of 5% of the axis range
            y_margin = (y_max - y_min) * 0.05  # to give a margin of 5% of the axis range
            z_margin = (z_max - z_min) * 0.05  # to give a margin of 5% of the axis range

            def _lower(val, margin):
                return np.floor(np.array(val - margin))

            def _upper(val, margin):
                return np.ceil(np.array(val + margin))

            self.bounding_box = {"x": [_lower(x_min, x_margin), _upper(x_max, x_margin)],
                                 "y": [_lower(y_min, y_margin), _upper(y_max, y_margin)],
                                 "z": [_lower(z_min, z_margin), _upper(z_max, z_margin)]}
            logger.info(f"Automatically estimated bounding-box: {self.bounding_box}")
        logger.info(f"See {self.log_file} for a detailed log about COLMAP jobs...")

        return points, extrinsics, intrinsics, sparse_pcd, dense_pcd, self.bounding_box


def test_runner(test_dataset='real_plant', colmap_exe="roboticsmicrofarms/colmap:3.8", **kwargs):
    """Create a ColmapRunner instance.

    Parameters
    ----------
    test_dataset : str
        Name of the test dataset to use.
        Defaults to 'real_plant'.
    colmap_exe : str
        Name of the `colmap_exe` to use.
        Defaults to 'roboticsmicrofarms/colmap:3.8'

    Returns
    -------
    plant3dvision.colmap.ColmapRunner
        A ColmapRunner instance.

    Examples
    --------
    >>> from plant3dvision.colmap import test_runner
    >>> colmap = test_runner()
    >>> print(colmap.colmap_exe)
    roboticsmicrofarms/colmap:3.8
    """
    from plantdb.commons.test_database import test_database
    db = test_database(test_dataset)
    db.connect()
    # - Select the dataset to reconstruct:
    dataset = db.get_scan(test_dataset)
    # - Get the corresponding 'images' fileset:
    images_fileset = dataset.get_fileset('images')
    image_files = images_fileset.get_files()
    args = {"feature_extractor": {"--ImageReader.single_camera": "1"}}
    return ColmapRunner(image_files, all_cli_args=args, colmap_exe=colmap_exe, **kwargs)
