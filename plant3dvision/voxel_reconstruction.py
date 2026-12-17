"""Bounding-box estimation from 2D object detections.

This module holds the standalone algorithm that recovers the 3D axis-aligned
bounding box of a plant from a set of 2D object detections, independent of the
``Voxels`` task. It is the reference implementation used by the
``bounding_box_mode == "detection"`` option.
"""
import logging

import numpy as np
from numpy import ndarray

logger = logging.getLogger(__name__)


def bounding_box_from_detection(
    rgb_files,
    camera_metadata_key: str,
    points3d: ndarray,
    *,
    detection_model: str = "yolo11n.pt",
    detection_classes: list[int] | None = None,
    detection_conf: float = 0.25,
    voxel_size: float = 5.0,
    threshold: float = 0.85,
    prune_ratio: float = 0.98,
    margins: float = 10.0,
) -> dict[str, tuple[float, float]]:
    """Estimate the plant's 3D bounding box from object detections.

    Each RGB image is passed through an object detector to locate the plant; the
    best 2D bounding box is turned into a filled binary mask. The masks are
    averaged-backprojected into a coarse volume over the pruned point cloud and
    the resulting cross-view agreement map is thresholded. The axis-aligned
    world-space bounds of the surviving voxels define the bounding box.

    Parameters
    ----------
    rgb_files : list of plantdb.commons.fsdb.core.File
        The undistorted RGB images to run the object detector on.
    camera_metadata_key : str
        The metadata key holding each image's camera parameters (e.g.
        ``"colmap_camera"``).
    points3d : numpy.ndarray
        The COLMAP point cloud, array of shape ``(n, 3)``.
    detection_model : str, optional
        Path or name of the ``ultralytics.YOLO`` model. Default is
        ``"yolo11n.pt"``.
    detection_classes : list[int], optional
        COCO class ids to look for (class 58 is "potted plant"). Default is
        ``None`` (no class filter).
    detection_conf : float, optional
        Minimum detection confidence. Default is ``0.25``.
    voxel_size : float, optional
        Edge length of a cubic voxel, in mm. Default is ``5.0``.
    threshold : float, optional
        Cross-view agreement threshold in ``[0, 1]`` above which a voxel is
        considered occupied. Default is ``0.85``.
    prune_ratio : float, optional
        Fraction of the point cloud kept when computing the coarse carving grid.
        Default is ``0.98``.
    margins : float, optional
        Extra space, in mm, added around the pruned point cloud for the carving
        grid. Default is ``10.0``.

    Returns
    -------
    dict[str, tuple[float, float]]
        The bounding box with keys ``'x'``, ``'y'`` and ``'z'``, each a
        ``(min, max)`` pair in millimetres.

    Raises
    ------
    RuntimeError
        If no plant is detected in any image, or the thresholded volume is empty.
    """
    # Local import to avoid a circular import between this module and the task.
    from plant3dvision.tasks.voxel_reconstruction import (
        camera_metadata_from_colmap,
        origin_from_bounding_box,
        remap_averaging,
        shape_from_bounding_box,
    )
    from plant3dvision.voxel_cuda import Backprojection
    from plantdb.commons import io
    from ultralytics import YOLO

    classes = list(detection_classes) if detection_classes is not None else None
    model = YOLO(detection_model)

    masks: dict[str, ndarray] = {}
    camera_metadata: dict[str, dict] = {}
    n_detected = 0
    for f in rgb_files:
        img = io.read_image(f)
        det = _detect_plant(model, img, classes, detection_conf)
        if det is None:
            logger.warning(f"No plant detected in '{f.id}'")
            continue
        n_detected += 1
        masks[f.id] = det
        camera_metadata[f.id] = camera_metadata_from_colmap(f.get_metadata(camera_metadata_key))

    if n_detected == 0:
        raise RuntimeError(f"No plant detected in any of the {len(rgb_files)} images!")

    from plant3dvision.proc3d import prune_to_percentile

    points3d = prune_to_percentile(points3d, prune_ratio)
    lo = points3d.min(axis=0) - margins
    hi = points3d.max(axis=0) + margins
    grid_bbox = {
        "x": (float(lo[0]), float(hi[0])),
        "y": (float(lo[1]), float(hi[1])),
        "z": (float(lo[2]), float(hi[2])),
    }
    shape = shape_from_bounding_box(grid_bbox, voxel_size)
    origin = origin_from_bounding_box(grid_bbox)
    logger.info(
        f"Carving detection volume: shape={shape}, "
        f"origin=({origin[0]:.1f}, {origin[1]:.1f}, {origin[2]:.1f}), voxel_size={voxel_size}"
    )

    bp = Backprojection(shape=list(shape), origin=list(origin),
                        voxel_size=float(voxel_size), method="averaging", log=True)
    vol = bp.process_fileset(masks, camera_metadata, invert=False)
    vol = remap_averaging(vol)

    occupied = np.argwhere(vol >= threshold)
    if len(occupied) == 0:
        raise RuntimeError(f"No voxel exceeds the {threshold} agreement threshold; empty volume!")

    mins = origin + occupied.min(axis=0) * voxel_size
    maxs = origin + (occupied.max(axis=0) + 1) * voxel_size
    bbox = {
        "x": (float(mins[0]), float(maxs[0])),
        "y": (float(mins[1]), float(maxs[1])),
        "z": (float(mins[2]), float(maxs[2])),
    }
    logger.info(f"Bounding-box from object detection: {bbox}")
    return bbox


def _detect_plant(model, img: ndarray, classes: list[int] | None, conf: float) -> ndarray | None:
    """Return a filled binary mask of the plant's bounding box, or ``None``.

    Parameters
    ----------
    model :
        The object detection model (``ultralytics.YOLO``).
    img : numpy.ndarray
        The RGB image (H, W, 3).
    classes : list[int] or None
        Optional COCO class filter.
    conf : float
        Minimum detection confidence.

    Returns
    -------
    numpy.ndarray or None
        A binary mask (H, W) with the detected bounding box filled, or ``None``
        if no target class is detected with sufficient confidence.
    """
    results = model.predict(source=img, classes=classes, conf=float(conf), verbose=False)
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return None
    best = int(boxes.conf.argmax())
    x1, y1, x2, y2 = map(int, boxes.xyxy[best].tolist())
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    return mask
