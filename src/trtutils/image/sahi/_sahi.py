# Copyright (c) 2025-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import TYPE_CHECKING

import cv2
import numpy as np
import nvtx

from trtutils._flags import FLAGS
from trtutils._log import LOG
from trtutils.image.postprocessors._common import nms

if TYPE_CHECKING:
    from typing_extensions import Self

    from trtutils.image.interfaces import DetectorInterface
    from trtutils.image.types import Detection


def patch_image(
    image: np.ndarray,
    patch_size: tuple[int, int],
    overlap: tuple[float, float],
) -> tuple[list[np.ndarray], list[tuple[int, int]], tuple[int, int]]:
    """
    Split an image into overlapping patches.

    The image is resized so the patches tile it exactly. patch_size is (width, height) and
    overlap is the (x, y) fraction of a patch shared with its neighbor. Returns the patches,
    their (x, y) offsets and the (width, height) of the resized image the offsets refer to.
    """
    patch_w, patch_h = patch_size
    pad_x = int(overlap[0] * patch_w)
    pad_y = int(overlap[1] * patch_h)
    if pad_x >= patch_w or pad_y >= patch_h:
        err_msg = f"Overlap {overlap} leaves no stride for patch size {patch_size}"
        raise ValueError(err_msg)

    def tiling(patch_dim: int, image_dim: int, pad: int) -> tuple[int, int]:
        if image_dim < patch_dim:
            return patch_dim, 1
        stride = patch_dim - pad
        count = math.ceil((image_dim - patch_dim) / stride) + 1
        return stride * (count - 1) + patch_dim, count

    height, width = image.shape[:2]
    new_w, num_w = tiling(patch_w, width, pad_x)
    new_h, num_h = tiling(patch_h, height, pad_y)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    patches: list[np.ndarray] = []
    offsets: list[tuple[int, int]] = []
    for i in range(num_h):
        for j in range(num_w):
            x = j * (patch_w - pad_x)
            y = i * (patch_h - pad_y)
            patches.append(resized[y : y + patch_h, x : x + patch_w])
            offsets.append((x, y))
    return patches, offsets, (new_w, new_h)


class SAHI:
    """
    Simple implementation of SAHI (Slicing Aided Hyper Inference).

    The image is resized so overlapping slices tile it exactly, each slice is run through
    the detector's ``end2end``, and the detections are mapped back to the input image and
    merged with NMS.
    """

    def __init__(
        self: Self,
        detector: DetectorInterface,
        slice_size: tuple[int, int] | None = None,
        slice_overlap: tuple[float, float] = (0.2, 0.2),
        iou_threshold: float = 0.5,
        *,
        agnostic_nms: bool = False,
        verbose: bool = False,
    ) -> None:
        """
        Initialize the SAHI wrapper.

        Parameters
        ----------
        detector: DetectorInterface
            The detector to wrap.
        slice_size: tuple[int, int] | None, optional
            The (width, height) of the slices to take.
            If None, the slice size will be the detectors input size.
            By default, None.
        slice_overlap: tuple[float, float], optional
            The (x, y) fraction of a slice shared with its neighbor.
            By default, (0.2, 0.2).
        iou_threshold: float, optional
            The IoU threshold of the NMS that merges the detections of all slices.
            By default, 0.5.
        agnostic_nms: bool, optional
            Whether the merging NMS is class agnostic.
            By default, False.
        verbose: bool, optional
            Whether to log per-slice and overall detection counts in :meth:`end2end`,
            unless overridden there.
            By default, False.

        """
        self._nvtx_tags = {
            "init": "sahi::init",
            "execute": "sahi::_execute",
            "end2end": "sahi::end2end",
        }
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["init"])
        self._detector = detector
        slice_size = slice_size if slice_size is not None else detector.input_shape
        self._slice_width = slice_size[0]
        self._slice_height = slice_size[1]
        self._slice_overlap = slice_overlap
        self._iou_threshold = iou_threshold
        self._agnostic_nms = agnostic_nms
        self._verbose = verbose

        # allocate the executor to process contiguous patchs in parallel
        cpu_cores = os.cpu_count()
        cpu_cores = 1 if cpu_cores is None else max(cpu_cores - 1, 1)
        self._executor = ThreadPoolExecutor(max_workers=cpu_cores)
        self._lock = Lock()
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # init

    def _execute(
        self: Self,
        patch: np.ndarray,
        offset: tuple[int, int],
        scale: tuple[float, float],
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        extra_nms: bool | None = None,
        agnostic_nms: bool | None = None,
    ) -> list[Detection]:
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["execute"])
        if not patch.flags.c_contiguous:
            patch = np.ascontiguousarray(patch)
        with self._lock:
            dets = self._detector.end2end(
                [patch],
                conf_thres=conf_thres,
                nms_iou_thres=nms_iou_thres,
                extra_nms=extra_nms,
                agnostic_nms=agnostic_nms,
            )[0]
        x, y = offset
        sx, sy = scale
        corrected_dets = []
        for det in dets:
            bbox, conf, class_id = det
            x1, y1, x2, y2 = bbox
            # offset based on patch
            x1 += x
            y1 += y
            x2 += x
            y2 += y
            # scale based on what patches are generated on
            x1 = int(x1 * sx)
            y1 = int(y1 * sy)
            x2 = int(x2 * sx)
            y2 = int(y2 * sy)
            # write back
            corrected_dets.append(((x1, y1, x2, y2), conf, class_id))
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # execute
        return corrected_dets

    def end2end(
        self: Self,
        image: np.ndarray,
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        extra_nms: bool | None = None,
        agnostic_nms: bool | None = None,
        verbose: bool | None = None,
    ) -> list[Detection]:
        """
        Perform end to end inference using detection model and SAHI.

        Parameters
        ----------
        image : np.ndarray
            The image (HWC format) to perform inference with.
        conf_thres : float, optional
            The confidence threshold with which to retrieve bounding boxes.
            By default None, which uses the detector's own value.
        nms_iou_thres : float, optional
            The IOU threshold to use during the optional/additional
            NMS operation, both per slice and for the final merge
            across slices. By default, None which uses the detector's
            value per slice and ``iou_threshold`` for the merge.
        extra_nms : bool, optional
            Whether or not to perform an additional NMS operation per slice.
            By default None, which uses the detector's value.
        agnostic_nms: bool, optional
            Whether or not to perform class-agnostic NMS for the
            optional/additional operation, both per slice and for the
            final merge across slices. By default None, which uses
            the detector's value per slice and the constructor's
            ``agnostic_nms`` for the merge.
        verbose : bool, optional
            Whether or not to log additional information.
            By default None, which uses the constructor's value.

        Returns
        -------
        list[Detection]
            Detections, each Detection is (bbox, score, class_id).

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["end2end"])
        if verbose is None:
            verbose = self._verbose

        patches, offsets, (nw, nh) = patch_image(
            image, (self._slice_width, self._slice_height), overlap=self._slice_overlap
        )
        height, width = image.shape[:2]
        sx = width / nw
        sy = height / nh

        futures = []
        for patch, offset in zip(patches, offsets):
            futures.append(
                (
                    self._executor.submit(
                        self._execute,
                        patch,
                        offset,
                        (sx, sy),
                        conf_thres,
                        nms_iou_thres,
                        extra_nms=extra_nms,
                        agnostic_nms=agnostic_nms,
                    ),
                    offset,
                )
            )
        detections = []
        for future, offset in futures:
            sub_dets = future.result()
            if verbose:
                LOG.info(f"SAHI: {len(sub_dets)} detections in slice {offset}")
            detections.extend(sub_dets)

        merge_iou = nms_iou_thres if nms_iou_thres is not None else self._iou_threshold
        merge_agnostic = agnostic_nms if agnostic_nms is not None else self._agnostic_nms
        dets = nms(detections, merge_iou, agnostic=merge_agnostic)

        if verbose:
            LOG.info(f"SAHI: {len(dets)} detections overall")

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # end2end
        return dets
