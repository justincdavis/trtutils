# Copyright (c) 2024-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""
CUDA kernel implementations for various preprocessing functions.

Attributes
----------
:attribute:`SCALE_SWAP_TRANSPOSE` : tuple[Path, str]
    Rescales an image, swaps channels, and transposes HWC -> CHW
:attribute:`SST_FAST` : tuple[Path, str]
    Rescales an image, swaps channels, and transposes HWC -> CHW (float32 output)
:attribute:`SST_FAST_F16` : tuple[Path, str]
    Rescales an image, swaps channels, and transposes HWC -> CHW (float16 output)
:attribute:`LETTERBOX_RESIZE` : tuple[Path, str]
    Resizes an image using the letterbox method.
:attribute:`LINEAR_RESIZE` : tuple[Path, str]
    Resizes and image using bilinear interpolation.
:attribute:`TENT_RESIZE` : tuple[Path, str]
    Antialiased resize: a tent filter as wide as the downscale factor, per axis, with the
    arguments and fill of ``LETTERBOX_RESIZE``.
:attribute:`IMAGENET_SST` : tuple[Path, str]
    ImageNet normalization with scale/swap/transpose (float32 output)
:attribute:`IMAGENET_SST_F16` : tuple[Path, str]
    ImageNet normalization with scale/swap/transpose (float16 output)
:attribute:`BGR_TO_BGRX_INT8` : tuple[Path, str]
    Converts a uint8 BGR image to the int8 BGRx (``image ^ 0x80``) a DLA reads.
:attribute:`HALF_TO_FLOAT` : tuple[Path, str]
    Casts float16 values to float32.
:attribute:`DET_CLS_POST` : Path
    Postprocess kernels for detection unletterbox and classification softmax.
:attribute:`HOI_POST` : Path
    Postprocess kernel for hand-object interaction: unletterbox, class-aware NMS, and gather.
:attribute:`YOLO_NMS` : Path
    Postprocess kernels for YOLO-style heads: decode, sort, NMS, and gather.
:attribute:`YOLO_OBB` : Path
    Postprocess kernels for oriented boxes: decode, probiou NMS, and keep.
:attribute:`YOLO_SEG` : Path
    Postprocess kernels for YOLO segmentation masks: clear, probabilities, and masks.
:attribute:`OCR_POST` : Path
    Postprocess kernels for OCR: CTC argmax and DB probability map binarization.
:attribute:`RESTORE_POST` : Path
    Postprocess kernel for image restoration: restored image to uint8 BGR.
:attribute:`OCR_PRE` : Path
    Preprocess kernels for OCR, bit-exact with OpenCV: text detection resize, text box
    crops, and the text recognition input.

"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_KERNEL_DIR = Path(__file__).parent / "_kernels"
_SST_FILE = _KERNEL_DIR / "sst.cu"
_SST_FAST_FILE = _KERNEL_DIR / "sst_opt.cu"
_LETTERBOX_FILE = _KERNEL_DIR / "letterbox.cu"
_LINEAR_FILE = _KERNEL_DIR / "linear.cu"
_SST_IMAGENET_FILE = _KERNEL_DIR / "sst_imagenet.cu"

SST_FAST: tuple[Path, str] = (
    _SST_FAST_FILE,
    "scaleSwapTranspose_opt",
)

SST_FAST_F16: tuple[Path, str] = (
    _SST_FAST_FILE,
    "scaleSwapTranspose_opt_f16",
)

SCALE_SWAP_TRANSPOSE: tuple[Path, str] = (
    _SST_FILE,
    "scaleSwapTranspose",
)

LETTERBOX_RESIZE: tuple[Path, str] = (
    _LETTERBOX_FILE,
    "letterboxResize",
)

LINEAR_RESIZE: tuple[Path, str] = (
    _LINEAR_FILE,
    "linearResize",
)

TENT_RESIZE: tuple[Path, str] = (
    _KERNEL_DIR / "tent.cu",
    "tentResize",
)

IMAGENET_SST: tuple[Path, str] = (
    _SST_IMAGENET_FILE,
    "scaleSwapTransposeImagenet",
)

IMAGENET_SST_F16: tuple[Path, str] = (
    _SST_IMAGENET_FILE,
    "scaleSwapTransposeImagenet_f16",
)

BGR_TO_BGRX_INT8: tuple[Path, str] = (
    _KERNEL_DIR / "dla_pre.cu",
    "bgrToBgrxInt8",
)

HALF_TO_FLOAT: tuple[Path, str] = (
    _KERNEL_DIR / "dla_pre.cu",
    "halfToFloat",
)

DET_CLS_POST: Path = _KERNEL_DIR / "det_cls_post.cu"
HOI_POST: Path = _KERNEL_DIR / "hoi_post.cu"
YOLO_NMS: Path = _KERNEL_DIR / "yolo_nms.cu"
YOLO_OBB: Path = _KERNEL_DIR / "yolo_obb.cu"
YOLO_SEG: Path = _KERNEL_DIR / "yolo_seg.cu"
OCR_POST: Path = _KERNEL_DIR / "ocr_post.cu"
OCR_PRE: Path = _KERNEL_DIR / "ocr_pre.cu"
RESTORE_POST: Path = _KERNEL_DIR / "restore_post.cu"

# loadIndex() in _kernels/postprocess.cuh
_INDEX_KIND = {np.dtype(np.int32): 0, np.dtype(np.float32): 1, np.dtype(np.int64): 2}


def index_kind(dtype: np.dtype | type) -> int:
    """
    Return the loadIndex() kind of an index tensor (class ids, counts).

    Parameters
    ----------
    dtype : np.dtype | type
        The datatype of the index tensor.

    Returns
    -------
    int
        The kind the kernels read it with: 0 for int32, 1 for float32, 2 for int64.

    Raises
    ------
    ValueError
        If dtype is not int32, int64, or float32.

    """
    kind = _INDEX_KIND.get(np.dtype(dtype))
    if kind is None:
        err_msg = f"CUDA postprocess index tensors must be int32, int64, or float32, got {dtype}"
        raise ValueError(err_msg)
    return kind
