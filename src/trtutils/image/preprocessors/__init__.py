# Copyright (c) 2024-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""
Preprocessors for images.

Classes
--------
:class:`CPUPreprocessor`
    CPU-based preprocessor.
:class:`CUDAPreprocessor`
    CUDA-based preprocessor.
:class:`DLAPreprocessor`
    DLA-based preprocessor.
:class:`TRTPreprocessor`
    TensorRT-based preprocessor.
:class:`ImagePreprocessor`
    Abstract base class for image preprocessors.
:class:`GPUImagePreprocessor`
    Abstract base class for GPU-based image preprocessors.

Functions
---------
:func:`preprocess`
    Preprocess an image for a model.
:func:`preprocess_text_detection`
    Preprocess images for a DB text detection model.
:func:`preprocess_text_recognition`
    Preprocess text line images for a CTC text recognition model.
:func:`resize_text_detection`
    Resize an image to a valid DB text detection input size.
:func:`crop_text_region`
    Crop and rectify a detected text region.
:func:`crop_boxes`
    Crop (x1, y1, x2, y2) boxes out of an image as views.
:func:`encode_prompts`
    Encode image-pixel point and box prompts for a SAM-style mask decoder.

"""

from __future__ import annotations

from ._base import ImagePreprocessor
from ._cpu import CPUPreprocessor, preprocess
from ._cpu_ocr import (
    crop_text_region,
    preprocess_text_detection,
    preprocess_text_recognition,
    resize_text_detection,
)
from ._cpu_promptable import encode_prompts
from ._crops import crop_boxes
from ._cuda import CUDAPreprocessor, GPUImagePreprocessor
from ._dla import DLAPreprocessor
from ._trt import TRTPreprocessor

__all__ = [
    "CPUPreprocessor",
    "CUDAPreprocessor",
    "DLAPreprocessor",
    "GPUImagePreprocessor",
    "ImagePreprocessor",
    "TRTPreprocessor",
    "crop_boxes",
    "crop_text_region",
    "encode_prompts",
    "preprocess",
    "preprocess_text_detection",
    "preprocess_text_recognition",
    "resize_text_detection",
]
