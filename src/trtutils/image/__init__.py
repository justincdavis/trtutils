# Copyright (c) 2025-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""
Utilities for using TensorRT on images.

Submodules
----------
:mod:`hooks`
    Hooks for building TensorRT engines of image models.
:mod:`kernels`
    Kernels for image processing with TensorRT.
:mod:`preprocessors`
    Preprocessors for images.
:mod:`postprocessors`
    Postprocessors for images.
:mod:`interfaces`
    Interfaces for image models.
:mod:`onnx_models`
    Base ONNX models for creating 'micro-engines' for image processing.
:mod:`sahi`
    SAHI (Slicing Aided Hyper Inference) for object detection.
:mod:`schema`
    Input and output schemas, to override a model's detected export layout.
:mod:`types`
    Type aliases for image model results.

Classes
-------
:class:`Classifier`
    Wrapper around classification models.
:class:`DepthEstimator`
    Wrapper around depth estimation models.
:class:`Detector`
    Wrapper around detection models.
:class:`FeatureExtractor`
    Wrapper around feature extraction models (image embeddings and feature maps).
:class:`HandInteractionDetector`
    Wrapper around hand-object interaction models.
:class:`ImageRestorer`
    Wrapper around image restoration / super-resolution models.
:class:`TextDetector`
    Wrapper around DB text detection models (e.g. PP-OCR).
:class:`TextRecognizer`
    Wrapper around CTC text recognition models (e.g. PP-OCR).
:class:`OCR`
    Two-stage OCR pipeline of a TextDetector and a TextRecognizer.
:class:`ImageEncoder`
    Wrapper around image encoders (e.g. the SAM image encoder).
:class:`MaskDecoder`
    Wrapper around SAM-style prompt and mask decoders.
:class:`PromptableSegmenter`
    Promptable segmentation pipeline of an ImageEncoder and a MaskDecoder.
:class:`~trtutils.image.sahi.SAHI`
    SAHI wrapper for slicing aided inference.
:class:`OBBDetector`
    Wrapper around oriented bounding box detection models.
:class:`PoseEstimator`
    Wrapper around pose estimation models.
:class:`Segmenter`
    Wrapper around instance segmentation models.
:class:`SemanticSegmenter`
    Wrapper around semantic segmentation models.
:class:`ImageModel`
    Base class for models which process images.

Functions
---------
:func:`draw_bboxes`
    Draw bounding boxes (with optional score/class tags) on an image.
:func:`draw_text`
    Draw text on an image.

Constants
---------
:data:`COCO91_TO_COCO80`
    COCO category ids (1-90) to 80-class indices, for use as a detector ``class_map``.

"""

from __future__ import annotations

from . import (
    hooks,
    interfaces,
    kernels,
    onnx_models,
    postprocessors,
    preprocessors,
    sahi,
    schema,
)
from ._class_maps import COCO91_TO_COCO80
from ._classifier import Classifier
from ._depth_estimator import DepthEstimator
from ._detector import Detector
from ._draw import draw_bboxes, draw_text
from ._feature_extractor import FeatureExtractor
from ._hand_interaction import HandInteractionDetector
from ._image_model import ImageModel
from ._image_restorer import ImageRestorer
from ._obb_detector import OBBDetector
from ._ocr import OCR, TextDetector, TextRecognizer
from ._pose_estimator import PoseEstimator
from ._promptable_segmenter import ImageEncoder, MaskDecoder, PromptableSegmenter
from ._segmenter import Segmenter
from ._semantic_segmenter import SemanticSegmenter
from .sahi import SAHI

__all__ = [
    "COCO91_TO_COCO80",
    "OCR",
    "SAHI",
    "Classifier",
    "DepthEstimator",
    "Detector",
    "FeatureExtractor",
    "HandInteractionDetector",
    "ImageEncoder",
    "ImageModel",
    "ImageRestorer",
    "MaskDecoder",
    "OBBDetector",
    "PoseEstimator",
    "PromptableSegmenter",
    "Segmenter",
    "SemanticSegmenter",
    "TextDetector",
    "TextRecognizer",
    "draw_bboxes",
    "draw_text",
    "hooks",
    "interfaces",
    "kernels",
    "onnx_models",
    "postprocessors",
    "preprocessors",
    "sahi",
    "schema",
]
