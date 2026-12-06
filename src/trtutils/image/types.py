# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""
Public type aliases for image model results.

Aliases
-------
:data:`Bbox`
    A bounding box as (x1, y1, x2, y2).
:data:`Detection`
    One detection as (bbox, score, class_id).
:data:`Classification`
    One classification as (class_id, confidence).
:data:`Embedding`
    One image embedding as a (C,) float32 vector.
:data:`FeatureMap`
    One dense feature map as a (C, h, w) float32 array.
:data:`HandInteraction`
    One hand-object interaction as (hand, first, second, side, contact).
:data:`RBox`
    A rotated box as (cx, cy, w, h, angle).
:data:`Segmentation`
    One instance segmentation as (bbox, score, class_id, mask).
:data:`SemanticMask`
    One semantic segmentation class map as an (H, W) uint8 array.
:data:`Pose`
    One pose as (bbox, score, keypoints).
:data:`OBBDetection`
    One oriented detection as (rbox, score, class_id).
:data:`RestoredImage`
    One restored image, uint8 BGR at the model's scale.
:data:`TextBox`
    One detected text region as (box, score).
:data:`Text`
    One recognized text line as (text, confidence).
:data:`TextLine`
    One detected and recognized text line as (box, text, score).
:data:`PromptMask`
    One promptable segmentation mask as (mask, predicted IoU).

Examples
--------
>>> from trtutils.image.types import Detection
>>> def largest(dets: list[Detection]) -> Detection: ...

"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from typing_extensions import TypeAlias

#: bounding box as (x1, y1, x2, y2) in original image pixels
Bbox: TypeAlias = Tuple[int, int, int, int]

#: detection as (bbox, score, class_id)
Detection: TypeAlias = Tuple[Bbox, float, int]

#: classification as (class_id, confidence)
Classification: TypeAlias = Tuple[int, float]

#: image embedding, a (C,) float32 vector
Embedding: TypeAlias = np.ndarray

#: dense feature map, a (C, h, w) float32 array on the model's patch grid
FeatureMap: TypeAlias = np.ndarray

#: rotated box as (cx, cy, w, h, angle), angle in radians
RBox: TypeAlias = Tuple[float, float, float, float, float]

#: oriented detection as (rbox, score, class_id)
OBBDetection: TypeAlias = Tuple[RBox, float, int]

#: segmentation as (bbox, score, class_id, mask), mask is uint8 at the original image resolution
Segmentation: TypeAlias = Tuple[Bbox, float, int, np.ndarray]

#: semantic class map, (H, W) uint8 class ids at the original image resolution; class ids
#: are capped at 255, so models with more than 256 classes do not fit
SemanticMask: TypeAlias = np.ndarray

#: pose as (bbox, score, keypoints), keypoints is (K, 3) as x, y, visibility in image pixels
Pose: TypeAlias = Tuple[Bbox, float, np.ndarray]

#: hand interaction as ((hand bbox, score), (first object bbox, score) | None,
#: (second object bbox, score) | None, side | None, contact | None)
HandInteraction: TypeAlias = Tuple[
    Tuple[Bbox, float],
    Optional[Tuple[Bbox, float]],
    Optional[Tuple[Bbox, float]],
    Optional[int],
    Optional[int],
]

#: restored image as a (scale * height, scale * width, 3) uint8 BGR array, like the input images
RestoredImage: TypeAlias = np.ndarray

#: text region as (box, score), box is the (4, 2) float32 corner points (TL, TR, BR, BL)
TextBox: TypeAlias = Tuple[np.ndarray, float]

#: recognized text as (text, confidence)
Text: TypeAlias = Tuple[str, float]

#: text line as (box, text, score), box as in :data:`TextBox`
TextLine: TypeAlias = Tuple[np.ndarray, str, float]

#: promptable segmentation mask as (mask, predicted IoU), mask is (H, W) uint8 (0 or 1) at the
#: original image resolution
PromptMask: TypeAlias = Tuple[np.ndarray, float]

__all__ = [
    "Bbox",
    "Classification",
    "Detection",
    "Embedding",
    "FeatureMap",
    "HandInteraction",
    "OBBDetection",
    "Pose",
    "PromptMask",
    "RBox",
    "RestoredImage",
    "Segmentation",
    "SemanticMask",
    "Text",
    "TextBox",
    "TextLine",
]
