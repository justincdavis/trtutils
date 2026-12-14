# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""
Input and output schemas of the image models.

Each task model detects which export layout its engine has from the engine's tensor
names. Pass a member (or its name as a string) as ``input_schema`` / ``output_schema``
to override the detection.

Enums
-----
:class:`InputSchema`
    Detector (and promptable segmenter image encoder) input layouts.
:class:`OutputSchema`
    Detector output layouts.
:class:`ClassifierOutputSchema`
    Classifier output layouts.
:class:`DepthEstimatorOutputSchema`
    Depth estimator output layouts.
:class:`FeatureExtractorOutputSchema`
    Feature extractor output layouts.
:class:`HandInteractionOutputSchema`
    Hand interaction detector output layouts.
:class:`ImageEncoderOutputSchema`
    Promptable segmenter image encoder output layouts.
:class:`ImageRestorerOutputSchema`
    Image restorer output layouts.
:class:`MaskDecoderInputSchema`
    Promptable segmenter mask decoder input layouts.
:class:`MaskDecoderOutputSchema`
    Promptable segmenter mask decoder output layouts.
:class:`OBBDetectorOutputSchema`
    Oriented bounding box detector output layouts.
:class:`PoseEstimatorOutputSchema`
    Pose estimator output layouts.
:class:`SegmenterOutputSchema`
    Instance segmenter output layouts.
:class:`SemanticSegmenterOutputSchema`
    Semantic segmenter output layouts.
:class:`TextDetectorOutputSchema`
    Text detector output layouts.
:class:`TextRecognizerOutputSchema`
    Text recognizer output layouts.

"""

from __future__ import annotations

from ._schema import (
    ClassifierOutputSchema,
    DepthEstimatorOutputSchema,
    FeatureExtractorOutputSchema,
    HandInteractionOutputSchema,
    ImageEncoderOutputSchema,
    ImageRestorerOutputSchema,
    InputSchema,
    MaskDecoderInputSchema,
    MaskDecoderOutputSchema,
    OBBDetectorOutputSchema,
    OutputSchema,
    PoseEstimatorOutputSchema,
    SegmenterOutputSchema,
    SemanticSegmenterOutputSchema,
    TextDetectorOutputSchema,
    TextRecognizerOutputSchema,
)

__all__ = [
    "ClassifierOutputSchema",
    "DepthEstimatorOutputSchema",
    "FeatureExtractorOutputSchema",
    "HandInteractionOutputSchema",
    "ImageEncoderOutputSchema",
    "ImageRestorerOutputSchema",
    "InputSchema",
    "MaskDecoderInputSchema",
    "MaskDecoderOutputSchema",
    "OBBDetectorOutputSchema",
    "OutputSchema",
    "PoseEstimatorOutputSchema",
    "SegmenterOutputSchema",
    "SemanticSegmenterOutputSchema",
    "TextDetectorOutputSchema",
    "TextRecognizerOutputSchema",
]
