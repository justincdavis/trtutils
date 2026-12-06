# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""Tests for src/trtutils/models/ -- which model wrappers antialias downscales by default."""

from __future__ import annotations

import inspect

import pytest

import trtutils.models as models
from trtutils.image import (
    Classifier,
    DepthEstimator,
    Detector,
    FeatureExtractor,
    HandInteractionDetector,
    ImageEncoder,
    ImageRestorer,
    OBBDetector,
    PoseEstimator,
    Segmenter,
    SemanticSegmenter,
)
from trtutils.image._image_model import ImageModel

pytestmark = pytest.mark.cpu

# upstream preprocessing resizes these with PIL / torchvision antialiasing; changing this set
# changes their default outputs, so it must be deliberate
ANTIALIASED = {
    # torchvision semantic segmenters
    "DeepLabV3",
    # Hugging Face image processor resizes PIL images
    "SegFormer",
    # torchvision classifiers
    "AlexNet",
    "ConvNeXt",
    "DenseNet",
    "EfficientNet",
    "EfficientNetV2",
    "GoogLeNet",
    "Inception",
    "MNASNet",
    "MaxViT",
    "MobileNetV2",
    "MobileNetV3",
    "RegNet",
    "ResNeXt",
    "ResNet",
    "ShuffleNetV2",
    "SqueezeNet",
    "SwinTransformer",
    "SwinTransformerV2",
    "VGG",
    "ViT",
    "WideResNet",
    # feature extractors whose timm transform resizes PIL images bicubic
    "DINOv2",
    "DINOv3",
    "DINOv3ConvNeXt",
    # person re-ID models whose torchreid / FastReID test transform resizes PIL images
    "FastReID",
    "OSNet",
    # SAM resizes PIL images, antialiased
    "MobileSAMEncoder",
    "SAMEncoder",
    # SAM2Transforms resizes tensors with torchvision Resize, antialiased
    "SAM2Encoder",
    # timm classifiers
    "DeiT",
    "DeiT3",
    "MobileNetV4",
    # DETR detectors whose upstream resizes PIL images with torchvision
    "DEIM",
    "DEIMv2",
    "DFINE",
    "RFDETR",
    "RTDETRv1",
    "RTDETRv2",
    "RTDETRv4",
}
# OCR preprocesses with its own bit-exact OpenCV pipeline and has no antialias option
# the SAM mask decoder takes no image; MobileSAM is not an ImageModel, its test is below
NO_OPTION = {
    "PPOCR",
    "PPOCRDetector",
    "PPOCRRecognizer",
    "MobileSAM",
    "MobileSAMDecoder",
    "SAM",
    "SAMDecoder",
    "SAM2",
    "SAM2Decoder",
}


def _default(cls: type) -> object:
    return inspect.signature(cls.__init__).parameters["antialias"].default


@pytest.mark.parametrize("name", sorted(set(models.__all__) - NO_OPTION))
def test_wrapper_antialias_default(name) -> None:
    """Wrappers of antialiasing upstreams default antialias on, all others off."""
    cls = getattr(models, name)
    assert issubclass(cls, ImageModel)
    assert _default(cls) is (name in ANTIALIASED)


@pytest.mark.parametrize(
    "cls",
    [
        pytest.param(cls, id=cls.__name__)
        for cls in (
            ImageModel,
            Detector,
            Classifier,
            DepthEstimator,
            FeatureExtractor,
            HandInteractionDetector,
            Segmenter,
            PoseEstimator,
            OBBDetector,
            SemanticSegmenter,
            ImageRestorer,
            ImageEncoder,
        )
    ],
)
def test_task_antialias_default(cls) -> None:
    """Task models default antialias off."""
    assert _default(cls) is False


def test_mobile_sam_antialias_default() -> None:
    """MobileSAM forwards antialias to its encoder, on as the encoder's default."""
    assert _default(models.MobileSAM) is _default(models.MobileSAMEncoder) is True


def test_sam_antialias_default() -> None:
    """SAM forwards antialias to its encoder, on as the encoder's default."""
    assert _default(models.SAM) is _default(models.SAMEncoder) is True


def test_sam2_antialias_default() -> None:
    """SAM2 forwards antialias to its encoder, on as the encoder's default."""
    assert _default(models.SAM2) is _default(models.SAM2Encoder) is True


def test_antialiased_names_exist() -> None:
    """Every pinned name is a model wrapper."""
    assert set(models.__all__) >= ANTIALIASED
