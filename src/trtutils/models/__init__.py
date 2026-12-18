# Copyright (c) 2024-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""
Implementations of various deep learning models.

Classes
-------
:class:`.YOLO`
    Alias for the Detector class with args preset for YOLO.
:class:`.YOLOv3`
    Alias for the YOLO class with args preset for YOLOv3.
:class:`.YOLOv5`
    Alias for the YOLO class with args preset for YOLOv5.
:class:`.YOLOv7`
    Alias for the YOLO class with args preset for YOLOv7.
:class:`.YOLOv8`
    Alias for the YOLO class with args preset for YOLOv8.
:class:`.YOLOv9`
    Alias for the YOLO class with args preset for YOLOv9.
:class:`.YOLOv10`
    Alias for the YOLO class with args preset for YOLOv10.
:class:`.YOLOv11`
    Alias for the YOLO class with args preset for YOLOv11.
:class:`.YOLOv12`
    Alias for the YOLO class with args preset for YOLOv12.
:class:`.YOLOv13`
    Alias for the YOLO class with args preset for YOLOv13.
:class:`.YOLOv26`
    Alias for the YOLO class with args preset for YOLOv26.
:class:`.YOLOX`
    Alias for the YOLO class with args preset for YOLOX.
:class:`.DETR`
    Alias for the Detector class with args preset for DETR.
:class:`.RTDETRv1`
    Alias for the DETR class with args preset for RT-DETRv1.
:class:`.RTDETRv2`
    Alias for the DETR class with args preset for RT-DETRv2.
:class:`.RTDETRv3`
    Alias for the DETR class with args preset for RT-DETRv3.
:class:`.RTDETRv4`
    Alias for the DETR class with args preset for RT-DETRv4.
:class:`.DFINE`
    Alias for the DETR class with args preset for D-FINE.
:class:`.DEIM`
    Alias for the DETR class with args preset for DEIM.
:class:`.DEIMv2`
    Alias for the DETR class with args preset for DEIMv2.
:class:`.RFDETR`
    Alias for the DETR class with args preset for RF-DETR.
:class:`.AlexNet`
    Alias for the Classifier class with args preset for AlexNet.
:class:`.ConvNeXt`
    Alias for the Classifier class with args preset for ConvNeXt.
:class:`.DeiT`
    Alias for the Classifier class with args preset for DeiT.
:class:`.DeiT3`
    Alias for the Classifier class with args preset for DeiT III.
:class:`.DenseNet`
    Alias for the Classifier class with args preset for DenseNet.
:class:`.EfficientNet`
    Alias for the Classifier class with args preset for EfficientNet.
:class:`.EfficientNetV2`
    Alias for the Classifier class with args preset for EfficientNet V2.
:class:`.GoogLeNet`
    Alias for the Classifier class with args preset for GoogLeNet.
:class:`.Inception`
    Alias for the Classifier class with args preset for Inception V3.
:class:`.MaxViT`
    Alias for the Classifier class with args preset for MaxViT.
:class:`.MNASNet`
    Alias for the Classifier class with args preset for MNASNet.
:class:`.MobileNetV2`
    Alias for the Classifier class with args preset for MobileNet V2.
:class:`.MobileNetV3`
    Alias for the Classifier class with args preset for MobileNet V3.
:class:`.MobileNetV4`
    Alias for the Classifier class with args preset for MobileNetV4.
:class:`.RegNet`
    Alias for the Classifier class with args preset for RegNet.
:class:`.ResNet`
    Alias for the Classifier class with args preset for ResNet.
:class:`.ResNeXt`
    Alias for the Classifier class with args preset for ResNeXt.
:class:`.ShuffleNetV2`
    Alias for the Classifier class with args preset for ShuffleNet V2.
:class:`.SqueezeNet`
    Alias for the Classifier class with args preset for SqueezeNet.
:class:`.SwinTransformer`
    Alias for the Classifier class with args preset for Swin Transformer.
:class:`.SwinTransformerV2`
    Alias for the Classifier class with args preset for Swin Transformer V2.
:class:`.VGG`
    Alias for the Classifier class with args preset for VGG.
:class:`.ViT`
    Alias for the Classifier class with args preset for ViT.
:class:`.WideResNet`
    Alias for the Classifier class with args preset for Wide ResNet.
:class:`.DepthAnythingV1`
    Alias for the DepthEstimator class with args preset for Depth-Anything-V1.
:class:`.DepthAnythingV2`
    Alias for the DepthEstimator class with args preset for Depth-Anything-V2.
:class:`.DepthAnythingV2Metric`
    Alias for the DepthEstimator class with args preset for the Depth-Anything-V2 metric models.
:class:`.HOIDETR`
    Alias for the HandInteractionDetector class with args preset for HOI-DETR.
:class:`.Hands23`
    Alias for the HandInteractionDetector class with args preset for Hands23.
:class:`.DepthAnythingV3`
    Alias for the DepthEstimator class with args preset for Depth-Anything-V3.
:class:`.DINOv2`
    Alias for the FeatureExtractor class with args preset for DINOv2.
:class:`.DINOv3`
    Alias for the FeatureExtractor class with args preset for DINOv3.
:class:`.DepthPro`
    Alias for the DepthEstimator class with args preset for Depth Pro (metric depth).
:class:`.DepthPro2`
    Alias for the DepthEstimator class with args preset for Depth Pro 2 (metric depth).
:class:`.OSNet`
    Alias for the FeatureExtractor class with args preset for OSNet person re-ID.
:class:`.FastReID`
    Alias for the FeatureExtractor class with args preset for FastReID person re-ID.
:class:`.DINOv3ConvNeXt`
    Alias for the FeatureExtractor class with args preset for the DINOv3 ConvNeXt backbones.
:class:`.RealESRGAN`
    Alias for the ImageRestorer class with args preset for Real-ESRGAN.
:class:`.PPOCRDetector`
    Alias for the TextDetector class with args preset for PaddleOCR (PP-OCR) detection.
:class:`.PPOCRRecognizer`
    Alias for the TextRecognizer class with args preset for PaddleOCR (PP-OCR) recognition.
:class:`.PPOCR`
    Alias for the OCR class combining PPOCRDetector and PPOCRRecognizer.
:class:`.YOLOv8Seg`
    Alias for the Segmenter class with args preset for YOLOv8-Seg.
:class:`.YOLOv9Seg`
    Alias for the Segmenter class with args preset for YOLOv9-Seg.
:class:`.YOLOv11Seg`
    Alias for the Segmenter class with args preset for YOLOv11-Seg.
:class:`.YOLOv12Seg`
    Alias for the Segmenter class with args preset for YOLOv12-Seg.
:class:`.YOLOv26Seg`
    Alias for the Segmenter class with args preset for YOLOv26-Seg.
:class:`.DeepLabV3`
    Alias for the SemanticSegmenter class with args preset for torchvision DeepLabV3.
:class:`.YOLOE`
    Alias for the Segmenter class with args preset for YOLOE (open-vocabulary).
:class:`.SegFormer`
    Alias for the SemanticSegmenter class with args preset for Hugging Face SegFormer.
:class:`.YOLOv8Pose`
    Alias for the PoseEstimator class with args preset for YOLOv8-Pose.
:class:`.YOLOv11Pose`
    Alias for the PoseEstimator class with args preset for YOLOv11-Pose.
:class:`.YOLOv26Pose`
    Alias for the PoseEstimator class with args preset for YOLOv26-Pose.
:class:`.RTMO`
    Alias for the PoseEstimator class with args preset for RTMO.
:class:`.YuNet`
    Alias for the PoseEstimator class with args preset for the YuNet face detector.
:class:`.YOLOv8OBB`
    Alias for the OBBDetector class with args preset for YOLOv8-OBB.
:class:`.YOLOv11OBB`
    Alias for the OBBDetector class with args preset for YOLOv11-OBB.
:class:`.YOLOv26OBB`
    Alias for the OBBDetector class with args preset for YOLOv26-OBB.
:class:`.YOLOv8Cls`
    Alias for the Classifier class with args preset for YOLOv8-Cls.
:class:`.YOLOv11Cls`
    Alias for the Classifier class with args preset for YOLOv11-Cls.
:class:`.YOLOv26Cls`
    Alias for the Classifier class with args preset for YOLOv26-Cls.
:class:`.SAMEncoder`
    Alias for the ImageEncoder class with args preset for the SAM (ViT-B, ViT-L) encoders.
:class:`.SAMDecoder`
    Alias for the MaskDecoder class with args preset for the SAM (ViT-B, ViT-L) decoders.
:class:`.SAM`
    Alias for the PromptableSegmenter class combining a SAMEncoder and a SAMDecoder.
:class:`.SAM2Encoder`
    Alias for the ImageEncoder class with args preset for the SAM 2.1 (Hiera) encoders.
:class:`.SAM2Decoder`
    Alias for the MaskDecoder class with args preset for the SAM 2.1 (Hiera) decoders.
:class:`.SAM2`
    Alias for the PromptableSegmenter class combining a SAM2Encoder and a SAM2Decoder.
:class:`.MobileSAMEncoder`
    Alias for the ImageEncoder class with args preset for the MobileSAM (TinyViT) encoder.
:class:`.MobileSAMDecoder`
    Alias for the MaskDecoder class with args preset for the MobileSAM decoder.
:class:`.MobileSAM`
    Alias for the PromptableSegmenter class combining a MobileSAMEncoder and a MobileSAMDecoder.

"""

from __future__ import annotations

from .classifiers import (
    VGG,
    AlexNet,
    ConvNeXt,
    DeiT,
    DeiT3,
    DenseNet,
    EfficientNet,
    EfficientNetV2,
    GoogLeNet,
    Inception,
    MaxViT,
    MNASNet,
    MobileNetV2,
    MobileNetV3,
    MobileNetV4,
    RegNet,
    ResNet,
    ResNeXt,
    ShuffleNetV2,
    SqueezeNet,
    SwinTransformer,
    SwinTransformerV2,
    ViT,
    WideResNet,
    YOLOv8Cls,
    YOLOv11Cls,
    YOLOv26Cls,
)
from .depth_estimators import (
    DepthAnythingV1,
    DepthAnythingV2,
    DepthAnythingV2Metric,
    DepthAnythingV3,
    DepthPro,
    DepthPro2,
)
from .detectors import (
    DEIM,
    DETR,
    DFINE,
    RFDETR,
    YOLO,
    YOLOX,
    DEIMv2,
    RTDETRv1,
    RTDETRv2,
    RTDETRv3,
    RTDETRv4,
    YOLOv3,
    YOLOv5,
    YOLOv7,
    YOLOv8,
    YOLOv9,
    YOLOv10,
    YOLOv11,
    YOLOv12,
    YOLOv13,
    YOLOv26,
)
from .feature_extractors import DINOv2, DINOv3, DINOv3ConvNeXt
from .hand_interaction import HOIDETR, Hands23
from .image_restorers import RealESRGAN
from .obb_detectors import YOLOv8OBB, YOLOv11OBB, YOLOv26OBB
from .ocr import PPOCR, PPOCRDetector, PPOCRRecognizer
from .pose_estimators import RTMO, YOLOv8Pose, YOLOv11Pose, YOLOv26Pose, YuNet
from .promptable_segmenters import (
    SAM,
    SAM2,
    MobileSAM,
    MobileSAMDecoder,
    MobileSAMEncoder,
    SAM2Decoder,
    SAM2Encoder,
    SAMDecoder,
    SAMEncoder,
)
from .reid import FastReID, OSNet
from .segmenters import YOLOE, YOLOv8Seg, YOLOv9Seg, YOLOv11Seg, YOLOv12Seg, YOLOv26Seg
from .semantic_segmenters import DeepLabV3, SegFormer

__all__ = [
    "DEIM",
    "DETR",
    "DFINE",
    "HOIDETR",
    "PPOCR",
    "RFDETR",
    "RTMO",
    "SAM",
    "SAM2",
    "VGG",
    "YOLO",
    "YOLOE",
    "YOLOX",
    "AlexNet",
    "ConvNeXt",
    "DEIMv2",
    "DINOv2",
    "DINOv3",
    "DINOv3ConvNeXt",
    "DeepLabV3",
    "DeiT",
    "DeiT3",
    "DenseNet",
    "DepthAnythingV1",
    "DepthAnythingV2",
    "DepthAnythingV2Metric",
    "DepthAnythingV3",
    "DepthPro",
    "DepthPro2",
    "EfficientNet",
    "EfficientNetV2",
    "FastReID",
    "GoogLeNet",
    "Hands23",
    "Inception",
    "MNASNet",
    "MaxViT",
    "MobileNetV2",
    "MobileNetV3",
    "MobileNetV4",
    "MobileSAM",
    "MobileSAMDecoder",
    "MobileSAMEncoder",
    "OSNet",
    "PPOCRDetector",
    "PPOCRRecognizer",
    "RTDETRv1",
    "RTDETRv2",
    "RTDETRv3",
    "RTDETRv4",
    "RealESRGAN",
    "RegNet",
    "ResNeXt",
    "ResNet",
    "SAM2Decoder",
    "SAM2Encoder",
    "SAMDecoder",
    "SAMEncoder",
    "SegFormer",
    "ShuffleNetV2",
    "SqueezeNet",
    "SwinTransformer",
    "SwinTransformerV2",
    "ViT",
    "WideResNet",
    "YOLOv3",
    "YOLOv5",
    "YOLOv7",
    "YOLOv8",
    "YOLOv8Cls",
    "YOLOv8OBB",
    "YOLOv8Pose",
    "YOLOv8Seg",
    "YOLOv9",
    "YOLOv9Seg",
    "YOLOv10",
    "YOLOv11",
    "YOLOv11Cls",
    "YOLOv11OBB",
    "YOLOv11Pose",
    "YOLOv11Seg",
    "YOLOv12",
    "YOLOv12Seg",
    "YOLOv13",
    "YOLOv26",
    "YOLOv26Cls",
    "YOLOv26OBB",
    "YOLOv26Pose",
    "YOLOv26Seg",
    "YuNet",
]
