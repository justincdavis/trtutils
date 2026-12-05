# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
from __future__ import annotations

from typing import ClassVar

from trtutils.image._segmenter import Segmenter
from trtutils.models._model import Model


class YOLOv8Seg(Segmenter, Model):
    """Alias of Segmenter with default args for YOLOv8-Seg."""

    _model_type = "yolov8_seg"
    _friendly_name = "YOLOv8-Seg"
    _default_imgsz = 640
    _input_tensors: ClassVar[list[tuple[str, str]]] = [("images", "image")]


class YOLOv9Seg(Segmenter, Model):
    """Alias of Segmenter with default args for YOLOv9-Seg."""

    _model_type = "yolov9_seg"
    _friendly_name = "YOLOv9-Seg"
    _default_imgsz = 640
    _input_tensors: ClassVar[list[tuple[str, str]]] = [("images", "image")]


class YOLOv11Seg(Segmenter, Model):
    """Alias of Segmenter with default args for YOLOv11-Seg."""

    _model_type = "yolov11_seg"
    _friendly_name = "YOLOv11-Seg"
    _default_imgsz = 640
    _input_tensors: ClassVar[list[tuple[str, str]]] = [("images", "image")]


class YOLOv12Seg(Segmenter, Model):
    """Alias of Segmenter with default args for YOLOv12-Seg (the YOLOv12 authors' weights)."""

    _model_type = "yolov12_seg"
    _friendly_name = "YOLOv12-Seg"
    _default_imgsz = 640
    _input_tensors: ClassVar[list[tuple[str, str]]] = [("images", "image")]


class YOLOv26Seg(Segmenter, Model):
    """
    Alias of Segmenter with default args for YOLOv26-Seg.

    YOLOv26 task heads export raw (``end2end=False``) and are decoded with NMS, so
    results can differ from ultralytics' default NMS-free ``.pt`` predict.
    """

    _model_type = "yolov26_seg"
    _friendly_name = "YOLOv26-Seg"
    _default_imgsz = 640
    _input_tensors: ClassVar[list[tuple[str, str]]] = [("images", "image")]


class YOLOE(Segmenter, Model):
    """
    Alias of Segmenter with default args for YOLOE (open-vocabulary YOLO).

    The class names are fixed at export (``Model.download(..., classes=[...])``, by default
    the 80 COCO names; prompt-free ``-pf`` models carry their own vocabulary) and written next
    to the ONNX as ``<output stem>.classes.txt``, one name per line in class id order. Other
    classes need a new export and a new engine. YOLOE-26 heads export raw (``end2end=False``)
    and are decoded with NMS, as for YOLOv26-Seg.
    """

    _model_type = "yoloe"
    _friendly_name = "YOLOE"
    _default_imgsz = 640
    _input_tensors: ClassVar[list[tuple[str, str]]] = [("images", "image")]
