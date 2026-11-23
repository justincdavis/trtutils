# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, NamedTuple

from ._deim import export_deim, export_deimv2
from ._depth_anything import (
    export_depth_anything_v1,
    export_depth_anything_v2,
    export_depth_anything_v3,
)
from ._depth_pro import export_depth_pro, export_depth_pro_2
from ._dfine import export_dfine, export_rtdetrv4
from ._fastreid import export_fastreid
from ._hands23 import export_hands23
from ._hoi_detr import export_hoi_detr
from ._osnet import export_osnet
from ._ppocr import export_ppocr
from ._realesrgan import export_realesrgan
from ._rfdetr import export_rfdetr
from ._rtdetr import export_rtdetrv1, export_rtdetrv2, export_rtdetrv3
from ._rtmo import export_rtmo
from ._sam import export_mobile_sam, export_sam, export_sam2
from ._segformer import export_segformer
from ._timm import export_timm_classifier, export_timm_features
from ._torchvision import export_torchvision_classifier, export_torchvision_segmenter
from ._ultralytics import export_ultralytics, export_yoloe, export_yoloe_pf
from ._yolo import (
    export_yolov7,
    export_yolov9,
    export_yolov10,
    export_yolov12,
    export_yolov13,
)
from ._yolox import export_yolox
from ._yunet import export_yunet

if TYPE_CHECKING:
    from pathlib import Path


class Exporter(NamedTuple):
    """
    An export function and what it supports.

    Attributes
    ----------
    fn : Callable[..., Path]
        The export function, called as ``fn(directory, config, python_path, bin_path,
        model, opset, imgsz, **kwargs)``.
    batch : bool
        Whether ``fn`` accepts ``batch`` and ``dynamic``. When False, a batch above 1
        or a dynamic request is rejected.
    dynamic_default : bool
        Whether the export is dynamic when neither ``batch`` nor ``dynamic`` is given.
    hw : bool
        Whether ``fn`` accepts a non-square ``imgsz`` as a ``(height, width)`` tuple. When
        False, ``fn`` only ever gets an int and a non-square size is rejected.
    classes : bool
        Whether ``fn`` accepts ``classes``, the class names (text prompts) baked into an
        open-vocabulary export. When False, a ``classes`` request is rejected.

    """

    fn: Callable[..., Path]
    batch: bool = False
    dynamic_default: bool = False
    hw: bool = False
    classes: bool = False


# config entries name their exporter with the "exporter" key
EXPORTERS: dict[str, Exporter] = {
    "deim": Exporter(export_deim),
    "deimv2": Exporter(export_deimv2),
    "depth_anything_v1": Exporter(export_depth_anything_v1),
    "depth_anything_v2": Exporter(export_depth_anything_v2),
    "depth_anything_v3": Exporter(export_depth_anything_v3),
    "depth_pro": Exporter(export_depth_pro),
    "depth_pro_2": Exporter(export_depth_pro_2, hw=True),
    "dfine": Exporter(export_dfine),
    "fastreid": Exporter(export_fastreid, batch=True, dynamic_default=True, hw=True),
    "hands23": Exporter(export_hands23),
    "hoi_detr": Exporter(export_hoi_detr),
    "osnet": Exporter(export_osnet, batch=True, dynamic_default=True, hw=True),
    "mobile_sam": Exporter(export_mobile_sam),
    "ppocr": Exporter(export_ppocr),
    "realesrgan": Exporter(export_realesrgan, hw=True),
    "rfdetr": Exporter(export_rfdetr),
    "rtdetrv1": Exporter(export_rtdetrv1),
    "rtdetrv2": Exporter(export_rtdetrv2),
    "rtdetrv3": Exporter(export_rtdetrv3),
    "rtdetrv4": Exporter(export_rtdetrv4),
    "rtmo": Exporter(export_rtmo),
    "segformer": Exporter(export_segformer, batch=True, dynamic_default=True),
    "sam": Exporter(export_sam),
    "sam2": Exporter(export_sam2),
    "timm": Exporter(export_timm_classifier, batch=True),
    "timm_features": Exporter(export_timm_features, batch=True, dynamic_default=True),
    "torchvision": Exporter(export_torchvision_classifier, batch=True, dynamic_default=True),
    "torchvision_segmentation": Exporter(
        export_torchvision_segmenter, batch=True, dynamic_default=True
    ),
    "ultralytics": Exporter(export_ultralytics, batch=True),
    "yolov7": Exporter(export_yolov7),
    "yolov9": Exporter(export_yolov9),
    "yolov10": Exporter(export_yolov10, batch=True),
    "yolov12": Exporter(export_yolov12, batch=True),
    "yolov13": Exporter(export_yolov13, batch=True),
    "yoloe": Exporter(export_yoloe, batch=True, classes=True),
    "yoloe_pf": Exporter(export_yoloe_pf, batch=True),
    "yolox": Exporter(export_yolox),
    "yunet": Exporter(export_yunet),
}

__all__ = [
    "EXPORTERS",
    "Exporter",
    "export_deim",
    "export_deimv2",
    "export_depth_anything_v1",
    "export_depth_anything_v2",
    "export_depth_anything_v3",
    "export_depth_pro",
    "export_depth_pro_2",
    "export_dfine",
    "export_fastreid",
    "export_hands23",
    "export_hoi_detr",
    "export_mobile_sam",
    "export_osnet",
    "export_ppocr",
    "export_realesrgan",
    "export_rfdetr",
    "export_rtdetrv1",
    "export_rtdetrv2",
    "export_rtdetrv3",
    "export_rtdetrv4",
    "export_rtmo",
    "export_sam",
    "export_sam2",
    "export_segformer",
    "export_timm_classifier",
    "export_timm_features",
    "export_torchvision_classifier",
    "export_torchvision_segmenter",
    "export_ultralytics",
    "export_yoloe",
    "export_yoloe_pf",
    "export_yolov7",
    "export_yolov9",
    "export_yolov10",
    "export_yolov12",
    "export_yolov13",
    "export_yolox",
    "export_yunet",
]
