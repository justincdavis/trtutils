# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from trtutils.image._classifier import Classifier
from trtutils.image.preprocessors._base import DEFAULT_CROP_PCT
from trtutils.models._model import Model

if TYPE_CHECKING:
    from pathlib import Path

    from typing_extensions import Self


class MobileNetV2(Classifier, Model):
    """Alias of Classifier with default args for MobileNet V2."""

    _model_type = "torchvision_classifier"
    _friendly_name = "MobileNet V2"
    _default_imgsz = 224
    _input_tensors: ClassVar[list[tuple[str, str]]] = [("input", "image")]

    def __init__(
        self: Self,
        engine_path: Path | str,
        warmup_iterations: int = 10,
        input_range: tuple[float, float] = (0, 1),
        preprocessor: str = "cuda",
        resize_method: str = "center_crop",
        mean: tuple[float, float, float] | None = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] | None = (0.229, 0.224, 0.225),
        dla_core: int | None = None,
        device: int | None = None,
        backend: str = "auto",
        *,
        warmup: bool | None = None,
        pagelocked_mem: bool | None = None,
        unified_mem: bool | None = None,
        cuda_graph: bool | None = None,
        postprocessor: str | None = None,
        cpu_resize: bool | None = None,
        antialias: bool = True,
        crop_pct: float = DEFAULT_CROP_PCT,
        no_warn: bool | None = None,
        verbose: bool | None = None,
    ) -> None:
        Classifier.__init__(
            self,
            engine_path=engine_path,
            warmup_iterations=warmup_iterations,
            input_range=input_range,
            preprocessor=preprocessor,
            resize_method=resize_method,
            mean=mean,
            std=std,
            dla_core=dla_core,
            device=device,
            backend=backend,
            warmup=warmup,
            pagelocked_mem=pagelocked_mem,
            unified_mem=unified_mem,
            cuda_graph=cuda_graph,
            postprocessor=postprocessor,
            cpu_resize=cpu_resize,
            antialias=antialias,
            crop_pct=crop_pct,
            no_warn=no_warn,
            verbose=verbose,
        )


class MobileNetV3(Classifier, Model):
    """Alias of Classifier with default args for MobileNet V3."""

    _model_type = "torchvision_classifier"
    _friendly_name = "MobileNet V3"
    _default_imgsz = 224
    _input_tensors: ClassVar[list[tuple[str, str]]] = [("input", "image")]

    def __init__(
        self: Self,
        engine_path: Path | str,
        warmup_iterations: int = 10,
        input_range: tuple[float, float] = (0, 1),
        preprocessor: str = "cuda",
        resize_method: str = "center_crop",
        mean: tuple[float, float, float] | None = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] | None = (0.229, 0.224, 0.225),
        dla_core: int | None = None,
        device: int | None = None,
        backend: str = "auto",
        *,
        warmup: bool | None = None,
        pagelocked_mem: bool | None = None,
        unified_mem: bool | None = None,
        cuda_graph: bool | None = None,
        postprocessor: str | None = None,
        cpu_resize: bool | None = None,
        antialias: bool = True,
        crop_pct: float = DEFAULT_CROP_PCT,
        no_warn: bool | None = None,
        verbose: bool | None = None,
    ) -> None:
        Classifier.__init__(
            self,
            engine_path=engine_path,
            warmup_iterations=warmup_iterations,
            input_range=input_range,
            preprocessor=preprocessor,
            resize_method=resize_method,
            mean=mean,
            std=std,
            dla_core=dla_core,
            device=device,
            backend=backend,
            warmup=warmup,
            pagelocked_mem=pagelocked_mem,
            unified_mem=unified_mem,
            cuda_graph=cuda_graph,
            postprocessor=postprocessor,
            cpu_resize=cpu_resize,
            antialias=antialias,
            crop_pct=crop_pct,
            no_warn=no_warn,
            verbose=verbose,
        )


class MobileNetV4(Classifier, Model):
    """
    Alias of Classifier with default args for MobileNetV4 (timm ImageNet-1k weights).

    Each model downloads at its timm train size (``conv_small`` 224, ``*_medium`` 256,
    ``*_large`` 384); any size divisible by the output stride (32) can be downloaded.
    The defaults match timm's evaluation at the train size (crop_pct 0.95), except
    ``mobilenetv4_conv_small``, whose reference crop_pct is 0.875. timm resizes PIL images
    (antialiased) with bicubic interpolation, trtutils with antialiased bilinear.
    """

    _model_type = "mobilenetv4"
    _friendly_name = "MobileNetV4"
    _default_imgsz = 256
    _input_tensors: ClassVar[list[tuple[str, str]]] = [("input", "image")]

    def __init__(
        self: Self,
        engine_path: Path | str,
        warmup_iterations: int = 10,
        input_range: tuple[float, float] = (0, 1),
        preprocessor: str = "cuda",
        resize_method: str = "center_crop",
        mean: tuple[float, float, float] | None = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] | None = (0.229, 0.224, 0.225),
        dla_core: int | None = None,
        device: int | None = None,
        backend: str = "auto",
        *,
        warmup: bool | None = None,
        pagelocked_mem: bool | None = None,
        unified_mem: bool | None = None,
        cuda_graph: bool | None = None,
        postprocessor: str | None = None,
        cpu_resize: bool | None = None,
        antialias: bool = True,
        crop_pct: float = 0.95,
        no_warn: bool | None = None,
        verbose: bool | None = None,
    ) -> None:
        Classifier.__init__(
            self,
            engine_path=engine_path,
            warmup_iterations=warmup_iterations,
            input_range=input_range,
            preprocessor=preprocessor,
            resize_method=resize_method,
            mean=mean,
            std=std,
            dla_core=dla_core,
            device=device,
            backend=backend,
            warmup=warmup,
            pagelocked_mem=pagelocked_mem,
            unified_mem=unified_mem,
            cuda_graph=cuda_graph,
            postprocessor=postprocessor,
            cpu_resize=cpu_resize,
            antialias=antialias,
            crop_pct=crop_pct,
            no_warn=no_warn,
            verbose=verbose,
        )
