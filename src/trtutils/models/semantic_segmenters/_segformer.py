# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from trtutils.image._semantic_segmenter import SemanticSegmenter
from trtutils.models._hooks import argmax_build_hook
from trtutils.models._model import Model

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from typing_extensions import Self


class SegFormer(SemanticSegmenter, Model):
    """
    Alias of SemanticSegmenter with default args for Hugging Face SegFormer (MiT-B0..B5).

    The ``_ade`` weights predict the 150 ADE20K classes, the ``_cityscapes`` weights the
    19 Cityscapes classes. The logits are at 1/4 of the input size; ``build()`` upsamples
    them bilinearly and runs the argmax in the engine (pass ``argmax=False`` to keep the
    logits). The weights are under NVIDIA's non-commercial SegFormer license.
    """

    _model_type = "segformer"
    _friendly_name = "SegFormer"
    _default_imgsz = 512
    _imgsz_divisor = 32
    _input_tensors: ClassVar[list[tuple[str, str]]] = [("input", "image")]
    _build_hooks: ClassVar[list[Callable[..., dict[str, Any]]]] = [argmax_build_hook]

    def __init__(
        self: Self,
        engine_path: Path | str,
        warmup_iterations: int = 10,
        input_range: tuple[float, float] = (0, 1),
        preprocessor: str = "cuda",
        resize_method: str = "linear",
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
        no_warn: bool | None = None,
        verbose: bool | None = None,
    ) -> None:
        SemanticSegmenter.__init__(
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
            no_warn=no_warn,
            verbose=verbose,
        )
