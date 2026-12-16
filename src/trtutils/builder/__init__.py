# Copyright (c) 2024-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""
Submodule containing tools for building TensorRT engines.

Submodules
----------
:mod:`hooks`
    Submodule containing hooks for building TensorRT engines.
:mod:`onnx`
    Submodule containing tools for working with ONNX models.
:mod:`quantize`
    Submodule for ONNX post-training quantization using NVIDIA modelopt.

Classes
-------
:class:`AbstractBatcher`
    Abstract base class for data batching classes.
:class:`EngineCalibrator`
    Calibrates an engine during quantization (entropy). Not available on TensorRT 11+.
:class:`ImageBatcher`
    Batches images for calibration during engine building.
:class:`MinMaxCalibrator`
    Calibrates an engine during quantization (min-max). Not available on TensorRT 11+.
:class:`SyntheticBatcher`
    Generates synthetic data batches for calibration during engine building.
:class:`ProgressBar`
    Progress bar implementation for TensorRT engine building. Only available
    when the installed TensorRT has progress monitors.

Functions
---------
:func:`build_engine`
    Build a TensorRT engine from an ONNX file, or from a network defined in code.
:func:`build_dla_engine`
    Build a TensorRT engine for DLA, assigning DLA-compatible layers automatically.
:func:`can_run_on_dla`
    Evaluate if the model can run on a DLA.
:func:`read_onnx`
    Read an ONNX file and get TensorRT objects.

"""

from __future__ import annotations

import contextlib
import importlib
from typing import TYPE_CHECKING

from trtutils._flags import FLAGS

from . import hooks
from ._batcher import AbstractBatcher, ImageBatcher, SyntheticBatcher
from ._build import build_engine
from ._dla import build_dla_engine, can_run_on_dla
from ._onnx import read_onnx

if TYPE_CHECKING:
    from . import onnx, quantize

__all__ = [
    "AbstractBatcher",
    "ImageBatcher",
    "SyntheticBatcher",
    "build_dla_engine",
    "build_engine",
    "can_run_on_dla",
    "hooks",
    "onnx",
    "quantize",
    "read_onnx",
]

# trt 11 removed the implicit calibrators
if FLAGS.INT8_CALIBRATION:
    from ._calibrator import EngineCalibrator, MinMaxCalibrator

    __all__ += ["EngineCalibrator", "MinMaxCalibrator"]

with contextlib.suppress(AttributeError):
    from ._progress import ProgressBar

    __all__ += ["ProgressBar"]

_LAZY_SUBMODULES = {"onnx", "quantize"}


def __getattr__(name: str) -> object:
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    err_msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(err_msg)


def __dir__() -> list[str]:
    return list(__all__)
