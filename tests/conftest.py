# Copyright (c) 2025-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
from __future__ import annotations

import os

# stub injection MUST run before any trtutils imports
_CPU_ONLY = os.environ.get("TRTUTILS_IGNORE_MISSING_CUDA", "0") == "1"
if _CPU_ONLY:
    from tests._cpu_stubs import inject

    inject()

from pathlib import Path

import cv2
import pytest

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
ENGINES_DIR = DATA_DIR / "engines"

# (min, opt, max) profiles for dynamic builds of data/simple.onnx (1x3x160x160,
# elementwise x * 0.5 + 1): batch-only, non-batch, and all dims dynamic
SIMPLE_DYNAMIC_PROFILES = {
    "batch": ((1, 3, 160, 160), (2, 3, 160, 160), (4, 3, 160, 160)),
    "spatial": ((1, 3, 32, 48), (1, 3, 96, 96), (1, 3, 160, 192)),
    "all-dims": ((1, 1, 32, 32), (2, 3, 64, 64), (3, 4, 96, 128)),
}

PREPROCESSORS = [
    pytest.param("cpu", None, id="cpu"),
    pytest.param("cuda", None, id="cuda"),
    pytest.param("trt", None, id="trt"),
    pytest.param("cuda", True, id="cuda-cpu_resize"),
]

# The CUDA kernels mirror the OpenCV 4.x fixed-point arithmetic bit for bit. 4.14 changed
# the rounding of cv2.resize and cv2.warpPerspective, and OpenCV 5 changed the rounding of
# the mask resize again, so the exact parity assertions only hold on OpenCV 4.x.
_OPENCV_VERSION = tuple(int(part) for part in cv2.__version__.split(".")[:2])
RESIZE_ROUNDING_CHANGED = _OPENCV_VERSION >= (4, 14)
RESIZE_SKIP_REASON = (
    "OpenCV >= 4.14 changed resize/warp rounding; the CUDA kernels mirror the 4.x arithmetic"
)
MASK_ROUNDING_CHANGED = _OPENCV_VERSION >= (5, 0)
MASK_SKIP_REASON = (
    "OpenCV >= 5.0 changed mask resize rounding; the kernels mirror the 4.x arithmetic"
)

if not _CPU_ONLY:
    from tests._gpu_fixtures import *  # noqa: F403
