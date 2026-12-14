# Copyright (c) 2024-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
# mypy: disable-error-code="import-untyped"
from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from trtutils.compat._libs import trt


@dataclass
class Flags:
    """
    Class for storing flags for trtutils.

    Attributes
    ----------
    CUDA_VERSION : tuple[int, int]
        The CUDA major and minor version as a tuple.
    CUDA_11 : bool
        Whether cuda-python major version is 11.
    CUDA_12 : bool
        Whether cuda-python major version is 12.
    CUDA_13 : bool
        Whether cuda-python major version is 13.
    TRT_VERSION : tuple[int, int]
        The TensorRT major and minor version as a tuple. (0, 0) if unknown.
    TRT_10 : bool
        Whether or not TensorRT has the I/O tensor API (ICudaEngine.num_io_tensors).
        This is also True on TensorRT 8.6, so gate on TRT_VERSION for version checks.
    TRT_HAS_UINT8 : bool
        Whether or not TensorRT supports UINT8 datatype.
    TRT_HAS_INT64 : bool
        Whether or not TensorRT supports INT64 datatype.
    NEW_CAN_RUN_ON_DLA : bool
        Whether or not TensorRT supports the new can_run_on_dla method.
    MEMSIZE_V2 : bool
        Whether or not ICudaEngine.device_memory_size_v2 is available.
    BUILD_PROGRESS : bool
        Whether or not TensorRT supports the trt.IProgressMonitor interface.
    BUILD_SERIALIZED : bool
        Whether or not TensorRT supports IBuilder.build_serialized_engine or not.
    EXEC_ASYNC_V3 : bool
        Whether or not execute_async_v3 is available
    EXEC_ASYNC_V2 : bool
        Whether or not execute_async_v2 is available
    EXEC_ASYNC_V1 : bool
        Whether or not execute_async is available.
    EXEC_V2 : bool
        Whether or not execute_v2 is available.
    EXEC_V1 : bool
        Whether or not execute_v1 is available.
    IS_JETSON : bool
        Whether or not the system is a Jetson system
    SM_VERSION : int
        The SM (compute capability) version as an integer.
        E.g. SM 7.5 -> 75, SM 10.0 -> 100.
    IS_BLACKWELL : bool
        Whether the detected GPU is Blackwell (SM 10.0) or newer.
    STRONGLY_TYPED_SUPPORTED : bool
        Whether the installed TensorRT exposes
        trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED.
    ONNX_PARSE_PATH : bool
        Whether trt.OnnxParser.parse accepts a model path argument,
        required to resolve ONNX external weight files.
    EXPLICIT_BATCH_FLAG : bool
        Whether trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH exists.
        Removed in TensorRT 11, where networks are always explicit batch.
    INT8_CALIBRATION : bool
        Whether trt.IInt8EntropyCalibrator2 exists, i.e. implicit INT8
        calibration is available. Removed in TensorRT 11.
    DYNAMIC_RANGE : bool
        Whether trt.ITensor.set_dynamic_range exists, i.e. implicit INT8 with
        per-tensor dynamic ranges is available. Removed in TensorRT 11.
    WEAK_TYPING : bool
        Whether trt.BuilderFlag.FP16 exists, i.e. weakly-typed networks with
        builder precision flags and per-layer precision are available.
        Removed in TensorRT 11, where precision comes from the ONNX graph.
    PLUGIN_CREATOR_LOOKUP : bool
        Whether trt.IPluginRegistry.get_plugin_creator exists. Removed in
        TensorRT 11, use get_creator there.
    PROFILE_SHARING : bool
        Whether the execution contexts of an engine can share an optimization
        profile, which TensorRT allows from version 10. Before that every
        context needs a profile of its own.
    SM_ARCH : str
        The GPU architecture name. E.g. "turing", "blackwell".
    DEVICE_NAME : str
        The name of the GPU device. E.g. "NVIDIA GeForce RTX 5080".
    HAS_DLA : bool
        Whether or not DLA hardware is available on the system.
    NUM_DLA_CORES : int
        The number of DLA cores available on the system. 0 if none.
    JIT : bool
        Whether or not just-in-time compilation is currently enabled
        (see enable_jit and disable_jit).
    FOUND_NUMBA : bool
        Whether or not a Numba installation was found.
    WARNED_NUMBA_NOT_FOUND : bool
        Whether or not the user has been warned that Numba was
        not found when calling enable_jit.
    NVTX_ENABLED : bool
        Whether or not NVTX profiling is enabled (see enable_nvtx and disable_nvtx).

    Notes
    -----
    The device and DLA flags (SM_VERSION, IS_BLACKWELL, SM_ARCH, DEVICE_NAME, HAS_DLA,
    NUM_DLA_CORES) hold defaults until :meth:`init_device_flags` and
    :meth:`init_jetson_flags` run, which happens on import of trtutils.

    """

    # CUDA flags
    CUDA_VERSION: tuple[int, int] = (0, 0)
    CUDA_11: bool = False
    CUDA_12: bool = False
    CUDA_13: bool = False

    # TensorRT flags
    TRT_VERSION: tuple[int, int] = (0, 0)
    TRT_10: bool = False
    STRONGLY_TYPED_SUPPORTED: bool = False
    ONNX_PARSE_PATH: bool = False
    EXPLICIT_BATCH_FLAG: bool = False
    INT8_CALIBRATION: bool = False
    DYNAMIC_RANGE: bool = False
    WEAK_TYPING: bool = False
    PLUGIN_CREATOR_LOOKUP: bool = False
    PROFILE_SHARING: bool = False
    TRT_HAS_UINT8: bool = False
    TRT_HAS_INT64: bool = False
    NEW_CAN_RUN_ON_DLA: bool = False
    MEMSIZE_V2: bool = False
    BUILD_PROGRESS: bool = False
    BUILD_SERIALIZED: bool = False
    EXEC_ASYNC_V3: bool = False
    EXEC_ASYNC_V2: bool = False
    EXEC_ASYNC_V1: bool = False
    EXEC_V2: bool = False
    EXEC_V1: bool = False

    # System flags
    IS_JETSON: bool = False
    SM_VERSION: int = 0
    IS_BLACKWELL: bool = False
    SM_ARCH: str = "unknown"
    DEVICE_NAME: str = "unknown"
    HAS_DLA: bool = False
    NUM_DLA_CORES: int = 0

    # Internal flags
    JIT: bool = False

    def init_device_flags(self) -> None:
        """
        Initialize device-specific flags from the current CUDA device.

        Sets SM_VERSION, IS_BLACKWELL, SM_ARCH and DEVICE_NAME. Called after core is imported.
        """
        from trtutils.core._device import (  # noqa: PLC0415
            get_compute_capability,
            get_device_name,
            get_sm_arch,
        )

        _sm = get_compute_capability()
        self.SM_VERSION = _sm[0] * 10 + _sm[1]
        self.IS_BLACKWELL = self.SM_VERSION >= 100  # noqa: PLR2004
        self.SM_ARCH = get_sm_arch(*_sm)
        self.DEVICE_NAME = get_device_name()

    def init_jetson_flags(self) -> None:
        """
        Initialize the DLA flags (NUM_DLA_CORES and HAS_DLA).

        Called after core is imported.
        """
        from trtutils.core._device import get_num_dla_cores  # noqa: PLC0415

        self.NUM_DLA_CORES = get_num_dla_cores()
        self.HAS_DLA = self.NUM_DLA_CORES > 0

    FOUND_NUMBA: bool = False
    WARNED_NUMBA_NOT_FOUND: bool = False
    NVTX_ENABLED: bool = False


def _get_version(package: str) -> tuple[int, int]:
    try:
        major, minor = [int(x) for x in version(package).split(".")[:2]]
    except PackageNotFoundError:
        major, minor = 0, 0
    return (major, minor)


def _get_trt_version() -> tuple[int, int]:
    # read the module, jetpack's tensorrt is not the pip tensorrt_cu* package
    try:
        major, minor = [int(x) for x in trt.__version__.split(".")[:2]]
    except (TypeError, ValueError):  # docs build mocks tensorrt
        major, minor = 0, 0
    return (major, minor)


FLAGS = Flags()

# Set CUDA flags
FLAGS.CUDA_VERSION = _get_version("cuda-python")
FLAGS.CUDA_11 = FLAGS.CUDA_VERSION[0] == 11  # noqa: PLR2004
FLAGS.CUDA_12 = FLAGS.CUDA_VERSION[0] == 12  # noqa: PLR2004
FLAGS.CUDA_13 = FLAGS.CUDA_VERSION[0] == 13  # noqa: PLR2004

# Set TensorRT flags
FLAGS.TRT_VERSION = _get_trt_version()
FLAGS.TRT_10 = hasattr(trt.ICudaEngine, "num_io_tensors")
FLAGS.TRT_HAS_UINT8 = hasattr(trt.DataType, "UINT8")
FLAGS.TRT_HAS_INT64 = hasattr(trt.DataType, "INT64")
FLAGS.NEW_CAN_RUN_ON_DLA = hasattr(trt.IBuilderConfig, "can_run_on_DLA")
FLAGS.MEMSIZE_V2 = hasattr(trt.ICudaEngine, "device_memory_size_v2")
FLAGS.BUILD_PROGRESS = hasattr(trt, "IProgressMonitor")
FLAGS.BUILD_SERIALIZED = hasattr(trt.Builder, "build_serialized_network")
FLAGS.EXEC_ASYNC_V3 = hasattr(trt.IExecutionContext, "execute_async_v3")
FLAGS.EXEC_ASYNC_V2 = hasattr(trt.IExecutionContext, "execute_async_v2")
FLAGS.EXEC_ASYNC_V1 = hasattr(trt.IExecutionContext, "execute_async")
FLAGS.EXEC_V2 = hasattr(trt.IExecutionContext, "execute_v2")
FLAGS.EXEC_V1 = hasattr(trt.IExecutionContext, "execute")
FLAGS.STRONGLY_TYPED_SUPPORTED = hasattr(
    trt.NetworkDefinitionCreationFlag,
    "STRONGLY_TYPED",
)
# pybind docstring carries the signature, cpu stubs have no OnnxParser
_parse_doc = getattr(getattr(trt, "OnnxParser", None), "parse", None).__doc__ or ""
FLAGS.ONNX_PARSE_PATH = "path" in _parse_doc
FLAGS.EXPLICIT_BATCH_FLAG = hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH")
FLAGS.INT8_CALIBRATION = hasattr(trt, "IInt8EntropyCalibrator2")
FLAGS.DYNAMIC_RANGE = hasattr(getattr(trt, "ITensor", None), "set_dynamic_range")
FLAGS.WEAK_TYPING = hasattr(getattr(trt, "BuilderFlag", None), "FP16")
FLAGS.PLUGIN_CREATOR_LOOKUP = hasattr(getattr(trt, "IPluginRegistry", None), "get_plugin_creator")
# the cpu stubs and the docs mock have no version, they stand in for a current TensorRT
FLAGS.PROFILE_SHARING = not (0, 0) < FLAGS.TRT_VERSION < (10, 0)

# Set system flags
FLAGS.IS_JETSON = Path("/etc/nv_tegra_release").exists()
