# Copyright (c) 2024-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
# mypy: disable-error-code="import-untyped"
from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from trtutils._config import CONFIG
from trtutils._flags import FLAGS
from trtutils._log import LOG
from trtutils.compat._libs import trt
from trtutils.core import cache as caching_tools
from trtutils.core._device import Device
from trtutils.core.cache import query_timing_cache, save_timing_cache_to_global

from ._onnx import create_network, read_onnx
from ._utils import check_implicit_calibration, get_check_dla, needs_dynamic_range

# trt 11 removed the implicit calibrators
if FLAGS.INT8_CALIBRATION:
    from ._calibrator import EngineCalibrator, MinMaxCalibrator

ProgressBar = None
if FLAGS.BUILD_PROGRESS:
    from ._progress import ProgressBar

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from ._calibrator import _Calibrator

    # A binding shape is either one static shape, or a (min, opt, max) triple
    # that builds a dynamic optimization profile for that input.
    BindingShape = tuple[int, ...] | tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]

    NetworkDefinition = Callable[
        [trt.INetworkDefinition, trt.IBuilderConfig], Sequence[np.ndarray] | None
    ]

    from ._batcher import AbstractBatcher

_MIN_OPTIM_LEVEL = 0
_PROFILE_TRIPLE = 3
_MAX_OPTIM_LEVEL = 5


def build_engine(  # noqa: C901, PLR0912, PLR0915
    onnx: Path | str | NetworkDefinition,
    output: Path | str,
    default_device: trt.DeviceType | str = trt.DeviceType.GPU,
    workspace: float = 4.0,
    dla_core: int | None = None,
    calibration_cache: Path | str | None = None,
    data_batcher: AbstractBatcher | None = None,
    layer_precision: list[tuple[int, trt.DataType | None]] | None = None,
    layer_device: list[tuple[int, trt.DeviceType | None]] | None = None,
    shapes: Sequence[tuple[str, BindingShape]] | None = None,
    input_tensor_formats: list[tuple[str, trt.DataType, trt.TensorFormat]] | None = None,
    output_tensor_formats: list[tuple[str, trt.DataType, trt.TensorFormat]] | None = None,
    hooks: list[Callable[[trt.INetworkDefinition], trt.INetworkDefinition]] | None = None,
    optimization_level: int = 3,
    profiling_verbosity: trt.ProfilingVerbosity | None = None,
    tiling_optimization_level: trt.TilingOptimizationLevel | None = None,
    tiling_l2_cache_limit: int | None = None,
    device: int | None = None,
    *,
    timing_cache: Path | str | bool | None = None,
    gpu_fallback: bool = False,
    prefer_precision_constraints: bool = False,
    reject_empty_algorithms: bool = False,
    ignore_timing_mismatch: bool = False,
    fp16: bool | None = None,
    fp8: bool | None = None,
    int8: bool | None = None,
    calibration_algorithm: str = "entropy",
    strongly_typed: bool = False,
    cache: bool | None = None,
    verbose: bool | None = None,
) -> None:
    """
    Build a TensorRT engine from an ONNX model, or from a network defined in code.

    The order in which operations occur inside build_engine:

    1. Parse the ONNX model, or define the network

    2. Apply any network hooks

    3. Create optimization profile and apply any manual shapes

    4. Apply builder flags (precision constraints, empty algorithms)

    5. Configure tensor formats if specified

    6. Configure precision (FP16, FP8, INT8)

    7. Set default device and DLA core

    8. Apply individual layer precision and device settings

    9. Set up timing cache

    10. Build the engine

    11. Save timing cache and engine

    Parameters
    ----------
    onnx : Path, str, Callable[[trt.INetworkDefinition, trt.IBuilderConfig], Sequence[np.ndarray] | None]
        The path to the onnx model, or a function that defines the network instead.
        The function is called with the empty network and the builder config, before
        the hooks and the other settings. TensorRT does not copy the weight arrays
        given to layers, so the function returns the arrays its layers reference and
        they are kept until the engine is built.
    output : Path, str
        The location to save the TensorRT engine.
    default_device : trt.DeviceType, str, optional
        The device to use for the engine.
        By default, trt.DeviceType.GPU.
        Options are trt.DeviceType.GPU, trt.DeviceType.DLA, or a string
        of "gpu" or "dla".
    timing_cache : Path, str, bool, optional
        Where to store the timing cache data.
        Can be a Path or str to a specific file, "global" or True to use
        the global timing cache stored in the trtutils cache directory,
        or None to not use a timing cache.
        Default is None.
    workspace : float
        The size of the workspace in gigabytes.
        Default is 4.0 GiB.
    calibration_cache : Path, str, optional
        The path to the calibration cache.
    data_batcher : AbstractBatcher, optional
        The data batcher to use for calibration. Its batches are one array for
        a single-input network, or a list of arrays in network input order or a
        dict of arrays keyed by input name for a network with several inputs.
        Each array holds a whole input: its static shape, or the opt shape given
        in ``shapes`` for an input with dynamic dimensions.
    calibration_algorithm : str, optional
        How INT8 calibration picks each tensor's range: ``"entropy"`` (default,
        TensorRT's entropy calibrator) minimizes the information lost and may clip
        rare large values; ``"minmax"`` covers every value seen, so nothing is
        clipped. Prefer ``"minmax"`` when large values matter, such as a 0-255
        image input or a detection head that concatenates box regression with
        scores in [0, 1]. TensorRT calibrates networks with DLA layers only with
        ``"entropy"``. A calibration cache only applies to the algorithm that wrote
        it; TensorRT recalibrates otherwise.
    dla_core : int, optional
        The DLA core to build the engine for.
        By default, None: core 0 when ``default_device`` is DLA, otherwise the GPU.
    layer_precision : list[tuple[int, trt.DataType | None]], optional
        The precision to use for specific layers.
        By default, None.
    layer_device : list[tuple[int, trt.DeviceType | None]], optional
        The device to use for specific layers.
        By default, None.
    shapes : list[tuple[str, BindingShape]], optional
        A list of (input_name, shape) pairs to specify the shapes of the input layers.
        For example, shapes=[("images", (1, 3, imgsz, imgsz))] will set the input
        “images” to a fixed shape. This shape will be used as the min, optimal,
        and max shape for the binding.
        A shape may also be a (min_shape, opt_shape, max_shape) triple to build
        a dynamic profile. For example,
        shapes=[("images", ((1, 3, imgsz, imgsz), (4, 3, imgsz, imgsz), (8, 3, imgsz, imgsz)))]
        builds an engine accepting batch sizes 1 through 8, with kernels tuned
        for batch 4.
        By default, None.
    input_tensor_formats : list[tuple[str, trt.DataType, trt.TensorFormat]], optional
        A list of (name, dtype format) to allow deep specification of input layers.
        For example, input_tensor_formats=[("input", trt.DataType.UINT8, trt.TensorFormat.HWC)]
        TensorRT inserts a reformat layer when the first layer cannot consume
        the requested format.
        The dtype is set on weakly-typed networks only. Strongly typed networks
        (``strongly_typed=True``, and every network on TensorRT 11) take it from
        the ONNX graph, and a dtype that differs from the graph's raises ValueError.
        By default, None
    output_tensor_formats : list[tuple[str, trt.DataType, trt.TensorFormat]], optional
        A list of (name, dtype format) to allow deep specification of output layers.
        For example, output_tensor_formats=[("output", trt.DataType.HALF, trt.TensorFormat.LINEAR)]
        TensorRT inserts a reformat layer when the last layer cannot produce
        the requested format.
        The dtype follows the same rules as for ``input_tensor_formats``.
        By default, None
    hooks : list[Callable[[trt.INetworkDefinition], trt.INetworkDefinition]], optional
        An optional list of 'hook' functions to modify the TensorRT network before
        the remainder of the build phase occurs.
        By default, None
    optimization_level : int, optional
        Optimization level to apply to the TensorRT builder config (0-5).
        By default, 3.
    profiling_verbosity : trt.ProfilingVerbosity | None, optional
        Level of detail for profiling information in the built engine.
        Options are: trt.ProfilingVerbosity.NONE, trt.ProfilingVerbosity.LAYER_NAMES_ONLY,
        trt.ProfilingVerbosity.DETAILED
        DETAILED is recommended for best layer names when using profile_engine.
        By default, None (uses TensorRT's default).
    tiling_optimization_level : trt.TilingOptimizationLevel | None, optional
        Tiling optimization level to enable cross-kernel tiled inference.
        By default, None (uses TensorRT's default).
    tiling_l2_cache_limit : int, None, optional
        L2 cache limit (in bytes) for tiling optimization.
        By default, None (TensorRT manages the default value).
    device : int, optional
        The CUDA device index to build the engine on. Default is None,
        which uses the current device.
    gpu_fallback : bool
        Whether or not to allow GPU fallback for unsupported layers
        when building the engine for DLA.
        By default, False
    prefer_precision_constraints : bool
        Whether or not to prefer precision constraints.
        By default, False
    reject_empty_algorithms : bool
        Whether or not to reject empty algorithms.
        By default, False
    ignore_timing_mismatch : bool
        Whether or not to allow different CUDA device generated timing
        caches to be used in the building of engines.
        By default, False
    fp16 : bool, optional
        If True, quantize the engine to FP16 precision.
    fp8 : bool, optional
        If True, enable FP8 precision for the engine.
        Requires compute capability >= 8.9 (Ada Lovelace / Hopper or newer).
    int8 : bool, optional
        If True, quantize the engine to INT8 precision. The scales come from
        calibration with ``data_batcher`` or ``calibration_cache``. Without either,
        no calibrator is attached and TensorRT uses the per-tensor dynamic ranges
        set on the network, e.g. by ``hooks.int8_ranges_hook``.
        Tensors without a range run in higher precision (a warning gives the
        count). On TensorRT 8.6 the build fails if no tensor has a range. Explicit
        ranges are the way to fix INT8 precision on the DLA with TensorRT 8.6,
        which rejects Q/DQ layers there.
    strongly_typed : bool, optional
        If True, build a strongly-typed network whose precision is entirely
        determined by the ONNX graph (Q/DQ nodes, explicit dtypes). Required
        on Blackwell (SM 10.0+) when mixing INT8 and FP8. Mutually exclusive
        with fp16/int8/fp8 builder flags and with calibration_cache,
        data_batcher, and layer_precision. Tensor-format dtypes must match the
        ONNX graph when enabled. By default, False.
        See ``docs/usage/strongly_typed.rst`` for guidance on generating a
        Q/DQ ONNX.
    cache : bool, optional
        Whether or not to cache the engine in the trtutils engine cache.
        If an existing version is found will use that.
        Uses the name of the output file to assess if the engine has been compiled before.
        As such, naming the output 'engine', 'model' or similiar will result in
        unintended caching behavior.
        By default None, will not cache the engine.
    verbose : bool, optional
        If True, print verbose output.
        By default, None or False

    Raises
    ------
    ValueError
        If ``calibration_algorithm`` is not "entropy" or "minmax", or is "minmax"
        for a network with DLA layers.
    ValueError
        If ``timing_cache`` or ``default_device`` has an invalid value, or
        ``optimization_level`` is not between 0 and 5.
    ValueError
        If ``strongly_typed`` is combined with ``fp16``/``fp8``/``int8``,
        ``calibration_cache``, ``data_batcher`` or ``layer_precision``, or
        INT8 and FP8 are both requested on Blackwell without ``strongly_typed``.
    ValueError
        If a name in ``input_tensor_formats`` or ``output_tensor_formats`` is
        not a network input or output.
    ValueError
        If a shape in ``shapes`` is a (min, opt, max) triple with mismatched
        ranks or not ordered min <= opt <= max.
    TypeError
        If a shape in ``shapes`` is not a sequence of integers.
    RuntimeError
        If the ONNX model cannot be parsed. The message lists the TensorRT
        ONNX parser errors.
    RuntimeError
        If the TensorRT engines fails to build
    RuntimeError
        On TensorRT 11, which has no weakly-typed networks, if ``fp16``, ``fp8``,
        ``prefer_precision_constraints``, ``reject_empty_algorithms`` or
        ``layer_precision`` is used without ``strongly_typed``.
    ValueError
        If layer is manually assigned to DLA and DLA is not supported
        and gpu_fallback is False
    ValueError
        If a calibration batch does not have one array per network input, or
        an array has fewer values than its input. Any other error raised while
        reading calibration batches is raised after the build as well.
    ValueError
        If a tensor-format dtype differs from the network's on a strongly typed
        network (``strongly_typed=True``, or any network on TensorRT 11).

    """
    if calibration_algorithm not in ("entropy", "minmax"):
        err_msg = (
            f"calibration_algorithm must be 'entropy' or 'minmax', got {calibration_algorithm!r}"
        )
        raise ValueError(err_msg)

    # strongly typed builds report these through their own checks below
    check_implicit_calibration(
        requested=not strongly_typed
        and (calibration_cache is not None or data_batcher is not None or bool(int8))
    )

    if not FLAGS.WEAK_TYPING and (
        prefer_precision_constraints
        or reject_empty_algorithms
        or (not strongly_typed and (fp16 or fp8 or layer_precision is not None))
    ):
        err_msg = (
            "Weakly-typed networks were removed in TensorRT 11: the fp16, fp8, "
            "prefer_precision_constraints, reject_empty_algorithms and layer_precision "
            "options are unavailable. Precision comes from the ONNX graph, so export "
            "the ONNX at the wanted precision and drop these options."
        )
        raise RuntimeError(err_msg)

    # load libnvinfer plugins
    CONFIG.load_plugins()

    output_path = Path(output).resolve()

    # first thing is to check cache
    if cache:
        exists, location = caching_tools.query(output_path.stem)
        if exists:
            caching_tools.write_atomic(output_path, location.read_bytes())
            return

    # validate and handle timing_cache parameter
    use_global_timing_cache = False
    if timing_cache is True or timing_cache == "global":
        use_global_timing_cache = True
        timing_cache_path = None
    elif timing_cache is None:
        timing_cache_path = None
    elif isinstance(timing_cache, (Path, str)):
        timing_cache_path = Path(timing_cache).resolve()
    else:
        err_msg = (
            f"Invalid timing_cache value: {timing_cache}. "
            "Must be None, Path, str, True, or 'global'."
        )
        raise ValueError(err_msg)

    # match the device
    valid_gpu = ["gpu", "GPU"]
    valid_dla = ["dla", "DLA"]
    if isinstance(default_device, str):
        if default_device not in valid_gpu + valid_dla:
            err_msg = (
                f"Invalid default device: {default_device}. Must be one of: {valid_gpu + valid_dla}"
            )
            raise ValueError(err_msg)
        default_device = trt.DeviceType.GPU if default_device in valid_gpu else trt.DeviceType.DLA
    else:
        if default_device not in [trt.DeviceType.GPU, trt.DeviceType.DLA]:
            err_msg = (
                f"Invalid default device: {default_device}. Must be one of: {valid_gpu + valid_dla}"
            )
            raise ValueError(err_msg)
        default_device = (
            trt.DeviceType.GPU if default_device == trt.DeviceType.GPU else trt.DeviceType.DLA
        )

    # tensorrt only says "DLA validation failed"
    uses_dla = default_device == trt.DeviceType.DLA or any(
        dev == trt.DeviceType.DLA for _, dev in layer_device or []
    )
    if calibration_algorithm == "minmax" and uses_dla:
        err_msg = (
            "TensorRT calibrates networks with DLA layers only with entropy calibration;"
            " use calibration_algorithm='entropy'"
        )
        raise ValueError(err_msg)

    # validate strongly_typed vs. incompatible args
    if strongly_typed:
        if calibration_cache is not None or data_batcher is not None:
            err_msg = (
                "strongly_typed=True does not support runtime calibration. "
                "Re-export the ONNX with explicit Q/DQ nodes and omit "
                "calibration_cache / data_batcher. "
                "See docs/usage/strongly_typed.rst."
            )
            raise ValueError(err_msg)
        if layer_precision is not None:
            err_msg = (
                "strongly_typed=True ignores per-layer precision overrides. "
                "Bake precision into the ONNX graph instead."
            )
            raise ValueError(err_msg)
        if fp16 or int8 or fp8:
            err_msg = (
                "strongly_typed=True derives precision from the ONNX graph; "
                "remove fp16/int8/fp8 builder flags."
            )
            raise ValueError(err_msg)
    elif FLAGS.IS_BLACKWELL and int8 and fp8:
        err_msg = (
            "INT8+FP8 mixed precision on Blackwell requires strongly_typed=True "
            "with a pre-quantized ONNX (explicit Q/DQ nodes). "
            "See docs/usage/strongly_typed.rst."
        )
        raise ValueError(err_msg)

    # read the onnx model, or let the caller define the network
    if callable(onnx):
        network, builder, config = create_network(workspace, strongly_typed=strongly_typed)
        _definition = onnx(network, config)
    else:
        network, builder, config, _definition = read_onnx(
            onnx,
            workspace,
            strongly_typed=strongly_typed,
        )

    # handle all hooks to start
    if hooks is not None:
        for hook in hooks:
            network = hook(network)

    # helper function for checking if layer can run on DLA
    check_dla: Callable[[trt.ILayer], bool] = get_check_dla(config)

    if verbose and FLAGS.BUILD_PROGRESS and ProgressBar is not None:
        LOG.debug("Applying ProgressBar to config")
        config.progress_monitor = ProgressBar()

    # create profile and config
    profile = builder.create_optimization_profile()

    # handle if manual shapes were passed for inputs
    opt_shapes: dict[str, tuple[int, ...]] = {}
    if shapes:
        for input_name, shape in shapes:
            min_shape, opt_shape, max_shape = _profile_shapes(input_name, shape)
            profile.set_shape(input_name, min_shape, opt_shape, max_shape)
            opt_shapes[input_name] = opt_shape

    config.add_optimization_profile(profile)

    if not (_MIN_OPTIM_LEVEL <= optimization_level <= _MAX_OPTIM_LEVEL):
        err_msg = "Builder optimization level must be between 0 and 5."
        raise ValueError(err_msg)
    config.builder_optimization_level = int(optimization_level)

    # handle profiling verbosity
    if profiling_verbosity is not None:
        config.profiling_verbosity = profiling_verbosity

    # handle tiling optimization
    if tiling_optimization_level is not None:
        config.tiling_optimization_level = tiling_optimization_level
    if tiling_l2_cache_limit is not None:
        config.l2_limit_for_tiling = tiling_l2_cache_limit

    # handle some flags
    if prefer_precision_constraints:
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    if reject_empty_algorithms:
        config.set_flag(trt.BuilderFlag.REJECT_EMPTY_ALGORITHMS)
    if input_tensor_formats is not None:
        for tensor_name, tensor_dtype, tensor_format in input_tensor_formats:
            found = False
            for idx in range(network.num_inputs):
                inp = network.get_input(idx)
                if inp.name == tensor_name:
                    if FLAGS.WEAK_TYPING and not strongly_typed:
                        inp.dtype = tensor_dtype
                    else:
                        _check_io_dtype(inp, tensor_dtype, "input_tensor_formats")
                    inp.allowed_formats = 1 << int(tensor_format)
                    found = True
                    break
            if not found:
                err_msg = f"Input tensor '{tensor_name}' not found in network"
                raise ValueError(err_msg)
    if output_tensor_formats is not None:
        for tensor_name, tensor_dtype, tensor_format in output_tensor_formats:
            found = False
            for idx in range(network.num_outputs):
                out = network.get_output(idx)
                if out.name == tensor_name:
                    if FLAGS.WEAK_TYPING and not strongly_typed:
                        out.dtype = tensor_dtype
                    else:
                        _check_io_dtype(out, tensor_dtype, "output_tensor_formats")
                    out.allowed_formats = 1 << int(tensor_format)
                    found = True
                    break
            if not found:
                err_msg = f"Output tensor '{tensor_name}' not found in network"
                raise ValueError(err_msg)

    # setup the precision sets -- skipped under strongly_typed since the
    # precision is carried by the ONNX graph itself
    calibrator: _Calibrator | None = None
    if FLAGS.WEAK_TYPING and not strongly_typed:
        if fp16 or fp8 or int8:
            # want to enable fp16 for int8, fp8, and fp16 since fp16 may be faster
            if not builder.platform_has_fast_fp16:
                LOG.warning("Platform does not have native fast FP16.")
            config.set_flag(trt.BuilderFlag.FP16)
        if fp8:
            config.set_flag(trt.BuilderFlag.FP8)
        if int8:
            if not builder.platform_has_fast_int8:
                LOG.warning("Platform does not have native fast INT8.")
            config.set_flag(trt.BuilderFlag.INT8)
            if calibration_cache is None and data_batcher is None:
                # without calibration data tensorrt uses the dynamic ranges set on the
                # network (e.g. by a hook); a calibrator would never get a batch
                missing, total = _missing_dynamic_ranges(network)
                if missing:
                    LOG.warning(
                        f"INT8 without calibration data: {missing} of {total} tensors have no"
                        " dynamic range and will run in higher precision. Pass data_batcher or"
                        " calibration_cache, or set the ranges with a hook."
                    )
            else:
                calibrator_type = (
                    MinMaxCalibrator if calibration_algorithm == "minmax" else EngineCalibrator
                )
                calibrator = calibrator_type(calibration_cache=calibration_cache)
                calibrator.set_input_dtypes(_input_dtypes(network))
                calibrator.set_input_shapes(_calibration_shapes(network, opt_shapes))
                if data_batcher is not None:
                    calibrator.set_batcher(data_batcher)
                config.int8_calibrator = calibrator

    # assign the default device
    config.default_device_type = default_device

    # handle DLA assignment; tensorrt leaves no core selected, so a dla device needs one
    if dla_core is None and default_device == trt.DeviceType.DLA:
        dla_core = 0
    if dla_core is not None:
        config.DLA_core = dla_core
    if gpu_fallback:
        config.set_flag(trt.BuilderFlag.GPU_FALLBACK)

    # handle individual layer precision
    if layer_precision is not None:
        # remove the validation since we bundle the layer idx with the precision
        # # validate length
        # if len(layer_precision) != network.num_layers:
        #     err_msg = "Layer precision list must be the same length as the number of layers in the network."
        #     raise ValueError(err_msg)
        # handle precision assignment
        for layer_idx, precision in layer_precision:
            if precision is None:
                continue
            layer = network.get_layer(layer_idx)
            layer.precision = precision

    # handle individual layer device
    if layer_device is not None:
        # remove the validation since we bundle the layer idx with the device
        # # validate length
        # if len(layer_device) != network.num_layers:
        #     err_msg = (
        #         "Layer device list must be the same length as the number of layers in the network."
        #     )
        #     raise ValueError(err_msg)
        # handle device assignment
        for layer_idx, layer_dev in layer_device:
            if layer_dev is None:
                continue
            layer = network.get_layer(layer_idx)
            # assess if can run on DLA
            if layer_dev == trt.DeviceType.DLA and not check_dla(layer):
                err_msg = f"Layer {layer.name} (type: {layer.type}) cannot run on DLA"
                if gpu_fallback:
                    err_msg += ", using GPU fallback"
                    LOG.warning(err_msg)
                else:
                    raise ValueError(err_msg)
            else:
                config.set_device_type(layer, layer_dev)

    # load/setup the timing cache
    t_cache: trt.ITimingCache | None = None
    if use_global_timing_cache:
        # use global timing cache from cache directory
        exists, global_cache_path = query_timing_cache()
        buffer = b""
        if exists:
            with global_cache_path.open("rb") as timing_cache_file:
                buffer = timing_cache_file.read()
        t_cache = config.create_timing_cache(buffer)
        config.set_timing_cache(t_cache, ignore_mismatch=ignore_timing_mismatch)
    elif timing_cache_path:
        # use specified timing cache path
        buffer = b""
        if timing_cache_path.exists():
            with timing_cache_path.open("rb") as timing_cache_file:
                buffer = timing_cache_file.read()
        t_cache = config.create_timing_cache(buffer)
        config.set_timing_cache(t_cache, ignore_mismatch=ignore_timing_mismatch)

    # build the engine
    with Device(device):
        if FLAGS.BUILD_SERIALIZED:
            engine_bytes = builder.build_serialized_network(network, config)
        else:
            engine_bytes = builder.build_engine(network, config)

    # save the timing cache
    if use_global_timing_cache:
        # save to global timing cache in cache directory
        post_t_cache = config.get_timing_cache()
        save_timing_cache_to_global(post_t_cache, overwrite=True)
    elif timing_cache_path:
        # save to specified timing cache path
        post_t_cache = config.get_timing_cache()
        with timing_cache_path.open("wb") as f:
            f.write(memoryview(post_t_cache.serialize()))

    # tensorrt only prints an error raised while calibrating and stops calibrating
    if calibrator is not None and calibrator.error is not None:
        raise calibrator.error

    if engine_bytes is None:
        err_msg = "Failed to build engine."
        raise RuntimeError(err_msg)

    caching_tools.write_atomic(output_path, memoryview(engine_bytes))

    if cache:
        caching_tools.store(output_path, overwrite=False, delete_source=False)


def _input_dtypes(network: trt.INetworkDefinition) -> dict[str, np.dtype]:
    """Numpy dtype of each network input with one (bfloat16, fp8 and int4 have none)."""
    dtypes: dict[str, np.dtype] = {}
    for idx in range(network.num_inputs):
        tensor = network.get_input(idx)
        with contextlib.suppress(TypeError):
            dtypes[tensor.name] = np.dtype(trt.nptype(tensor.dtype))
    return dtypes


def _calibration_shapes(
    network: trt.INetworkDefinition,
    opt_shapes: Mapping[str, tuple[int, ...]],
) -> dict[str, tuple[int, ...]]:
    """
    Shape TensorRT calibrates each network input at, for the inputs where it is known.

    That is the opt shape of the input's profile, else its static shape. ``build_engine``
    sets no calibration profile, so TensorRT calibrates at its one optimization profile.
    """
    calibration: dict[str, tuple[int, ...]] = {}
    for idx in range(network.num_inputs):
        tensor = network.get_input(idx)
        shape = opt_shapes.get(tensor.name, tuple(tensor.shape))
        # a dynamic input without a profile fails the build anyway
        if all(dim >= 0 for dim in shape):
            calibration[tensor.name] = shape
    return calibration


def _missing_dynamic_ranges(network: trt.INetworkDefinition) -> tuple[int, int]:
    """
    Count the network inputs and layer outputs that need a dynamic range but have none.

    Returns
    -------
    tuple[int, int]
        The number of those tensors without a dynamic range, and their total.

    """
    tensors = [network.get_input(idx) for idx in range(network.num_inputs)]
    for idx in range(network.num_layers):
        layer = network.get_layer(idx)
        tensors.extend(layer.get_output(out) for out in range(layer.num_outputs))
    quantizable = [t for t in tensors if needs_dynamic_range(t)]
    return sum(t.dynamic_range is None for t in quantizable), len(quantizable)


def _check_io_dtype(tensor: trt.ITensor, dtype: trt.DataType, arg: str) -> None:
    """
    Check a tensor-format dtype against a network I/O tensor that cannot be retyped.

    Strongly typed networks (``strongly_typed=True``, and every network on TensorRT 11,
    where ``ITensor.dtype`` is read-only) take their I/O dtypes from the graph.

    Raises
    ------
    ValueError
        If ``dtype`` is not the dtype of ``tensor``.

    """
    if tensor.dtype != dtype:
        err_msg = (
            f"{arg} requests {dtype} for '{tensor.name}', but the network has {tensor.dtype}. "
            "Strongly typed networks (strongly_typed=True, and every network on TensorRT 11) "
            "take their I/O dtypes from the graph: export the ONNX with this dtype, add a Cast "
            f"in a hook, or request {tensor.dtype}."
        )
        raise ValueError(err_msg)


def _dims(input_name: str, shape: object) -> tuple[int, ...]:
    """
    Validate one shape: a sequence of integer dimensions (tuple, list, array, Dims).

    Raises
    ------
    TypeError
        If the shape is not a sequence of integers.

    """
    with contextlib.suppress(ValueError, TypeError):
        dims = np.asarray(shape)
        if dims.ndim == 1 and (dims.size == 0 or np.issubdtype(dims.dtype, np.integer)):
            return tuple(int(d) for d in dims)
    err_msg = f"Invalid shape for input '{input_name}': expected a tuple of ints, got {shape!r}."
    raise TypeError(err_msg)


def _profile_shapes(
    input_name: str,
    shape: BindingShape,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """
    Resolve a static shape or a (min, opt, max) triple into profile shapes.

    Raises
    ------
    ValueError
        If a triple has mismatched ranks or is not ordered min <= opt <= max.

    """
    if len(shape) != _PROFILE_TRIPLE or not all(isinstance(p, (tuple, list)) for p in shape):
        # single static shape: the minimum, optimal, and maximum are all the same
        static = _dims(input_name, shape)
        return static, static, static
    min_shape, opt_shape, max_shape = (_dims(input_name, part) for part in shape)
    ordered = len(min_shape) == len(opt_shape) == len(max_shape) and all(
        lo <= opt <= hi for lo, opt, hi in zip(min_shape, opt_shape, max_shape)
    )
    if not ordered:
        err_msg = (
            f"Invalid profile for input '{input_name}': expected (min, opt, max) shapes of "
            f"equal rank with min <= opt <= max, got {min_shape}, {opt_shape}, {max_shape}."
        )
        raise ValueError(err_msg)
    return min_shape, opt_shape, max_shape
