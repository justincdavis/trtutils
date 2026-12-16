# Copyright (c) 2024-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
# mypy: disable-error-code="import-untyped"
from __future__ import annotations

from pathlib import Path

from trtutils._flags import FLAGS
from trtutils._log import LOG
from trtutils.compat._libs import trt
from trtutils.core._engine import create_engine
from trtutils.core._stream import destroy_stream


def _get_batch_size(engine: trt.ICudaEngine, input_tensors: list) -> int:
    # explicit-batch engines report max_batch_size == 1 on TRT 8, so read the input shape
    batch_size: int = 0
    if getattr(engine, "has_implicit_batch_dimension", False):
        batch_size = engine.max_batch_size
    elif input_tensors:
        name, shape, _, _ = input_tensors[0]
        if shape and len(shape) > 0:
            batch_size = shape[0]
            if batch_size < 0:
                # dynamic batch: report the max of the first profile
                if FLAGS.TRT_10:
                    batch_size = engine.get_tensor_profile_shape(name, 0)[2][0]
                else:
                    batch_size = engine.get_profile_shape(0, name)[2][0]
    return batch_size


def inspect_engine(
    engine: Path | str | trt.ICudaEngine,
    *,
    verbose: bool | None = None,
) -> tuple[
    int,
    int,
    list[tuple[str, tuple[int, ...], trt.DataType, trt.TensorFormat]],
    list[tuple[str, tuple[int, ...], trt.DataType, trt.TensorFormat]],
]:
    """
    Inspect a TensorRT engine.

    Parameters
    ----------
    engine : Path | str | trt.ICudaEngine
        Path to the TensorRT engine file or an already loaded engine
    verbose : bool | None, optional
        Whether to log the engine information, by default None

    Returns
    -------
    tuple[int, int, list[tuple[str, tuple[int, ...], trt.DataType, trt.TensorFormat]], list[tuple[str, tuple[int, ...], trt.DataType, trt.TensorFormat]]]
        The device memory size of the engine in bytes, the max batch size (the batch
        dim of the first input, the max of its first profile when dynamic), and two lists
        of input and output tensors as (name, shape, dtype, format). Dynamic dimensions
        are reported as -1 in the shapes.

    Raises
    ------
    FileNotFoundError
        If a path is given and the engine file does not exist.
    RuntimeError
        If a path is given and the engine cannot be deserialized.

    """
    loaded = False
    stream = None
    if isinstance(engine, (Path, str)):
        engine, context, logger, stream = create_engine(engine)
        loaded = True

    engine_mem_size: int = (
        engine.device_memory_size_v2 if FLAGS.MEMSIZE_V2 else engine.device_memory_size
    )

    # Get all input and output tensors first
    input_tensors = []
    output_tensors = []
    num_tensors = range(engine.num_io_tensors) if FLAGS.TRT_10 else range(engine.num_bindings)

    for i in num_tensors:
        # check
        if FLAGS.TRT_10:
            tensor_name = engine.get_tensor_name(i)
            shape = engine.get_tensor_shape(tensor_name)
            dtype = engine.get_tensor_dtype(tensor_name)
            fmt = engine.get_tensor_format(tensor_name)
            is_input = engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT
        else:
            tensor_name = engine.get_binding_name(i)
            shape = engine.get_binding_shape(i)
            dtype = engine.get_binding_dtype(i)
            fmt = engine.get_binding_format(i)
            is_input = engine.binding_is_input(i)

        # store
        if is_input:
            input_tensors.append((tensor_name, shape, dtype, fmt))
        else:
            output_tensors.append((tensor_name, shape, dtype, fmt))

    batch_size = _get_batch_size(engine, input_tensors)

    if verbose:
        LOG.info("Engine Info:")
        LOG.info(f"\tMax Batch Size: {batch_size}")
        LOG.info(f"\tNum IO Tensors: {num_tensors}")
        LOG.info(f"\tDevice Memory Size: {engine_mem_size / (1024 * 1024):.2f} MB")
        LOG.info("\tInput Tensors:")
        for name, shape, dtype, fmt in input_tensors:
            LOG.info(f"\t\t{name}: shape={shape}, dtype={dtype}, format={fmt}")
        LOG.info("\tOutput Tensors:")
        for name, shape, dtype, fmt in output_tensors:
            LOG.info(f"\t\t{name}: shape={shape}, dtype={dtype}, format={fmt}")
        LOG.info("")

    if loaded:
        del engine
        del context
        del logger
        if stream is not None:
            destroy_stream(stream)

    return engine_mem_size, batch_size, input_tensors, output_tensors
