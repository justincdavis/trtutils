# Copyright (c) 2024-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
# mypy: disable-error-code="import-untyped"
from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from collections.abc import Mapping
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import nvtx

from trtutils._flags import FLAGS
from trtutils._log import LOG

from ._bindings import Binding, allocate_bindings
from ._buffer import Buffer
from ._device import Device
from ._dla import DLAInputBinding, DLAMemoryGuard, dla_input_names
from ._engine import create_engine, get_engine_names
from ._stream import destroy_stream

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.random import Generator
    from typing_extensions import Self, TypeAlias

    from trtutils.compat._libs import cuda, cudart, trt

    # engine inputs: positional in ``input_names`` order, or keyed by input name
    EngineInputs: TypeAlias = "Sequence[Buffer] | Mapping[str, Buffer]"


class TRTEngineInterface(ABC):
    """
    Abstract base class for TensorRT engines.

    Loads a serialized engine, creates its execution context and CUDA stream,
    allocates the I/O bindings, and exposes the engine's metadata (names, shapes,
    dtypes, bindings). Subclasses such as :class:`~trtutils.TRTEngine` implement
    execution.
    """

    def __init__(
        self: Self,
        engine_path: Path | str,
        stream: cuda.cudaStream_t | None = None,
        dla_core: int | None = None,
        device: int | None = None,
        *,
        pagelocked_mem: bool | None = None,
        unified_mem: bool | None = None,
        no_warn: bool | None = None,
        verbose: bool | None = None,
    ) -> None:
        """
        Load the TensorRT engine from a file.

        Parameters
        ----------
        engine_path : Path | str
            The path to the serialized engine file.
        stream : cuda.cudaStream_t, optional
            The CUDA stream to use for this engine.
            By default None, will allocate a new stream.
        dla_core : int, optional
            The DLA core to assign DLA layers of the engine to. Default is None.
            If None, any DLA layers will be assigned to DLA core 0.
            Pass it for any engine with DLA layers: it also enables the check
            that keeps a DLA from reading stale data at device addresses freed
            and handed out again (see ``core._dla.DLAMemoryGuard``).
        device : int, optional
            The CUDA device index to use for this engine. Default is None,
            which uses the current device.
        pagelocked_mem : bool, optional
            Whether or not to use pagelocked memory for host allocations.
            By default None, which means pagelocked memory will be used.
        unified_mem : bool, optional
            Whether or not the system has unified memory.
            If True, use cudaHostAllocMapped to take advantage of unified memory.
            By default None, which is True on Jetson and False otherwise.
        no_warn : bool, optional
            If True, suppresses warnings from TensorRT during engine deserialization.
            Default is None, which means warnings will be shown.
        verbose : bool, optional
            Whether or not to give additional information over stdout.

        Raises
        ------
        FileNotFoundError
            If the engine file is not found.
        RuntimeError
            If the engine cannot be deserialized or its execution context cannot be created.
        ValueError
            If the engine has no input or no output tensors.

        """
        # store path stem as name
        self._name = Path(engine_path).stem

        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(f"engine_interface::init [{self.name}]")
        try:
            self._dla_core = dla_core
            self._device = device
            self._device_guard = Device(device)
            self._pagelocked_mem = pagelocked_mem if pagelocked_mem is not None else True
            self._unified_mem = unified_mem if unified_mem is not None else FLAGS.IS_JETSON
            self._verbose = verbose

            self._own_stream = stream is None
            with self._device_guard:
                # engine, context, logger, and CUDA stream
                self._engine, self._context, self._logger, self._stream = create_engine(
                    engine_path,
                    stream=stream,
                    dla_core=dla_core,
                    device=device,
                    no_warn=no_warn,
                )

                # get the input and output names
                self._input_names, self._output_names = get_engine_names(self._engine)

                # allocate memory for inputs and outputs
                self._inputs, self._outputs, self._allocations = allocate_bindings(
                    self._engine,
                    self._context,
                    pagelocked_mem=self._pagelocked_mem,
                    unified_mem=self._unified_mem,
                )

            # inputs a DLA reads in place check their device memory before each bind;
            # they share one guard, since TensorRT keeps the DLA registrations of
            # all of them for the life of each context
            dla_inputs = dla_input_names(self._engine, self._input_names, dla_core)
            if dla_inputs:
                guard = DLAMemoryGuard()
                for i_binding in self._inputs:
                    if i_binding.name in dla_inputs:
                        DLAInputBinding.convert(i_binding, guard)

            # store useful properties about the engine
            self._memsize: int = 0
            if FLAGS.MEMSIZE_V2:
                self._memsize = self._engine.device_memory_size_v2
            else:
                self._memsize = self._engine.device_memory_size

            # additional verbose output about loaded engine information
            if self._verbose:
                LOG.info(f"Loaded engine: {self._name}")
                LOG.info(f"\tDevice: {self._device}")
                LOG.info(f"\tDLA Core: {self._dla_core}")
                LOG.info(f"\tPagelocked Mem: {self._pagelocked_mem}")
                LOG.info(f"\tUnified Mem: {self._unified_mem}")
                LOG.info(f"\tMemsize: {self._memsize}")
                for i_binding in self._inputs:
                    LOG.info(f"\tInput: {i_binding.name} {i_binding.shape} {i_binding.dtype}")
                for o_binding in self._outputs:
                    LOG.info(f"\tOutput: {o_binding.name} {o_binding.shape} {o_binding.dtype}")

            # store cache random data
            self._rand_input: list[Buffer] | None = None

            # setup the nvtx tags
            self._nvtx_tags: dict[str, str] = {
                "warmup": f"engine_interface::warmup [{self.name}]",
                "mock_execute": f"engine_interface::mock_execute [{self.name}]",
            }

        finally:
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()  # init

    @property
    def name(self: Self) -> str:
        """The name of the engine, as the stem of the Path."""
        return self._name

    @property
    def engine(self: Self) -> trt.ICudaEngine:
        """Access the raw TensorRT CUDA engine."""
        return self._engine

    @property
    def context(self: Self) -> trt.IExecutionContext:
        """Access the TensorRT execution context for the engine."""
        return self._context

    @property
    def logger(self: Self) -> trt.ILogger:
        """Access the TensorRT logger used for the engine."""
        return self._logger

    @property
    def stream(self: Self) -> cudart.cudaStream_t:
        """Access the underlying CUDA stream."""
        return self._stream

    @property
    def memsize(self: Self) -> int:
        """The device memory the engine needs to execute, in bytes."""
        return self._memsize

    @property
    def dla_core(self: Self) -> int | None:
        """The DLA core assigned to the engine."""
        return self._dla_core

    @property
    def device(self: Self) -> int | None:
        """The CUDA device assigned to the engine."""
        return self._device

    @property
    def pagelocked_mem(self: Self) -> bool:
        """Whether the host buffers of the engine use pagelocked memory."""
        return self._pagelocked_mem

    @property
    def unified_mem(self: Self) -> bool:
        """Whether the host buffers of the engine are mapped into device memory."""
        return self._unified_mem

    @cached_property
    def input_spec(self: Self) -> list[tuple[list[int], np.dtype]]:
        """
        Get the specs for the input tensor of the network. Useful to prepare memory allocations.

        Returns
        -------
        list[tuple[list[int], np.dtype]]
            A list with two items per element, the shape and (numpy) datatype of each input tensor.

        """
        return [(i.shape, i.dtype) for i in self._inputs]

    @cached_property
    def input_shapes(self: Self) -> list[tuple[int, ...]]:
        """
        Get the shapes for the input tensors of the network.

        Returns
        -------
        list[tuple[int, ...]]
            A list with the shape of each input tensor.

        """
        return [tuple(i.shape) for i in self._inputs]

    @cached_property
    def batch_size(self: Self) -> int:
        """
        Get the batch size of the engine (first dim of first input).

        For a dynamic-batch engine this is the max profile batch size.

        Returns
        -------
        int
            The batch size. Returns 1 if there are no inputs.

        """
        if self._inputs and len(self._inputs[0].shape) > 0:
            return self._inputs[0].shape[0]
        return 1

    @cached_property
    def is_dynamic_batch(self: Self) -> bool:
        """
        Check if the engine accepts more than one batch size (its first input's batch dim).

        Returns
        -------
        bool
            True if the engine has dynamic batch size.

        """
        binding = self._inputs[0]
        return len(binding.max_shape) > 0 and binding.min_shape[0] != binding.max_shape[0]

    @cached_property
    def input_dtypes(self: Self) -> list[np.dtype]:
        """
        Get the datatypes for the input tensors of the network.

        Returns
        -------
        list[np.dtype]
            A list with the datatype of each input tensor.

        """
        return [i.dtype for i in self._inputs]

    @property
    def input_names(self: Self) -> list[str]:
        """
        Get the names of the input tensors of the network, in engine order.

        A sequence passed to :meth:`execute` / :meth:`raw_exec` is matched to
        the inputs in this order. TensorRT does not promise that it is the
        ONNX ``graph.input`` order, so pass a mapping of input name to Buffer
        instead of relying on it.

        Returns
        -------
        list[str]
            A list with the name of each input tensor.

        """
        return self._input_names

    @cached_property
    def output_spec(self: Self) -> list[tuple[list[int], np.dtype]]:
        """
        Get the specs for the output tensor of the network. Useful to prepare memory allocations.

        Returns
        -------
        list[tuple[list[int], np.dtype]]
            A list with two items per element, the shape and (numpy) datatype of each output tensor.

        """
        return [(o.shape, o.dtype) for o in self._outputs]

    @cached_property
    def output_shapes(self: Self) -> list[tuple[int, ...]]:
        """
        Get the shapes for the output tensors of the network.

        Returns
        -------
        list[tuple[int, ...]]
            A list with the shape of each output tensor.

        """
        return [tuple(o.shape) for o in self._outputs]

    @cached_property
    def output_dtypes(self: Self) -> list[np.dtype]:
        """
        Get the datatypes for the output tensors of the network.

        Returns
        -------
        list[np.dtype]
            A list with the datatype of each output tensor.

        """
        return [o.dtype for o in self._outputs]

    @property
    def output_names(self: Self) -> list[str]:
        """
        Get the names of the output tensors of the network, in engine order.

        :meth:`execute` and :meth:`raw_exec` return the outputs in this order,
        which is not necessarily the ONNX ``graph.output`` order: TensorRT 8.6,
        for one, orders them by where their producing nodes appear in the graph.
        Label outputs with ``dict(zip(engine.output_names, outputs))``.

        Returns
        -------
        list[str]
            A list with the name of each output tensor.

        """
        return self._output_names

    @property
    def input_bindings(self: Self) -> list[Binding]:
        """
        Get the input bindings.

        Returns
        -------
        list[Binding]
            The input bindings.

        """
        return self._inputs

    @property
    def output_bindings(self: Self) -> list[Binding]:
        """
        Get the output bindings.

        Returns
        -------
        list[Binding]
            The output bindings.

        """
        return self._outputs

    def _inputs_in_engine_order(self: Self, data: EngineInputs) -> Sequence[Buffer]:
        """
        Order inputs keyed by name into engine order; sequences pass through unchanged.

        Raises
        ------
        ValueError
            If a mapping misses an engine input or names a tensor that is not one.

        """
        if not isinstance(data, Mapping):
            return data
        names = self._input_names
        missing = [name for name in names if name not in data]
        unknown = [key for key in data if key not in names]
        if missing or unknown:
            err_msg = f"Engine '{self._name}' has inputs {names}"
            if missing:
                err_msg += f"; missing {missing}"
            if unknown:
                err_msg += f"; unknown {unknown}"
            raise ValueError(err_msg + ".")
        return [data[name] for name in names]

    def __del__(self: Self) -> None:
        # NOTE: handle stream sync/cleanup better
        # # Ensure CUDA stream is synchronized before freeing resources
        # # This prevents issues in multithreaded environments
        # with contextlib.suppress(Exception):
        #     stream_synchronize(self._stream)

        def _del(obj: object, attr: str) -> None:
            with contextlib.suppress(AttributeError):
                delattr(obj, attr)

        with contextlib.suppress(AttributeError):
            for binding in self._inputs:
                with contextlib.suppress(RuntimeError):
                    binding.free()
        with contextlib.suppress(AttributeError):
            for binding in self._outputs:
                with contextlib.suppress(RuntimeError):
                    binding.free()

        attrs = ["_context", "_engine"]
        for attr in attrs:
            _del(self, attr)

        # only a stream the engine created is its to destroy, and only once:
        # destroying a stale handle crashes or frees a stream that reused it
        with contextlib.suppress(AttributeError, RuntimeError):
            if self._own_stream:
                self._own_stream = False
                with self._device_guard:
                    destroy_stream(self._stream)

    @abstractmethod
    def execute(
        self: Self,
        data: EngineInputs,
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
        debug: bool | None = None,
    ) -> list[np.ndarray]:
        """
        Execute the network with the given inputs.

        Parameters
        ----------
        data : Sequence[Buffer] | Mapping[str, Buffer]
            One Buffer per engine input, on the host or the device: a
            sequence in :attr:`input_names` order, or a mapping from input
            name to Buffer.
        no_copy : bool, optional
            If True, the outputs will not be copied out
            from the cuda allocated host memory. Instead,
            the host memory will be returned directly.
            This memory WILL BE OVERWRITTEN INPLACE
            by future inferences.
        verbose : bool, optional
            Whether or not to output additional information
            to stdout. If not provided, will default to overall
            engines verbose setting.
        debug : bool, optional
            Enable intermediate stream synchronize for debugging.

        Returns
        -------
        list[np.ndarray]
            The outputs of the network, in :attr:`output_names` order.

        """

    @abstractmethod
    def raw_exec(
        self: Self,
        data: EngineInputs,
        *,
        verbose: bool | None = None,
        debug: bool | None = None,
    ) -> list[Buffer]:
        """
        Enqueue the network on its stream, leaving the outputs on the device.

        Parameters
        ----------
        data : Sequence[Buffer] | Mapping[str, Buffer]
            One Buffer per engine input, on the host or the device: a
            sequence in :attr:`input_names` order, or a mapping from input
            name to Buffer.
        verbose : bool, optional
            Whether or not to output additional information
            to stdout. If not provided, will default to overall
            engines verbose setting.
        debug : bool, optional
            Enable intermediate stream synchronize for debugging.

        Returns
        -------
        list[Buffer]
            Device views of the outputs, shaped to the executed input shapes.

        """

    @cached_property
    def _rng(self: Self) -> Generator:
        return np.random.default_rng()

    def get_random_input(
        self: Self, *, new: bool | None = None, verbose: bool | None = None
    ) -> list[Buffer]:
        """
        Generate a random input for the network.

        Parameters
        ----------
        new : bool, optional
            Whether or not to generate new input. By default None/False.
        verbose : bool, optional
            Whether or not to output additional information
            to stdout. If not provided, will default to overall
            engines verbose setting.

        Returns
        -------
        list[Buffer]
            One random host Buffer per engine input, at the max input shape.

        """
        verbose = verbose if verbose is not None else self._verbose
        if new or self._rand_input is None:
            # generate in input datatype directly instead of casting (if possible)
            rand_input: list[Buffer] = []
            for shape, dtype in self.input_spec:
                if dtype in (np.float32, np.float64):
                    rand_arr = self._rng.random(size=shape, dtype=dtype)
                else:
                    # Generator.random only supports float32/float64, cast the rest
                    rand_arr = self._rng.random(size=shape, dtype=np.float32).astype(dtype)
                rand_input.append(Buffer.wrap(rand_arr))
            self._rand_input = rand_input
            if verbose:
                LOG.debug(
                    f"Generated random input: {[(b.shape, b.dtype) for b in self._rand_input]}"
                )
            return self._rand_input
        if verbose:
            LOG.debug(f"Using random input: {[(b.shape, b.dtype) for b in self._rand_input]}")
        return self._rand_input

    def __call__(
        self: Self,
        data: EngineInputs,
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
        debug: bool | None = None,
    ) -> list[np.ndarray]:
        """
        Execute the network with the given inputs.

        Parameters
        ----------
        data : Sequence[Buffer] | Mapping[str, Buffer]
            One Buffer per engine input, on the host or the device: a
            sequence in :attr:`input_names` order, or a mapping from input
            name to Buffer.
        no_copy : bool, optional
            If True, the outputs will not be copied out
            from the cuda allocated host memory. Instead,
            the host memory will be returned directly.
            This memory WILL BE OVERWRITTEN INPLACE
            by future inferences.
        verbose : bool, optional
            Whether or not to output additional information
            to stdout. If not provided, will default to overall
            engines verbose setting.
        debug : bool, optional
            Enable intermediate stream synchronize for debugging.

        Returns
        -------
        list[np.ndarray]
            The outputs of the network, in :attr:`output_names` order.

        """
        return self.execute(data, no_copy=no_copy, verbose=verbose, debug=debug)

    def mock_execute(
        self: Self,
        data: EngineInputs | None = None,
        *,
        verbose: bool | None = None,
        debug: bool | None = None,
    ) -> list[np.ndarray]:
        """
        Perform a mock execution of the network.

        This call is useful for warming up the network and
        for testing/benchmarking purposes.

        Parameters
        ----------
        data : Sequence[Buffer] | Mapping[str, Buffer], optional
            The inputs to the network, by default None
            If None, random inputs will be generated.
        verbose : bool, optional
            Whether or not to output additional information
            to stdout. If not provided, will default to overall
            engines verbose setting.
        debug : bool, optional
            Enable intermediate stream synchronize for debugging.

        Returns
        -------
        list[np.ndarray]
            The outputs of the network, in :attr:`output_names` order.

        """
        verbose = verbose if verbose is not None else self._verbose
        if verbose:
            LOG.debug(f"Mock-execute: data={bool(data)}")

        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["mock_execute"])

        if data is None:
            data = self.get_random_input(verbose=verbose)
        output = self.execute(data, no_copy=True, verbose=verbose, debug=debug)

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # mock_execute

        return output

    def warmup(
        self: Self,
        iterations: int,
        *,
        verbose: bool | None = None,
        debug: bool | None = None,
    ) -> None:
        """
        Warmup the network for a given number of iterations.

        Parameters
        ----------
        iterations : int
            The number of iterations to warmup the network.
        verbose : bool, optional
            Whether or not to output additional information
            to stdout. If not provided, will default to overall
            engines verbose setting.
        debug : bool, optional
            Enable intermediate stream synchronize for debugging.

        """
        verbose = verbose if verbose is not None else self._verbose

        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["warmup"])

        for _ in range(iterations):
            self.mock_execute(verbose=verbose, debug=debug)

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # warmup
