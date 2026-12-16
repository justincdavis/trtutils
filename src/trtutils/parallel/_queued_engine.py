# Copyright (c) 2025-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
from __future__ import annotations

import logging
from queue import Empty, Queue
from threading import Event, Thread
from typing import TYPE_CHECKING

import nvtx

from trtutils._engine import TRTEngine
from trtutils._flags import FLAGS

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    from typing_extensions import Self

    from trtutils.core._buffer import Buffer


class QueuedTRTEngine:
    """
    Run a TRTEngine in a background thread, fed and drained through queues.

    :meth:`submit` returns immediately; :meth:`retrieve` returns the results in
    submission order. The thread is a daemon, stopped with :meth:`stop` or when
    the object is deleted.
    """

    def __init__(
        self: Self,
        engine: TRTEngine | Path | str,
        warmup_iterations: int = 5,
        dla_core: int | None = None,
        device: int | None = None,
        *,
        warmup: bool | None = None,
        cuda_graph: bool | None = None,
    ) -> None:
        """
        Create a QueuedTRTEngine.

        Parameters
        ----------
        engine : TRTEngine | Path | str
            An existing TRTEngine, or the Path to the compiled TensorRT engine.
            With an existing TRTEngine, ``warmup_iterations``, ``dla_core``,
            ``device``, ``warmup`` and ``cuda_graph`` are ignored.
        warmup_iterations : int, optional
            The number of iterations to warmup the engine.
            By default 5
        dla_core : int, optional
            The DLA core to assign DLA layers of the engine to. Default is None.
            If None, any DLA layers will be assigned to DLA core 0.
        device : int, optional
            The CUDA device index to use for this engine. Default is None,
            which uses the current device.
        warmup : bool, optional
            Whether or not to perform warmup iterations. By default None,
            which lets TRTEngine decide (no warmup).
        cuda_graph : bool, optional
            Whether to enable CUDA graph capture for the underlying TRTEngine.
            Forwarded to TRTEngine; only used when constructing a new engine
            from a path. By default None, which lets TRTEngine decide.

        """
        self._stopped = Event()  # set when the user stops the thread
        self._engine: TRTEngine
        if isinstance(engine, TRTEngine):
            self._engine = engine
        else:
            self._engine = TRTEngine(
                engine_path=engine,
                warmup_iterations=warmup_iterations,
                warmup=warmup,
                dla_core=dla_core,
                device=device,
                cuda_graph=cuda_graph,
            )
        self._nvtx_tags = {
            "init": f"queued_engine::init [{self._engine.name}]",
            "_run": f"queued_engine::_run [{self._engine.name}]",
            "submit": f"queued_engine::submit [{self._engine.name}]",
            "retrieve": f"queued_engine::retrieve [{self._engine.name}]",
        }
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["init"])
        self._input_queue: Queue[list[Buffer]] = Queue()
        # outputs, or the error the engine raised for an input
        self._output_queue: Queue[list[np.ndarray] | Exception] = Queue()
        self._thread = Thread(
            target=self._run,
            # the worker must not hold self, or an unstopped engine is never collected
            args=(
                self._engine,
                self._input_queue,
                self._output_queue,
                self._stopped,
                self._nvtx_tags["_run"],
            ),
            daemon=True,
        )
        self._thread.start()
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # init

    def __del__(self: Self) -> None:
        if hasattr(self, "_thread"):
            self.stop()

    @property
    def input_spec(self: Self) -> list[tuple[list[int], np.dtype]]:
        """
        Get the specs for the input tensor of the network. Useful to prepare memory allocations.

        Returns
        -------
        list[tuple[list[int], np.dtype]]
            A list with two items per element, the shape and (numpy) datatype of each input tensor.

        """
        return self._engine.input_spec

    @property
    def input_shapes(self: Self) -> list[tuple[int, ...]]:
        """
        Get the shapes for the input tensors of the network.

        Returns
        -------
        list[tuple[int, ...]]
            A list with the shape of each input tensor.

        """
        return self._engine.input_shapes

    @property
    def input_dtypes(self: Self) -> list[np.dtype]:
        """
        Get the datatypes for the input tensors of the network.

        Returns
        -------
        list[np.dtype]
            A list with the datatype of each input tensor.

        """
        return self._engine.input_dtypes

    @property
    def output_spec(self: Self) -> list[tuple[list[int], np.dtype]]:
        """
        Get the specs for the output tensor of the network. Useful to prepare memory allocations.

        Returns
        -------
        list[tuple[list[int], np.dtype]]
            A list with two items per element, the shape and (numpy) datatype of each output tensor.

        """
        return self._engine.output_spec

    @property
    def output_shapes(self: Self) -> list[tuple[int, ...]]:
        """
        Get the shapes for the output tensors of the network.

        Returns
        -------
        list[tuple[int, ...]]
            A list with the shape of each output tensor.

        """
        return self._engine.output_shapes

    @property
    def output_dtypes(self: Self) -> list[np.dtype]:
        """
        Get the datatypes for the output tensors of the network.

        Returns
        -------
        list[np.dtype]
            A list with the datatype of each output tensor.

        """
        return self._engine.output_dtypes

    def get_random_input(self: Self, *, new: bool | None = None) -> list[Buffer]:
        """
        Get a random input to the underlying TRTEngine.

        Parameters
        ----------
        new : bool, optional
            Whether or not to get a new input or the cached already generated one.
            By default, None/False

        Returns
        -------
        list[Buffer]
            The random input.

        """
        return self._engine.get_random_input(new=new)

    def stop(
        self: Self,
    ) -> None:
        """Stop the thread containing the TRTEngine."""
        self._stopped.set()
        self._thread.join()

    def submit(
        self: Self,
        data: list[Buffer],
    ) -> None:
        """
        Put data in the input queue.

        Parameters
        ----------
        data : list[Buffer]
            One Buffer per engine input. The Buffers must stay unmodified
            until the result is retrieved.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["submit"])
        self._input_queue.put(data)
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()

    def mock_submit(
        self: Self,
    ) -> None:
        """Send a random input to the engine."""
        data = self._engine.get_random_input()
        self._input_queue.put(data)

    def retrieve(
        self: Self,
        timeout: float | None = None,
    ) -> list[np.ndarray] | None:
        """
        Get an output from the engine thread.

        Parameters
        ----------
        timeout : float, optional
            Timeout in seconds for waiting for data. By default None, which
            waits until a result is available.

        Returns
        -------
        list[np.ndarray] | None
            The output from the engine, or None if the timeout passed first.

        Raises
        ------
        Exception
            The error the engine raised for the corresponding input.

        """
        result = self.retrieve_result(timeout)
        if isinstance(result, Exception):
            raise result
        return result

    def retrieve_result(
        self: Self,
        timeout: float | None = None,
    ) -> list[np.ndarray] | Exception | None:
        """
        Get an output from the engine thread, or the error it raised, without raising it.

        Parameters
        ----------
        timeout : float, optional
            Timeout in seconds for waiting for data. By default None, which
            waits until a result is available.

        Returns
        -------
        list[np.ndarray] | Exception | None
            The output from the engine, the error the engine raised for the
            corresponding input, or None if the timeout passed first.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["retrieve"])
        try:
            return self._output_queue.get(timeout=timeout)
        except Empty:
            return None
        finally:
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()

    @staticmethod
    def _run(
        engine: TRTEngine,
        input_queue: Queue[list[Buffer]],
        output_queue: Queue[list[np.ndarray] | Exception],
        stopped: Event,
        nvtx_tag: str,
    ) -> None:
        while not stopped.is_set():
            try:
                inputs = input_queue.get(timeout=0.1)
            except Empty:
                continue

            if FLAGS.NVTX_ENABLED:
                nvtx.push_range(nvtx_tag)
            result: list[np.ndarray] | Exception
            try:
                result = engine(inputs)
            except Exception as err:
                # hand the error to retrieve(), which raises it in the caller's
                # thread, and keep serving later inputs; the traceback is logged
                # through LOG's stdlib logger
                logging.getLogger("trtutils").exception("%s: execution failed", engine.name)
                result = err
            finally:
                if FLAGS.NVTX_ENABLED:
                    nvtx.pop_range()
            output_queue.put(result)
