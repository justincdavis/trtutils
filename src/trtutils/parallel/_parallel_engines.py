# Copyright (c) 2025-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
from __future__ import annotations

from typing import TYPE_CHECKING

import nvtx

from trtutils._flags import FLAGS

from ._queued_engine import QueuedTRTEngine

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import numpy as np
    from typing_extensions import Self

    from trtutils._engine import TRTEngine
    from trtutils.core._buffer import Buffer


class ParallelTRTEngines:
    """
    Run many TRTEngines in parallel, each in its own thread.

    Inputs are submitted to all engines with :meth:`submit` and the outputs of
    all engines are collected with :meth:`retrieve`.
    """

    def __init__(
        self: Self,
        engines: Sequence[
            TRTEngine
            | Path
            | str
            | tuple[TRTEngine | Path | str, int]
            | tuple[TRTEngine | Path | str, int | None, int | None]
        ],
        warmup_iterations: int = 5,
        *,
        warmup: bool | None = None,
        cuda_graph: bool | None = None,
    ) -> None:
        """
        Create a ParallelTRTEngines instance.

        Parameters
        ----------
        engines : Sequence[...]
            The engines to use. Each element can be:
            - A TRTEngine, Path, or str
            - A 2-tuple of (engine, dla_core)
            - A 3-tuple of (engine, dla_core, device)
            The dla_core, device, warmup and cuda_graph settings only apply to
            engines constructed from a path.
        warmup_iterations : int, optional
            The number of iterations to perform warmup for.
            By default 5
        warmup : bool, optional
            Whether or not to run warmup iterations on the engines.
            By default None, which lets TRTEngine decide (no warmup).
        cuda_graph : bool, optional
            Whether to enable CUDA graph capture on the underlying TRTEngines.
            Forwarded to each QueuedTRTEngine; only applies when an engine is
            constructed from a path. By default None, which lets TRTEngine
            decide.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range("parallel_engines::init")
        self._engines: list[QueuedTRTEngine] = []
        for engine_info in engines:
            dla_core: int | None = None
            device: int | None = None
            if isinstance(engine_info, tuple):
                engine, dla_core, *rest = engine_info
                device = rest[0] if rest else None
            else:
                engine = engine_info
            q_engine = QueuedTRTEngine(
                engine=engine,
                warmup_iterations=warmup_iterations,
                warmup=warmup,
                dla_core=dla_core,
                device=device,
                cuda_graph=cuda_graph,
            )
            self._engines.append(q_engine)
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # init

    def get_random_input(
        self: Self,
        *,
        new: bool | None = None,
    ) -> list[list[Buffer]]:
        """
        Get a random input to the underlying TRTEngines.

        Parameters
        ----------
        new : bool, optional
            Whether or not to get a new input or the cached already generated one.
            By default, None/False

        Returns
        -------
        list[list[Buffer]]
            The random inputs.

        """
        return [e.get_random_input(new=new) for e in self._engines]

    def stop(self: Self) -> None:
        """Stop the underlying engine threads."""
        for engine in self._engines:
            engine.stop()

    def submit(
        self: Self,
        inputs: list[list[Buffer]],
    ) -> None:
        """
        Submit data to be processed by the engines.

        Parameters
        ----------
        inputs : list[list[Buffer]]
            The inputs to pass to the engines.
            Should be a list of the same length as the engines created.

        Raises
        ------
        ValueError
            If the inputs are not the same size as the engines.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range("parallel_engines::submit")
        if len(inputs) != len(self._engines):
            err_msg = f"Cannot match {len(inputs)} inputs to {len(self._engines)} engines."
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()
            raise ValueError(err_msg)
        for data, engine in zip(inputs, self._engines):
            engine.submit(data)
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()

    def mock_submit(
        self: Self,
    ) -> None:
        """Send random data to the engines."""
        for engine in self._engines:
            engine.mock_submit()

    def retrieve(
        self: Self,
        timeout: float | None = None,
    ) -> list[list[np.ndarray] | None]:
        """
        Get the outputs from the engines.

        Parameters
        ----------
        timeout : float, optional
            Timeout in seconds for waiting on each engine. By default None,
            which waits until a result is available.

        Returns
        -------
        list[list[np.ndarray] | None]
            The output from each engine, or None for an engine whose timeout passed first.

        Raises
        ------
        Exception
            The first error an engine raised for its input. Every engine's
            result is taken first, so none is left behind for the next call.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range("parallel_engines::retrieve")
        try:
            results = [engine.retrieve_result(timeout=timeout) for engine in self._engines]
            outputs: list[list[np.ndarray] | None] = []
            for result in results:
                if isinstance(result, Exception):
                    raise result
                outputs.append(result)
            return outputs
        finally:
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()
