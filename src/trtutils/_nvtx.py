# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
from __future__ import annotations

from typing import TYPE_CHECKING

import nvtx

from ._flags import FLAGS

if TYPE_CHECKING:
    from types import TracebackType

    from typing_extensions import Self


def enable_nvtx() -> None:
    """Enable trtutils NVTX profiling ranges inside engines and models."""
    FLAGS.NVTX_ENABLED = True


def disable_nvtx() -> None:
    """Disable trtutils NVTX profiling."""
    FLAGS.NVTX_ENABLED = False


class NVTX:
    """
    Context manager that opens a named NVTX range and enables trtutils NVTX profiling.

    NVTX profiling is enabled inside the block and, on exit, disabled again only if it was
    off before entering.

    Examples
    --------
    >>> with NVTX("my scope"):
    ...     engine.execute(inputs)

    """

    def __init__(self: Self, name: str) -> None:
        """
        Initialize trtutils NVTX context manager.

        Parameters
        ----------
        name : str
            The name of the NVTX scope.

        """
        self._name = name
        self._pre_enabled: list[bool] = []

    def __enter__(self: Self) -> None:
        """Enter the NVTX context manager."""
        nvtx.push_range(self._name)
        self._pre_enabled.append(FLAGS.NVTX_ENABLED)
        enable_nvtx()

    def __exit__(
        self: Self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Exit the NVTX context manager."""
        if not self._pre_enabled.pop():
            disable_nvtx()

        nvtx.pop_range()
