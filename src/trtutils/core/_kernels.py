# Copyright (c) 2024-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
# mypy: disable-error-code="import-untyped"
from __future__ import annotations

import contextlib
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import nvtx

from trtutils._flags import FLAGS
from trtutils._log import LOG
from trtutils.compat._libs import cuda

from ._cuda import cuda_call
from ._nvrtc import compile_and_load_kernel

if TYPE_CHECKING:
    from collections.abc import Sequence

    from typing_extensions import Self

    from trtutils.compat._libs import cudart


class KernelArgs(np.ndarray):
    """
    A kernel argument pointer array that owns the buffers it points into.

    The pointers in the array reference separately allocated numpy buffers,
    one per argument. Those buffers must outlive every launch that uses the
    array, or the kernel reads freed memory. Holding them on the array
    itself ties their lifetime to the pointers that reference them, so an
    argument array stays valid for as long as a caller keeps it, including
    across other calls to :meth:`Kernel.create_args`.

    Build one from argument values with :meth:`KernelArgs.from_values`, or
    from an existing pointer array and its buffers with ``KernelArgs(...)``.
    """

    _keepalive: list[np.ndarray]

    def __new__(
        cls: type[Self],
        pointers: np.ndarray,
        keepalive: Sequence[np.ndarray],
    ) -> Self:
        """
        Create an argument array from pointers and the buffers they point into.

        Parameters
        ----------
        pointers : np.ndarray
            The argument pointer array (one uint64 pointer per argument), as
            returned by :func:`create_kernel_args`.
        keepalive : Sequence[np.ndarray]
            The buffers the pointers reference, kept alive by the array.

        Returns
        -------
        KernelArgs
            The argument array.

        """
        self = np.asarray(pointers, dtype=np.uint64).view(cls)
        self._keepalive = list(keepalive)
        return self

    @classmethod
    def from_values(
        cls: type[Self],
        *args: float | np.ndarray,
        verbose: bool | None = None,
    ) -> Self:
        """
        Create an argument array from kernel argument values.

        Parameters
        ----------
        *args : float | np.ndarray
            The kernel arguments, as accepted by :func:`create_kernel_args`.
        verbose : bool, optional
            Whether or not to output additional information about the passed args.

        Returns
        -------
        KernelArgs
            The argument array, owning one buffer per argument.

        """
        pointers, keepalive = create_kernel_args(*args, verbose=verbose)
        return cls(pointers, keepalive)

    @property
    def keepalive(self: Self) -> list[np.ndarray]:
        """The buffers the argument pointers reference."""
        return self._keepalive

    def __array_finalize__(self: Self, obj: np.ndarray | None) -> None:
        # propagate through views and slices so a derived array cannot
        # outlive the buffers its pointers reference
        if obj is not None:
            self._keepalive = getattr(obj, "_keepalive", [])


class Kernel:
    """
    Compile a CUDA kernel from a source file with NVRTC and launch it.

    Sibling headers of the kernel file resolve with ``#include "name.cuh"``.
    """

    def __init__(
        self: Self,
        kernel_file: Path | str,
        name: str,
        *,
        verbose: bool | None = None,
    ) -> None:
        """
        Create the specified kernel from the CUDA code.

        Parameters
        ----------
        kernel_file : Path | str
            The CUDA file containing the kernel definition.
        name : str
            The name of the kernel to compile.
        verbose : bool, optional
            Whether or not to log additional information. By default None.

        Raises
        ------
        FileNotFoundError
            If the kernel file does not exist.
        RuntimeError
            If the kernel fails to compile or load.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(f"kernel::init [{name}]")
        try:
            kernel_file = kernel_file if isinstance(kernel_file, Path) else Path(kernel_file)
            with kernel_file.open("r") as f:
                kernel_code: str = f.read()
            self._name = name
            self._nvtx_tag_call = f"kernel::call [{name}]"
            # sibling headers resolve with #include "name.cuh"
            self._module, self._kernel = compile_and_load_kernel(
                kernel_code,
                name,
                [f"-I{kernel_file.resolve().parent}"],
                verbose=verbose,
            )
            self._freed = False
        finally:
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()

    def free(self: Self) -> None:
        """Free the memory of the loaded kernel."""
        if self._freed or self._module is None:
            return
        # CUDA context may already be destroyed during interpreter shutdown
        with contextlib.suppress(Exception):
            cuda_call(cuda.cuModuleUnload(self._module))
        self._module = None
        self._freed = True

    def __del__(self: Self) -> None:
        with contextlib.suppress(AttributeError, RuntimeError, SystemError):
            self.free()

    def create_args(
        self: Self,
        *args: float | np.ndarray,
        verbose: bool | None = False,
    ) -> KernelArgs:
        """
        Create the argument pointer array for a CUDA kernel call.

        Is a wrapper around :func:`trtutils.core.create_kernel_args`. The
        returned array owns the intermediate buffers its pointers reference,
        so it stays valid for as long as the caller keeps it and may safely
        be cached and reused across later calls to this method.

        Parameters
        ----------
        *args : float | np.ndarray
            All args to pass to the kernel as integers, floats, or pre-formed args.
            If arrays are to be passed to the kernel, they should be
            given as an integer representing the pointer returned
            from CUDA malloc.
            A preformed arg is one which is already wrapped as an np.ndarray
            with specific type.
        verbose : bool, optional
            Whether or not to output additional information about the passed args.

        Returns
        -------
        KernelArgs
            The argument pointers (one per arg), owning the buffers they point at.

        """
        return KernelArgs.from_values(*args, verbose=verbose)

    def __call__(
        self: Self,
        num_blocks: tuple[int, int, int],
        num_threads: tuple[int, int, int],
        stream: cudart.cudaStream_t,
        args: np.ndarray,
        *,
        verbose: bool | None = None,
    ) -> None:
        self.call(num_blocks, num_threads, stream, args, verbose=verbose)

    def call(
        self: Self,
        num_blocks: tuple[int, int, int],
        num_threads: tuple[int, int, int],
        stream: cudart.cudaStream_t,
        args: np.ndarray,
        *,
        verbose: bool | None = None,
    ) -> None:
        """
        Launch the kernel with the specified blocks, threads, and args in a stream.

        Parameters
        ----------
        num_blocks: tuple[int, int, int]
            The number of blocks to use for the kernel calls.
        num_threads: tuple[int, int, int]
            The number of threads to use for the kernel calls.
        stream: cudart.cudaStream_t
            The CUDA stream to execute the kernel in.
        args: np.ndarray
            The NumPy array containing the pointers to the arguments.
            This array should be 1D containing int64 pointers to a NumPy
            array containing each individual argument.
        verbose : bool, optional
            Whether or not to log additional information. By default None.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tag_call)
        if verbose:
            LOG.debug(
                f"Calling kernel: {self._name}, blocks: {num_blocks}, threads: {num_threads}, args: {args}",
            )

        launch_kernel(
            self._kernel,
            num_blocks,
            num_threads,
            stream,
            args,
        )
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()


def launch_kernel(
    kernel: cuda.CUkernel,
    num_blocks: tuple[int, int, int],
    num_threads: tuple[int, int, int],
    stream: cudart.cudaStream_t,
    args: np.ndarray,
) -> None:
    """
    Launch a CUDA kernel with specified blocks, threads, and args in a stream.

    Parameters
    ----------
    kernel: cuda.CUkernel
        The CUDA kernel as compiled by NVRTC using the compile_kernel function.
    num_blocks: tuple[int, int, int]
        The number of blocks to use for the kernel call.
    num_threads: tuple[int, int, int]
        The number of threads to use for the kernel call.
    stream: cudart.cudaStream_t
        The CUDA stream to execute the kernel in.
    args: np.ndarray
        The NumPy array containing the pointers to the arguments.
        This array should be 1D containing int64 pointers to a NumPy
        array containing each individual argument.

    """
    if FLAGS.NVTX_ENABLED:
        nvtx.push_range("core::launch_kernel")
    cuda_call(
        cuda.cuLaunchKernel(
            kernel,
            *num_blocks,
            *num_threads,
            0,
            stream,
            args.ctypes.data,
            0,
        ),
    )
    if FLAGS.NVTX_ENABLED:
        nvtx.pop_range()


def create_kernel_args(
    *args: float | np.ndarray,
    verbose: bool | None = False,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Create the argument pointer array for a CUDA kernel call.

    Adapted from the workflow present in:
    https://nvidia.github.io/cuda-python/overview.html#cuda-python-workflow
    Integers become uint64 (int64 if negative) and floats become float32; pass a
    pre-formed np.ndarray for any other type.

    The intermediate argument buffers MUST be kept alive for as long as the
    pointer array is used by a launch, or the kernel reads freed memory.
    :meth:`Kernel.create_args` returns a :class:`KernelArgs` that handles this and is
    the recommended way to interact with kernels inside of trtutils.

    Parameters
    ----------
    *args : float | np.ndarray
        All args to pass to the kernel as integers, floats, or pre-formed args.
        If arrays are to be passed to the kernel, they should be
        given as an integer representing the pointer returned
        from CUDA malloc.
        A preformed arg is one which is already wrapped as an np.ndarray
        with specific type.
    verbose : bool, optional
        Whether or not to output additional information about the passed args.
        By default False.

    Returns
    -------
    tuple[np.ndarray, list[np.ndarray]]
        The np.ndarray of argument pointers (one pointer per arg), and the allocated arrays

    Raises
    ------
    TypeError
        If the type of an argument is not integer, float, or np.ndarray

    """
    # verbose output
    if verbose:
        LOG.debug(f"Converting args: {args}")

    # convert all args to np.ndarrays
    converted_args: list[np.ndarray] = []
    for arg in args:
        if isinstance(arg, int):
            converted_args.append(np.array([arg], dtype=np.int64 if arg < 0 else np.uint64))
        elif isinstance(arg, float):
            converted_args.append(np.array([arg], dtype=np.float32))
        elif isinstance(arg, np.ndarray):
            converted_args.append(arg)
        else:
            err_msg = f"Unrecognized arg type for CUDA kernel: {type(arg)}"
            raise TypeError(err_msg)

        if verbose:
            last_arg = converted_args[-1]
            LOG.debug(f"Converted Arg: {arg} -> Array: {last_arg} {last_arg.dtype}")

    # get a pointer to each np.ndarray and pack into new array
    ptrs: np.ndarray = np.array(
        [arg.ctypes.data for arg in converted_args],
        dtype=np.uint64,
    )

    if verbose:
        LOG.debug(f"Generated pointers: {ptrs}")

    return ptrs, converted_args


def f64(value: float) -> tuple[str, float]:
    """Mark a :func:`cached_args` value to pass as a double instead of a float."""
    return ("f64", value)


# typed: 1, 1.0 and True hash equal but pack as different kernel argument types
@lru_cache(maxsize=1024, typed=True)
def cached_args(kernel: Kernel, *values: float | tuple[str, float]) -> KernelArgs:
    """
    Memoized :meth:`Kernel.create_args` for scalar arguments.

    Pointers, shapes and thresholds repeat frame to frame, and packing the
    arguments costs ~10-20 us per launch. Wrap doubles with :func:`f64`.
    """
    return kernel.create_args(
        *(np.array([v[1]], dtype=np.float64) if isinstance(v, tuple) else v for v in values)
    )
