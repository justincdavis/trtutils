# Copyright (c) 2024-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""
CUDA backend for TRTEngine.

This module provides the CUDA backend for the TRTEngine class. It provides
utilities for managing device memory, copying data between host and device,
and running inference on the engine.

Submodules
----------
:mod:`cache`
    Tools for managing cached TensorRT engines.

Classes
-------
:class:`Binding`
    A TensorRT I/O tensor: metadata plus a host and a device Buffer.
:class:`Buffer`
    One contiguous, typed allocation on the host or device; the engine input type.
:class:`CUDAGraph`
    Wrapper around CUDA graph capture and execution.
:class:`Device`
    Context manager for saving and restoring the current CUDA device.
:class:`TRTEngineInterface`
    An interface for the TRTEngine class.
:class:`Kernel`
    Wrapper around CUDA kernels.
:class:`KernelArgs`
    A kernel argument array that keeps its argument buffers alive.
:class:`MemoryLocation`
    Where a Buffer resides: host or device.

Functions
---------
:func:`allocate_bindings`
    Allocate the bindings for a TensorRT engine.
:func:`allocate_pinned_memory`
    Allocate pagelocked memory using CUDA.
:func:`allocate_managed_memory`
    Allocate managed memory using CUDA.
:func:`create_binding`
    Create a Binding from a np.ndarray.
:func:`create_context`
    Create a CUDA context.
:func:`create_engine`
    Create a TensorRT engine from a serialized engine file.
:func:`create_stream`
    Create a CUDA stream.
:func:`cuda_call`
    A function for checking the return status of a CUDA call.
:func:`cuda_malloc`
    Allocate memory on the CUDA device using CUDA runtime.
:func:`destroy_context`
    Destroy a CUDA context.
:func:`destroy_stream`
    Destroy a CUDA stream.
:func:`memcpy_device_to_host`
    Copy data from device to host.
:func:`memcpy_host_to_device`
    Copy data from host to device.
:func:`memcpy_device_to_host_async`
    Copy data from device to host async.
:func:`memcpy_host_to_device_async`
    Copy data from host to device async.
:func:`memcpy_device_to_device`
    Copy data from device to device.
:func:`memcpy_device_to_device_async`
    Copy data from device to device async.
:func:`memcpy_host_to_device_offset`
    Copy data from host to device with an offset.
:func:`memcpy_host_to_device_offset_async`
    Copy data from host to device with an offset async.
:func:`stream_synchronize`
    Synchronize the CUDA stream.
:func:`cuda_stream_begin_capture`
    Begin capturing a CUDA graph on a stream.
:func:`cuda_stream_end_capture`
    End capturing a CUDA graph and return the captured graph.
:func:`cuda_graph_instantiate`
    Instantiate a CUDA graph executable.
:func:`cuda_graph_launch`
    Launch a CUDA graph executable.
:func:`cuda_graph_destroy`
    Destroy a CUDA graph.
:func:`cuda_graph_exec_destroy`
    Destroy a CUDA graph executable.
:func:`nvrtc_call`
    A function for checking the return status of a NVRTC call.
:func:`compile_kernel`
    Compile a kernel using NVRTC.
:func:`load_kernel`
    Load a CUDA module and kernel from PTX from NVRTC.
:func:`compile_and_load_kernel`
    Compile and load a kernel using NVRTC.
:func:`launch_kernel`
    Launch a CUDA kernel.
:func:`create_kernel_args`
    Create the argument array for a kernel call.
:func:`get_compute_capability`
    Get the compute capability (SM version) of a CUDA device.
:func:`get_device`
    Get the current CUDA device.
:func:`get_device_count`
    Get the number of CUDA devices available.
:func:`get_device_name`
    Get the name of a CUDA device.
:func:`get_engine_names`
    Get the input/output names of a TensorRT engine.
:func:`get_num_dla_cores`
    Get the number of DLA cores available.
:func:`get_sm_arch`
    Get the GPU architecture name from a compute capability version.
:func:`set_device`
    Set the current CUDA device.
:func:`init_cuda`
    Initialize CUDA.
:func:`cuda_free`
    Free a CUDA device pointer.
:func:`cuda_host_free`
    Free a CUDA host pointer.
:func:`allocate_to_device`
    Allocate device memory for each numpy array and copy the data over.
:func:`free_device_ptrs`
    Free a list of CUDA device pointers.

"""

from __future__ import annotations

from . import cache
from ._bindings import (
    Binding,
    allocate_bindings,
    create_binding,
)
from ._buffer import Buffer, MemoryLocation
from ._context import create_context, destroy_context
from ._cuda import cuda_call, init_cuda
from ._device import (
    Device,
    get_compute_capability,
    get_device,
    get_device_count,
    get_device_name,
    get_num_dla_cores,
    get_sm_arch,
    set_device,
)
from ._engine import create_engine, get_engine_names
from ._graph import (
    CUDAGraph,
    cuda_graph_destroy,
    cuda_graph_exec_destroy,
    cuda_graph_instantiate,
    cuda_graph_launch,
    cuda_stream_begin_capture,
    cuda_stream_end_capture,
)
from ._interface import TRTEngineInterface
from ._kernels import Kernel, KernelArgs, create_kernel_args, launch_kernel
from ._memory import (
    allocate_managed_memory,
    allocate_pinned_memory,
    allocate_to_device,
    cuda_free,
    cuda_host_free,
    cuda_malloc,
    free_device_ptrs,
    memcpy_device_to_device,
    memcpy_device_to_device_async,
    memcpy_device_to_host,
    memcpy_device_to_host_async,
    memcpy_host_to_device,
    memcpy_host_to_device_async,
    memcpy_host_to_device_offset,
    memcpy_host_to_device_offset_async,
)
from ._nvrtc import compile_and_load_kernel, compile_kernel, load_kernel, nvrtc_call
from ._stream import create_stream, destroy_stream, stream_synchronize

__all__ = [
    "Binding",
    "Buffer",
    "CUDAGraph",
    "Device",
    "Kernel",
    "KernelArgs",
    "MemoryLocation",
    "TRTEngineInterface",
    "allocate_bindings",
    "allocate_managed_memory",
    "allocate_pinned_memory",
    "allocate_to_device",
    "cache",
    "compile_and_load_kernel",
    "compile_kernel",
    "create_binding",
    "create_context",
    "create_engine",
    "create_kernel_args",
    "create_stream",
    "cuda_call",
    "cuda_free",
    "cuda_graph_destroy",
    "cuda_graph_exec_destroy",
    "cuda_graph_instantiate",
    "cuda_graph_launch",
    "cuda_host_free",
    "cuda_malloc",
    "cuda_stream_begin_capture",
    "cuda_stream_end_capture",
    "destroy_context",
    "destroy_stream",
    "free_device_ptrs",
    "get_compute_capability",
    "get_device",
    "get_device_count",
    "get_device_name",
    "get_engine_names",
    "get_num_dla_cores",
    "get_sm_arch",
    "init_cuda",
    "launch_kernel",
    "load_kernel",
    "memcpy_device_to_device",
    "memcpy_device_to_device_async",
    "memcpy_device_to_host",
    "memcpy_device_to_host_async",
    "memcpy_host_to_device",
    "memcpy_host_to_device_async",
    "memcpy_host_to_device_offset",
    "memcpy_host_to_device_offset_async",
    "nvrtc_call",
    "set_device",
    "stream_synchronize",
]
