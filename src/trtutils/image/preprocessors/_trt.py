# Copyright (c) 2024-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
# mypy: disable-error-code="import-untyped"
from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import numpy as np
import nvtx

from trtutils._engine import TRTEngine
from trtutils._flags import FLAGS
from trtutils._log import LOG
from trtutils.compat._libs import trt
from trtutils.core._bindings import create_binding
from trtutils.core._memory import memcpy_host_to_device_async
from trtutils.core._stream import destroy_stream, stream_synchronize
from trtutils.image.onnx_models import build_image_preproc, build_image_preproc_imagenet

from ._base import DEFAULT_CROP_PCT
from ._cuda import GPUImagePreprocessor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from typing_extensions import Self

    from trtutils.compat._libs import cudart
    from trtutils.core._bindings import Binding
    from trtutils.core._buffer import Buffer


class TRTPreprocessor(GPUImagePreprocessor):
    """TRT-based preprocessor for image processing models."""

    def __init__(
        self: Self,
        output_shape: tuple[int, int],
        output_range: tuple[float, float],
        dtype: np.dtype[Any],
        batch_size: int = 1,
        resize: str = "letterbox",
        mean: tuple[float, float, float] | None = None,
        std: tuple[float, float, float] | None = None,
        stream: cudart.cudaStream_t | None = None,
        threads: tuple[int, int, int] | None = None,
        tag: str | None = None,
        *,
        crop_pct: float = DEFAULT_CROP_PCT,
        antialias: bool = False,
        pagelocked_mem: bool | None = None,
        unified_mem: bool | None = None,
        cpu_resize: bool | None = None,
    ) -> None:
        """
        Create a TRTPreprocessor for image processing models.

        Parameters
        ----------
        output_shape : tuple[int, int]
            The shape of the image the model expects.
            In the form [width, height]
        output_range : tuple[float, float]
            The range of the image values the model expects.
            Examples: (0.0, 1.0), (0.0, 255.0)
        dtype : np.dtype
            The datatype of the image.
            Examples: np.float32, np.float16, np.uint8
        batch_size : int
            The batch size for the preprocessing engine.
            Default is 1.
        resize : str, optional
            The default resize method to use.
            By default, letterbox resizing will be used.
            Options are: ['letterbox', 'linear', 'center_crop', 'pad']
        mean : tuple[float, float, float], optional
            The mean to subtract from the image.
            By default, None, which will not subtract any mean.
        std : tuple[float, float, float], optional
            The standard deviation to divide the image by.
            By default, None, which will not divide by any standard deviation.
        stream : cudart.cudaStream_t, optional
            The CUDA stream to use for preprocessing execution.
            If not provided, the preprocessor will use its own stream.
        threads : tuple[int, int, int], optional
            The number of threads to use per-block of computation.
            Can be changed depending on GPU size.
        tag : str, optional
            The tag to prefix to all logging statements made.
            By default None, which tags 'TRTPreprocessor'; a tag is
            prefixed to it. If used within a model class, will be the model tag.
        crop_pct : float
            The fraction of the resized image kept by center_crop resizing.
            By default 0.875 (resize 256, crop 224). Ignored by other methods.
        antialias : bool
            Whether downscales filter with a tent as wide as the scale factor, per axis,
            as PIL's BILINEAR and torchvision's ``antialias=True`` do. The resize runs on
            the GPU (or the CPU with ``cpu_resize``) before the engine. Images that are
            not downscaled resize exactly as without it. By default False.
        pagelocked_mem : bool, optional
            Whether or not to allocate output memory as pagelocked.
            By default, pagelocked memory will be used.
        unified_mem : bool, optional
            Whether or not the system has unified memory.
            If True, use cudaHostAllocMapped to take advantage of unified memory.
            By default None, which means the default host allocation will be used.
        cpu_resize : bool, optional
            Whether to resize host images on the CPU, as :class:`CPUPreprocessor`
            does, uploading only the resized image to the engine. Device Buffers are
            always resized on the GPU. By default None, which resizes on the GPU.

        Raises
        ------
        RuntimeError
            If imagenet buffers are required but not allocated.

        """
        tag = "TRTPreprocessor" if tag is None else f"{tag}.TRTPreprocessor"
        super().__init__(
            output_shape,
            output_range,
            dtype,
            resize,
            mean,
            std,
            stream,
            threads,
            tag,
            crop_pct=crop_pct,
            antialias=antialias,
            pagelocked_mem=pagelocked_mem,
            unified_mem=unified_mem,
            cpu_resize=cpu_resize,
        )

        self._nvtx_tags.update(
            {
                "trt_direct_preproc": f"preproc::trt_direct_preproc [{self._tag}]",
            }
        )

        self._batch_size = batch_size

        # Batch intermediate buffer for TRT engine input
        dummy_intermediate: np.ndarray = np.zeros(
            (self._batch_size, self._o_shape[1], self._o_shape[0], 3),
            dtype=np.uint8,
        )
        self._intermediate_binding = create_binding(
            dummy_intermediate,
            pagelocked_mem=self._pagelocked_mem,
            unified_mem=self._unified_mem,
        )

        # determine preprocessing mode, imagenet or yolo
        self._use_imagenet: bool = self._mean_buffer is not None and self._std_buffer is not None
        # if not imagenet, allocate the scale/offset CUDA locations
        if not self._use_imagenet:
            scale_arr: np.ndarray = np.array((self._scale,), dtype=np.float32)
            self._scale_binding = create_binding(scale_arr)
            memcpy_host_to_device_async(
                self._scale_binding.allocation,
                scale_arr,
                self._stream,
            )
            offset_arr: np.ndarray = np.array((self._offset,), dtype=np.float32)
            self._offset_binding = create_binding(offset_arr)
            memcpy_host_to_device_async(
                self._offset_binding.allocation,
                offset_arr,
                self._stream,
            )
            stream_synchronize(self._stream)

        # assign the built engine path based on preprocessing mode
        if self._use_imagenet:
            self._engine_path = build_image_preproc_imagenet(
                self._o_shape, self._o_dtype, self._batch_size, trt.__version__
            )
        else:
            self._engine_path = build_image_preproc(
                self._o_shape, self._o_dtype, self._batch_size, trt.__version__
            )

        # create the engine
        self._engine = TRTEngine(
            self._engine_path,
            stream=self._stream,
            warmup_iterations=1,
            warmup=True,
            pagelocked_mem=self._pagelocked_mem,
            unified_mem=self._unified_mem,
        )

        self._engine_output_binding = self._engine.output_bindings[0]

        # the engine inputs never change: the batch of resized images, then
        # either scale/offset or imagenet mean/std, all resident on the device
        self._engine_inputs: list[Buffer] = [self._intermediate_binding.device]
        if not self._use_imagenet:
            self._engine_inputs.extend([self._scale_binding.device, self._offset_binding.device])
        else:
            if self._mean_buffer is None or self._std_buffer is None:
                err_msg = "Imagenet buffers not allocated for TRT preprocessor."
                raise RuntimeError(err_msg)
            self._engine_inputs.extend([self._mean_buffer.device, self._std_buffer.device])

    def __del__(self: Self) -> None:
        # destroy an owned stream once: a stale handle crashes or frees a stream
        # that reused it
        with contextlib.suppress(AttributeError, RuntimeError):
            if self._own_stream:
                self._own_stream = False
                destroy_stream(self._stream)
        with contextlib.suppress(AttributeError):
            del self._intermediate_binding
        with contextlib.suppress(AttributeError):
            del self._engine

    @property
    def output_binding(self: Self) -> Binding:
        """Get the output binding for the TRT preprocessor."""
        return self._engine_output_binding

    def direct_preproc(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        resize: str | None = None,
        *,
        antialias: bool | None = None,
        no_warn: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[Buffer, list[tuple[float, float]], list[tuple[float, float]]]:
        """
        Preprocess images for the model.

        Parameters
        ----------
        images : Sequence[np.ndarray | Buffer]
            The images to preprocess.
        resize : str, optional
            The method to resize the image with, options are
            [letterbox, linear, center_crop, pad]. By default None, which uses the
            method given in the constructor.
        antialias : bool, optional
            Whether to antialias downscales. By default None, which uses the value
            given in the constructor.
        no_warn : bool, optional
            If True, do not warn about usage.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        tuple[Buffer, list[tuple[float, float]], list[tuple[float, float]]]
            The device Buffer of preprocessed data, list of ratios, and list of padding per image.

        Raises
        ------
        ValueError
            If batch size exceeds the configured batch size for the TRT engine.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["trt_direct_preproc"])

        if verbose:
            LOG.debug(f"{self._tag}: direct_preproc")

        if not no_warn:
            LOG.warning(
                "Calling direct_preproc is potentially dangerous. Outputs can be overwritten inplace!",
            )

        batch_size = len(images)

        # Check batch size doesn't exceed configured engine batch size
        if batch_size > self._batch_size:
            err_msg = f"{self._tag}: Batch size {batch_size} exceeds configured batch size {self._batch_size}"
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()  # trt_direct_preproc
            raise ValueError(err_msg)

        # Resize images and copy to batch buffer
        ratios_list, padding_list = self._resize_images_to_batch(
            images,
            self._intermediate_binding.allocation,
            resize=resize,
            antialias=antialias,
            verbose=verbose,
        )

        # run the engine on only the images given
        intermediate, *params = self._engine_inputs
        outputs = self._engine.raw_exec([intermediate[:batch_size], *params])

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # trt_direct_preproc

        return outputs[0], ratios_list, padding_list
