# Copyright (c) 2024-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
# mypy: disable-error-code="import-untyped"
from __future__ import annotations

import contextlib
import math
from abc import abstractmethod
from functools import cached_property
from typing import TYPE_CHECKING, Any, overload

import numpy as np
import nvtx

from trtutils._flags import FLAGS
from trtutils._log import LOG
from trtutils.core._bindings import create_binding
from trtutils.core._buffer import Buffer
from trtutils.core._kernels import Kernel, cached_args
from trtutils.core._memory import (
    memcpy_host_to_device_async,
    memcpy_host_to_device_staged_async,
)
from trtutils.core._stream import create_stream, destroy_stream, stream_synchronize
from trtutils.image.kernels import (
    IMAGENET_SST,
    IMAGENET_SST_F16,
    LETTERBOX_RESIZE,
    LINEAR_RESIZE,
    SST_FAST,
    SST_FAST_F16,
    TENT_RESIZE,
)

from ._base import DEFAULT_CROP_PCT, RESIZE_METHODS, ImagePreprocessor, crop_geometry
from ._cpu import resize_image

if TYPE_CHECKING:
    from collections.abc import Sequence

    from typing_extensions import Self

    from trtutils.compat._libs import cudart
    from trtutils.core._bindings import Binding

_COLOR_CHANNELS = 3
_IMAGE_DIMENSIONS = 3
_SST_KERNELS = {
    np.dtype(np.float32): (SST_FAST, IMAGENET_SST),
    np.dtype(np.float16): (SST_FAST_F16, IMAGENET_SST_F16),
}
# the sst kernels index by a fixed TILE_DIM of 32, so they ignore the threads setting
_SST_TILE_DIM = 32


class GPUImagePreprocessor(ImagePreprocessor):
    """GPU-based image preprocessor."""

    def __init__(
        self: Self,
        output_shape: tuple[int, int],
        output_range: tuple[float, float],
        dtype: np.dtype[Any],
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
        Create a GPUImagePreprocessor for image processing models.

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
            The number of threads per block for the resize kernels.
            Can be changed depending on GPU size. By default (32, 32, 1).
        tag : str, optional
            The tag to prefix to all logging statements made.
            By default None, no tag.
            If used within a model class, will be the model tag.
        crop_pct : float
            The fraction of the resized image kept by center_crop resizing.
            By default 0.875 (resize 256, crop 224). Ignored by other methods.
        antialias : bool
            Whether downscales filter with a tent as wide as the scale factor, per axis,
            as PIL's BILINEAR and torchvision's ``antialias=True`` do, on the GPU and in
            ``cpu_resize`` alike. Images that are not downscaled resize exactly as
            without it. By default False.
        pagelocked_mem : bool, optional
            Whether or not to allocate output memory as pagelocked.
            By default, pagelocked memory will be used.
        unified_mem : bool, optional
            Whether or not the system has unified memory.
            If True, use cudaHostAllocMapped to take advantage of unified memory.
            By default None, which means the default host allocation will be used.
        cpu_resize : bool, optional
            Whether to resize host images on the CPU, as :class:`CPUPreprocessor`
            does, uploading only the resized image. Device Buffers are always
            resized on the GPU. By default None, which resizes on the GPU.

        """
        super().__init__(
            output_shape=output_shape,
            output_range=output_range,
            dtype=dtype,
            resize=resize,
            mean=mean,
            std=std,
            tag=tag,
            crop_pct=crop_pct,
            antialias=antialias,
        )

        self._nvtx_tags.update(
            {
                "gpu_init": f"preproc::gpu_init [{self._tag}]",
                "gpu_warmup": f"preproc::gpu_warmup [{self._tag}]",
                "gpu_preprocess": f"preproc::gpu_preprocess [{self._tag}]",
                "direct_preproc": f"preproc::direct_preproc [{self._tag}]",
                "resize_images_to_batch": f"preproc::resize_images_to_batch [{self._tag}]",
                "create_resize_args": f"preproc::create_resize_args [{self._tag}]",
                "validate_input": f"preproc::validate_input [{self._tag}]",
                "reallocate_input": f"preproc::reallocate_input [{self._tag}]",
                "allocate_imagenet_buffers": f"preproc::allocate_imagenet_buffers [{self._tag}]",
                "resize_single": f"preproc::resize_single_image [{self._tag}]",
                "resize_homogeneous": f"preproc::resize_homogeneous_batch [{self._tag}]",
                "resize_heterogeneous": f"preproc::resize_heterogeneous_batch [{self._tag}]",
                "reallocate_batch_input": f"preproc::reallocate_batch_input [{self._tag}]",
                "pack_batch_buffer": f"preproc::pack_batch_buffer [{self._tag}]",
                "stream_sync": f"preproc::stream_sync [{self._tag}]",
                "copy_output": f"preproc::copy_output [{self._tag}]",
                "cpu_resize": f"preproc::cpu_resize [{self._tag}]",
            }
        )

        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["gpu_init"])

        # handle memory flags
        self._pagelocked_mem = pagelocked_mem if pagelocked_mem is not None else True
        self._unified_mem = unified_mem
        self._cpu_resize = bool(cpu_resize)

        # handle stream
        self._stream: cudart.cudaStream_t
        self._own_stream = False
        if stream is not None:
            self._stream = stream
        else:
            self._stream = create_stream()
            self._own_stream = True

        # allocate input, output binding
        # need input -> intermediate -> output
        # staging buffers start at 1080p and only grow: freeing pinned memory
        # synchronizes the device, so reallocating per shape change is costly
        self._input_binding = create_binding(
            np.zeros((1080, 1920, 3), dtype=np.uint8),
            pagelocked_mem=self._pagelocked_mem,
            unified_mem=self._unified_mem,
        )

        # block and thread info
        self._num_threads: tuple[int, int, int] = threads or (32, 32, 1)
        self._num_blocks: tuple[int, int, int] = (
            math.ceil(self._o_shape[0] / self._num_threads[0]),
            math.ceil(self._o_shape[1] / self._num_threads[1]),
            1,
        )

        # linear uses its own kernel, letterbox, pad and center_crop share one
        self._linear_kernel = Kernel(LINEAR_RESIZE[0], LINEAR_RESIZE[1])
        self._letterbox_kernel = Kernel(LETTERBOX_RESIZE[0], LETTERBOX_RESIZE[1])

        # if the imagenet mean/std are supplied, allocate the cuda buffers
        self._mean_buffer: Binding | None = None
        self._std_buffer: Binding | None = None
        if mean is not None and std is not None:
            self._allocate_imagenet_buffers()

        # Cache for _create_resize_args: avoid repacking kernel args for same resolution
        self._cached_resize_key: tuple[int, int, str, bool] | None = None
        self._cached_resize_result: (
            tuple[Kernel, tuple[float, float], tuple[float, float], tuple[int, ...]] | None
        ) = None

        # Homogeneous-batch staging buffer: one contiguous H2D for same-sized images.
        self._batch_input_binding = create_binding(
            np.zeros((1, 1080, 1920, 3), dtype=np.uint8),
            is_input=True,
            pagelocked_mem=self._pagelocked_mem,
            unified_mem=self._unified_mem,
        )

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # gpu_init

    @cached_property
    def _tent_kernel(self: Self) -> Kernel:
        # compiled on first use, so preprocessors that never antialias skip the NVRTC compile
        return Kernel(TENT_RESIZE[0], TENT_RESIZE[1])

    def __del__(self: Self) -> None:
        with contextlib.suppress(AttributeError):
            del self._mean_buffer
        with contextlib.suppress(AttributeError):
            del self._std_buffer
        with contextlib.suppress(AttributeError):
            del self._input_binding
        with contextlib.suppress(AttributeError):
            del self._batch_input_binding

    def warmup(self: Self) -> None:
        """
        Warmup the CUDA preprocessor.

        Allocates all CUDA memory and enables future passes
        to be significantly faster.
        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["gpu_warmup"])

        rand_data: np.ndarray = np.random.default_rng().integers(
            0,
            255,
            (*self._o_shape, 3),
            dtype=np.uint8,
        )
        self.preprocess([rand_data], resize=self._resize, no_copy=True)

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # gpu_warmup

    # __call__ overloads
    @overload
    def __call__(
        self: Self,
        images: np.ndarray | Buffer,
        resize: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @overload
    def __call__(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        resize: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    def __call__(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        resize: str | None = None,
        *,
        antialias: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]:
        """
        Preprocess images for the model.

        Parameters
        ----------
        images : np.ndarray | Buffer | Sequence[np.ndarray | Buffer]
            A single image (HWC format) or list of images to preprocess.
        resize : str, optional
            The method to resize the image with.
            Options are [letterbox, linear, center_crop, pad], will use method
            provided in constructor by default.
        antialias : bool, optional
            Whether to antialias downscales. By default None, which uses the value
            given in the constructor.
        no_copy : bool, optional
            If True, the outputs will not be copied out
            from the cuda allocated host memory. Instead,
            the host memory will be returned directly.
            This memory WILL BE OVERWRITTEN INPLACE
            by future preprocessing calls.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]
            The preprocessed batch tensor, list of ratios, and list of padding per image.

        """
        return self.preprocess(
            images, resize=resize, antialias=antialias, no_copy=no_copy, verbose=verbose
        )

    def _allocate_imagenet_buffers(self: Self) -> None:
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["allocate_imagenet_buffers"])

        # self._mean and self._std are set during the initialiation of ImagePreprocessor
        if self._mean is None or self._std is None:
            err_msg = "Imagenet buffers require mean/std to be set."
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()  # allocate_imagenet_buffers
            raise ValueError(err_msg)
        self._mean_buffer = create_binding(self._mean)
        memcpy_host_to_device_async(
            self._mean_buffer.allocation,
            self._mean,
            self._stream,
        )
        self._std_buffer = create_binding(self._std)
        memcpy_host_to_device_async(
            self._std_buffer.allocation,
            self._std,
            self._stream,
        )

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # allocate_imagenet_buffers

    def _reallocate_input(
        self: Self,
        image: np.ndarray,
        *,
        verbose: bool | None = None,
    ) -> None:
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["reallocate_input"])

        if verbose:
            LOG.debug(f"{self._tag}: Growing input binding to {image.shape}")

        self._input_binding = create_binding(
            image,
            is_input=True,
            pagelocked_mem=self._pagelocked_mem,
            unified_mem=self._unified_mem,
        )

        # Invalidate resize args cache: input binding allocation changed
        self._cached_resize_key = None
        self._cached_resize_result = None

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # reallocate_input

    def _validate_input(  # noqa: C901
        self: Self,
        image: np.ndarray | Buffer,
        resize: str | None = None,
        *,
        verbose: bool | None = None,
    ) -> str:
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["validate_input"])

        if verbose:
            LOG.debug(f"{self._tag}: validate_input")

        # valid the method
        resize = resize if resize is not None else self._resize
        if resize not in RESIZE_METHODS:
            err_msg = (
                f"{self._tag}: Unknown method for image resizing. Options are {list(RESIZE_METHODS)}"
            )
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()  # validate_input
            raise ValueError(err_msg)

        if image.ndim != _IMAGE_DIMENSIONS:
            err_msg = f"{self._tag}: Image must be (height, width, channels)"
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()  # validate_input
            raise ValueError(err_msg)

        img_shape = image.shape

        if verbose:
            LOG.debug(
                f"{self._tag}: Image shape: {img_shape}, Allocated: {self._input_binding.host_allocation.shape}",
            )

        if img_shape[2] != _COLOR_CHANNELS or image.dtype != np.uint8:
            err_msg = f"{self._tag}: Can only preprocess uint8 color images."
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()  # validate_input
            raise ValueError(err_msg)

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # validate_input

        return resize

    def _reallocate_batch_input(
        self: Self,
        batch_size: int,
        height: int,
        width: int,
    ) -> np.ndarray:
        """Grow the homogeneous batch staging buffer if needed; return a host view of the batch."""
        shape = (batch_size, height, width, _COLOR_CHANNELS)
        size = math.prod(shape)
        if size > self._batch_input_binding.host_allocation.size:
            self._batch_input_binding = create_binding(
                np.zeros(shape, dtype=np.uint8),
                is_input=True,
                pagelocked_mem=self._pagelocked_mem,
                unified_mem=self._unified_mem,
            )
        return self._batch_input_binding.host_allocation.reshape(-1)[:size].reshape(shape)

    @abstractmethod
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
        Preprocess images for the model with H2D copies and GPU kernels.

        This method performs the complete preprocessing pipeline:
        1. Host-to-device copy of input images
        2. Resize kernels (letterbox, linear, center_crop or pad)
        3. Normalization (SST) kernel

        Parameters
        ----------
        images : Sequence[np.ndarray | Buffer]
            The images to preprocess (HWC format, uint8).
        resize : str, optional
            The resize method. Options are ['letterbox', 'linear', 'center_crop', 'pad'].
            If None, uses the configured default.
        antialias : bool, optional
            Whether to antialias downscales. If None, uses the configured default.
        no_warn : bool, optional
            If True, suppress warnings about usage.
        verbose : bool, optional
            Enable verbose logging.

        Returns
        -------
        tuple[Buffer, list[tuple[float, float]], list[tuple[float, float]]]
            Device Buffer of the preprocessed batch, shaped (batch, 3, height, width)
            for exactly the given images, list of ratios (scale_x, scale_y),
            and list of padding (pad_x, pad_y) per image. The Buffer views
            the preprocessor's output memory and is overwritten by the next call.

        """

    @property
    @abstractmethod
    def output_binding(self: Self) -> Binding:
        """
        Get the output binding for the preprocessor.

        Subclasses must implement this to return their specific output binding.

        Returns
        -------
        Binding
            The output binding containing the preprocessed data.

        """

    # preprocess overloads
    @overload
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer,
        resize: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @overload
    def preprocess(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        resize: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    def preprocess(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        resize: str | None = None,
        *,
        antialias: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]:
        """
        Preprocess images for the model.

        Parameters
        ----------
        images : np.ndarray | Buffer | Sequence[np.ndarray | Buffer]
            A single image (HWC format) or list of images to preprocess.
        resize : str, optional
            The method to resize the image with.
            Options are [letterbox, linear, center_crop, pad], will use method
            provided in constructor by default.
        antialias : bool, optional
            Whether to antialias downscales. By default None, which uses the value
            given in the constructor.
        no_copy : bool, optional
            If True, the outputs will not be copied out
            from the cuda allocated host memory. Instead,
            the host memory will be returned directly.
            This memory WILL BE OVERWRITTEN INPLACE
            by future preprocessing calls.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]
            The preprocessed batch tensor, list of ratios, and list of padding per image.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["gpu_preprocess"])

        # Handle single-image input
        if isinstance(images, (np.ndarray, Buffer)):
            batch_images: Sequence[np.ndarray | Buffer] = [images]
        else:
            batch_images = images

        output, ratios_list, padding_list = self.direct_preproc(
            batch_images,
            resize=resize,
            antialias=antialias,
            no_warn=True,
            verbose=verbose,
        )

        # only the submitted images are copied back, even when the output
        # memory is allocated for a larger batch
        host_output = self.output_binding.fetch(output.shape, self._stream)

        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["stream_sync"])
        stream_synchronize(self._stream)
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # stream_sync

        if no_copy:
            result = (host_output.array, ratios_list, padding_list)
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()  # gpu_preprocess
            return result

        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["copy_output"])
        result = (host_output.array.copy(), ratios_list, padding_list)
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # copy_output
            nvtx.pop_range()  # gpu_preprocess
        return result

    def _create_resize_args(
        self: Self,
        height: int,
        width: int,
        method: str,
        input_ptr: int,
        output_ptr: int,
        *,
        antialias: bool = False,
        input_stride: int = 0,
        output_stride: int = 0,
        verbose: bool | None = None,
    ) -> tuple[Kernel, np.ndarray, tuple[float, float], tuple[float, float]]:
        """
        Create arguments for resize kernel.

        Parameters
        ----------
        height : int
            Input image height.
        width : int
            Input image width.
        method : str
            Resize method ('letterbox', 'linear', 'center_crop' or 'pad').
        input_ptr : int
            Device pointer to source image data.
        output_ptr : int
            Device pointer to destination image data.
        antialias : bool, optional
            Whether to resize a downscale with the tent kernel. By default False.
        input_stride : int, optional
            Bytes between batch elements in source buffer. 0 means single image.
        output_stride : int, optional
            Bytes between batch elements in destination buffer. 0 means single image.
        verbose : bool, optional
            Enable verbose logging.

        Returns
        -------
        tuple[Kernel, np.ndarray, tuple[float, float], tuple[float, float]]
            Resize kernel, kernel args, ratios, and padding.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["create_resize_args"])

        # Check cache: for constant-resolution input, geometry is identical every frame.
        cache_key = (height, width, method, antialias)
        if cache_key == self._cached_resize_key and self._cached_resize_result is not None:
            resize_kernel, ratios, padding, geometry_args = self._cached_resize_result
        else:
            if verbose:
                LOG.debug(f"{self._tag}: create_resize_args ({method})")
            resize_kernel, ratios, padding, region = self._resize_geometry(height, width, method)
            o_width, o_height = self._o_shape
            geometry_args: tuple[int, ...] = (width, height, o_width, o_height, *region)
            if antialias and (region[2] < width or region[3] < height):
                # a downscale: the tent kernel takes letterbox's arguments
                resize_kernel = self._tent_kernel
            elif resize_kernel is self._linear_kernel:
                geometry_args = geometry_args[:4]

            self._cached_resize_key = cache_key
            self._cached_resize_result = (resize_kernel, ratios, padding, geometry_args)

        # pointers and geometry repeat frame to frame, so the packed args are memoized
        resize_args = cached_args(
            resize_kernel, input_ptr, output_ptr, *geometry_args, input_stride, output_stride
        )

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # create_resize_args

        return resize_kernel, resize_args, ratios, padding

    def _resize_geometry(
        self: Self, height: int, width: int, method: str
    ) -> tuple[Kernel, tuple[float, float], tuple[float, float], tuple[int, int, int, int]]:
        """
        Get the bilinear kernel, ratios, padding and output region of a resize.

        The region is the (left, top, width, height) of the resized image on the output.
        """
        o_width, o_height = self._o_shape
        if method in ("letterbox", "pad"):
            scale = min(o_width / width, o_height / height)
            new_width = round(width * scale)
            new_height = round(height * scale)
            # pad puts the image at the top-left, letterbox centres it
            centred = method == "letterbox"
            pad_w = (o_width - new_width) / 2 if centred else 0.0
            pad_h = (o_height - new_height) / 2 if centred else 0.0
            region = (round(pad_w - 0.1), round(pad_h - 0.1), new_width, new_height)
            return self._letterbox_kernel, (scale, scale), (pad_w, pad_h), region
        if method == "center_crop":
            (resized_w, resized_h, left, top), ratios, padding = crop_geometry(
                width, height, self._o_shape, self._crop_pct
            )
            # a letterbox whose resized image overhangs the output on every side
            region = (-left, -top, resized_w, resized_h)
            return self._letterbox_kernel, ratios, padding, region
        ratios = (o_width / width, o_height / height)
        return self._linear_kernel, ratios, (0, 0), (0, 0, o_width, o_height)

    def _stage_image(self: Self, image: np.ndarray | Buffer, *, verbose: bool | None) -> int:
        """Get a device pointer to one image, staging host images in the input binding."""
        if isinstance(image, Buffer):
            return image.device_ptr
        if image.nbytes > self._input_binding.host_allocation.nbytes:
            self._reallocate_input(image, verbose=verbose)
        binding = self._input_binding
        if self._pagelocked_mem and self._unified_mem:
            # the kernel for the previous image may still read this mapped buffer
            stream_synchronize(self._stream)
            binding.host_allocation.reshape(-1)[: image.size] = image.reshape(-1)
        elif self._pagelocked_mem:
            # large images go through the pinned binding in chunks that overlap their DMA
            memcpy_host_to_device_staged_async(
                binding.allocation, image, binding.host_allocation, self._stream
            )
        else:
            memcpy_host_to_device_async(binding.allocation, image, self._stream)
        return binding.allocation

    def _resize_single_image_to_batch(
        self: Self,
        image: np.ndarray | Buffer,
        batch_buffer_ptr: int,
        resize_method: str,
        *,
        antialias: bool = False,
        verbose: bool | None = None,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Resize a single image directly into the batch destination."""
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["resize_single"])

        height, width = image.shape[:2]
        resize_kernel, resize_args, ratios, padding = self._create_resize_args(
            height,
            width,
            resize_method,
            self._stage_image(image, verbose=verbose),
            batch_buffer_ptr,
            antialias=antialias,
            verbose=verbose,
        )
        resize_kernel.call(
            self._num_blocks,
            self._num_threads,
            self._stream,
            resize_args,
        )

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # resize_single

        return ratios, padding

    def _resize_homogeneous_batch(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        batch_buffer_ptr: int,
        resize_method: str,
        *,
        antialias: bool = False,
        verbose: bool | None = None,
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Resize same-sized images with one H2D copy and one kernel launch."""
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["resize_homogeneous"])

        batch_size = len(images)
        height, width = images[0].shape[:2]

        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["reallocate_batch_input"])
        host_batch = self._reallocate_batch_input(batch_size, height, width)
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # reallocate_batch_input
            nvtx.push_range(self._nvtx_tags["pack_batch_buffer"])

        # earlier copies or kernels may still read the pinned or mapped buffer
        if self._pagelocked_mem:
            stream_synchronize(self._stream)
        nbytes = host_batch[0].nbytes
        for i, image in enumerate(images):
            slot = self._batch_input_binding.allocation + i * nbytes
            if not self._pagelocked_mem:
                # pageable: copy straight into the device slot, skipping a host pack
                memcpy_host_to_device_async(slot, np.ascontiguousarray(image), self._stream)
                continue
            np.copyto(host_batch[i], image)
            # pinned: start this image's DMA so the next host copy overlaps it;
            # mapped memory needs no copy, the pack is the transfer
            if not self._unified_mem:
                memcpy_host_to_device_async(slot, host_batch[i], self._stream)
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # pack_batch_buffer

        o_width, o_height = self._o_shape
        in_stride = height * width * _COLOR_CHANNELS
        out_stride = o_height * o_width * _COLOR_CHANNELS
        resize_kernel, resize_args, ratios, padding = self._create_resize_args(
            height,
            width,
            resize_method,
            self._batch_input_binding.allocation,
            batch_buffer_ptr,
            antialias=antialias,
            input_stride=in_stride,
            output_stride=out_stride,
            verbose=verbose,
        )
        resize_kernel.call(
            (self._num_blocks[0], self._num_blocks[1], batch_size),
            self._num_threads,
            self._stream,
            resize_args,
        )

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # resize_homogeneous

        return [ratios] * batch_size, [padding] * batch_size

    def _resize_heterogeneous_batch(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        batch_buffer_ptr: int,
        resize_method: str,
        *,
        antialias: bool = False,
        verbose: bool | None = None,
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Resize mixed-size images with direct writes to batch output."""
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["resize_heterogeneous"])

        ratios_list: list[tuple[float, float]] = []
        padding_list: list[tuple[float, float]] = []
        o_width, o_height = self._o_shape
        single_image_bytes = o_height * o_width * _COLOR_CHANNELS

        for i, image in enumerate(images):
            self._validate_input(image, resize_method, verbose=verbose)
            height, width = image.shape[:2]
            resize_kernel, resize_args, ratios, padding = self._create_resize_args(
                height,
                width,
                resize_method,
                self._stage_image(image, verbose=verbose),
                batch_buffer_ptr + (i * single_image_bytes),
                antialias=antialias,
                verbose=verbose,
            )
            resize_kernel.call(
                self._num_blocks,
                self._num_threads,
                self._stream,
                resize_args,
            )
            ratios_list.append(ratios)
            padding_list.append(padding)

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # resize_heterogeneous

        return ratios_list, padding_list

    def _resize_images_to_batch(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        batch_buffer_ptr: int,
        resize: str | None = None,
        *,
        antialias: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """
        Resize images and copy to batch buffer.

        Parameters
        ----------
        images : Sequence[np.ndarray | Buffer]
            Images to resize.
        batch_buffer_ptr : int
            GPU pointer to batch buffer to copy resized images to.
        resize : str, optional
            Resize method.
        antialias : bool, optional
            Whether to antialias downscales. By default None, the configured default.
        verbose : bool, optional
            Enable verbose logging.

        Returns
        -------
        tuple[list[tuple[float, float]], list[tuple[float, float]]]
            Lists of ratios and padding per image.

        """
        antialias = antialias if antialias is not None else self._antialias
        if self._cpu_resize:
            return self._cpu_resize_to_batch(
                images, batch_buffer_ptr, resize, antialias=antialias, verbose=verbose
            )
        return self._gpu_resize_to_batch(
            images, batch_buffer_ptr, resize, antialias=antialias, verbose=verbose
        )

    def _gpu_resize_to_batch(  # noqa: C901
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        batch_buffer_ptr: int,
        resize: str | None,
        *,
        antialias: bool,
        verbose: bool | None,
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Resize images on the GPU into the batch buffer."""
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["resize_images_to_batch"])

        if len(images) == 0:
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()  # resize_images_to_batch
            return [], []

        # the kernels read device and mapped buffers in place, other host buffers are staged
        images = [
            img.array if isinstance(img, Buffer) and not img.device_visible else img
            for img in images
        ]
        resize_method = self._validate_input(images[0], resize, verbose=verbose)
        if len(images) == 1:
            ratios, padding = self._resize_single_image_to_batch(
                images[0],
                batch_buffer_ptr,
                resize_method,
                antialias=antialias,
                verbose=verbose,
            )
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()  # resize_images_to_batch
            return [ratios], [padding]

        # device buffers are resized in place one at a time, not packed into the batch staging
        first_height, first_width = images[0].shape[:2]
        homogeneous = not any(isinstance(img, Buffer) for img in images)
        for image in images[1:]:
            if (
                image.ndim != _IMAGE_DIMENSIONS
                or image.shape[2] != _COLOR_CHANNELS
                or image.dtype != np.uint8
            ):
                err_msg = f"{self._tag}: Image must be uint8 (height, width, channels=3)"
                if FLAGS.NVTX_ENABLED:
                    nvtx.pop_range()  # resize_images_to_batch
                raise ValueError(err_msg)
            if image.shape[:2] != (first_height, first_width):
                homogeneous = False

        if homogeneous:
            ratios_list, padding_list = self._resize_homogeneous_batch(
                images,
                batch_buffer_ptr,
                resize_method,
                antialias=antialias,
            )
        else:
            ratios_list, padding_list = self._resize_heterogeneous_batch(
                images,
                batch_buffer_ptr,
                resize_method,
                antialias=antialias,
                verbose=verbose,
            )

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # resize_images_to_batch

        return ratios_list, padding_list

    def _cpu_resize_to_batch(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        batch_buffer_ptr: int,
        resize: str | None,
        *,
        antialias: bool,
        verbose: bool | None,
    ) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Resize host images on the CPU and upload them, and device Buffers on the GPU."""
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["cpu_resize"])
        try:
            o_width, o_height = self._o_shape
            image_bytes = o_height * o_width * _COLOR_CHANNELS
            staging = None
            if self._pagelocked_mem:
                staging = self._reallocate_batch_input(len(images), o_height, o_width)
                # the previous upload may still read the pinned staging
                stream_synchronize(self._stream)
            ratios_list: list[tuple[float, float]] = []
            padding_list: list[tuple[float, float]] = []
            for i, image in enumerate(images):
                method = self._validate_input(image, resize, verbose=verbose)
                slot = batch_buffer_ptr + i * image_bytes
                if isinstance(image, Buffer) and image.is_device:
                    ratios, padding = self._resize_single_image_to_batch(
                        image, slot, method, antialias=antialias, verbose=verbose
                    )
                else:
                    host = image.array if isinstance(image, Buffer) else image
                    resized, ratios, padding = resize_image(
                        host, self._o_shape, method, self._crop_pct, antialias=antialias
                    )
                    if staging is not None:
                        np.copyto(staging[i], resized)
                        resized = staging[i]
                    memcpy_host_to_device_async(slot, resized, self._stream)
                ratios_list.append(ratios)
                padding_list.append(padding)
        finally:
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()  # cpu_resize

        return ratios_list, padding_list


class CUDAPreprocessor(GPUImagePreprocessor):
    """CUDA-based preprocessor for image processing models."""

    def __init__(
        self: Self,
        output_shape: tuple[int, int],
        output_range: tuple[float, float],
        dtype: np.dtype[Any],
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
        normalize: bool = True,
        cpu_resize: bool | None = None,
    ) -> None:
        """
        Create a CUDAPreprocessor for image processing models.

        Parameters
        ----------
        output_shape : tuple[int, int]
            The shape of the image the model expects.
            In the form [width, height]
        output_range : tuple[float, float]
            The range of the image values the model expects.
            Examples: (0.0, 1.0), (0.0, 255.0)
        dtype : np.dtype
            The datatype of the normalized image, np.float32 or np.float16.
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
            The number of threads per block for the resize kernels.
            Can be changed depending on GPU size. By default (32, 32, 1).
        tag : str, optional
            The tag to prefix to all logging statements made.
            By default None, which tags 'CUDAPreprocessor'; a tag is
            prefixed to it. If used within a model class, will be the model tag.
        crop_pct : float
            The fraction of the resized image kept by center_crop resizing.
            By default 0.875 (resize 256, crop 224). Ignored by other methods.
        antialias : bool
            Whether downscales filter with a tent as wide as the scale factor, per axis,
            as PIL's BILINEAR and torchvision's ``antialias=True`` do, on the GPU and in
            ``cpu_resize`` alike. Images that are not downscaled resize exactly as
            without it. By default False.
        pagelocked_mem : bool, optional
            Whether or not to allocate output memory as pagelocked.
            By default, pagelocked memory will be used.
        unified_mem : bool, optional
            Whether or not the system has unified memory.
            If True, use cudaHostAllocMapped to take advantage of unified memory.
            By default None, which means the default host allocation will be used.
        normalize : bool, optional
            When False, return the letterboxed uint8 HWC image and skip scale,
            channel swap, and transpose. Default is True.
        cpu_resize : bool, optional
            Whether to resize host images on the CPU, as :class:`CPUPreprocessor`
            does, uploading only the resized image. Device Buffers are always
            resized on the GPU. By default None, which resizes on the GPU.

        Raises
        ------
        ValueError
            If normalize is True and dtype is not float32 or float16

        """
        tag = "CUDAPreprocessor" if tag is None else f"{tag}.CUDAPreprocessor"
        dtype = np.dtype(dtype)
        if normalize and dtype not in _SST_KERNELS:
            err_msg = f"{tag}: dtype must be float32 or float16 to normalize, got {dtype}"
            raise ValueError(err_msg)
        self._normalize = normalize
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
                "cuda_direct_preproc": f"preproc::cuda_direct_preproc [{self._tag}]",
                "reallocate_batch_buffers": f"preproc::reallocate_batch_buffers [{self._tag}]",
                "create_sst_args": f"preproc::create_sst_args [{self._tag}]",
            }
        )

        # SST input binding: (N, H', W', 3) uint8 - starts at batch_size=1
        dummy_sstinput: np.ndarray = np.zeros(
            (1, self._o_shape[1], self._o_shape[0], 3),
            dtype=np.uint8,
        )
        self._sst_input_binding = create_binding(
            dummy_sstinput,
            is_input=True,
            pagelocked_mem=self._pagelocked_mem,
            unified_mem=self._unified_mem,
        )

        # SST output binding: (N, 3, H', W') float - starts at batch_size=1
        dummy_output: np.ndarray = np.zeros(
            (1, 3, self._o_shape[1], self._o_shape[0]),
            dtype=self._o_dtype,
        )
        self._output_binding = create_binding(
            dummy_output,
            pagelocked_mem=self._pagelocked_mem,
            unified_mem=self._unified_mem,
        )

        # choose sst kernel based on whether imagenet mean/std are provided
        self._use_imagenet: bool = self._mean is not None and self._std is not None
        # normalize=False only resizes, so skip the NVRTC compile
        if self._normalize:
            fast, imagenet = _SST_KERNELS[self._o_dtype]
            sst = imagenet if self._use_imagenet else fast
            self._sst_kernel = Kernel(sst[0], sst[1])

    def __del__(self: Self) -> None:
        # destroy an owned stream once: a stale handle crashes or frees a stream
        # that reused it
        with contextlib.suppress(AttributeError, RuntimeError):
            if self._own_stream:
                self._own_stream = False
                destroy_stream(self._stream)
        with contextlib.suppress(AttributeError):
            del self._input_binding
        with contextlib.suppress(AttributeError):
            del self._output_binding
        with contextlib.suppress(AttributeError):
            del self._sst_input_binding

    @property
    def output_binding(self: Self) -> Binding:
        """Get the output binding for the CUDA preprocessor."""
        # normalize=False leaves the letterboxed uint8 image in the SST input
        if not self._normalize:
            return self._sst_input_binding
        return self._output_binding

    def _reallocate_batch_buffers(self: Self, batch_size: int) -> None:
        """Grow the SST buffers when a batch exceeds their capacity; smaller batches use a prefix."""
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["reallocate_batch_buffers"])

        # keeping the allocation for smaller batches keeps the output address
        # stable, so the engine's CUDA graph for each batch size stays valid
        if batch_size <= self._output_binding.max_shape[0]:
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()  # reallocate_batch_buffers
            return

        # Reallocate SST input buffer: (N, H', W', 3) uint8
        dummy_sst_input = np.zeros(
            (batch_size, self._o_shape[1], self._o_shape[0], 3),
            dtype=np.uint8,
        )
        self._sst_input_binding = create_binding(
            dummy_sst_input,
            is_input=True,
            pagelocked_mem=self._pagelocked_mem,
            unified_mem=self._unified_mem,
        )

        # Reallocate output buffer: (N, 3, H', W') float
        dummy_output = np.zeros(
            (batch_size, 3, self._o_shape[1], self._o_shape[0]),
            dtype=self._o_dtype,
        )
        self._output_binding = create_binding(
            dummy_output,
            pagelocked_mem=self._pagelocked_mem,
            unified_mem=self._unified_mem,
        )

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # reallocate_batch_buffers

    def _create_sst_args(
        self: Self,
        batch_size: int,
        *,
        verbose: bool | None = None,
    ) -> np.ndarray:
        """
        Create arguments for SST kernel with batch support.

        Returns
        -------
        np.ndarray
            Packed kernel argument array.

        Raises
        ------
        RuntimeError
            If the imagenet buffers are not allocated.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["create_sst_args"])

        if verbose:
            LOG.debug(f"{self._tag}: Making sst args (batch_size={batch_size})")

        o_width, o_height = self._o_shape

        if self._use_imagenet:
            if self._mean_buffer is None or self._std_buffer is None:
                err_msg = "Imagenet buffers not allocated for SST kernel."
                if FLAGS.NVTX_ENABLED:
                    nvtx.pop_range()  # create_sst_args
                raise RuntimeError(err_msg)
            # Signature: input, output, mean, std, height, width, batch_size
            sst_args = cached_args(
                self._sst_kernel,
                self._sst_input_binding.allocation,
                self._output_binding.allocation,
                self._mean_buffer.allocation,
                self._std_buffer.allocation,
                o_height,
                o_width,
                batch_size,
            )
        else:
            # Signature: input, output, scale, offset, height, width, batch_size
            sst_args = cached_args(
                self._sst_kernel,
                self._sst_input_binding.allocation,
                self._output_binding.allocation,
                self._scale,
                self._offset,
                o_height,
                o_width,
                batch_size,
            )

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # create_sst_args

        return sst_args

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

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["cuda_direct_preproc"])

        if verbose:
            LOG.debug(f"{self._tag}: direct_preproc")

        if not no_warn:
            LOG.warning(
                "Calling direct_preproc is potentially dangerous. Outputs can be overwritten inplace!",
            )

        batch_size = len(images)

        self._reallocate_batch_buffers(batch_size)

        # Resize images and copy to batch buffer
        ratios_list, padding_list = self._resize_images_to_batch(
            images,
            self._sst_input_binding.allocation,
            resize=resize,
            antialias=antialias,
            verbose=verbose,
        )
        if not self._normalize:
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()  # cuda_direct_preproc
            return self._sst_input_binding.device[:batch_size], ratios_list, padding_list

        # Create SST args for batched processing
        sst_args = self._create_sst_args(batch_size, verbose=verbose)

        # Run batched SST kernel with batch_size in Z dimension
        batch_num_blocks = (
            math.ceil(self._o_shape[0] / _SST_TILE_DIM),
            math.ceil(self._o_shape[1] / _SST_TILE_DIM),
            batch_size,
        )

        self._sst_kernel.call(
            batch_num_blocks,
            (_SST_TILE_DIM, _SST_TILE_DIM, 1),
            self._stream,
            sst_args,
        )

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # cuda_direct_preproc

        return self._output_binding.device[:batch_size], ratios_list, padding_list
