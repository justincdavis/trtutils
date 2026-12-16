# Copyright (c) 2024-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
from __future__ import annotations

import concurrent.futures
import contextlib
import os
import weakref
from abc import ABC, abstractmethod
from functools import partial
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread
from typing import TYPE_CHECKING

import cv2
import numpy as np

from trtutils._log import LOG
from trtutils.image.preprocessors._cpu import letterbox

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from typing_extensions import Self


class AbstractBatcher(ABC):
    """
    Abstract base class for data batching classes.

    A batcher feeds INT8 calibration. ``get_next_batch`` returns one batch per
    call: a numpy array for a single-input network, or for a network with
    several inputs, a list or tuple of arrays in network input order or a dict
    of arrays keyed by input name. Each array has the shape of its input.
    Batches are cast to the dtype TensorRT reads each input as.
    """

    @abstractmethod
    def __init__(self: Self) -> None:
        """Initialize the batcher."""

    @property
    @abstractmethod
    def num_batches(self: Self) -> int:
        """Get the number of batches."""

    @property
    @abstractmethod
    def batch_size(self: Self) -> int:
        """Get the batch size, the leading dimension of the (first) input's array."""

    @abstractmethod
    def get_next_batch(
        self: Self,
    ) -> np.ndarray | Sequence[np.ndarray] | Mapping[str, np.ndarray] | None:
        """
        Get the next batch of data.

        Returns
        -------
        np.ndarray | Sequence[np.ndarray] | Mapping[str, np.ndarray] | None
            One array for a single-input network, a list or tuple of arrays in
            network input order, or a dict of arrays keyed by input name.
            None when there are no more batches.

        """

    def save_calibration_data(
        self: Self,
        output_path: Path | str,
        *,
        verbose: bool | None = None,
    ) -> Path:
        """
        Drain all batches and save concatenated calibration data to a .npy file.

        Only single-input batches (numpy arrays) can be saved.

        Parameters
        ----------
        output_path : Path, str
            The path to save the calibration data to.
        verbose : bool, optional
            Whether to print verbose output, by default None.

        Returns
        -------
        Path
            The resolved path to the saved calibration data.

        Raises
        ------
        ValueError
            If no batches could be retrieved from the batcher.
        TypeError
            If the batcher returns multi-input batches (a list, tuple or dict).

        """
        batches: list[np.ndarray] = []
        batch_idx = 0

        while True:
            batch = self.get_next_batch()
            if batch is None:
                break
            if not isinstance(batch, np.ndarray):
                err_msg = (
                    "save_calibration_data saves single-input batches (numpy arrays), got a"
                    f" {type(batch).__name__} batch."
                )
                raise TypeError(err_msg)
            batches.append(batch)
            batch_idx += 1
            if verbose:
                LOG.debug(f"Collected calibration batch {batch_idx}")

        if len(batches) == 0:
            err_msg = "No batches could be retrieved from the batcher."
            raise ValueError(err_msg)

        calibration_data = np.concatenate(batches, axis=0)

        if verbose:
            LOG.debug(
                f"Calibration data shape: {calibration_data.shape}, dtype: {calibration_data.dtype}"
            )

        output = Path(output_path).resolve()
        np.save(output, calibration_data)

        LOG.info(f"Saved calibration data to {output}")

        return output


def _load_image(
    image_path: Path,
    *,
    resize_method: str,
    width: int,
    height: int,
    input_scale: tuple[float, float],
    order: str,
    dtype: np.dtype | type[np.generic],
    mean: tuple[float, float, float] | None = None,
    std: tuple[float, float, float] | None = None,
    bgr: bool = False,
) -> np.ndarray:
    img = cv2.imread(str(image_path.resolve()))
    if img is None:
        err_msg = f"Failed to load image from {image_path}"
        raise FileNotFoundError(err_msg)
    # the image models feed RGB, so calibration must too
    if not bgr:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # resize and rescale the image
    if resize_method == "letterbox":
        resized_img, _, _ = letterbox(img, (width, height))
    else:
        resized_img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
    if mean is not None and std is not None:
        # as the cpu preprocessor: mean/std replace input_scale
        rescaled_img = (resized_img.astype(float) / 255.0 - np.array(mean)) / np.array(std)
    else:
        low, high = input_scale
        rescaled_img = resized_img.astype(float) / 255.0 * (high - low) + low

    # run the transpose operations and make contiguous
    new_img: np.ndarray = rescaled_img[np.newaxis, :]
    if order == "NCHW":
        new_img = np.transpose(new_img, (0, 3, 1, 2))
    new_img = new_img.astype(dtype)
    return np.ascontiguousarray(new_img)


class ImageBatcher(AbstractBatcher):
    """Creates image batches for calibrating TensorRT engines."""

    def __init__(  # noqa: C901, PLR0912, PLR0915
        self: Self,
        image_dir: Path | str,
        shape: tuple[int, int, int],
        dtype: np.dtype | type[np.generic],
        batch_size: int = 8,
        order: str = "NCHW",
        max_images: int | None = None,
        resize_method: str = "letterbox",
        input_scale: tuple[float, float] = (0.0, 1.0),
        mean: tuple[float, float, float] | None = None,
        std: tuple[float, float, float] | None = None,
        *,
        bgr: bool = False,
        verbose: bool | None = None,
    ) -> None:
        """
        Create batches of images for TensorRT calibration.

        Images are preprocessed as the image models preprocess them at inference:
        converted to RGB, resized, then scaled to ``input_scale`` (or normalized
        with ``mean`` and ``std``). Use the same values as the model.

        Parameters
        ----------
        image_dir : Path, str
            The directory containing the images to calibrate the model with.
        shape : tuple[int, int, int]
            The expected input shape of the network in format HWC
            (height, width, channels)
        dtype : np.dtype
            The expected datatype input of the network
        batch_size : int, optional
            The batch size to group images in.
            Default is 8
        order : str, optional
            The ordering of data elements expected by the network.
            Options are: ['NCHW', 'NHWC'], default is 'NCHW'
        max_images : int, optional
            Optionally, specify the maximum number of images to calibrate with.
            Must be greater than 1. A trailing group of fewer than batch_size
            images is dropped. Only .jpg, .jpeg and .png files directly in
            image_dir are used, in sorted order.
        resize_method : str, optional
            The method by which to resize the images
            Options are: ['letterbox', 'linear'], default is 'letterbox'
        input_scale : tuple[float, float], optional
            The range with which the image should have values in
            Examples are: (0.0, 255.0), (0.0, 1.0), (-1.0, 1.0)
            The default is (0.0, 1.0)
        mean : tuple[float, float, float], optional
            The per-channel (RGB) mean to subtract from the image scaled to [0, 1].
            Given with ``std``, it replaces ``input_scale``, as in the image models.
            Default is None.
        std : tuple[float, float, float], optional
            The per-channel (RGB) standard deviation to divide by, with ``mean``.
            Default is None.
        bgr : bool, optional
            Keep OpenCV's BGR channel order instead of converting to RGB, for engines
            that swap the channels themselves, such as ``Model.build(embed_sst=True)``.
            Default is False.
        verbose : bool, optional
            Whether to print verbose output, by default None

        Raises
        ------
        FileNotFoundError
            If the input_dir cannot be found
        NotADirectoryError
            If the input_dir is a file
        ValueError
            If the max_images is set to 1 or less
        ValueError
            If no images could be found in the input_dir
        ValueError
            If no valid batches could be formed (fewer images than batch_size)
        ValueError
            If resize_method or order is not one of the valid options, or the low
            value of input_scale is not less than the high value
        ValueError
            If only one of mean and std is given

        """
        self._verbose = verbose
        if (mean is None) != (std is None):
            err_msg = "mean and std must be given together"
            raise ValueError(err_msg)

        # verify resize method and input scale
        valid_resize_methods = ["letterbox", "linear"]
        if resize_method not in valid_resize_methods:
            err_msg = f"Invalid resize method found, options are: {valid_resize_methods}"
            raise ValueError(err_msg)
        if input_scale[0] >= input_scale[1]:
            err_msg = "Low value of input_scale must be less than the high value."
            raise ValueError(err_msg)
        self._resize_method = resize_method
        self._input_scale = input_scale

        # handle the shape and dtype
        self._dtype = dtype
        self._batch = batch_size
        self._height = shape[0]
        self._width = shape[1]
        self._channel = shape[2]

        # assign order
        valid_orders: list[str] = ["NCHW", "NHWC"]
        if order not in valid_orders:
            err_msg = f"Invalid order found, {order}, options are: {valid_orders}"
            raise ValueError(err_msg)
        self._order = order
        self._data_shape: tuple[int, int, int, int] = (
            self._batch,
            self._channel,
            self._height,
            self._width,
        )
        if order == "NHWC":
            self._data_shape = (self._batch, self._height, self._width, self._channel)

        # verify image directory
        image_dir_path: Path = Path(image_dir)
        if not image_dir_path.exists():
            err_msg = f"Could not find image directory: {image_dir}"
            raise FileNotFoundError(err_msg)
        if image_dir_path.is_file():
            err_msg = f"Image directory: {image_dir} is a file."
            raise NotADirectoryError(err_msg)

        # get the paths of all images
        image_exts: list[str] = [".jpg", ".jpeg", ".png"]
        self._images: list[Path] = []
        for extension in image_exts:
            for file in image_dir_path.glob(f"*{extension}"):
                self._images.append(file)

        # ensure we found some images
        if len(self._images) == 0:
            err_msg = f"Could not find any images in directory: {image_dir}"
            raise ValueError(err_msg)

        # make the list deterministic
        self._images.sort()

        # trim to max_images
        if max_images is not None:
            if not max_images > 1:
                err_msg = f"max_images must be greated than 1, found: {max_images}"
                raise ValueError(err_msg)

            self._images = self._images[0:max_images]

        # generate batches list
        self._batches: list[list[Path]] = []
        for i in range(0, len(self._images), self._batch):
            with contextlib.suppress(IndexError):
                batch: list[Path] = [self._images[i + j] for j in range(self._batch)]
                self._batches.append(batch)

        if len(self._batches) == 0:
            err_msg = "Could not form any valid batches."
            raise ValueError(err_msg)

        LOG.debug(f"ImageBatcher found images: {len(self._images)}")
        LOG.debug(f"ImageBatcher formed batches: {len(self._batches)}")

        # tracking indices for iteration
        self._current_batch: int = 0

        # threading setup to speedup loading
        cpu_cores = os.cpu_count()
        if cpu_cores is None:
            cpu_cores = 1
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, min(self._batch, cpu_cores - 1)),
        )
        self._event: Event = Event()
        self._queue: Queue[np.ndarray] = Queue(maxsize=3)
        # one-slot box the worker reports a failure through
        self._error: list[Exception] = []
        load = partial(
            _load_image,
            resize_method=self._resize_method,
            width=self._width,
            height=self._height,
            input_scale=self._input_scale,
            order=self._order,
            dtype=self._dtype,
            mean=mean,
            std=std,
            bgr=bgr,
        )
        # the worker must not hold self, or an unclosed batcher is never collected
        self._thread: Thread = Thread(
            target=self._run,
            args=(
                self._pool,
                self._batches,
                load,
                self._data_shape,
                self._dtype,
                self._queue,
                self._event,
                self._error,
            ),
            kwargs={"verbose": self._verbose},
            daemon=True,
        )
        # finalize also runs at exit, and holds only what stopping needs
        self._finalizer = weakref.finalize(self, self._stop, self._event, self._thread)

        self._thread.start()

    @property
    def num_batches(self: Self) -> int:
        """Get the number of batches."""
        return len(self._batches)

    @property
    def batch_size(self: Self) -> int:
        """Get the batch size."""
        return self._batch

    @staticmethod
    def _stop(event: Event, thread: Thread) -> None:
        event.set()
        thread.join()

    def _close(self: Self) -> None:
        self._finalizer()

    @staticmethod
    def _run(
        pool: concurrent.futures.ThreadPoolExecutor,
        batches: list[list[Path]],
        load: Callable[[Path], np.ndarray],
        data_shape: tuple[int, int, int, int],
        dtype: np.dtype | type[np.generic],
        queue: Queue[np.ndarray],
        event: Event,
        error: list[Exception],
        *,
        verbose: bool | None,
    ) -> None:
        try:
            for idx, image_paths in enumerate(batches):
                if event.is_set():
                    return

                LOG.debug(f"ImageBatcher getting batch: {idx}")

                data = np.zeros(data_shape, dtype=dtype)
                for i, img in enumerate(pool.map(load, image_paths)):
                    data[i] = img

                # keep trying to put images into the queue
                while not event.is_set():
                    try:
                        queue.put(data, timeout=0.1)
                    except Full:
                        continue
                    if verbose:
                        LOG.debug(f"ImageBatcher put batch: {idx} / {len(batches)}")
                    break
        except Exception as e:  # noqa: BLE001
            # surface worker failures to get_next_batch
            error.append(e)

    def get_next_batch(self: Self) -> np.ndarray | None:
        """
        Get a batch of images which have been preprocessed.

        Returns
        -------
        np.ndarray | None
            The batch of images if one exists

        """
        if self._current_batch == len(self._batches):
            return None

        while not self._event.is_set():
            if self._error and self._queue.empty():
                raise self._error[0]
            with contextlib.suppress(Empty):
                batch = self._queue.get(timeout=0.1)
                self._current_batch += 1

                if self._verbose:
                    LOG.debug(
                        f"ImageBatcher get batch: {self._current_batch} / {len(self._batches)}"
                    )

                return batch

        return None


class SyntheticBatcher(AbstractBatcher):
    """Creates synthetic data batches for calibrating TensorRT engines."""

    def __init__(
        self: Self,
        shape: tuple[int, int, int],
        dtype: np.dtype | type[np.generic],
        batch_size: int = 8,
        num_batches: int = 10,
        data_range: tuple[float, float] = (0.0, 1.0),
        order: str = "NCHW",
        *,
        verbose: bool | None = None,
    ) -> None:
        """
        Create batches of synthetic data for TensorRT calibration.

        Parameters
        ----------
        shape : tuple[int, int, int]
            The expected input shape of the network in format HWC
            (height, width, channels)
        dtype : np.dtype
            The expected datatype input of the network
        batch_size : int, optional
            The batch size to group data in.
            Default is 8
        num_batches : int, optional
            The number of batches to generate.
            Default is 10
        data_range : tuple[float, float], optional
            The range for random data generation in float32.
            Examples are: (0.0, 1.0), (0.0, 255.0), (-1.0, 1.0)
            The default is (0.0, 1.0)
        order : str, optional
            The ordering of data elements expected by the network.
            Options are: ['NCHW', 'NHWC'], default is 'NCHW'
        verbose : bool, optional
            Whether to print verbose output, by default None

        Raises
        ------
        ValueError
            If num_batches is less than one
        ValueError
            If order is not one of the valid options

        Notes
        -----
        Each batch is new uniform random data, cast to ``dtype`` from float32.

        """
        self._verbose = verbose

        # handle the shape and dtype
        self._dtype = dtype
        self._batch = batch_size
        self._height = shape[0]
        self._width = shape[1]
        self._channel = shape[2]
        self._data_range = data_range

        # assign order
        valid_orders: list[str] = ["NCHW", "NHWC"]
        if order not in valid_orders:
            err_msg = f"Invalid order found, {order}, options are: {valid_orders}"
            raise ValueError(err_msg)
        self._order = order
        self._data_shape: tuple[int, int, int, int] = (
            self._batch,
            self._channel,
            self._height,
            self._width,
        )
        if order == "NHWC":
            self._data_shape = (self._batch, self._height, self._width, self._channel)

        # validate num_batches
        if num_batches < 1:
            err_msg = f"num_batches must be at least 1, found: {num_batches}"
            raise ValueError(err_msg)
        self._num_batches = num_batches

        # tracking indices for iteration
        self._current_batch: int = 0

        if self._verbose:
            LOG.debug(
                f"SyntheticBatcher will generate {num_batches} batches of shape {self._data_shape}"
            )

    @property
    def num_batches(self: Self) -> int:
        """Get the number of batches."""
        return self._num_batches

    @property
    def batch_size(self: Self) -> int:
        """Get the batch size."""
        return self._batch

    def get_next_batch(self: Self) -> np.ndarray | None:
        """
        Get a batch of synthetic data.

        Returns
        -------
        np.ndarray | None
            The batch of synthetic data if one exists, None if all batches have been returned

        """
        if self._current_batch >= self._num_batches:
            return None

        # Generate random float32 data in the specified range
        rng = np.random.default_rng()
        data = rng.uniform(
            low=self._data_range[0],
            high=self._data_range[1],
            size=self._data_shape,
        ).astype(np.float32)

        # Convert to target dtype
        data = data.astype(self._dtype)

        # Ensure contiguous memory
        if not data.flags["C_CONTIGUOUS"]:
            data = np.ascontiguousarray(data)

        self._current_batch += 1

        if self._verbose:
            LOG.debug(
                f"SyntheticBatcher generated batch: {self._current_batch} / {self._num_batches}"
            )

        return data
