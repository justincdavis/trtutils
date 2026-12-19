# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, overload

import numpy as np
import nvtx

from trtutils._flags import FLAGS
from trtutils._log import LOG
from trtutils.core._buffer import Buffer

from ._image_model import ImageModel
from ._schema import SegmenterOutputSchema
from .interfaces import SegmenterInterface
from .postprocessors import get_segmentations, postprocess_yolo_seg
from .postprocessors._cpu_segmentation import MaskCanvas
from .postprocessors._cuda_segmentation import CUDASegPostprocessor

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from typing_extensions import Literal, Self

    from trtutils.image.types import Segmentation

    from ._image_model import _PostFn


class Segmenter(ImageModel, SegmenterInterface):
    """Implementation of instance segmentation models (YOLO-style ``output0`` + ``output1`` prototypes)."""

    _OUTPUT_SCHEMA = SegmenterOutputSchema
    _supports_pad = False
    _CUDA_POSTPROCESSOR = CUDASegPostprocessor
    _cuda_post_default = True

    def __init__(
        self: Self,
        engine_path: Path | str,
        warmup_iterations: int = 10,
        input_range: tuple[float, float] = (0.0, 1.0),
        preprocessor: str = "cuda",
        resize_method: str = "letterbox",
        conf_thres: float = 0.1,
        nms_iou_thres: float = 0.5,
        max_det: int = 300,
        mask_thres: float = 0.5,
        mean: tuple[float, float, float] | None = None,
        std: tuple[float, float, float] | None = None,
        output_schema: SegmenterOutputSchema | str | None = None,
        dla_core: int | None = None,
        device: int | None = None,
        backend: str = "auto",
        *,
        warmup: bool | None = None,
        pagelocked_mem: bool | None = None,
        unified_mem: bool | None = None,
        cuda_graph: bool | None = None,
        postprocessor: str | None = None,
        cpu_resize: bool | None = None,
        antialias: bool = False,
        no_warn: bool | None = None,
        verbose: bool | None = None,
    ) -> None:
        """
        Create a Segmenter object.

        Parameters
        ----------
        engine_path : Path, str
            The Path or str to the compiled TensorRT engine.
        warmup_iterations : int
            The number of warmup iterations to perform.
            The default is 10.
        input_range : tuple[float, float]
            The range of input values which should be passed to
            the model. By default [0.0, 1.0].
        preprocessor : str
            The type of preprocessor to use.
            The options are ['cpu', 'cuda', 'trt', 'dla0', 'dla1'], default is 'cuda'.
        resize_method : str
            The type of resize algorithm to use.
            The options are ['letterbox', 'linear', 'center_crop'], default is 'letterbox'.
            'pad' is rejected, as masks cannot be mapped back from it.
        conf_thres : float, optional
            The confidence threshold above which to keep results.
            By default 0.1
        nms_iou_thres : float, optional
            The IOU threshold to use in the NMS operation. By default, 0.5
        max_det : int, optional
            The maximum number of results kept per image after NMS. By default, 300
        mask_thres : float, optional
            The threshold applied to the sigmoid mask logits to produce
            the binary masks. By default, 0.5
        mean : tuple[float, float, float] | None, optional
            The mean values to use for normalization.
            By default, None, which means no normalization will be applied.
        std : tuple[float, float, float] | None, optional
            The standard deviation values to use for normalization.
            By default, None, which means no normalization will be applied.
        output_schema : SegmenterOutputSchema, str, optional
            Manually specify the output schema instead of auto-detection.
            Can be a SegmenterOutputSchema value or a string matching its name (e.g., "YOLO").
            By default None, which means the schema will be auto-detected from
            the engine's output names.
        dla_core : int, optional
            The DLA core to assign DLA layers of the engine to. Default is None.
            If None, any DLA layers will be assigned to DLA core 0.
        device : int, optional
            The CUDA device index to use. Default is None,
            which uses the current device.
        backend : str
            The execution backend to use. Options are ['auto', 'async_v3', 'async_v2'].
            Default is 'auto', which selects the best available backend.
        warmup : bool, optional
            Whether or not to perform warmup iterations.
        pagelocked_mem : bool, optional
            Whether or not to use pagelocked memory for underlying CUDA operations.
            By default, pagelocked memory will be used.
        unified_mem : bool, optional
            Whether or not the system has unified memory.
            If True, use cudaHostAllocMapped to take advantage of unified memory.
            By default None, which means the default host allocation will be used.
        cuda_graph : bool, optional
            Whether or not to enable CUDA graph capture for optimized execution.
            When enabled, the engine records a CUDA graph for each input
            configuration (batch size, resolution, input buffers) once it
            repeats and replays it afterwards, for run() and end2end() alike.
            Preprocessing and postprocessing run outside the graphs.
            Only effective with async_v3 backend. Default is True.
        postprocessor : str, optional
            Where to postprocess, 'cpu' or 'cuda'. 'cuda' decodes the engine outputs
            on the GPU and copies back only the final results. Default is None,
            which picks 'cuda' when the engine fits, else 'cpu'.
        cpu_resize : bool, optional
            Whether to resize images on the CPU and leave the rest of the
            preprocessing to the preprocessor. Default is None, which resizes on
            the CPU only what the preprocessor cannot resize, see :class:`ImageModel`.
        antialias : bool, optional
            Whether downscales are antialiased: filtered with a tent as wide as the scale
            factor, per axis, as PIL's BILINEAR and torchvision's ``antialias=True`` do.
            Default is False, see :class:`ImageModel`.
        no_warn : bool, optional
            If True, suppresses warnings from TensorRT during engine deserialization.
            Default is None, which means warnings will be shown.
        verbose : bool, optional
            Whether or not to log additional information.
            Only covers the initialization phase.

        Raises
        ------
        ValueError
            If the output schema string is invalid, or the engine outputs do
            not match the output schema.

        """
        super().__init__(
            engine_path=engine_path,
            warmup_iterations=warmup_iterations,
            input_range=input_range,
            preprocessor=preprocessor,
            resize_method=resize_method,
            mean=mean,
            std=std,
            dla_core=dla_core,
            device=device,
            backend=backend,
            warmup=warmup,
            pagelocked_mem=pagelocked_mem,
            unified_mem=unified_mem,
            cuda_graph=cuda_graph,
            postprocessor=postprocessor,
            cpu_resize=cpu_resize,
            antialias=antialias,
            no_warn=no_warn,
            verbose=verbose,
            output_schema=output_schema,
        )

        # prepend with 'seg_' to avoid conflicts with ImageModel._nvtx_tags
        self._nvtx_tags.update(
            {
                "seg_init": f"segmenter::init [{self._tag}]",
                "seg_postprocess": f"segmenter::postprocess [{self._tag}]",
                "seg_get": f"segmenter::get_segmentations [{self._tag}]",
            }
        )

        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["seg_init"])

        self._conf_thres: float = conf_thres
        self._nms_iou: float = nms_iou_thres
        self._max_det: int = max_det
        self._mask_thres: float = mask_thres
        # reused mask stacks per batch slot, pageable (no_copy CPU path) and mapped (CUDA path)
        self._canvases: dict[bool, list[MaskCanvas]] = {False: [], True: []}

        if self._verbose:
            LOG.debug(f"{self._tag}: Output schema: {self._output_schema}")

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # init

    @property
    def output_schema(self: Self) -> SegmenterOutputSchema:
        """Get the output schema used by this model."""
        return self._output_schema

    def postprocess(
        self: Self,
        outputs: list[np.ndarray] | list[Buffer],
        ratios: list[tuple[float, float]],
        padding: list[tuple[float, float]],
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        mask_thres: float | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[list[np.ndarray]]:
        """
        Postprocess the raw engine outputs.

        Parameters
        ----------
        outputs : list[np.ndarray] | list[Buffer]
            The raw outputs from the engine to postprocess.
        ratios : list[tuple[float, float]]
            The rescale ratios used during preprocessing for each image.
        padding : list[tuple[float, float]]
            The padding values used during preprocessing for each image.
        conf_thres : float, optional
            The confidence threshold to filter by.
            If not passed, will use value from constructor.
        nms_iou_thres : float, optional
            The IOU threshold to use in the NMS operation.
            If not passed, will use value from constructor.
        mask_thres : float, optional
            The threshold applied to the sigmoid mask logits.
            If not passed, will use value from constructor.
        no_copy : bool, optional
            If True, masks are written into a reused buffer per batch slot,
            which the next call with no_copy overwrites. This skips zeroing a
            new full-frame mask stack each frame. By default None, which
            returns new mask arrays.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        list[list[np.ndarray]]
            The postprocessed outputs per image, each containing
            [bboxes (N, 4), scores (N,), class_ids (N,), masks (N, H, W)], with masks
            as uint8 at the original image resolution.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["seg_postprocess"])

        if verbose:
            LOG.debug(f"{self._tag}: postprocess")

        conf_thres = conf_thres if conf_thres is not None else self._conf_thres
        nms_iou_thres = nms_iou_thres if nms_iou_thres is not None else self._nms_iou
        mask_thres = mask_thres if mask_thres is not None else self._mask_thres
        batch = outputs[0].shape[0]
        t0 = time.perf_counter()
        device_outputs = self._device_outputs(outputs)
        if device_outputs is not None:
            canvases = self._mask_canvases(batch, mapped=True)
            data = self._require_cuda_post()(
                device_outputs,
                ratios,
                padding,
                conf_thres,
                nms_iou_thres,
                mask_thres,
                max_det=self._max_det,
                input_size=self._input_size,
                canvases=canvases,
            )
            if not no_copy:
                for image, canvas in zip(data, canvases):
                    image[3] = canvas.detach(image[3])
        else:
            data = postprocess_yolo_seg(
                self._host_outputs(outputs),
                ratios,
                padding,
                conf_thres,
                nms_iou_thres,
                max_det=self._max_det,
                input_size=self._input_size,
                mask_thres=mask_thres,
                canvases=self._mask_canvases(batch, mapped=False) if no_copy else None,
                verbose=verbose,
            )
        t1 = time.perf_counter()
        self._post_profile = (t0, t1)

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # postprocess

        return data

    def _mask_canvases(self: Self, batch: int, *, mapped: bool) -> list[MaskCanvas]:
        """Return the reused canvases of the first ``batch`` slots, mapped for the CUDA path."""
        pool = self._canvases[mapped]
        pool.extend(MaskCanvas(mapped=mapped) for _ in range(batch - len(pool)))
        return pool[:batch]

    def _post_fn(
        self: Self,
        conf_thres: float | None,
        nms_iou_thres: float | None = None,
        *,
        mask_thres: float | None = None,
        verbose: bool | None,
    ) -> _PostFn:
        """Bridge ``_run_core`` / ``_end2end_core`` to :meth:`postprocess`."""
        return lambda o, r, p, nc: self.postprocess(
            o,
            r,
            p,
            conf_thres,
            nms_iou_thres,
            mask_thres=mask_thres,
            no_copy=nc,
            verbose=verbose,
        )

    # __call__ overloads
    @overload
    def __call__(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    def __call__(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    def __call__(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        ratios: tuple[float, float] | list[tuple[float, float]] | None = None,
        padding: tuple[float, float] | list[tuple[float, float]] | None = None,
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        mask_thres: float | None = None,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """
        Run the model on input, see :meth:`run`.

        Parameters
        ----------
        images : np.ndarray | Buffer | Sequence[np.ndarray | Buffer]
            A single image (HWC format) or list of images to run the model on.
        ratios : tuple[float, float] | list[tuple[float, float]], optional
            The ratios generated during preprocessing.
        padding : tuple[float, float] | list[tuple[float, float]], optional
            The padding values used during preprocessing.
        conf_thres : float, optional
            The confidence threshold to filter by during postprocessing.
        nms_iou_thres : float, optional
            The IOU threshold to use in the NMS operation during postprocessing.
        mask_thres : float, optional
            The threshold applied to the sigmoid mask logits during postprocessing.
        preprocessed : bool, optional
            Whether or not the inputs have been preprocessed.
        postprocess : bool, optional
            Whether or not to postprocess the outputs. By default True.
        no_copy : bool, optional
            If True, the outputs are not copied out of the CUDA host memory
            and WILL BE OVERWRITTEN INPLACE by future inferences.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        list[np.ndarray] | list[list[np.ndarray]]
            For a single image: its postprocessed outputs. For a batch: those
            per image. With postprocess=False: the raw outputs.

        """
        return self._run_core(
            images,
            ratios,
            padding,
            preprocessed=preprocessed,
            postprocess=postprocess,
            no_copy=no_copy,
            verbose=verbose,
            post=self._post_fn(conf_thres, nms_iou_thres, mask_thres=mask_thres, verbose=verbose),
        )

    # run overloads - batch input (3 overloads)
    @overload
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[np.ndarray]]: ...

    @overload
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    # run overloads - single image input (3 overloads)
    @overload
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    def run(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        ratios: tuple[float, float] | list[tuple[float, float]] | None = None,
        padding: tuple[float, float] | list[tuple[float, float]] | None = None,
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        mask_thres: float | None = None,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """
        Run the model on input.

        Parameters
        ----------
        images : np.ndarray | Buffer | Sequence[np.ndarray | Buffer]
            A single image (HWC format) or list of images to run the model on.
        ratios : tuple[float, float] | list[tuple[float, float]], optional
            The ratios generated during preprocessing. For single image, pass tuple.
            For batch, pass list.
        padding : tuple[float, float] | list[tuple[float, float]], optional
            The padding values used during preprocessing. For single image, pass tuple.
            For batch, pass list.
        conf_thres : float, optional
            The confidence threshold to filter by during postprocessing.
        nms_iou_thres : float, optional
            The IOU threshold to use in the NMS operation during postprocessing.
        mask_thres : float, optional
            The threshold applied to the sigmoid mask logits during postprocessing.
        preprocessed : bool, optional
            Whether or not the inputs have been preprocessed.
            If postprocessing will occur on preprocessed inputs, ratios and
            padding must be passed.
        postprocess : bool, optional
            Whether or not to postprocess the outputs. By default True.
        no_copy : bool, optional
            If True, the outputs are not copied out of the CUDA host memory
            and WILL BE OVERWRITTEN INPLACE by future inferences.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        list[np.ndarray] | list[list[np.ndarray]]
            For a single image: its postprocessed outputs. For a batch: those
            per image. With postprocess=False: the raw outputs.

        Raises
        ------
        RuntimeError
            If postprocessing is running, but ratios/padding not found
        ValueError
            If preprocessed inputs are not a single batch tensor.

        """
        return self._run_core(
            images,
            ratios,
            padding,
            preprocessed=preprocessed,
            postprocess=postprocess,
            no_copy=no_copy,
            verbose=verbose,
            post=self._post_fn(conf_thres, nms_iou_thres, mask_thres=mask_thres, verbose=verbose),
        )

    @overload
    def get_segmentations(
        self: Self,
        outputs: list[np.ndarray],
        conf_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[Segmentation]: ...
    @overload
    def get_segmentations(
        self: Self,
        outputs: list[list[np.ndarray]],
        conf_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[list[Segmentation]]: ...
    def get_segmentations(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        conf_thres: float | None = None,
        *,
        verbose: bool | None = None,
    ) -> list[Segmentation] | list[list[Segmentation]]:
        """
        Get the segmentations from postprocessed outputs.

        Parameters
        ----------
        outputs : list[np.ndarray] | list[list[np.ndarray]]
            For single image: the postprocessed outputs of that image.
            For batch: the postprocessed outputs per image.
        conf_thres : float, optional
            The confidence threshold to filter by.
            By default None, which will use value passed during initialization.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        list[Segmentation] | list[list[Segmentation]]
            The segmentations of the image, or per image for a batch.
            Each is ((x1, y1, x2, y2), score, class_id, mask).

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["seg_get"])

        if verbose:
            LOG.debug(f"{self._tag}: get_segmentations")

        conf_thres = conf_thres if conf_thres is not None else self._conf_thres

        batch, single = self._as_batch(outputs)
        result = get_segmentations(batch, conf_thres, verbose=verbose)

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # get_segmentations

        return result[0] if single else result

    # end2end overloads
    @overload
    def end2end(
        self: Self,
        images: np.ndarray | Buffer,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        verbose: bool | None = ...,
    ) -> list[Segmentation]: ...
    @overload
    def end2end(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[Segmentation]]: ...
    def end2end(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        mask_thres: float | None = None,
        verbose: bool | None = None,
    ) -> list[Segmentation] | list[list[Segmentation]]:
        """
        Perform end to end inference for an image or a batch of images.

        Equivalent to running preprocess, run, postprocess, and
        get_segmentations in that order.
        Masks are also fitted to each input image's
        height and width, which letterbox rounding can miss by a pixel.

        Parameters
        ----------
        images : np.ndarray | Buffer | Sequence[np.ndarray | Buffer]
            A single image (HWC format) or list of images to perform inference with.
        conf_thres : float, optional
            The confidence threshold to filter by.
            By default None, which will use value passed during initialization.
        nms_iou_thres : float, optional
            The IOU threshold to use in the NMS operation.
            By default None, which will use value passed during initialization.
        mask_thres : float, optional
            The threshold applied to the sigmoid mask logits.
            By default None, which will use value passed during initialization.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        list[Segmentation] | list[list[Segmentation]]
            The segmentations of the image, or per image for a batch.
            The masks are views of a reused mask canvas, so the next call
            overwrites them; copy a mask to keep it.

        """
        result: Any = self._end2end_core(
            images,
            verbose=verbose,
            post=self._post_fn(conf_thres, nms_iou_thres, mask_thres=mask_thres, verbose=verbose),
            get=lambda pp: self.get_segmentations(pp, conf_thres, verbose=verbose),
        )
        # letterbox rounding can size masks 1px off the image, so fit them to it
        single = isinstance(images, (np.ndarray, Buffer))
        fitted = [
            [(b, s, c, _fit_mask(m, image.shape)) for b, s, c, m in segs]
            for image, segs in zip([images] if single else images, [result] if single else result)
        ]
        return fitted[0] if single else fitted


def _fit_mask(mask: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    height, width = shape[:2]
    if mask.shape == (height, width):
        return mask
    fitted = np.zeros((height, width), dtype=mask.dtype)
    h, w = min(height, mask.shape[0]), min(width, mask.shape[1])
    fitted[:h, :w] = mask[:h, :w]
    return fitted
