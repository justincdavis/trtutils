# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
from __future__ import annotations

import time
from functools import partial
from typing import TYPE_CHECKING, overload

import numpy as np
import nvtx
from typing_extensions import Literal

from trtutils._flags import FLAGS
from trtutils._log import LOG

from ._image_model import ImageModel
from ._schema import HandInteractionOutputSchema
from .interfaces import HandInteractionDetectorInterface
from .postprocessors import get_interactions, postprocess_hand_interactions
from .postprocessors._cuda_hand_interaction import CUDAHoiPostprocessor

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from typing_extensions import Self

    from trtutils.core._buffer import Buffer

    from ._image_model import _PostFn
    from .types import HandInteraction


class HandInteractionDetector(ImageModel, HandInteractionDetectorInterface):
    """
    Implementation of hand-object interaction detectors.

    Wraps engines for hand-object interaction model families (e.g. HOI-DETR,
    Hands23) that follow a unified, fixed-K output contract:
    ``boxes (B,K,4)`` xyxy in network-input pixels, ``scores (B,K)``,
    ``labels (B,K)`` (0 hand, 1 object, 2 second object), ``pair_probs
    (B,K,K,C)`` where ``[...,0]`` is the no-interaction class, and an
    optional ``side (B,K)`` (0 left, 1 right, valid where label is hand).
    All model-specific heads (pairing MLP, attribute heads, touch gating)
    are expected to run in-graph so a single postprocessor handles every
    model in the family. Letterbox padding is centered and is undone by
    the postprocessor using the ratios/padding returned from preprocessing.
    """

    _OUTPUT_SCHEMA = HandInteractionOutputSchema
    _supports_pad = False
    _CUDA_POSTPROCESSOR = CUDAHoiPostprocessor
    # opt in: NMS of a fixed top-k (about 100) is not clearly faster than the host
    _cuda_post_default = False

    def __init__(
        self: Self,
        engine_path: Path | str,
        warmup_iterations: int = 10,
        input_range: tuple[float, float] = (0.0, 1.0),
        preprocessor: str = "cuda",
        resize_method: str = "letterbox",
        conf_thres: float = 0.3,
        pair_thres: float = 0.5,
        second_pair_thres: float | None = None,
        nms_iou_thres: float = 0.5,
        mean: tuple[float, float, float] | None = None,
        std: tuple[float, float, float] | None = None,
        output_schema: HandInteractionOutputSchema | str | None = None,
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
        Create a HandInteractionDetector object.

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
            'pad' is rejected, as boxes cannot be mapped back from it.
        conf_thres : float
            The confidence threshold used to filter candidate boxes and as
            the NMS score threshold. By default 0.3.
        pair_thres : float
            The minimum link probability to link a hand to a first object.
            By default 0.5.
        second_pair_thres : float, optional
            The minimum link probability to link a first object to a second
            object. By default None, which uses pair_thres.
        nms_iou_thres : float
            The IOU threshold to use for the class-aware NMS operation.
            By default 0.5.
        mean : tuple[float, float, float] | None, optional
            The mean values to use for normalization.
            By default, None, which means no normalization will be applied.
        std : tuple[float, float, float] | None, optional
            The standard deviation values to use for normalization.
            By default, None, which means no normalization will be applied.
        output_schema : HandInteractionOutputSchema, str, optional
            Manually specify the output schema instead of auto-detection.
            Can be a HandInteractionOutputSchema enum value or a string matching
            the enum name (e.g., "HOI_DETR", "HANDS23").
            By default None, which means the schema will be auto-detected from
            the engine's output names.
        dla_core : int, optional
            The DLA core to assign DLA layers of the engine to. Default is None.
            If None, any DLA layers will be assigned to DLA core 0.
        device : int, optional
            The CUDA device index to use for this detector. Default is None,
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
            Where to postprocess, 'cpu' or 'cuda'. Default is None, which
            uses 'cpu'; 'cuda' is opt-in and needs float32 boxes, scores and pair
            probabilities, else a ValueError is raised.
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
            If the output schema string is invalid, or the engine outputs
            match no HandInteractionOutputSchema.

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

        self._conf_thres: float = conf_thres
        self._pair_thres: float = pair_thres
        self._second_pair_thres: float | None = second_pair_thres
        self._nms_iou_thres: float = nms_iou_thres

        # prepend with 'hoi_' to avoid conflicts with ImageModel._nvtx_tags
        self._nvtx_tags.update(
            {
                "hoi_postprocess": f"hand_interaction_detector::postprocess [{self._tag}]",
                "hoi_get_interactions": f"hand_interaction_detector::get_interactions [{self._tag}]",
            }
        )

    @property
    def output_schema(self: Self) -> HandInteractionOutputSchema:
        """Get the output schema used by this detector."""
        return self._output_schema

    def _cuda_unsupported(self: Self) -> str | None:
        """CUDA reads float32 boxes, scores and pair probabilities; labels and side are indices."""
        # [boxes, scores, labels, pair_probs, (side)]
        dtypes = self._order_outputs(list(self._engine.output_dtypes))
        if any(dtypes[i] != np.float32 for i in (0, 1, 3)):
            return "needs float32 boxes, scores and pair probabilities"
        if any(dtype not in (np.int32, np.int64, np.float32) for dtype in dtypes[2:3] + dtypes[4:]):
            return "needs int32, int64 or float32 labels and side"
        return None

    def postprocess(
        self: Self,
        outputs: list[np.ndarray] | list[Buffer],
        ratios: list[tuple[float, float]],
        padding: list[tuple[float, float]],
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[list[np.ndarray]]:
        """
        Postprocess the outputs.

        Parameters
        ----------
        outputs : list[np.ndarray] | list[Buffer]
            The raw outputs from the engine to postprocess, device Buffers
            when the postprocessor is 'cuda'.
        ratios : list[tuple[float, float]]
            The rescale ratios used during preprocessing for each image.
        padding : list[tuple[float, float]]
            The padding values used during preprocessing for each image.
        conf_thres : float, optional
            The confidence threshold to filter candidates by.
            If not passed, will use the value from the constructor.
        nms_iou_thres : float, optional
            The IOU threshold to use for the class-aware NMS operation.
            If not passed, will use the value from the constructor.
        no_copy : bool, optional
            Kept for interface symmetry with the other postprocessors.
            NMS-based indexing always allocates new arrays.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        list[list[np.ndarray]]
            The postprocessed outputs per image: [bboxes, scores, labels,
            pair_probs, side].

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["hoi_postprocess"])

        if verbose:
            LOG.debug(f"{self._tag}: postprocess")

        conf_thres = conf_thres if conf_thres is not None else self._conf_thres
        nms_iou = nms_iou_thres if nms_iou_thres is not None else self._nms_iou_thres
        t0 = time.perf_counter()
        data = self._postprocess_with(
            partial(postprocess_hand_interactions, no_copy=no_copy),
            outputs,
            ratios,
            padding,
            conf_thres,
            nms_iou,
            input_size=self._input_size,
            verbose=verbose,
        )
        t1 = time.perf_counter()
        self._post_profile = (t0, t1)

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # postprocess

        return data

    def _post_fn(
        self: Self,
        conf_thres: float | None,
        nms_iou_thres: float | None = None,
        *,
        verbose: bool | None,
    ) -> _PostFn:
        """Bridge ``_run_core`` / ``_end2end_core`` to :meth:`postprocess`."""
        return lambda o, r, p, nc: self.postprocess(
            o, r, p, conf_thres, nms_iou_thres, no_copy=nc, verbose=verbose
        )

    # __call__ overloads
    @overload
    def __call__(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        *,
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
        *,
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
        *,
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
            Optional confidence threshold to filter candidates by during
            postprocessing.
        preprocessed : bool, optional
            Whether or not the inputs have been preprocessed.
            If None, will preprocess inputs.
        postprocess : bool, optional
            Whether or not to postprocess the outputs.
            If None, will postprocess outputs.
        no_copy : bool, optional
            If True, the outputs will not be copied out
            from the cuda allocated host memory. Instead,
            the host memory will be returned directly.
            This memory WILL BE OVERWRITTEN INPLACE by
            future inferences.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        list[np.ndarray] | list[list[np.ndarray]]
            The outputs. For single image with postprocess=True,
            returns list[np.ndarray]. For batch, returns batch results.

        """
        return self._run_core(
            images,
            ratios,
            padding,
            preprocessed=preprocessed,
            postprocess=postprocess,
            no_copy=no_copy,
            verbose=verbose,
            post=self._post_fn(conf_thres, verbose=verbose),
        )

    # run overloads - batch input (3 overloads)
    @overload
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        *,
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
        *,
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
        *,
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
        *,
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
        *,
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
        *,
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
        *,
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
            Optional confidence threshold to filter candidates by during
            postprocessing.
        preprocessed : bool, optional
            Whether or not the inputs have been preprocessed.
            If None, will preprocess inputs.
        postprocess : bool, optional
            Whether or not to postprocess the outputs.
            If None, will postprocess outputs.
            If postprocessing will occur and the inputs were
            passed already preprocessed, then the ratios and
            padding must be passed for postprocessing.
        no_copy : bool, optional
            If True, the outputs will not be copied out
            from the cuda allocated host memory. Instead,
            the host memory will be returned directly.
            This memory WILL BE OVERWRITTEN INPLACE by
            future inferences.
            In special case where, preprocessing and
            postprocessing will occur during run and no_copy
            was not passed (is None), then no_copy will be used
            for preprocessing and inference stages.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        list[np.ndarray] | list[list[np.ndarray]]
            For single image with postprocess=True: list[np.ndarray] (single image outputs).
            For batch with postprocess=True: list[list[np.ndarray]] (per-image outputs).
            For postprocess=False: list[np.ndarray] (raw outputs).

        Raises
        ------
        ValueError
            If preprocessed inputs are not a single batch tensor.
        RuntimeError
            If postprocessing is requested for already-preprocessed inputs
            without passing ratios/padding.

        """
        return self._run_core(
            images,
            ratios,
            padding,
            preprocessed=preprocessed,
            postprocess=postprocess,
            no_copy=no_copy,
            verbose=verbose,
            post=self._post_fn(conf_thres, verbose=verbose),
        )

    # get_interactions overloads
    @overload
    def get_interactions(
        self: Self,
        outputs: list[np.ndarray],
        pair_thres: float | None = ...,
        second_pair_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[HandInteraction]: ...

    @overload
    def get_interactions(
        self: Self,
        outputs: list[list[np.ndarray]],
        pair_thres: float | None = ...,
        second_pair_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[list[HandInteraction]]: ...

    def get_interactions(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        pair_thres: float | None = None,
        second_pair_thres: float | None = None,
        *,
        verbose: bool | None = None,
    ) -> list[HandInteraction] | list[list[HandInteraction]]:
        """
        Get the hand-object interactions from postprocessed outputs.

        Parameters
        ----------
        outputs : list[np.ndarray] | list[list[np.ndarray]]
            For single image: list[np.ndarray] (single image's postprocessed outputs).
            For batch: list[list[np.ndarray]] (postprocessed outputs per image).
        pair_thres : float, optional
            The minimum link probability to link a hand to a first object.
            By default None, which uses the value from the constructor.
        second_pair_thres : float, optional
            The minimum link probability to link a first object to a second
            object. By default None, which uses the value from the constructor.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        list[HandInteraction] | list[list[HandInteraction]]
            For single image: list[HandInteraction], one per hand, as (hand, first, second, side,
            contact). hand is (bbox, score), first and second are (bbox, score) or None, and
            side and contact are int or None.
            For batch: list[list[HandInteraction]] — interactions per image.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["hoi_get_interactions"])

        if verbose:
            LOG.debug(f"{self._tag}: get_interactions")

        pair_thres = pair_thres if pair_thres is not None else self._pair_thres
        second_thres = (
            second_pair_thres if second_pair_thres is not None else self._second_pair_thres
        )

        batch, single = self._as_batch(outputs)
        result = get_interactions(batch, pair_thres, second_thres, verbose=verbose)

        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # get_interactions

        return result[0] if single else result

    # end2end overloads
    @overload
    def end2end(
        self: Self,
        images: np.ndarray | Buffer,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        pair_thres: float | None = ...,
        second_pair_thres: float | None = ...,
        verbose: bool | None = ...,
    ) -> list[HandInteraction]: ...

    @overload
    def end2end(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        pair_thres: float | None = ...,
        second_pair_thres: float | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[HandInteraction]]: ...

    def end2end(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        pair_thres: float | None = None,
        second_pair_thres: float | None = None,
        verbose: bool | None = None,
    ) -> list[HandInteraction] | list[list[HandInteraction]]:
        """
        Perform end to end inference for a batch of images.

        Equivalent to running preprocess, run, postprocess, and
        get_interactions in that order. Makes some memory transfer
        optimizations under the hood to improve performance.

        Parameters
        ----------
        images : np.ndarray | Buffer | Sequence[np.ndarray | Buffer]
            A single image (HWC format) or list of images to perform inference with.
        conf_thres : float, optional
            The confidence threshold to filter candidates by.
            By default None, which uses the value from the constructor.
        nms_iou_thres : float, optional
            The IOU threshold to use for the class-aware NMS operation.
            By default None, which uses the value from the constructor.
        pair_thres : float, optional
            The minimum link probability to link a hand to a first object.
            By default None, which uses the value from the constructor.
        second_pair_thres : float, optional
            The minimum link probability to link a first object to a second
            object. By default None, which uses the value from the constructor.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        list[HandInteraction] | list[list[HandInteraction]]
            For single image: list[HandInteraction], one per hand, as (hand, first, second, side,
            contact). hand is (bbox, score), first and second are (bbox, score) or None, and
            side and contact are int or None.
            For batch: list[list[HandInteraction]] — interactions per image.

        """
        return self._end2end_core(
            images,
            verbose=verbose,
            post=self._post_fn(conf_thres, nms_iou_thres, verbose=verbose),
            get=lambda pp: self.get_interactions(pp, pair_thres, second_pair_thres, verbose=verbose),
        )
