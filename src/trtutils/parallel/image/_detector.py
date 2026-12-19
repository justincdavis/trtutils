# Copyright (c) 2025-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from queue import Empty, Queue
from threading import Event, Thread
from typing import TYPE_CHECKING

import numpy as np
import nvtx
from typing_extensions import TypeGuard

from trtutils._flags import FLAGS
from trtutils._log import LOG
from trtutils.image._detector import Detector

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from typing_extensions import Self

    from trtutils.image.types import Detection


def _is_postprocessed_batches(
    outputs: list[list[list[np.ndarray]] | list[np.ndarray]],
) -> TypeGuard[list[list[list[np.ndarray]]]]:
    return all(
        isinstance(model_outputs, list) and (not model_outputs or isinstance(model_outputs[0], list))
        for model_outputs in outputs
    )


@dataclass
class _InputPacket:
    data: list[np.ndarray]
    ratios: list[tuple[float, float]] | None = None
    padding: list[tuple[float, float]] | None = None
    preprocess_method: str | None = "trt"
    preprocessed: bool | None = None
    postprocess: bool | None = None
    no_copy: bool | None = None


@dataclass
class _OutputPacket:
    data: list[np.ndarray] | list[list[np.ndarray]]
    ratios: list[tuple[float, float]] | None = None
    padding: list[tuple[float, float]] | None = None
    postprocessed: bool | None = None
    # an error raised while processing the batch, re-raised by retrieve()
    error: Exception | None = None


@dataclass
class EngineInfo:
    """
    Configuration for a single engine in ParallelDetector.

    All fields except engine_path are optional. When None, the value from
    ParallelDetector's constructor will be used as the default.

    Attributes
    ----------
    engine_path : Path | str
        The path to the serialized engine file.
    detector_class : type[Detector]
        The Detector class to create for this engine. By default Detector.
    dla_core : int | None
        The DLA core to assign DLA layers of the engine to.
    input_range : tuple[float, float] | None
        The range of input values which should be passed to the model.
    preprocessor : str | None
        The type of preprocessor to use.
    resize_method : str | None
        The type of resize algorithm to use.
    conf_thres : float | None
        The confidence threshold above which to generate detections.
    nms_iou_thres : float | None
        The IOU threshold to use in the optional additional NMS operation.
    mean : tuple[float, float, float] | None
        The mean values to use for normalization.
    std : tuple[float, float, float] | None
        The standard deviation values to use for normalization.
    input_schema : str | None
        The input schema of the engine, overriding auto-detection.
    output_schema : str | None
        The output schema of the engine, overriding auto-detection.
    backend : str | None
        The execution backend to use.
    warmup : bool | None
        Whether or not to run the warmup iterations.
    pagelocked_mem : bool | None
        Whether or not to use pagelocked memory for underlying CUDA operations.
    unified_mem : bool | None
        Whether or not the system has unified memory.
    cuda_graph : bool | None
        Whether or not to enable CUDA graph capture.
    extra_nms : bool | None
        Whether or not an additional CPU-side NMS operation should be conducted.
    agnostic_nms : bool | None
        Whether or not the additional NMS operation should be class agnostic.
    cpu_resize : bool | None
        Whether to resize images on the CPU.

    """

    engine_path: Path | str
    detector_class: type[Detector] = Detector
    # Per-engine overrides (None = use ParallelDetector defaults)
    dla_core: int | None = None
    input_range: tuple[float, float] | None = None
    preprocessor: str | None = None
    resize_method: str | None = None
    conf_thres: float | None = None
    nms_iou_thres: float | None = None
    mean: tuple[float, float, float] | None = None
    std: tuple[float, float, float] | None = None
    input_schema: str | None = None
    output_schema: str | None = None
    backend: str | None = None
    warmup: bool | None = None
    pagelocked_mem: bool | None = None
    unified_mem: bool | None = None
    cuda_graph: bool | None = None
    extra_nms: bool | None = None
    agnostic_nms: bool | None = None
    cpu_resize: bool | None = None


class ParallelDetector:
    """
    A parallel implementation of Detector.

    Allows multiple version of Detector to be allocated and executed
    at the same time. Primarily useful for multi-gpu/multi-accelerator
    systems such as the NVIDIA Jetson series. Since the TensorRT engines
    are compiled for a specific device, no device specification is needed
    inside of this class.
    """

    def __init__(  # noqa: C901
        self: Self,
        engines: Sequence[EngineInfo],
        warmup_iterations: int = 10,
        input_range: tuple[float, float] = (0.0, 1.0),
        preprocessor: str = "cuda",
        resize_method: str = "letterbox",
        conf_thres: float = 0.1,
        nms_iou_thres: float = 0.5,
        mean: tuple[float, float, float] | None = None,
        std: tuple[float, float, float] | None = None,
        backend: str = "auto",
        *,
        warmup: bool | None = None,
        pagelocked_mem: bool | None = None,
        unified_mem: bool | None = None,
        cuda_graph: bool | None = None,
        cpu_resize: bool | None = None,
        extra_nms: bool | None = None,
        agnostic_nms: bool | None = None,
        sequential_load: bool | None = None,
        no_warn: bool | None = None,
        verbose: bool | None = None,
    ) -> None:
        """
        Create a ParallelDetector instance.

        Parameters
        ----------
        engines : Sequence[EngineInfo]
            The information required for creation of the Detector models.
            Per-engine options in EngineInfo override the defaults specified here.
        warmup_iterations : int
            The number of warmup iterations to run.
            Warmup occurs in parallel in each thread. Default is 10.
        input_range : tuple[float, float]
            The range of input values which should be passed to
            the model. By default [0.0, 1.0].
        preprocessor : str
            The type of preprocessor to use.
            The options are ['cpu', 'cuda', 'trt', 'dla0', 'dla1'], default is 'cuda'.
        resize_method : str
            The type of resize algorithm to use.
            The options are ['letterbox', 'linear'], default is 'letterbox'.
        conf_thres : float
            The confidence threshold above which to generate detections.
            By default 0.1.
        nms_iou_thres : float
            The IOU threshold to use in the optional and additional
            NMS operation. By default 0.5.
        mean : tuple[float, float, float] | None
            The mean values to use for the imagenet normalization.
            By default None, which means no normalization will be applied.
        std : tuple[float, float, float] | None
            The standard deviation values to use for the imagenet normalization.
            By default None, which means no normalization will be applied.
        backend : str
            The execution backend to use. Options are ['auto', 'async_v3', 'async_v2'].
            Default is 'auto', which selects the best available backend.
        warmup : bool, optional
            Whether or not to run the warmup iterations.
        pagelocked_mem : bool, optional
            Whether or not to use pagelocked memory for underlying CUDA operations.
            By default, pagelocked memory will be used.
        unified_mem : bool, optional
            Whether or not the system has unified memory.
            If True, use cudaHostAllocMapped to take advantage of unified memory.
            By default None, which means the default host allocation will be used.
        cuda_graph : bool, optional
            Whether or not to enable CUDA graph capture for optimized execution.
            When enabled, each engine records a CUDA graph for each input
            configuration (batch size, resolution, input buffers) once it
            repeats and replays it afterwards.
            Only effective with async_v3 backend. Default is True.
        cpu_resize : bool, optional
            Whether to resize images on the CPU and leave the rest of the
            preprocessing to the preprocessor. Default is None, which resizes on
            the CPU only what the preprocessor cannot resize, see :class:`ImageModel`.
        extra_nms : bool, optional
            Whether or not an additional CPU-side NMS operation
            should be conducted on final detections.
        agnostic_nms : bool, optional
            Whether or not the optional/additional NMS operation
            should perform class agnostic NMS.
        sequential_load : bool, optional
            If True, load models one at a time instead of in parallel.
            This is useful when memory is constrained or when hardware
            resources (e.g., DLA cores) cannot be initialized concurrently.
            Default is None (parallel loading).
        no_warn : bool, optional
            If True, suppresses warnings from TensorRT during engine deserialization.
            Default is None, which means warnings will be shown.
        verbose : bool, optional
            Whether or not to output additional information.
            Only covers initialization of the models.

        Raises
        ------
        RuntimeError
            If a Detector model could not be created.

        """
        self._engine_info: list[EngineInfo] = list(engines)
        self._tag = str(len(self._engine_info))
        self._nvtx_tags = {
            "init": f"parallel_detector::init [{self._tag}]",
            "preprocess": f"parallel_detector::preprocess [{self._tag}]",
            "preprocess_model": f"parallel_detector::preprocess_model [{self._tag}]",
            "postprocess": f"parallel_detector::postprocess [{self._tag}]",
            "postprocess_model": f"parallel_detector::postprocess_model [{self._tag}]",
            "get_detections": f"parallel_detector::get_detections [{self._tag}]",
            "get_detections_model": f"parallel_detector::get_detections_model [{self._tag}]",
            "submit": f"parallel_detector::submit [{self._tag}]",
            "submit_model": f"parallel_detector::submit_model [{self._tag}]",
            "retrieve": f"parallel_detector::retrieve [{self._tag}]",
            "retrieve_model": f"parallel_detector::retrieve_model [{self._tag}]",
            "end2end": f"parallel_detector::end2end [{self._tag}]",
        }
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["init"])
        self._warmup_iterations = warmup_iterations
        self._input_range = input_range
        self._preprocessor = preprocessor
        self._resize_method = resize_method
        self._conf_thres = conf_thres
        self._nms_iou_thres = nms_iou_thres
        self._mean = mean
        self._std = std
        self._backend = backend
        self._warmup = warmup
        self._pagelocked_mem = pagelocked_mem
        self._unified_mem = unified_mem
        self._cuda_graph = cuda_graph
        self._cpu_resize = cpu_resize
        self._extra_nms = extra_nms
        self._agnostic_nms = agnostic_nms
        self._sequential_load = sequential_load
        self._no_warn = no_warn
        self._verbose = verbose

        self._stopflag = Event()
        self._iqueues: list[Queue[_InputPacket]] = [Queue() for _ in self._engine_info]
        self._oqueues: list[Queue[_OutputPacket]] = [Queue() for _ in self._engine_info]
        self._profilers: list[tuple[float, float]] = [(0.0, 0.0) for _ in self._engine_info]
        self._flags: list[Event] = [Event() for _ in self._engine_info]
        self._models: list[Detector | None] = [None for _ in self._engine_info]
        self._threads: list[Thread] = [
            Thread(target=self._run, args=(idx,), daemon=True)
            for idx in range(len(self._engine_info))
        ]
        if self._sequential_load:
            # Load models one at a time
            for idx, thread in enumerate(self._threads):
                thread.start()
                self._flags[idx].wait()
        else:
            # Load models in parallel (default)
            for thread in self._threads:
                thread.start()
            for flag in self._flags:
                flag.wait()
        for idx, model in enumerate(self._models):
            if model is None:
                self.stop()
                err_msg = f"Error creating Detector model: {self._engine_info[idx].engine_path}"
                if FLAGS.NVTX_ENABLED:
                    nvtx.pop_range()  # init
                raise RuntimeError(err_msg)

        if self._verbose:
            LOG.debug(
                f"{self._tag}: Initialized ParallelDetector with tag: {self._tag}, num engines: {len(self._models)}",
            )
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # init

    def __del__(self: Self) -> None:
        # __init__ may have failed before the stop flag and threads existed
        with contextlib.suppress(AttributeError):
            self.stop()
        # if Detector objects still exist, try manually del them
        with contextlib.suppress(AttributeError):
            for model in self._models:
                with contextlib.suppress(AttributeError):
                    del model

    @property
    def models(self: Self) -> list[Detector]:
        """
        Get the underlying Detector models.

        Returns
        -------
        list[Detector]
            A list of the underlying models.

        Raises
        ------
        RuntimeError
            If any values are None, not initialized yet.

        """
        models = [m for m in self._models.copy() if m is not None]
        if len(models) != len(self._models):
            err_msg = "Models are not initialized yet."
            raise RuntimeError(err_msg)
        return models

    def get_model(self: Self, modelid: int) -> Detector:
        """
        Get a Detector model with id.

        Parameters
        ----------
        modelid : int
            The model ID to get. Based on original list passed during init.

        Returns
        -------
        Detector
            The Detector model

        Raises
        ------
        RuntimeError
            If access is attempted before init is complete

        """
        model = self._models[modelid]
        if model is None:
            err_msg = f"Model {modelid} is not initialized yet."
            raise RuntimeError(err_msg)
        return model

    def get_model_profiling(self: Self, modelid: int) -> tuple[float, float, float]:
        """
        Get the latency of a specific model as profiled in thread.

        Parameters
        ----------
        modelid : int
            The model ID of the profiling to get.

        Returns
        -------
        tuple[float, float, float]
            The start time, end time, and delta

        """
        t0, t1 = self._profilers[modelid]
        return t0, t1, t1 - t0

    def get_profiling(self: Self) -> list[tuple[float, float, float]]:
        """
        Get all the profiling results for all models.

        Returns
        -------
        list[tuple[float, float, float]]
            The profiling data

        """
        return [self.get_model_profiling(idx) for idx in range(len(self._models))]

    def stop(self: Self) -> None:
        """Stop the threads."""
        self._stopflag.set()
        with contextlib.suppress(RuntimeError, TimeoutError):
            for thread in self._threads:
                thread.join()

    def preprocess(
        self: Self,
        inputs: list[list[np.ndarray]],
        resize: str = "letterbox",
        method: str | None = None,
        *,
        antialias: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[
        list[np.ndarray],
        list[list[tuple[float, float]]],
        list[list[tuple[float, float]]],
    ]:
        """
        Preprocess inputs for inference.

        Parameters
        ----------
        inputs : list[list[np.ndarray]]
            The inputs to preprocess, one batch per model.
        resize : str
            The method to resize the image with.
            By default letterbox, options are [letterbox, linear]
        method : str, optional
            The underlying preprocessor to use.
            Options are 'cpu', 'cuda', 'trt', 'dla0' or 'dla1'. By default None, which
            will use the preprocessor stated in the constructor.
        antialias : bool, optional
            Whether to antialias downscales. By default None, which uses each
            model's setting.
        no_copy : bool, optional
            If True and using CUDA, do not copy the
            data from the allocated memory. If the data
            is not copied, it WILL BE OVERWRITTEN INPLACE
            once new data is generated.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        tuple[list[np.ndarray], list[list[tuple[float, float]]], list[list[tuple[float, float]]]]
            The preprocessed tensors, ratios per image per model, and padding per image per model.

        Raises
        ------
        ValueError
            If inputs do not match the number of models

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["preprocess"])
        if len(inputs) != len(self._engine_info):
            err_msg = "Inputs do not match models"
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()
            raise ValueError(err_msg)

        tensors: list[np.ndarray] = []
        ratios: list[list[tuple[float, float]]] = []
        paddings: list[list[tuple[float, float]]] = []
        for modelid, batch in enumerate(inputs):
            tensor, ratio_list, padding_list = self.preprocess_model(
                batch,
                modelid,
                resize=resize,
                method=method,
                antialias=antialias,
                no_copy=no_copy,
                verbose=verbose,
            )
            tensors.append(tensor)
            ratios.append(ratio_list)
            paddings.append(padding_list)
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()
        return tensors, ratios, paddings

    def preprocess_model(
        self: Self,
        images: list[np.ndarray],
        modelid: int,
        resize: str = "letterbox",
        method: str | None = None,
        *,
        antialias: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]:
        """
        Preprocess a batch of images for a specific model.

        Parameters
        ----------
        images : list[np.ndarray]
            The batch of images to preprocess.
        modelid : int
            The model to preprocess the data for.
        resize : str
            The method to resize the image with.
            By default letterbox, options are [letterbox, linear]
        method : str, optional
            The underlying preprocessor to use.
            Options are 'cpu', 'cuda', 'trt', 'dla0' or 'dla1'. By default None, which
            will use the preprocessor stated in the constructor.
        antialias : bool, optional
            Whether to antialias downscales. By default None, which uses each
            model's setting.
        no_copy : bool, optional
            If True and using CUDA, do not copy the
            data from the allocated memory. If the data
            is not copied, it WILL BE OVERWRITTEN INPLACE
            once new data is generated.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]
            The preprocessed tensor, ratios per image, and padding per image.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["preprocess_model"])
        if verbose:
            LOG.debug(f"{self._tag}: Preprocess model: {modelid}")
        result = self.get_model(modelid).preprocess(
            images,
            resize=resize,
            method=method,
            antialias=antialias,
            no_copy=no_copy,
            verbose=verbose,
        )
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()
        return result

    def postprocess(
        self: Self,
        outputs: list[list[np.ndarray]],
        ratios: list[list[tuple[float, float]]],
        paddings: list[list[tuple[float, float]]],
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[list[list[np.ndarray]]]:
        """
        Postprocess outputs for inference.

        Parameters
        ----------
        outputs : list[list[np.ndarray]]
            The raw outputs per model.
        ratios : list[list[tuple[float, float]]]
            The ratios per image per model.
        paddings : list[list[tuple[float, float]]]
            The paddings per image per model.
        no_copy : bool, optional
            If True, do not copy the data from the allocated
            memory. If the data is not copied, it WILL BE
            OVERWRITTEN INPLACE once new data is generated.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        list[list[list[np.ndarray]]]
            The postprocessed outputs per image per model.

        Raises
        ------
        ValueError
            If outputs do not match the number of models

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["postprocess"])
        if len(outputs) != len(self._engine_info):
            err_msg = "Outputs do not match models"
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()
            raise ValueError(err_msg)
        result = [
            self.postprocess_model(
                output, modelid, ratio_list, padding_list, no_copy=no_copy, verbose=verbose
            )
            for modelid, (output, ratio_list, padding_list) in enumerate(
                zip(outputs, ratios, paddings),
            )
        ]
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()
        return result

    def postprocess_model(
        self: Self,
        outputs: list[np.ndarray],
        modelid: int,
        ratios: list[tuple[float, float]],
        padding: list[tuple[float, float]],
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[list[np.ndarray]]:
        """
        Postprocess outputs for a specific model.

        Parameters
        ----------
        outputs : list[np.ndarray]
            The raw outputs to postprocess.
        modelid : int
            The model to postprocess the data for.
        ratios : list[tuple[float, float]]
            The ratios per image from preprocessing.
        padding : list[tuple[float, float]]
            The padding per image from preprocessing.
        no_copy : bool, optional
            If True, do not copy the data from the allocated
            memory. If the data is not copied, it WILL BE
            OVERWRITTEN INPLACE once new data is generated.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        list[list[np.ndarray]]
            The postprocessed outputs per image.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["postprocess_model"])
        if verbose:
            LOG.debug(f"{self._tag}: Postprocess model: {modelid}")
        result = self.get_model(modelid).postprocess(
            outputs,
            ratios,
            padding,
            no_copy=no_copy,
            verbose=verbose,
        )
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()
        return result

    def get_detections(
        self: Self,
        outputs: list[list[list[np.ndarray]]],
        *,
        verbose: bool | None = None,
    ) -> list[list[list[Detection]]]:
        """
        Get the detections of the YOLO models.

        Parameters
        ----------
        outputs : list[list[list[np.ndarray]]]
            The postprocessed outputs per image per model.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        list[list[list[Detection]]]
            Detections per image per model, each Detection is (bbox, score, class_id).

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["get_detections"])
        result = [
            self.get_detections_model(output, modelid, verbose=verbose)
            for modelid, output in enumerate(outputs)
        ]
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()
        return result

    def get_detections_model(
        self: Self,
        outputs: list[list[np.ndarray]],
        modelid: int,
        *,
        verbose: bool | None = None,
    ) -> list[list[Detection]]:
        """
        Get the detections for a batch from a single model.

        Parameters
        ----------
        outputs : list[list[np.ndarray]]
            The postprocessed outputs per image.
        modelid : int
            The model ID of which model is forming detections.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        list[list[Detection]]
            Detections per image, each Detection is (bbox, score, class_id).

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["get_detections_model"])
        if verbose:
            LOG.debug(f"{self._tag}: GetDetections model: {modelid}")
        result = self.get_model(modelid).get_detections(outputs, verbose=verbose)
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()
        return result

    def submit(
        self: Self,
        inputs: list[list[np.ndarray]],
        ratios: list[list[tuple[float, float]]] | None = None,
        paddings: list[list[tuple[float, float]]] | None = None,
        preprocess_method: str | None = None,
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> None:
        """
        Submit batches to all models.

        Parameters
        ----------
        inputs : list[list[np.ndarray]]
            The batches to pass to each model.
        ratios : list[list[tuple[float, float]]], optional
            The ratios per image per model.
        paddings : list[list[tuple[float, float]]], optional
            The padding per image per model.
        preprocess_method : str, optional
            The method to use for preprocessing.
            Options are 'cpu', 'cuda', 'trt', 'dla0' or 'dla1'. By default None, which
            will use the preprocessor stated in the constructor.
        preprocessed : bool, optional
            Whether or not the inputs are preprocessed
        postprocess : bool, optional
            Whether or not to postprocess the outputs right away
        no_copy : bool, optional
            If True, do not copy the data from the allocated
            memory. If the data is not copied, it WILL BE
            OVERWRITTEN INPLACE once new data is generated.
        verbose : bool, optional
            Whether or not to log additional information.

        Raises
        ------
        ValueError
            If the input length does not match the models
            If preprocessed is True, but ratios/paddings not provided

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["submit"])
        if len(inputs) != len(self._engine_info):
            err_msg = "Inputs do not match models."
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()
            raise ValueError(err_msg)
        if (preprocessed and postprocess) and (ratios is None or paddings is None):
            err_msg = "Must provide ratios/paddings if input is marked preprocessed and postprocess is True."
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()
            raise ValueError(err_msg)
        for modelid, batch in enumerate(inputs):
            ratio_list = None if ratios is None else ratios[modelid]
            padding_list = None if paddings is None else paddings[modelid]
            self.submit_model(
                batch,
                modelid,
                ratio_list,
                padding_list,
                preprocess_method=preprocess_method,
                preprocessed=preprocessed,
                postprocess=postprocess,
                no_copy=no_copy,
                verbose=verbose,
            )
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()

    def submit_model(
        self: Self,
        images: list[np.ndarray],
        modelid: int,
        ratios: list[tuple[float, float]] | None = None,
        padding: list[tuple[float, float]] | None = None,
        preprocess_method: str | None = None,
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> None:
        """
        Submit a batch to a specific model.

        Parameters
        ----------
        images : list[np.ndarray]
            The batch of images to send to the model.
        modelid : int
            The specific model index to send the data to.
        ratios : list[tuple[float, float]], optional
            The ratios per image from preprocessing.
        padding : list[tuple[float, float]], optional
            The padding per image from preprocessing.
        preprocess_method : str, optional
            The method to use for preprocessing.
            Options are 'cpu', 'cuda', 'trt', 'dla0' or 'dla1'. By default None, which
            will use the preprocessor stated in the constructor.
        preprocessed : bool, optional
            Whether or not the inputs are preprocessed.
        postprocess : bool, optional
            Whether or not to perform postprocessing.
        no_copy : bool, optional
            If True, do not copy the data from the allocated
            memory. If the data is not copied, it WILL BE
            OVERWRITTEN INPLACE once new data is generated.
        verbose : bool, optional
            Whether or not to log additional information.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["submit_model"])
        if verbose:
            LOG.debug(f"{self._tag}: Submit model: {modelid}")
        packet = _InputPacket(
            data=images,
            ratios=ratios,
            padding=padding,
            preprocess_method=preprocess_method,
            preprocessed=preprocessed,
            postprocess=postprocess,
            no_copy=no_copy,
        )
        self._iqueues[modelid].put(packet)
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()

    def get_random_input(
        self: Self,
    ) -> list[list[np.ndarray]]:
        """
        Get random inputs (one per model).

        Returns
        -------
        list[list[np.ndarray]]
            The random inputs per model.

        """
        return [self.get_model(mid).get_random_input() for mid in range(len(self._models))]

    def mock_submit(
        self,
        data: list[list[np.ndarray]] | list[np.ndarray] | None = None,
        modelid: int | None = None,
    ) -> None:
        """
        Perform a mock submit for all models or a specific model.

        Parameters
        ----------
        data : list[list[np.ndarray]], list[np.ndarray], optional
            The inputs to use for the inference. If modelid is specified,
            should be list[np.ndarray] (single batch). Otherwise should be
            list[list[np.ndarray]] (batch per model).
        modelid : int, optional
            The specific engine to perform a mock submit for.

        Raises
        ------
        ValueError
            If specified modelid, but gave list of batches
            If gave single batch, but did not specify modelid

        """
        if modelid is not None:
            if data is not None and len(data) > 0 and isinstance(data[0], np.ndarray):
                # Single batch for single model
                data_single = [d for d in data if isinstance(d, np.ndarray)]
                self.submit_model(
                    data_single,
                    modelid,
                    preprocessed=True,
                    postprocess=False,
                    no_copy=True,
                )
            elif data is not None and len(data) > 0 and isinstance(data[0], list):
                err_msg = "Submitted list[list[np.ndarray]], but specified model ID."
                raise ValueError(err_msg)
            else:
                # Generate random data
                random_input = self.get_model(modelid).get_random_input()
                self.submit_model(
                    random_input,
                    modelid,
                    preprocessed=True,
                    postprocess=False,
                    no_copy=True,
                )
        else:
            if data is not None and len(data) > 0 and isinstance(data[0], list):
                # Batches for all models
                data_batches = [d for d in data if isinstance(d, list)]
                self.submit(data_batches, preprocessed=True, postprocess=False, no_copy=True)
            elif data is not None and len(data) > 0 and isinstance(data[0], np.ndarray):
                err_msg = "Submitted list[np.ndarray], but no model ID to specify which model."
                raise ValueError(err_msg)
            else:
                # Generate random data
                inputs = [self.get_model(mid).get_random_input() for mid in range(len(self._models))]
                self.submit(inputs, preprocessed=True, postprocess=False, no_copy=True)

    def retrieve(
        self: Self,
        *,
        verbose: bool | None = None,
    ) -> tuple[
        list[list[list[np.ndarray]] | list[np.ndarray]],
        list[list[tuple[float, float]] | None],
        list[list[tuple[float, float]] | None],
    ]:
        """
        Get outputs back from all the models.

        Parameters
        ----------
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        tuple[
            list[list[list[np.ndarray]] | list[np.ndarray]],
            list[list[tuple[float, float]] | None],
            list[list[tuple[float, float]] | None],
        ]
            The outputs per image per model, ratios per image per model, padding per image per model.

        Raises
        ------
        Exception
            The first error a model raised while processing its batch. Every
            model's result is taken off its queue first, so none is left behind.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["retrieve"])
        try:
            packets = [
                self._get_packet(modelid, verbose=verbose)
                for modelid in range(len(self._engine_info))
            ]
            for packet in packets:
                if packet.error is not None:
                    raise packet.error
            return (
                [packet.data for packet in packets],
                [packet.ratios for packet in packets],
                [packet.padding for packet in packets],
            )
        finally:
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()

    def retrieve_model(
        self: Self,
        modelid: int,
        *,
        verbose: bool | None = None,
    ) -> tuple[
        list[list[np.ndarray]] | list[np.ndarray],
        list[tuple[float, float]] | None,
        list[tuple[float, float]] | None,
    ]:
        """
        Get the outputs from a specific model.

        Parameters
        ----------
        modelid : int
            The model to retrieve data from.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        tuple[list[list[np.ndarray]] | list[np.ndarray], list[tuple[float, float]] | None, list[tuple[float, float]] | None]
            The outputs per image, ratios per image, and padding per image.

        Raises
        ------
        Exception
            The error the model raised while processing the batch, if any.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["retrieve_model"])
        try:
            packet = self._get_packet(modelid, verbose=verbose)
        finally:
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()
        if packet.error is not None:
            raise packet.error
        return (packet.data, packet.ratios, packet.padding)

    def _get_packet(self: Self, modelid: int, *, verbose: bool | None) -> _OutputPacket:
        if verbose:
            LOG.debug(f"{self._tag}: Retrieve model: {modelid}")
        return self._oqueues[modelid].get()

    def end2end(
        self: Self,
        inputs: list[list[np.ndarray]],
        ratios: list[list[tuple[float, float]]] | None = None,
        paddings: list[list[tuple[float, float]]] | None = None,
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[list[list[Detection]]]:
        """
        Perform end-to-end inference for all models.

        Parameters
        ----------
        inputs : list[list[np.ndarray]]
            The batches to pass to each model.
        ratios : list[list[tuple[float, float]]], optional
            The ratios per image per model.
        paddings : list[list[tuple[float, float]]], optional
            The padding per image per model.
        preprocessed : bool, optional
            Whether or not the inputs are preprocessed
        postprocess : bool, optional
            Whether or not to postprocess the outputs right away
        no_copy : bool, optional
            If True, do not copy the data from the allocated
            memory. If the data is not copied, it WILL BE
            OVERWRITTEN INPLACE once new data is generated.
        verbose : bool, optional
            Whether or not to log additional information.

        Returns
        -------
        list[list[list[Detection]]]
            Detections per image per model, each Detection is (bbox, score, class_id).

        Raises
        ------
        ValueError
            If postprocess is False when calling end2end.
        RuntimeError
            If postprocessed outputs are not available for end2end.

        """
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(self._nvtx_tags["end2end"])
        if postprocess is None:
            postprocess = True
        if not postprocess:
            err_msg = "end2end requires postprocess to be True."
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()
            raise ValueError(err_msg)
        self.submit(
            inputs,
            ratios,
            paddings,
            preprocessed=preprocessed,
            postprocess=postprocess,
            no_copy=no_copy,
            verbose=verbose,
        )
        outputs, _, _ = self.retrieve(verbose=verbose)
        if not _is_postprocessed_batches(outputs):
            err_msg = "Expected postprocessed outputs for end2end."
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()
            raise RuntimeError(err_msg)
        result = self.get_detections(outputs, verbose=verbose)
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()
        return result

    def _run(self: Self, threadid: int) -> None:
        # perform warmup
        info = self._engine_info[threadid]
        det_class = info.detector_class
        flag = self._flags[threadid]

        # Resolve per-engine overrides vs global defaults
        input_range = info.input_range if info.input_range is not None else self._input_range
        preprocessor = info.preprocessor if info.preprocessor is not None else self._preprocessor
        resize_method = info.resize_method if info.resize_method is not None else self._resize_method
        conf_thres = info.conf_thres if info.conf_thres is not None else self._conf_thres
        nms_iou_thres = info.nms_iou_thres if info.nms_iou_thres is not None else self._nms_iou_thres
        mean = info.mean if info.mean is not None else self._mean
        std = info.std if info.std is not None else self._std
        backend = info.backend if info.backend is not None else self._backend
        warmup = info.warmup if info.warmup is not None else self._warmup
        pagelocked_mem = (
            info.pagelocked_mem if info.pagelocked_mem is not None else self._pagelocked_mem
        )
        unified_mem = info.unified_mem if info.unified_mem is not None else self._unified_mem
        cuda_graph = info.cuda_graph if info.cuda_graph is not None else self._cuda_graph
        cpu_resize = info.cpu_resize if info.cpu_resize is not None else self._cpu_resize
        extra_nms = info.extra_nms if info.extra_nms is not None else self._extra_nms
        agnostic_nms = info.agnostic_nms if info.agnostic_nms is not None else self._agnostic_nms

        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(f"parallel_detector::_run::model_init [{self._tag}:{threadid}]")
        try:
            detector = det_class(
                engine_path=info.engine_path,
                warmup_iterations=self._warmup_iterations,
                input_range=input_range,
                preprocessor=preprocessor,
                resize_method=resize_method,
                conf_thres=conf_thres,
                nms_iou_thres=nms_iou_thres,
                mean=mean,
                std=std,
                input_schema=info.input_schema,
                output_schema=info.output_schema,
                dla_core=info.dla_core,
                backend=backend,
                warmup=warmup,
                pagelocked_mem=pagelocked_mem,
                unified_mem=unified_mem,
                cuda_graph=cuda_graph,
                cpu_resize=cpu_resize,
                extra_nms=extra_nms,
                agnostic_nms=agnostic_nms,
                no_warn=self._no_warn,
                verbose=self._verbose,
            )
        except Exception:
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()  # model_init
            flag.set()
            raise
        self._models[threadid] = detector
        if FLAGS.NVTX_ENABLED:
            nvtx.pop_range()  # model_init

        # set flag that we are ready
        flag.set()

        # handle inference
        while not self._stopflag.is_set():
            try:
                data = self._iqueues[threadid].get(timeout=0.1)
            except Empty:
                continue
            LOG.debug(f"{self._tag}: Received data")
            if FLAGS.NVTX_ENABLED:
                nvtx.push_range(f"parallel_detector::_run [{self._tag}:{threadid}]")
            try:
                packet = self._process(detector, data, threadid)
            except Exception as err:
                # hand the error to retrieve(), which raises it in the caller's
                # thread, and keep serving later batches; the traceback is logged
                # through LOG's stdlib logger
                logging.getLogger("trtutils").exception(
                    "%s: model %d failed on a batch", self._tag, threadid
                )
                packet = _OutputPacket(data=[], error=err)
            finally:
                if FLAGS.NVTX_ENABLED:
                    nvtx.pop_range()  # _run
            self._oqueues[threadid].put(packet)

        del detector

    def _process(self: Self, detector: Detector, data: _InputPacket, threadid: int) -> _OutputPacket:
        """Run one submitted batch through a model, optionally postprocessing it."""
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(f"parallel_detector::_run::infer [{self._tag}:{threadid}]")
        try:
            results, ratios, padding = detector.infer(
                data.data,
                data.preprocess_method,
                preprocessed=bool(data.preprocessed),
                ratios=data.ratios,
                padding=data.padding,
                postprocess=bool(data.postprocess),
                no_copy=data.no_copy,
            )
        finally:
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()  # infer
        self._profilers[threadid] = detector.infer_profile
        if not data.postprocess:
            return _OutputPacket(data=results, ratios=ratios, padding=padding, postprocessed=False)

        if ratios is None or padding is None:
            err_msg = "Ratios/Padding is None, but postprocess set to True."
            raise ValueError(err_msg)
        if FLAGS.NVTX_ENABLED:
            nvtx.push_range(f"parallel_detector::_run::postprocess [{self._tag}:{threadid}]")
        try:
            postprocessed = detector.postprocess(results, ratios, padding, no_copy=data.no_copy)
        finally:
            if FLAGS.NVTX_ENABLED:
                nvtx.pop_range()  # postprocess
        return _OutputPacket(data=postprocessed, ratios=ratios, padding=padding, postprocessed=True)
