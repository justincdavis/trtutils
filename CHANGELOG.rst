1.0.0 (Unreleased)
------------------

Added
^^^^^

Engine and memory

* ``trtutils.Buffer`` / ``MemoryLocation`` (also ``core.Buffer``): one typed allocation on the
  host (pageable, pinned, or pinned and mapped) or the device, reference counted so views never
  outlive it. ``Buffer.wrap`` wraps NumPy arrays and views CuPy and PyTorch tensors in place
* ``TRTEngine(cuda_graph=...)``: one CUDA graph per input configuration, captured on the second
  run; ``TRTEngine.cuda_graph_enabled`` toggles capture/replay after construction
* ``TRTEngine(shape_contexts=N)``: opt-in pool of execution contexts, one per input shape.
  Warm up every shape in use
* ``TRTEngine.active_input_shapes`` / ``active_output_shapes``. ``execute``, ``raw_exec``,
  ``__call__`` and ``mock_execute`` also take a mapping of input name to ``Buffer``. Outputs come
  back in ``output_names`` order, which on TensorRT 8.6 may differ from the ONNX order
* ``QueuedTRTEngine.retrieve_result`` returns the next output or its error without raising
* ``core.Binding`` layout properties (``nbytes``, ``strides``, ``vectorized_dim``,
  ``components_per_element``), ``core.KernelArgs`` (``Kernel.create_args``),
  ``create_stream(non_blocking=True)``, and ``trtutils.Device`` / ``get_device`` / ``set_device``

Image models

* ``trtutils.image`` task models, all ``ImageModel`` subclasses with ``preprocess`` / ``run`` /
  ``postprocess`` / ``end2end``: ``Detector``, ``Classifier``, ``DepthEstimator``,
  ``HandInteractionDetector``, ``Segmenter``, ``SemanticSegmenter``, ``PoseEstimator``,
  ``OBBDetector``, ``TextDetector``, ``TextRecognizer``, ``OCR``, ``FeatureExtractor``,
  ``ImageRestorer``, ``SAHI`` (sliced inference), and ``ImageEncoder`` / ``MaskDecoder`` /
  ``PromptableSegmenter`` for SAM-style promptable segmentation
* ``ImageModel`` helpers: ``prepare_inputs``, ``engine_inputs``, ``infer``, ``infer_profile``,
  ``get_preprocessor``, ``mock_run``, ``shape_contexts``. Image models accept ``Buffer`` inputs
  (device, mapped or host), alone or mixed with arrays
* ``output_schema`` override (enum or name) on the task models; outputs are matched by name.
  The schema enums are public in ``image.schema``. ``image.interfaces`` protocols and
  ``image.types`` result aliases for every task
* Task options: ``Detector(class_map=...)`` with ``image.COCO91_TO_COCO80``,
  ``Classifier(softmax=...)``, ``DepthEstimator(normalize=False)`` for raw depth,
  ``FeatureExtractor(normalize=...)`` and ``end2end_boxes`` (one embedding per box),
  ``TextRecognizer.end2end_regions`` and ``width_bucket``
* ``PromptableSegmenter``: ``set_image`` once, then ``predict(points, labels, boxes, multimask=,
  mask_thres=)`` per prompt, returning ``image.types.PromptMask``
* ``SemanticSegmenter`` returns one ``(H, W)`` uint8 class map per image
  (``image.hooks.semantic_argmax_hook`` puts the argmax in the engine); ``ImageRestorer``
  returns ``(scale * height, scale * width, 3)`` uint8 BGR images, never rescaling the input
* ``parallel.image.ParallelDetector``: runs image detectors in parallel threads

Preprocessing and postprocessing

* ``preprocessor=`` on the image models: ``"cuda"`` (default), ``"cpu"``, ``"trt"``, and
  ``"dla0"`` / ``"dla1"`` (``DLAPreprocessor``, which runs the resize, channel swap and
  normalization on a DLA)
* ``postprocessor="cpu" | "cuda"`` on the image models. The default is ``"cuda"`` for
  ``Segmenter``, ``OBBDetector``, ``PoseEstimator``, the OCR models and ``ImageRestorer``, and
  ``"cpu"`` for the others. ``Detector`` CUDA postprocessing covers YOLO-v10 and EfficientNMS only
* ``resize_method="center_crop"`` (with ``crop_pct``, default 0.875) and ``resize_method="pad"``
  (top-left resize, padded with gray, as SAM-style encoders expect). ``CPUPreprocessor(resize=fn)``
  for models whose input shape changes per batch
* ``antialias``: downscales filter like PIL's ``BILINEAR`` and torchvision's ``antialias=True``.
  Off by default except for the wrappers listed under Changed and ``DINOv3``, ``DeepLabV3`` and
  ``RTDETRv4``
* ``cpu_resize`` on the image models and GPU/DLA preprocessors (CLI ``--cpu_resize`` /
  ``--no_cpu_resize``): ``True`` resizes host images on the CPU, ``False`` never does, ``None``
  (default) resizes on the CPU only what the preprocessor cannot
* Pre/postprocessing functions for each task in ``preprocessors`` and ``postprocessors``

Pre-configured models, download and export

* ``trtutils.models``: wrappers with ``download()`` / ``build()``

  * Detectors: YOLOX, YOLOv3-v13, YOLOv26, RT-DETR / RT-DETRv3 / RT-DETRv4, D-FINE, DEIM,
    RF-DETR (including Large)
  * Classifiers: torchvision families, DeiT / DeiT3, MobileNetV4, YOLO-cls
  * Segmentation: YOLOv8 / v11 / v26 / ``YOLOv9Seg`` / ``YOLOv12Seg``, ``YOLOE``
    (open-vocabulary, class prompts fixed at export), ``DeepLabV3``, ``SegFormer``
  * Pose and OBB: YOLOv8 / v11 / v26, ``RTMO``, ``YuNet`` (faces with five landmarks)
  * Depth: Depth-Anything v1 / v2 / v3, ``DepthAnythingV2Metric`` (metres), ``DepthPro`` and
    ``DepthPro2`` (metric depth plus estimated focal length)
  * Features and re-ID: ``DINOv2``, ``DINOv3``, ``DINOv3ConvNeXt``, ``OSNet``, ``FastReID``
  * Promptable segmentation: ``MobileSAM``, ``SAM`` (ViT-B / ViT-L), ``SAM2`` (SAM 2.1 image mode)
  * Restoration: ``RealESRGAN``
  * Hand interaction (``Hands23``, ``HOIDETR``) and OCR (``PPOCRDetector``,
    ``PPOCRRecognizer``, ``PPOCR``, including PP-OCRv5 with ``models.ocr.PPOCR_KEYS_V5``)

* Some weights have their own, non-commercial licenses (Depth Pro / Depth Pro 2, DINOv3,
  SegFormer); ``download_model`` logs each model's license
* ``download`` / ``download_model`` and ``trtutils download``, with ``batch``, ``dynamic``,
  ``imgsz`` (int or ``(height, width)``; CLI ``--imgsz HEIGHT WIDTH``) and ``classes`` (YOLOE)
* ``Model.build`` / ``Model.download``: non-square ``imgsz``, ``dynamic_batch=True`` and
  ``embed_sst=True`` (BGR-to-RGB, normalize and HWC-to-CHW inside the ONNX graph, so the engine
  takes uint8 HWC images). ``builder.onnx.embed_sst`` and ``builder.onnx.get_static_hw``

Engine building

* ``build_engine`` takes a function that defines the network in code in place of an ONNX path,
  and ``shapes=`` accepts ``(min, opt, max)`` triples per input for a dynamic profile
* INT8 calibration of networks with several inputs: ``AbstractBatcher.get_next_batch`` may
  return a list, tuple or dict of arrays
* ``build_engine(calibration_algorithm="minmax")`` and ``builder.MinMaxCalibrator`` (not
  available for networks with DLA layers)
* ``builder.hooks``: ``fp16_io_hook``, ``int8_input_hook`` and ``int8_ranges_hook`` (INT8 without
  calibration data)

Inspection and profiling

* ``inspect.inspect_placement`` / ``PlacementReport`` (DLA or GPU per layer),
  ``EngineLayer.onnx_layers``, ``LayerInfo.inputs`` and ``trtutils.profile_engine``

CLI

* Commands ``detect``, ``classify``, ``download``, ``profile``, ``build_yolo``, ``quantize``,
  ``generate_calibration`` and ``clear_cache``. ``detect`` / ``classify`` take ``--preprocessor``
  and ``--antialias``

Research

* Paper implementations ``research.shift`` (SHIFT), ``research.drift`` (DRIFT) and
  ``research.haxconn`` (HaX-CoNN, ``haxconn`` extra), each with ``characterize``, a scheduler, a
  runner, a config with the paper's hyperparameters, and ``trtutils research <name>`` commands

Changed
^^^^^^^
* **Breaking:** ``TRTEngine`` inputs are ``Buffer`` objects. ``execute``, ``__call__``,
  ``mock_execute``, ``raw_exec``, ``QueuedTRTEngine`` and ``ParallelTRTEngines.submit`` take
  Buffers; wrap NumPy arrays with ``Buffer.wrap(array)``. ``get_random_input`` returns host Buffers
* **Breaking:** ``TRTEngine.execute`` runs at the shapes of the submitted Buffers and validates
  every input (dtype, rank, static dims, profile bounds); mismatches raise ``ValueError``.
  Rejected ``set_input_shape`` calls raise. Dynamic engines return outputs at the executed shape
* **Breaking:** ``TRTEngine.raw_exec`` returns device ``Buffer`` views of the outputs instead of
  pointers. Its ``no_warn`` argument is removed
* **Breaking:** ``core.Binding`` wraps a host and a device ``Buffer`` (``host`` / ``device``); its
  fields are read-only properties
* **Breaking:** ``Kernel`` no longer takes ``max_arg_cache``
* **Breaking:** ``yolo_efficient_nms_hook`` moved from ``builder.hooks`` to ``image.hooks``
* **Breaking:** ``QueuedTRTEngine`` and ``ParallelTRTEngines`` are no longer exported from the
  top-level ``trtutils``. Import them from ``trtutils.parallel``
* **Breaking:** ``core.cache`` functions are renamed: ``clear_cache`` is ``clear``,
  ``query_cache`` is ``query`` and ``store_in_cache`` is ``store``
* **Breaking:** ``preprocessor="hybrid"`` and ``HybridPreprocessor`` are removed. Use
  ``preprocessor="cuda", cpu_resize=True`` (CLI ``--preprocessor cuda --cpu_resize``)
* The torchvision classifier wrappers, ``DeiT`` / ``DeiT3``, ``RTDETRv1``, ``RTDETRv2``,
  ``DFINE``, ``DEIM``, ``DEIMv2`` and ``RFDETR`` default to ``antialias=True`` to match upstream.
  Pass ``antialias=False`` for the previous output
* ``build_engine(int8=True)`` without ``data_batcher`` or ``calibration_cache`` attaches no
  calibrator and uses the dynamic ranges set on the network (e.g. by a hook)
* ``read_onnx`` (and so ``build_engine``, ``can_run_on_dla``, ``inspect_onnx_layers``) raises
  ONNX parse failures with the TensorRT parser errors instead of only "Cannot parse ONNX file"
* ``download_model`` logs a license notice per download (``no_warn`` hides it). Download configs
  name their exporter with an ``exporter`` key and may share keys through ``"_defaults"``
* The CLI errors on unrecognized arguments instead of ignoring them (only ``trtexec`` forwards
  unknown arguments)
* Requires ``jetsontools>=1.0.0,<2.0.0``

Performance
^^^^^^^^^^^
* Buffers already on the device skip the host-to-device copy
* CPU preprocessing packs a batch in one pass, and ``TRTPreprocessor`` runs at the submitted
  batch size
* ``cpu_resize=True`` with the CUDA preprocessor can speed up large host images, and the OCR
  models' default CUDA postprocessors overlap the pages of a batch
* Less host work per ``Buffer`` and per ``TRTEngine.raw_exec`` call

Fixed
^^^^^
* ``ImageBatcher`` (and the CLI's INT8 calibration) feeds RGB images, as the image models do at
  inference; it fed BGR, so INT8 engines were calibrated on swapped channels. New ``mean`` /
  ``std`` normalize like the image models; ``bgr=True`` (``--bgr``) keeps BGR for engines that
  swap channels themselves, such as ``Model.build(embed_sst=True)``
* INT8 calibration: no hang when an image fails to load (the batcher raises), no failure with
  zero worker threads on a 1-CPU machine, one reused device buffer instead of a leak per batch
* INT8 calibration casts each batch to the dtype TensorRT reads for its input (float16, and
  int8 inputs as float32), raises ``ValueError`` on a batch smaller than its input, and
  ``build_engine`` raises errors from the batcher instead of TensorRT swallowing them
* ``TRTEngine`` sizes each binding by the bytes its TensorRT format spans (vectorized and DLA
  formats wrote past their bindings or failed to enqueue), allocates dynamic non-batch
  dimensions at the max profile shape, and raises on a rejected enqueue instead of returning
  the previous outputs
* ``TRTEngine`` loaded with ``dla_core`` no longer reads stale data when a device input's
  address is freed and reused (e.g. after ``torch.cuda.empty_cache()``)
* ``TRTEngine(backend=...)`` raises ``ValueError`` at construction when TensorRT lacks the
  backend. ``TRTEngine``, ``CUDAPreprocessor`` and ``TRTPreprocessor`` destroy their stream only
  once; a second ``__del__`` could segfault on Jetson
* Pinned host memory is freed only when nothing references it, fixing a use-after-free
* ``memcpy_host_to_device*`` gathers non-contiguous arrays before copying;
  ``memcpy_device_to_host*`` raises ``ValueError`` on a non-contiguous destination
* ``Kernel.create_args`` cached argument arrays no longer point at freed buffers, and negative
  Python int kernel arguments are packed as int64
* ``QueuedTRTEngine`` / ``ParallelTRTEngines``: a worker error is raised by ``retrieve`` instead
  of hanging it, and an unstopped ``QueuedTRTEngine`` is garbage collected.
  ``get_random_input`` works on float16 inputs
* CPU ``linear`` resize returns (width, height) ratios; they were swapped, which misplaced
  results on non-square inputs
* ``CUDAPreprocessor``: integer ``output_range`` bounds match float bounds, and float16 output
  no longer overruns its buffer (other dtypes raise ``ValueError``)
* ``build_engine`` writes engine files atomically, raises on a tensor-format dtype it cannot set
  (TensorRT 11), no longer enables ``DIRECT_IO`` when tensor formats are given (which failed some
  DLA builds), and with ``default_device="dla"`` and no ``dla_core`` uses DLA core 0
* ``build_dla_engine`` builds models that run fully on the DLA and passes ``optimization_level``
  on. ``can_run_on_dla`` and ``inspect_onnx_layers`` restore the passed ``config``'s device and
  DLA core. ``read_onnx`` raises on a file TensorRT 8.6 parses into an empty network
* ``trtexec``: ``build_engine`` passes every requested precision flag, paths with spaces work,
  and the workspace uses ``--memPoolSize`` on TensorRT 8.4 and later
* ``trtutils build --device`` is passed to ``build_engine``; ``core.cache.clear`` no longer
  raises when the cache directory does not exist
* ``benchmark_engine`` / ``benchmark_engines`` (and ``jetson`` versions): ``warmup=None`` warms up
  as documented, ``iterations < 1`` raises ``ValueError`` up front, and the ``jetson`` versions
  raise a clear ``RuntimeError`` when no tegrastats sample lands inside an inference
* ``register_jit`` functions run Numba-compiled (the ``jit`` extra had no effect). ``JIT``,
  ``NVTX`` and ``LOG.with_level`` / ``LOG.suppress`` restore the prior state when nested, and the
  logger level alone decides what is emitted
* ``CUDAPreprocessor`` with non-default ``threads`` writes the whole output (the SST kernels
  now always run 32x32 blocks; ``threads`` applies to the resize kernels)
* ``build_engine`` with the global timing cache no longer fails on Windows after the build.
  ``identify_quantize_speedups_by_layer`` deletes its temporary engines and timing cache
* NVRTC compile errors include the compiler log, and each compile frees its NVRTC program.
  A failed CUDA graph capture warns and disables graphs instead of raising ``UnboundLocalError``

Removed
^^^^^^^
* ``trtutils.impls`` package: ``impls.yolo.YOLO``, ``ParallelYOLO``, the YOLO variant classes and
  their preprocessors. Use ``image.Detector`` or the ``trtutils.models`` YOLO wrappers
* ``TRTModel``, ``QueuedTRTModel`` and ``ParallelTRTModels``. Use ``TRTEngine`` for raw engines or
  the ``trtutils.image`` models
* ``trtutils yolo`` CLI subcommand. Use ``trtutils detect`` / ``trtutils classify``
* ``TRTEngine.direct_exec``. ``execute`` reads device Buffers in place
* ``cv2ext`` dependency. The helpers trtutils used now live in ``trtutils.image``
  (``draw_bboxes``, ``draw_text``) and the CPU preprocessing/postprocessing modules
* ``direct_io`` (``build_engine``, ``build_dla_engine``, AxoNN ``build_engine``) and the CLI
  ``--direct_io`` flag
* ``update_mean_std`` and ``update_output_range`` on the image preprocessors. Create a new
  preprocessor instead; ``ImageModel.update_mean_std`` and ``ImageModel.update_input_range``
  already do

0.6.1 (2025-06-17)
------------------

Added
^^^^^
* ``core.cuda_free`` and ``core.cuda_host_free`` for freeing CUDA device and host memory
* ``core.allocate_to_device`` and ``core.free_device_ptrs`` for managing CUDA device memory

Fixed
^^^^^
* ``TRTEngine``: Correctly reset input bindings when using ``direct_exec`` or ``raw_exec``

0.6.0 (2025-06-16)
------------------

Added
^^^^^
* TensorRT-based image preprocessing pipeline (``impls.yolo._preprocessors._trt``)
  * Automatically falls back to CUDA or CPU preprocessors when unsupported
* Engine cache utilities (``core.cache``) enabling on-disk reuse of timing caches and faster start-up
* Just-In-Time kernel generation via ``_jit`` module and ``--jit`` CLI flag
* Managed (Unified) CUDA memory option for ``TRTEngine``
* Device-specific DLA core selection through ``--dla-core`` flag
* Faster scale-swap-transpose (SST) CUDA kernel implementation
* Multi-stream and live-webcam demo applications residing in ``demos/``
* Alternative preprocessing methods measured in benchmarking
* Additional verbose / debug CLI flags and richer ``inspect`` command output

Changed
^^^^^^^
* Lazy loading of TensorRT plugins and YOLO preprocessors reduces import overhead
* Default host-side memory allocator uses pagelocked memory for all allocations; managed memory enabled by additional flag.

Fixed
^^^^^
* Resolved occasional overwrite of benchmark result files
* Miscellaneous stability fixes identified by the expanded CI test-suite


0.5.0 (2025-04-24)
------------------

Added
^^^^^
* Comprehensive engine builder subpackage (``builder``) and ``trtutils build`` CLI command
  * Layer-wise progress bar, timing cache support, and INT8 calibration via ``ImageBatcher`` / ``Calibrator``
  * Dedicated DLA build helpers (``builder._dla``) with per-layer precision and chunk-size specification
* Support for TensorRT ``execute_async_v3`` backend
* Unified logging facility exported through ``trtutils.get_logger``
* Extensive benchmarking scripts with automatic documentation generation
* Continuous Integration pipelines and greatly expanded automated test-suite (#40)

Improved
^^^^^^^^
* Enhanced YOLO CLI (image batching, new convenience flags)
* Build and benchmarking documentation now generated automatically in CI
* Utilization of timing caches when building engines with ``trtexec`` for faster rebuilds

Fixed
^^^^^
* Memory leak in ``CUDAPreprocessor`` due to incorrect explicit free call
* Numerous minor bugs uncovered by the new tests


0.4.1 (2025-03-04)
------------------

Added
^^^^^
* core.init_cuda
  * Use to start CUDA if not using a TRTEngine and only the core setup.
* benchmark_engines and jetson.benchmark_engines
  * Can benchmark TRTEngines in concurrently running mode
* Example yolo CLI program
  * Currently only support video file input and display.
* General CLI fixes for trtexec
* Experimental non-pagelocked memory addressing for TRTengines
  * Unstable, should be used with caution. Will be refined in the future
  * Does not provide performance improvement, simply for testing speedup of pagelocked memory utilization. As such, low-priority
* Basic internal profiling setup for YOLO objects.
  * No current public access, but accessible through: (_pre)(_infer)(_post)_profile attributes
  * Only stores last timestamp tuple
  * No end2end method support yet

Fixed
^^^^^
* yolo.CUDAPreprocessor using the wrong block size during resize call
* Various fixes and extensions to ParallelTRTEngines

0.4.0 (2024-12-05)
------------------

Added
^^^^^
* CUDA-based resize kernels

  * Perform linear or letterbox resizing

* core.create_kernel_args and core.Kernel

0.3.4 (2024-11-12)
------------------

Added
^^^^^
* CUDA-based preprocessing for YOLO:

  * Introduced ``CUDAPreprocessor`` and ``CPUPreprocessor``
  * Additional parameters in YOLO constructor and methods:

    * ``conf_thres``
    * ``extra_nms``, ``agnostic_nms``
    * ``resize_method``, ``preprocessing_unit``

* Runtime CUDA kernel generation with NVRTC:

  * Final transform (transpose from HWC to BCHW) reduced from 50ms to 5ms for 1280x1280, achieving a 10x speedup

Improved
^^^^^^^^
* Multi-threading safety:

  * ``ParallelYOLO`` enforces serial deserialization of engine files
  * ``CUDAProcessor`` now serializes initialization
  * Core CUDA/NVRTC calls use mutexes

0.3.3 (2024-10-31)
------------------

Added
^^^^^
* ``impls.yolo.YOLO``:

  * Added ``input_range`` parameter for specifying the input range
  * ``YOLOX`` uses ``[0:255]``, all others use ``[0:1]``

0.3.2 (2024-10-31)
------------------

Added
^^^^^
* Variations of ``impls.yolo.YOLO``: YOLOv7, YOLOv8, YOLOv9, YOLOv10, and YOLOX

Changed
^^^^^^^
* ``impls.yolo.YOLO``:

  * Version inference is now automatic
  * Postprocessing determined from outputs

0.3.1 (2024-10-29)
------------------

Improved
^^^^^^^^
* Outputs from ``impls.yolo.YOLO`` now use standard Python types:

  * Improved compatibility with JIT compilers like ``numba``

0.3.0 (2024-10-25)
------------------

Added
^^^^^
* ``impls.yolo.ParallelYOLO``: Enables running multiple YOLO models simultaneously

Improved
^^^^^^^^
* ``TRTEngine``:

  * Uses async memory copies and execution
  * Implements pagelocked memory on host

Removed
^^^^^^^
* ``backend`` submodule: Deprecated in favor of CUDA Python engines

0.2.3 (2024-10-17)
------------------

Added
^^^^^
* ``jetson.benchmark_engine`` integrated with ``jetsontools > 0.0.3``

Improved
^^^^^^^^
* ``TRTEngine``: Enhanced threading documentation

Fixed
^^^^^
* ``trtexec.build_engine``: Correctly builds for DLA core 0

0.2.2 (2024-10-17)
------------------

Changed
^^^^^^^
* ``TRTEngine``:

  * Uses ``execute_async_v2`` for inference
  * ``core.create_engine`` now creates a ``cudaStream``

0.2.1 (2024-10-16)
------------------

Added
^^^^^
* Locks for TensorRT engine creation and CUDA memory allocation

0.2.0 (2024-10-02)
------------------

Added
^^^^^
* ``benchmark_engine``: Measures engine latency
* Submodules:

  * ``jetson``
  * ``impls``
  * ``impls.yolo``: Supports YOLO variants (V7 to V10)

Changed
^^^^^^^
* ``trtexec.build_from_onnx`` renamed to ``trtexec.build_engine``

0.1.2 (2024-10-10)
------------------

Added
^^^^^
* Async and parallel execution classes:

  * ``QueuedTRTEngine``, ``QueuedTRTModel``
  * ``ParallelTRTEngine``, ``ParallelTRTModel``

0.1.1 (2024-07-30)
------------------

Fixed
^^^^^
* Resolved ``AttributeError`` during deallocation crashes

0.1.0 (2024-07-30)
------------------

Changed
^^^^^^^
* Default ``TRTEngine`` now uses CUDA Python:

  * Improved stability and compatibility
  * Legacy PyCUDA version available via ``trtutils.backends.PyCudaTRTEngine``

0.0.8 (2024-07-21)
------------------

Added
^^^^^
* ``trtexec`` submodule:

  * Locate and run ``trtexec`` commands programmatically

0.0.3 (2024-02-22)
------------------

Fixed
^^^^^
* Correct package detection as fully typed

Improved
^^^^^^^^
* Examples, documentation, and stricter linting/typing

Added
^^^^^
* PyCUDA install script for Linux
