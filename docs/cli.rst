.. _cli:

TRTUtils CLI Documentation
==========================

This document provides a comprehensive guide to the TRTUtils command-line interface (CLI).

Overview
--------

TRTUtils provides a command-line interface with several subcommands for working with TensorRT engines and models. The main commands are:

* ``benchmark``: Benchmark a TensorRT engine
* ``build``: Build a TensorRT engine from an ONNX model
* ``build_yolo``: Build a TensorRT engine from an ONNX model with YOLO NMS injection
* ``build_dla``: Build a TensorRT engine with mixed GPU/DLA layers and precision automatically
* ``can_run_on_dla``: Evaluate if a model can run on a DLA and specific layer/chunk compatibility.
* ``classify``: Run image classification on an image
* ``clear_cache``: Clear the trtutils engine cache
* ``detect``: Run object detection on an image or video
* ``download``: Download a model from remote source and convert to ONNX
* ``generate_calibration``: Generate calibration data from images and save to .npy
* ``inspect``: Inspect a TensorRT engine
* ``profile``: Profile a TensorRT engine layer-by-layer
* ``quantize``: Quantize an ONNX model using NVIDIA ModelOpt
* ``research``: Research paper implementations (only present when research modules are available)
* ``trtexec``: Run trtexec with the provided options

Global Options
--------------

These options are available on every command, and may also be given before the subcommand:

* ``--log_level``: Set the log level (choices: DEBUG, INFO, WARNING, ERROR, CRITICAL, upper or lower case; default: INFO)
* ``--verbose``: Enable verbose output
* ``--nvtx``: Enable NVTX markers for profiling with Nsight Systems

``--dla_core`` (DLA core to assign DLA layers of the engine to, default: None) is accepted by
``benchmark``, ``build``, ``build_yolo``, ``build_dla``, ``classify``, ``detect``, and ``profile``,
and by the ``research axonn`` and ``research haxconn`` commands that build or run engines.
``build_dla`` and ``research axonn build`` use core 0 when it is not given.

Only ``trtexec`` forwards unrecognized arguments (to the trtexec binary); any other command
rejects unknown arguments.

Commands
--------

Benchmark
~~~~~~~~~

Benchmark a TensorRT engine to measure its performance metrics.

.. code-block:: console

    # Basic benchmarking
    python3 -m trtutils benchmark --engine model.engine --iterations 2000

    # Jetson benchmarking with energy/power metrics
    python3 -m trtutils benchmark --engine model.engine --jetson --tegra_interval 1

    # Custom warmup iterations (warmup always runs)
    python3 -m trtutils benchmark --engine model.engine --warmup_iterations 200

Options
^^^^^^^

* ``--engine, -e``: Path to the engine file (required)
* ``--iterations, -i``: Number of iterations to measure over (default: 1000)
* ``--jetson, -j``: Use the Jetson-specific benchmarker to record energy and power draw metrics
* ``--tegra_interval``: Milliseconds between each tegrastats sampling for Jetson benchmarking (default: 5)
* ``--warmup_iterations, -wi``: Number of warmup iterations, always run before measuring (default: 10)
* ``--cuda_graph``: Enable CUDA graph capture for the engine (off by default)
* ``--dla_core``: DLA core to run the engine on (default: None)

Output
^^^^^^

The benchmark command will output:
* Latency metrics (mean, median, min, max) in milliseconds
* Energy consumption metrics (if using Jetson) in Joules
* Power draw metrics (if using Jetson) in Watts

Build
~~~~~

Build a TensorRT engine from an ONNX model.

.. code-block:: console

    # Basic FP32 build
    python3 -m trtutils build --onnx model.onnx --output model.engine

    # FP16 build
    python3 -m trtutils build --onnx model.onnx --output model.engine --fp16

    # INT8 build with calibration
    python3 -m trtutils build \
        --onnx model.onnx \
        --output model.engine \
        --int8 \
        --calibration_dir ./calibration_images \
        --input_shape 640 640 3 \
        --input_dtype float32

    # Build with fixed input shapes
    python3 -m trtutils build \
        --onnx model.onnx \
        --output model.engine \
        --shape input:1,3,640,640 \
        --fp16

Options
^^^^^^^

**Required:**

* ``--onnx, -o``: Path to the ONNX model file
* ``--output, -out``: Path to save the TensorRT engine file

**Build Configuration:**

* ``--dla_core``: DLA core for DLA layers (default: None)
* ``--device, -d``: Device to use for the engine (choices: gpu, dla, GPU, DLA; default: gpu)
* ``--workspace, -w``: Workspace size in GB (default: 4.0)
* ``--optimization_level``: TensorRT builder optimization level (0-5). Default is 3.
* ``--shape, -s``: Fix input binding shapes. Format: NAME:dim1,dim2[,dim3...]. Can be specified multiple times for multiple inputs
* ``--fp16``: Quantize the engine to FP16 precision
* ``--fp8``: Enable FP8 precision. Requires compute capability 8.9 or newer
* ``--int8``: Quantize the engine to INT8 precision
* ``--strongly_typed``: Build a strongly-typed network. Precision comes from the ONNX graph (Q/DQ nodes and explicit dtypes). Mutually exclusive with ``--fp16``, ``--int8``, ``--fp8``, and the calibration arguments
* ``--gpu_fallback``: Allow GPU fallback for unsupported layers when building for DLA

**Caching and Optimization:**

* ``--timing_cache, -tc``: Path to store timing cache data, or ``global`` to use the global timing cache in the trtutils cache directory
* ``--calibration_cache, -cc``: Path to store calibration cache data
* ``--cache``: Cache the engine in the trtutils engine cache
* ``--prefer_precision_constraints``: Prefer precision constraints
* ``--reject_empty_algorithms``: Reject empty algorithms
* ``--ignore_timing_mismatch``: Allow different CUDA device timing caches to be used

**Calibration (for INT8):**

* ``--calibration_dir, -cd``: Directory containing images for INT8 calibration
* ``--input_shape, -is``: Input shape in HWC format (height, width, channels)
* ``--input_dtype, -id``: Input data type (choices: float32, float16, int8)
* ``--batch_size, -bs``: Batch size for calibration (default: 8)
* ``--data_order, -do``: Data ordering expected by the network (choices: NCHW, NHWC; default: NCHW)
* ``--max_images, -mi``: Maximum number of images to use for calibration
* ``--resize_method, -rm``: Method to resize images (choices: letterbox, linear; default: letterbox)
* ``--input_scale, -sc``: Input value range (default: [0.0, 1.0])
* ``--bgr``: Calibrate on BGR images instead of RGB, for engines that swap channels themselves

.. note::
   When using INT8 quantization with calibration, you must provide:
   * ``--calibration_dir``: Directory containing calibration images
   * ``--input_shape``: Expected input shape in HWC format
   * ``--input_dtype``: Expected input data type

Build YOLO
~~~~~~~~~~~

Build a TensorRT engine from an ONNX model with YOLO NMS injection. This command automatically injects efficient Non-Maximum Suppression (NMS) operations optimized for YOLO object detection models.

.. code-block:: console

    # Basic YOLO build with NMS
    python3 -m trtutils build_yolo --onnx yolo.onnx --output yolo.engine

    # FP16 YOLO build with custom NMS parameters
    python3 -m trtutils build_yolo \
        --onnx yolo.onnx \
        --output yolo.engine \
        --fp16 \
        --num_classes 80 \
        --conf_threshold 0.25 \
        --iou_threshold 0.45 \
        --top_k 100

    # INT8 YOLO build with calibration and custom NMS
    python3 -m trtutils build_yolo \
        --onnx yolo.onnx \
        --output yolo.engine \
        --int8 \
        --calibration_dir ./calibration_images \
        --input_shape 640 640 3 \
        --input_dtype float32 \
        --num_classes 80 \
        --conf_threshold 0.25 \
        --iou_threshold 0.5 \
        --box_coding center_size

Options
^^^^^^^

This command supports all options from the ``build`` command, plus the following YOLO-specific options:

**YOLO NMS Configuration:**

* ``--num_classes``: Number of classes for NMS (default: 80)
* ``--conf_threshold``: Score threshold for NMS (default: 0.25)
* ``--iou_threshold``: IOU threshold for NMS (default: 0.5)
* ``--top_k``: Top-k boxes for NMS (default: 100)
* ``--box_coding``: Box coding for TRT EfficientNMS (choices: corner, center_size; default: center_size)
* ``--class_agnostic``: Use class-agnostic NMS

.. note::
   The YOLO NMS injection uses TensorRT's EfficientNMS plugin for optimal performance.
   This is particularly useful when converting YOLO models from frameworks that don't
   include optimized NMS operations in the exported ONNX model.

Build DLA
~~~~~~~~~

Build a TensorRT engine for DLA, supporting mixed GPU/DLA layers and precision.

.. code-block:: console

    python3 -m trtutils build_dla \
        --onnx model.onnx \
        --output model.engine \
        --dla_core 0 \
        --max_chunks 1 \
        --min_layers 20 \
        --calibration_dir ./calibration_images \
        --input_shape 640 640 3 \
        --input_dtype float32 \
        --batch_size 8 \
        --data_order NCHW \
        --resize_method letterbox \
        --input_scale 0.0 1.0

Options
^^^^^^^

**Required:**

* ``--onnx, -o``: Path to the ONNX model file
* ``--output, -out``: Path to save the TensorRT engine file
* ``--calibration_dir, -cd``: Directory containing images for calibration (required for DLA)
* ``--input_shape, -is``: Input shape in HWC format (required for DLA)
* ``--input_dtype, -id``: Input data type (required for DLA)

**DLA Configuration:**

* ``--dla_core``: DLA core to build for (default: 0)
* ``--max_chunks``: Maximum number of DLA chunks to assign (default: 1)
* ``--min_layers``: Minimum number of layers in a chunk to be assigned to DLA (default: 20)
* ``--fp8``: Enable FP8 precision for GPU layers. Requires compute capability 8.9 or newer
* ``--strongly_typed``: Build from a pre-quantized ONNX (Q/DQ nodes). Skips calibration; precision comes from the graph

**Other options:** Same as the ``build`` command for calibration, caching, and optimization settings. ``--device``, ``--fp16``, ``--int8``, and ``--gpu_fallback`` belong to ``build`` and ``build_yolo``, not ``build_dla``. Calibration (``--calibration_dir``, ``--input_shape``, ``--input_dtype``) is required unless ``--strongly_typed`` is set.

Can Run on DLA
~~~~~~~~~~~~~~

Evaluate if a model can run on a DLA (Deep Learning Accelerator).

.. code-block:: console

    # Basic compatibility check
    python3 -m trtutils can_run_on_dla --onnx model.onnx

    # Detailed layer information
    python3 -m trtutils can_run_on_dla --onnx model.onnx --verbose_layers

    # Detailed chunk information
    python3 -m trtutils can_run_on_dla --onnx model.onnx --verbose_chunks

    # Full detailed output
    python3 -m trtutils can_run_on_dla --onnx model.onnx --verbose_layers --verbose_chunks

Options
^^^^^^^

* ``--onnx, -o``: Path to the ONNX model file (required)
* ``--verbose_layers``: Print detailed information about each layer's DLA compatibility
* ``--verbose_chunks``: Print detailed information about layer chunks and their device assignments

Output
^^^^^^

The command will output:

* Whether the model is fully DLA compatible
* The percentage of layers that are compatible with DLA
* If ``--verbose_layers`` is enabled:

  * Detailed information about each layer including name, type, precision, and metadata
  * DLA compatibility status for each layer

* If ``--verbose_chunks`` is enabled:

  * Number of layer chunks found
  * For each chunk:

    * Start and end layer indices
    * Number of layers in the chunk
    * Device assignment (DLA or GPU)

Classify
~~~~~~~~

Run image classification on an image with comprehensive configuration options.

.. code-block:: console

    # Basic image classification
    python3 -m trtutils classify --engine model.engine --input image.jpg --show

    # With warmup and custom configuration
    python3 -m trtutils classify \
        --engine model.engine \
        --input image.jpg \
        --warmup \
        --warmup_iterations 20 \
        --preprocessor cuda \
        --input_range 0.0 1.0 \
        --pagelocked_mem \
        --verbose

Options
^^^^^^^

**Required:**

* ``--engine, -e``: Path to the TensorRT engine file
* ``--input, -i``: Path to the input image file

**Preprocessing:**

* ``--input_range, -r``: Input value range (default: [0.0, 1.0])
* ``--preprocessor, -p``: Preprocessor to use (choices: cpu, cuda, trt, dla0, dla1; default: cuda)
* ``--cpu_resize`` / ``--no_cpu_resize``: Always / never resize on the CPU, leaving the rest of the
  preprocessing to the preprocessor (default: only images the preprocessor cannot resize)
* ``--resize_method, -rm``: Method to resize images (choices: letterbox, linear, center_crop, pad; default: letterbox)
* ``--crop_pct``: Fraction of the resized image kept by ``center_crop`` (default: 0.875)
* ``--antialias``: Antialias downscales with a tent filter as wide as the scale factor, as PIL
  ``BILINEAR`` and torchvision ``antialias=True`` do (default: off)

**Memory and Performance:**

* ``--warmup``: Perform warmup iterations
* ``--warmup_iterations, -wi``: Number of warmup iterations (default: 10)
* ``--pagelocked_mem``: Use pagelocked memory for CUDA operations
* ``--unified_mem``: Use unified memory for CUDA operations
* ``--no_warn``: Suppress warnings from TensorRT

**Display:**

* ``--dla_core``: DLA core to run the engine on (default: None)
* ``--show``: Show the classification results (opens display window)

Output
^^^^^^

The command will output:
* Classification result (class index and confidence score)
* Timing information for each stage:

  * Preprocessing time in milliseconds
  * Inference time in milliseconds
  * Postprocessing time in milliseconds
  * Classification parsing time in milliseconds

Detect
~~~~~~

Run object detection on an image or video with comprehensive configuration options.

.. code-block:: console

    # Basic image inference
    python3 -m trtutils detect --engine model.engine --input image.jpg --show

    # Video inference with custom thresholds
    python3 -m trtutils detect \
        --engine model.engine \
        --input video.mp4 \
        --conf_thres 0.25 \
        --nms_iou_thres 0.45 \
        --preprocessor cuda \
        --show

    # Advanced configuration
    python3 -m trtutils detect \
        --engine model.engine \
        --input image.jpg \
        --warmup \
        --warmup_iterations 20 \
        --pagelocked_mem \
        --extra_nms \
        --agnostic_nms \
        --verbose

Options
^^^^^^^

**Required:**

* ``--engine, -e``: Path to the TensorRT engine file
* ``--input, -i``: Path to the input image or video file

**Detection Configuration:**

* ``--conf_thres, -c``: Confidence threshold for detections (default: 0.1)
* ``--nms_iou_thres``: NMS IOU threshold for detections (default: 0.5)
* ``--extra_nms``: Perform additional CPU-side NMS
* ``--agnostic_nms``: Perform class-agnostic NMS

**Preprocessing:**

* ``--input_range, -r``: Input value range (default: [0.0, 1.0])
* ``--preprocessor, -p``: Preprocessor to use (choices: cpu, cuda, trt, dla0, dla1; default: cuda)
* ``--cpu_resize`` / ``--no_cpu_resize``: Always / never resize on the CPU, leaving the rest of the
  preprocessing to the preprocessor (default: only images the preprocessor cannot resize)
* ``--resize_method, -rm``: Method to resize images (choices: letterbox, linear; default: letterbox)
* ``--antialias``: Antialias downscales with a tent filter as wide as the scale factor, as PIL
  ``BILINEAR`` and torchvision ``antialias=True`` do (default: off)

**Memory and Performance:**

* ``--warmup``: Perform warmup iterations
* ``--warmup_iterations, -wi``: Number of warmup iterations (default: 10)
* ``--pagelocked_mem``: Use pagelocked memory for CUDA operations
* ``--unified_mem``: Use unified memory for CUDA operations
* ``--no_warn``: Suppress warnings from TensorRT

**Display:**

* ``--dla_core``: DLA core to run the engine on (default: None)
* ``--show``: Show the detections (opens display window)

Output
^^^^^^

The command will output timing information for each stage:
* Preprocessing time in milliseconds
* Inference time in milliseconds
* Postprocessing time in milliseconds
* Detection parsing time in milliseconds

Download
~~~~~~~~

Download a model from remote source and convert to ONNX format. This command supports automatic downloading and conversion of various YOLO and DETR models.

.. code-block:: console

    # Download YOLOv8n
    python3 -m trtutils download --model yolov8n --output yolov8n.onnx

    # Download YOLOv11m with custom settings
    python3 -m trtutils download --model yolov11m --output yolov11m.onnx --imgsz 640 --opset 17

    # Download YOLOX small model
    python3 -m trtutils download --model yoloxs --output yoloxs.onnx --imgsz 640 --opset 17

    # Download YOLOv10n at batch 8, or with a dynamic batch dimension
    python3 -m trtutils download --model yolov10n --output yolov10n_b8.onnx --batch 8
    python3 -m trtutils download --model yolov10n --output yolov10n_dyn.onnx --dynamic

    # Download RT-DETRv1 model
    python3 -m trtutils download --model rtdetrv1_r18 --output rtdetrv1.onnx

    # Download YOLOE with its classes (text prompts) baked in; also writes yoloe.classes.txt
    python3 -m trtutils download --model yoloe-11s-seg --output yoloe.onnx --classes person car "traffic light"

Options
^^^^^^^

**Required** (not needed with ``--list_models``):

* ``--model``: Name of the model to download. See :ref:`Supported Models <models>` for available models
* ``--output``: Path to save the ONNX model file

**Optional:**

* ``--list_models``: Print the model names ``--model`` accepts and exit
* ``--opset``: ONNX opset version to use (default: 17)
* ``--imgsz``: Image size to use for the model: one value for a square image, or two values
  ``HEIGHT WIDTH`` (for example ``--imgsz 256 128``). Only exporters that support it accept a
  non-square size; the others raise an error (default: the model's own size, usually 640)
* ``--classes``: Class names (text prompts) to bake into an open-vocabulary model (YOLOE
  text-prompt models), in class id order; quote names with spaces. The names are also
  written next to the ONNX as ``<output stem>.classes.txt``. Defaults to the 80 COCO names;
  other models raise an error. Changing the classes needs a new export and engine
* ``--batch``: Export at a fixed batch size (default: 1). Supported by the Ultralytics
  models, YOLOv10/12/13, and torchvision classifiers; other families raise an error
* ``--dynamic``: Export with a symbolic batch dimension so one ONNX builds engines for a
  range of batch sizes (Ultralytics and YOLOv10/12/13 also leave height and width
  symbolic). Cannot be combined with ``--batch``. Torchvision classifiers and DINOv3 export
  dynamic by default
* ``--simplify``: Simplify the exported ONNX. With no arguments, runs polygraphy then
  onnxslim. Name tools and order explicitly, for example
  ``--simplify polygraphy onnxslim onnxsim``
* ``--no_cache``: Do not cache downloaded weights, repositories, or uv packages
* ``--requirements_export``: Write ``uv pip freeze`` of the exporter environment to this path

Supported Models
^^^^^^^^^^^^^^^^

**YOLO Models:**

* YOLOv7: All variants with pretrained weights
* YOLOv8: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x (via Ultralytics)
* YOLOv9: All variants with pretrained weights
* YOLOv10: All variants with pretrained weights
* YOLOv11: yolov11n, yolov11s, yolov11m, yolov11l, yolov11x (via Ultralytics)
* YOLOv12: All variants with pretrained weights
* YOLOv13: yolov13n, yolov13s, yolov13l, yolov13x
* YOLOX: yoloxn, yoloxt, yoloxs, yoloxm, yoloxl, yoloxx, yolox_darknet

**DETR Models:**

* RT-DETRv1, RT-DETRv2, RT-DETRv3: Multiple configurations
* RT-DETRv4: rtdetrv4_s, rtdetrv4_m, rtdetrv4_l, rtdetrv4_x
* D-FINE: Multiple configurations
* DEIM: Multiple configurations
* DEIMv2: deimv2_atto, deimv2_femto, deimv2_pico, deimv2_n, deimv2_s, deimv2_m, deimv2_l, deimv2_x
* RF-DETR: rfdetr_n, rfdetr_s, rfdetr_m, rfdetr_l

**Open-vocabulary Models:**

* YOLOE: yoloe-v8{s,m,l}-seg, yoloe-11{s,m,l}-seg, yoloe-26{n,s,m,l,x}-seg, each also as a
  prompt-free ``-pf`` model (via Ultralytics). ``--classes`` sets the prompts of the
  text-prompt models

Notes
^^^^^

* The download process will create a temporary virtual environment to handle dependencies
* Each download logs the license of the model's weights; copyleft (GPL-3.0, AGPL-3.0) and
  non-commercial licenses get a louder notice. See :ref:`Supported Models <models>` for the per-family list
* RT-DETRv3 and RT-DETRv4 are fixed at 640; RF-DETR is fixed per variant (rfdetr_n 384, rfdetr_s 512, rfdetr_m 576,
  rfdetr_l 704)
* DEIMv2 is fixed per variant (deimv2_atto 320, deimv2_femto 416, all others 640)

Inspect
~~~~~~~

Inspect a TensorRT engine for metadata and IO information.

.. code-block:: console

    # Basic inspection
    python3 -m trtutils inspect --engine model.engine

    # Verbose inspection
    python3 -m trtutils inspect --engine model.engine --verbose

Options
^^^^^^^

* ``--engine, -e``: Path to the engine file (required)

Output
^^^^^^

The inspect command will output:
* Engine size in MB
* Max batch size
* Input and output tensor names, shapes, data types, and formats

Profile
~~~~~~~

Profile a TensorRT engine layer-by-layer.

.. code-block:: console

    # Basic profiling
    python3 -m trtutils profile --engine model.engine --output profile.json

    # Jetson profiling with per-layer power and energy
    python3 -m trtutils profile --engine model.engine --output profile.json --jetson

Options
^^^^^^^

* ``--engine, -e``: Path to the engine file (required)
* ``--output, -o``: Path to save the JSON profiling results (required)
* ``--iterations, -i``: Number of profiling iterations (default: 100, or 10000 with ``--jetson``)
* ``--warmup``: Perform warmup iterations before profiling
* ``--warmup_iterations, -wi``: Number of warmup iterations (default: 10)
* ``--save_raw``: Include raw timing values in the JSON output
* ``--jetson``: Measure per-layer power and energy, defaults to 10000 iterations
* ``--tegra_interval``: Milliseconds between tegrastats samples, Jetson only (default: 5)
* ``--dla_core``: DLA core to run the engine on (default: None)

Quantize
~~~~~~~~

Quantize an ONNX model using NVIDIA ModelOpt. Requires the ``quantize`` extra.

.. code-block:: console

    # INT8 quantization
    python3 -m trtutils quantize --onnx model.onnx --output model_int8.onnx \
        --calibration_data calib.npy

    # FP8 quantization with entropy calibration
    python3 -m trtutils quantize --onnx model.onnx --output model_fp8.onnx \
        --calibration_data calib.npy --quantize_mode fp8 --calibration_method entropy

Options
^^^^^^^

* ``--onnx, -o``: Path to the ONNX model file (required)
* ``--output, -out``: Path to save the quantized ONNX model (required)
* ``--calibration_data, -cf``: Path to the calibration ``.npy`` file (required)
* ``--quantize_mode, -qm``: Quantization mode (choices: int4, int8, fp8; default: int8)
* ``--calibration_method, -cm``: Calibration method (choices: max, entropy, percentile, mse; default: max)
* ``--calibrate_per_node``: Calibrate per node instead of per tensor

Generate Calibration
~~~~~~~~~~~~~~~~~~~~

Generate a calibration ``.npy`` file from a directory of images, for use with
``quantize`` or the INT8 build commands.

.. code-block:: console

    python3 -m trtutils generate_calibration --calibration_dir images/ \
        --input_shape 640 640 3 --input_dtype float32 --output calib.npy

Options
^^^^^^^

* ``--output, -out``: Path to save the calibration ``.npy`` file (required)
* ``--calibration_dir, -cd``: Directory containing images for calibration
* ``--input_shape, -is``: Input shape in HWC format (height, width, channels)
* ``--input_dtype, -id``: Input data type (choices: float32, float16, int8)
* ``--batch_size, -bs``: Batch size for calibration (default: 8)
* ``--data_order, -do``: Data ordering expected by the network (choices: NCHW, NHWC; default: NCHW)
* ``--max_images, -mi``: Maximum number of images to use
* ``--resize_method, -rm``: Method to resize images (choices: letterbox, linear; default: letterbox)
* ``--input_scale, -sc``: Input value range (default: 0.0 1.0)
* ``--bgr``: Calibrate on BGR images instead of RGB, for engines that swap channels themselves

Clear Cache
~~~~~~~~~~~

Clear the trtutils engine cache.

.. code-block:: console

    python3 -m trtutils clear_cache

Options
^^^^^^^

* ``--no_warn``: Suppress the warning about clearing the cache

Research
~~~~~~~~

Research paper implementations from :mod:`trtutils.research`. The subcommand is
only registered when research modules are available, and each module provides
its own subcommands (``axonn``, ``drift``, ``haxconn``, ``shift``).

.. code-block:: console

    # list the available research modules
    python3 -m trtutils research

AxoNN
^^^^^

:mod:`trtutils.research.axonn` builds an energy-aware GPU/DLA engine: it fixes dynamic
dimensions in the ONNX, profiles per-layer latency and energy on GPU and DLA, and solves for
an energy-optimal GPU/DLA schedule. ``axonn build`` accepts the ``build`` command's common
options (``--onnx``, ``--output``, ``--timing_cache``, ``--calibration_cache``, ``--workspace``,
``--optimization_level``, ``--shape``, ``--prefer_precision_constraints``,
``--reject_empty_algorithms``, ``--ignore_timing_mismatch``, ``--cache``), the calibration
options, and ``--dla_core`` (default: 0). Without ``--calibration_dir``, synthetic calibration
batches are used.

.. code-block:: console

    python3 -m trtutils research axonn build \
        --onnx model.onnx --output model.engine --dla_core 0 \
        --energy_ratio 0.8 --max_transitions 1

``build`` options:

* ``--energy_target``: Energy consumption target in millijoules per inference; overrides
  ``--energy_ratio`` (default: None)
* ``--energy_ratio``: Fraction of the GPU-only baseline energy used as the target, 0.0-1.0;
  lower values push more layers to the DLA (default: 0.8)
* ``--max_transitions``: Maximum GPU/DLA transitions (default: 1)
* ``--profile_iterations``: Profiling iterations (default: 1000)
* ``--warmup_iterations``: Warmup iterations (default: 50)
* ``--num_batches``: Synthetic calibration batches, used when no ``--calibration_dir`` is
  given (default: 10)

SHIFT
^^^^^

:mod:`trtutils.research.shift` characterizes (model, accelerator) pairs and runs the
SHIFT scheduler over a video. ``--model NAME ENGINE [DLA_CORE]`` is repeated once per
pair; give ``DLA_CORE`` for engines with DLA layers.

.. code-block:: console

    # characterize on labeled images (YOLO-format .txt labels, one per image stem)
    python3 -m trtutils research shift characterize \
        --model yolov10n_gpu yolov10n.engine \
        --model yolov10n_dla yolov10n_dla.engine 0 \
        --images val/images --labels val/labels --output traits.json

    # run SHIFT over a video
    python3 -m trtutils research shift run \
        --model yolov10n_gpu yolov10n.engine \
        --model yolov10n_dla yolov10n_dla.engine 0 \
        --characterization traits.json --input video.mp4

``characterize`` options:

* ``--model``: A pair as ``NAME ENGINE [DLA_CORE]``, repeated (required)
* ``--images``: Directory of images (required)
* ``--labels``: Directory of YOLO-format labels; a missing file means no objects (required)
* ``--output``: JSON file for the characterization (required)
* ``--iterations``: Benchmark iterations per pair (default: 1000)
* ``--warmup_iterations``: Benchmark warmup iterations per pair (default: 50)

``run`` options:

* ``--model``: A pair as ``NAME ENGINE [DLA_CORE]``, repeated (required)
* ``--characterization``: JSON file from ``characterize`` (required)
* ``--input``: Video or image file (required)
* ``--preset``: ``paper`` (default) or ``shiftdetector`` hyperparameters
* ``--memory_budget``: Memory budget in MB; pairs then load on demand (default: load all)
* ``--accuracy_threshold``, ``--momentum``, ``--distance_threshold``, ``--accuracy_weight``,
  ``--energy_weight``, ``--latency_weight``, ``--similarity``, ``--confidence_metric``,
  ``--accuracy_metric``, ``--num_bins``, ``--outlier_percentile``, ``--min_connects``:
  override one ``ShiftConfig`` field of the preset

DRIFT
^^^^^

:mod:`trtutils.research.drift` characterizes detection models and runs DRIFT over a
video: each frame's high-priority region (the padded box around the previous frame's
``--priority`` classes) runs on a GPU model while the packed rest of the frame runs on a
second model, concurrently when it is on a DLA. ``--model NAME ENGINE [DLA_CORE]`` is
repeated once per model; give ``DLA_CORE`` for DLA engines (CUDA graphs are then off).

.. code-block:: console

    # characterize on labeled images (YOLO-format .txt labels with class ids)
    python3 -m trtutils research drift characterize \
        --model yolov10m_1280 yolov10m_1280.engine \
        --model yolov10n_640 yolov10n_640.engine \
        --model yoloxs_480_dla yoloxs_480_dla.engine 0 \
        --input_range yoloxs_480_dla 0 255 \
        --images val/images --labels val/labels \
        --latency_input video.mp4 --output traits.json

    # run DRIFT over a video with people (COCO class 0) as the high-priority class
    python3 -m trtutils research drift run \
        --model yolov10m_1280 yolov10m_1280.engine \
        --model yolov10n_640 yolov10n_640.engine \
        --model yoloxs_480_dla yoloxs_480_dla.engine 0 \
        --input_range yoloxs_480_dla 0 255 \
        --characterization traits.json --input video.mp4 --priority 0

``characterize`` options:

* ``--model``: A model as ``NAME ENGINE [DLA_CORE]``, repeated (required)
* ``--input_range``: A model's input range as ``NAME LOW HIGH``, repeated (default: 0 1)
* ``--images``: Directory of images (required)
* ``--labels``: Directory of YOLO-format labels with class ids; a missing file means no
  objects (required)
* ``--output``: JSON file for the characterization (required)
* ``--latency_input``: Video or image for the latency loops (default: the first labeled images)
* ``--latency_frames``: Frames the latency loops cycle through, from ``--latency_input`` or the
  labeled images (default: 30)
* ``--prefetch``: Labeled images decoded ahead in the background (default: 4)
* ``--prefetch_workers``: Background threads decoding labeled images (default: 2)
* ``--iterations``: Timed calls per model and per GPU+DLA pair (default: 200)
* ``--warmup_iterations``: Untimed calls before each timing loop (default: 20)
* ``--iou_threshold``: IoU for a detection to match a label (default: 0.5)

``run`` options:

* ``--model``, ``--input_range``: as for ``characterize``
* ``--characterization``: JSON file from ``characterize`` (required)
* ``--input``: Video or image file (required)
* ``--priority``: High-priority class ids (required)
* ``--baseline``: Baseline GPU model (default: the GPU model with the highest mean F1)
* ``--seed``: Seed of the frame packer's sampler
* ``--preset``: ``paper`` (default) or ``upstream`` hyperparameters
* one flag per ``DriftConfig`` field (``--hp_padding``, ``--grid_divisor``,
  ``--lp_accuracy_goal``, ``--dense_groups``, ...; booleans as ``--hp_square`` /
  ``--no_hp_square``) overrides that field of the preset

HaX-CoNN
^^^^^^^^

:mod:`trtutils.research.haxconn` schedules several DNNs that run concurrently on the GPU
and a DLA: each DNN is split into layer groups, and every group is mapped to an
accelerator so that the slowest DNN finishes first, accounting for GPU/DLA transition
costs and the memory contention between the two accelerators. Memory throughput is read
from tegrastats, which needs root or passwordless sudo; lock the clocks
(``sudo jetson_clocks``) before characterizing.

.. code-block:: console

    # characterize each DNN (INT8, as in the paper's Orin experiments)
    python3 -m trtutils research haxconn characterize \
        --onnx resnet34.onnx --output resnet34.json --int8 --memory --max_groups 12
    python3 -m trtutils research haxconn characterize \
        --onnx vgg16.onnx --output vgg16.json --int8 --memory --max_groups 12

    # calibrate the GPU/DLA contention model once per board
    python3 -m trtutils research haxconn calibrate --output calibration.json --int8

    # solve, then run the schedule next to the naive baselines
    python3 -m trtutils research haxconn solve \
        --model resnet34 resnet34.json --model vgg16 vgg16.json \
        --calibration calibration.json --output schedule.json
    python3 -m trtutils research haxconn run \
        --model resnet34 resnet34.onnx resnet34.json \
        --model vgg16 vgg16.onnx vgg16.json \
        --calibration calibration.json --schedule schedule.json --baselines

    # D-HaX-CoNN: build every engine a schedule can use, then change the running set
    python3 -m trtutils research haxconn prebuild \
        --model resnet34 resnet34.onnx resnet34.json \
        --model vgg16 vgg16.onnx vgg16.json --engine_dir engines
    python3 -m trtutils research haxconn dynamic \
        --model resnet34 resnet34.onnx resnet34.json \
        --model vgg16 vgg16.onnx vgg16.json --calibration calibration.json \
        --engine_dir engines --build prebuilt \
        --workload resnet34,vgg16 --workload resnet34 --period 10 --output timeline.json

``characterize`` options (plus ``--dla_core``):

* ``--onnx``: The ONNX model, with static shapes (required)
* ``--output``: JSON file for the traits (required)
* ``--max_groups``: Most layer groups to keep (default: every transition point)
* ``--iterations`` / ``--warmup_iterations``: Timed and untimed runs per group engine
  (default: 200 / 20)
* ``--workspace``: TensorRT workspace in GiB (default: 4.0)
* ``--timing_cache``: Timing cache shared by the builds
* ``--int8``: Measure INT8 instead of FP16 engines
* ``--memory``: Measure memory throughput, needed for contention-aware scheduling
* ``--memory_seconds``: Memory sampling per group engine (default: 1.5)

``calibrate`` options (plus ``--dla_core``):

* ``--output``: JSON file for the calibration (required)
* ``--sizes`` / ``--kernels``: Probe input and kernel sizes (default: 64 128 192 256 / 1 3)
* ``--seconds``: Seconds per measurement (default: 1.5)
* ``--int8``: Run the probes in INT8

``solve`` options:

* ``--model``: A DNN as ``NAME TRAITS``, repeated (required)
* ``--calibration``: JSON file from ``calibrate``; needed unless ``--contention none``
* ``--output``: JSON file for the schedule
* ``--preset``: ``paper`` (default) or ``upstream`` hyperparameters
* one flag per ``HaxConnConfig`` field (``--objective``, ``--contention``,
  ``--max_transitions``, ``--solver``, ``--time_budget``, ``--latency_metric``,
  ``--memory_metric``, ``--update_ms``) overrides that field of the preset; ``none`` lifts
  the transition limit or the time budget, or switches on every improvement

``run`` options (plus ``--dla_core``):

* ``--model``: A DNN as ``NAME ONNX TRAITS``, repeated (required)
* ``--calibration``, ``--preset`` and the config flags: as for ``solve``
* ``--schedule``: JSON file from ``solve`` (default: solve first)
* ``--engine_dir``: Directory that keeps the built engines (default: temporary)
* ``--iterations`` / ``--warmup_iterations``: Timed and untimed rounds (default: 200 / 20)
* ``--baselines``: Also run the GPU-only and naive GPU/DLA schedules
* ``--dynamic``: D-HaX-CoNN, start on a naive schedule and switch as better ones are found

``prebuild`` options (plus ``--dla_core``):

* ``--model``: A DNN as ``NAME ONNX TRAITS``, repeated (required)
* ``--engine_dir``: Directory for the engines, the runtime's (required)
* ``--max_transitions``: Transition limit of the config the runtime uses (default: 1)
* ``--workspace`` / ``--timing_cache``: As for ``characterize``

``dynamic`` options (plus ``--dla_core``), D-HaX-CoNN on a changing set of DNNs:

* ``--model``: A DNN as ``NAME ONNX TRAITS``, repeated (required)
* ``--workload``: DNNs that run together, comma-separated, repeated; they run in order
  (required)
* ``--period`` / ``--cycles``: Seconds per workload and passes over the sequence
  (default: 10 / 1)
* ``--calibration``, ``--preset`` and the config flags: as for ``solve``
* ``--engine_dir``: Directory that keeps the engines (default: temporary)
* ``--prebuild``: Build every engine a schedule can use before running
* ``--build``: ``background`` (default) builds a better schedule's engines while running;
  ``prebuilt`` only switches to schedules whose engines exist
* ``--solver_core``: CPU core the solver thread is pinned to
* ``--output``: JSON file with every round and a summary per workload: first and final
  schedule and latency, time to the final schedule, and the final schedule's latency while
  the solver runs and after

TRTExec
~~~~~~~

Run trtexec with the provided options. This command passes all arguments directly to the native trtexec binary.

.. code-block:: console

    # Build engine with trtexec
    python3 -m trtutils trtexec --onnx=model.onnx --saveEngine=model.engine --fp16

    # Benchmark with trtexec
    python3 -m trtutils trtexec --loadEngine=model.engine --iterations=1000

Options
^^^^^^^

All standard trtexec options are supported. Refer to the TensorRT documentation for complete trtexec usage.

Parent Parser Organization
--------------------------

The CLI is organized using parent parsers to avoid duplication:

* **general_parser**: ``--log_level``, ``--verbose``, ``--nvtx`` (every command)
* **dla_parser**: ``--dla_core``
* **build_common_parser**: ``--onnx``, ``--output``, ``--timing_cache``, ``--workspace``, optimization flags
* **build_device_parser**: ``--device``, ``--gpu_fallback``, ``--fp16``, ``--fp8``, ``--int8``, ``--strongly_typed`` (``build`` and ``build_yolo``)
* **calibration_parser**: Calibration options for INT8 quantization
* **warmup_parser**: ``--warmup``; a separate parser provides ``--warmup_iterations``
* **memory_parser**: Memory management options ``--pagelocked_mem``, ``--unified_mem``, ``--no_warn``
* **cpu_resize_parser** and **antialias_parser**: ``--cpu_resize`` / ``--no_cpu_resize`` and ``--antialias`` (``detect`` and ``classify``)

This organization ensures consistency across commands and reduces code duplication while maintaining comprehensive parameter coverage.
