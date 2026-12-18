.. _usage:

Usage Guide
===========

This section provides detailed documentation for using trtutils. For step-by-step
tutorials, see the :ref:`Tutorial Overview <tutorial_overview>` section.

Core Components
---------------

The main components of trtutils are:

- :py:class:`~trtutils.TRTEngine`: runs any TensorRT engine, with async_v2 and async_v3
  backends, CUDA graphs, and pagelocked or unified memory.
- :py:class:`~trtutils.core.Buffer`: the input type of the engine, one typed allocation on the
  host or the device. ``Buffer.wrap`` views NumPy and CUDA arrays without copying.
- :py:mod:`trtutils.image`: task models built on ``ImageModel``, including ``Detector``,
  ``Classifier``, ``Segmenter``, ``SemanticSegmenter``, ``PoseEstimator``, ``OBBDetector``,
  ``DepthEstimator``, ``FeatureExtractor``, ``HandInteractionDetector``, ``ImageRestorer``,
  ``OCR`` and ``PromptableSegmenter``, plus ``SAHI`` for sliced inference. They share the
  preprocessors (CPU, CUDA, TensorRT, DLA) and postprocessors.
- :py:mod:`trtutils.models`: pre-configured wrappers such as ``YOLOv8``, ``RTDETRv2``,
  ``RFDETR`` and ``DepthAnythingV2``. Each subclasses a task model and adds ``download()``
  and ``build()``. ``YOLO`` and ``DETR`` are the generic detector wrappers the family
  classes are built on.
- :py:mod:`trtutils.builder`: ``build_engine`` and the DLA, calibration, and ONNX helpers.
- :py:mod:`trtutils.download`: model download and ONNX export, also available through
  ``trtutils download``.
- :py:mod:`trtutils.inspect`: ``inspect_engine``, ``inspect_onnx_layers`` and
  ``inspect_placement`` (where layers run, DLA or GPU).
- :py:mod:`trtutils.profiling`: per-layer profiling with ``profile_engine``. Engine
  throughput is measured with ``benchmark_engine``.
- :py:mod:`trtutils.jetson`: Jetson benchmarking and profiling with power and energy metrics.
- :py:mod:`trtutils.parallel`: ``ParallelTRTEngines`` and ``QueuedTRTEngine`` for running
  engines concurrently.

For detailed tutorials on using these components, see:

- :ref:`Basic Usage Tutorial <tutorials_basic>`
- :ref:`Advanced Usage Tutorial <tutorials_advanced>`
- :ref:`YOLO Tutorials <tutorials_yolo>`
- :ref:`Supported Models <models>`

Guides
------

.. toctree::
   :maxdepth: 1

   Image Preprocessing and Postprocessing <image_preprocessing>
   Engine Execution and Memory <engine_memory>
   Input and Output Schemas <output_schemas>
   Embedding Preprocessing in the Engine <embed_sst>
   NVTX Profiling and FLAGS <nvtx_flags>
   Strongly-Typed Networks <strongly_typed>
   Jetson Performance <jetson_performance>

API Reference
-------------

.. toctree::
   :maxdepth: 1
   :caption: Contents:

   Core API <../source/trtutils.core>
   Image API <../source/trtutils.image>
   Models API <../source/trtutils.models>
   Builder API <../source/trtutils.builder>
   Download API <../source/trtutils.download>
   Inspect API <../source/trtutils.inspect>
   Profiling API <../source/trtutils.profiling>
   Parallel API <../source/trtutils.parallel>
   Jetson Utilities <../source/trtutils.jetson>
   TensorRT Executable <../source/trtutils.trtexec>

Additional Resources
--------------------

- :ref:`Tutorial Overview <tutorial_overview>`: Step-by-step guides
- :ref:`Examples <examples>`: Code examples and demos
- :ref:`Changelog <changelog>`: Version history and changes
