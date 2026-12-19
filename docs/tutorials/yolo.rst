.. _basic_yolo:

YOLO Basic Usage
================

This tutorial will guide you through using trtutils with YOLO models.
We will cover:

1. Downloading ONNX weights and building a TensorRT engine
2. Running inference with the engine
3. Advanced features like parallel execution and benchmarking

Building TensorRT Engines
-------------------------

Download the ONNX weights with the CLI. Each model name comes from the download
configs; ``--list_models`` prints them all:

.. code-block:: console

    $ python3 -m trtutils download --list_models
    $ python3 -m trtutils download --model yolov8n --output yolov8n.onnx

The model classes download and build from Python. ``build`` adds the NMS and
other hooks the family needs, and reads the image size from the ONNX:

.. code-block:: python

    from trtutils.models import YOLOv8

    YOLOv8.download("yolov8n", "yolov8n.onnx")
    YOLOv8.build("yolov8n.onnx", "yolo.engine")

For an ONNX that already includes NMS, or for full control, use
:py:func:`~trtutils.builder.build_engine`:

.. code-block:: python

    from trtutils.builder import build_engine

    build_engine("yolo.onnx", "yolo.engine", fp16=True)

The :py:func:`~trtutils.trtexec.build_engine` wrapper around ``trtexec`` is also
available (see :py:func:`~trtutils.trtexec.find_trtexec`):

.. code-block:: python

    from trtutils.trtexec import build_engine

    build_engine(
        "yolo.onnx",
        "yolo.engine",
        fp16=True,
        workspace=1024,  # MiB (1GB)
    )

Running YOLO Inference
----------------------

The :py:class:`~trtutils.models.detectors.YOLO` class provides a high-level interface
for running YOLO inference. It handles all the preprocessing and postprocessing
steps automatically.

Example:

.. code-block:: python

    import cv2
    from trtutils.models import YOLO

    # Load the YOLO model
    yolo = YOLO("yolo.engine")

    # Read and process an image
    img = cv2.imread("example.jpg")
    detections = yolo.end2end(img)

    # Print results
    for bbox, confidence, class_id in detections:
        print(f"Class: {class_id}, Confidence: {confidence}")
        print(f"Bounding Box: {bbox}")

Advanced Features
-----------------

Parallel Execution
^^^^^^^^^^^^^^^^^^

You can run multiple YOLO models in parallel using the :py:class:`~trtutils.parallel.image.ParallelDetector` class.
Each model receives its own batch, so the input is a list of batches:

.. code-block:: python

    from trtutils.parallel.image import EngineInfo, ParallelDetector

    # Create a parallel detector over multiple engines
    yolo = ParallelDetector(
        [EngineInfo("yolo1.engine"), EngineInfo("yolo2.engine")],
    )

    # one batch (a list of images) per model
    batches = [[cv2.imread(f"image{i}.jpg")] for i in range(2)]
    results = yolo.end2end(batches)

    # results[model][image] is a list of (bbox, confidence, class_id)
    for i, model_dets in enumerate(results):
        print(f"Results for model {i}:")
        for bbox, confidence, class_id in model_dets[0]:
            print(f"Class: {class_id}, Confidence: {confidence}")
            print(f"Bounding Box: {bbox}")

    # submit/retrieve split end2end into two calls; with postprocess=True
    # retrieve returns the postprocessed tensors that get_detections expects
    yolo.submit(batches, postprocess=True)
    outputs, ratios, paddings = yolo.retrieve()
    results = yolo.get_detections(outputs)

    # or drive a single model
    yolo.submit_model([cv2.imread("image0.jpg")], 0, postprocess=True)
    output, ratios, padding = yolo.retrieve_model(0)
    detections = yolo.get_detections_model(output, 0)

Benchmarking
^^^^^^^^^^^^

You can benchmark YOLO models using the built-in benchmarking utilities.
It is recommended to enable the MAXN power mode and enable jetson_clocks when 
using Jetson devices to get both the fastest and most stable results.

If using Python API:

.. code-block:: python

    from trtutils import benchmark_engine

    # latency.mean is seconds. The CLI prints the same value in milliseconds.
    results = benchmark_engine("yolo.engine", iterations=1000)
    print(f"Average latency: {results.latency.mean * 1000:.2f} ms")
    print(f"Throughput: {1 / results.latency.mean:.2f} FPS")

    # On Jetson devices, you can also measure power consumption.
    # power_draw is milliwatts and energy is millijoules per iteration.
    # The CLI prints watts and joules.
    from trtutils.jetson import benchmark_engine as jetson_benchmark

    results = jetson_benchmark(
        "yolo.engine",
        iterations=1000,
        tegra_interval=1  # More frequent power measurements
    )
    print(f"Average power draw: {results.power_draw.mean / 1000:.2f} W")
    print(f"Mean energy per iteration: {results.energy.mean / 1000:.2f} J")

If using CLI:

.. code-block:: bash

    python3 -m trtutils benchmark -e yolo.engine --iterations 1000 --tegra_interval 1

    # On Jetson devices, you can also measure power consumption by adding the --jetson flag
    # This requires that jetsontools be installed via pip
    # pip install jetsontools
    # This is installed by default as a dependency from 0.6.0 onwards
    python3 -m trtutils benchmark -e yolo.engine --iterations 1000 --tegra_interval 1 --jetson

Troubleshooting
---------------

Common issues and solutions:

1. **ONNX Export Fails**
   - Ensure you're using the correct virtual environment
   - Ensure you have the latest version of ultralytics or other package for YOLO
   - Check if your PyTorch weights are valid

2. **Engine Creation Fails**
   - Ensure you have enough GPU memory (workspace parameter)
   - Check if the ONNX weights are valid
   - Try different ONNX opset versions

3. **Incorrect Detections**
   - Verify the input image preprocessing matches the training
   - Check if the confidence and IoU thresholds are appropriate

4. **Performance Issues**
   - Try enabling FP16 precision
   - On Jetson devices, ensure MAXN power mode and enable jetson_clocks

5. **Dynamic Shape Issues**
   - Always specify the input shape when building the engine (for dynamic input shape models)
   - The shape must match the img-size used during export
   - If you need multiple input sizes, build separate engines 
