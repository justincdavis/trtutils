.. _tutorials_rtdetrv3:

RT-DETRv3 Tutorial
==================

This tutorial will guide you through using trtutils with RT-DETRv3 models.
We will cover:

1. Downloading ONNX weights from RT-DETRv3
2. Building a TensorRT engine
3. Running inference with the engine
4. Advanced features and optimizations

Downloading ONNX Weights
-------------------------

RT-DETRv3 models can be automatically downloaded and converted to ONNX format using the trtutils CLI:

.. code-block:: bash

    # Download and convert RT-DETRv3 models to ONNX
    # Available models: rtdetrv3_r18, rtdetrv3_r34, rtdetrv3_r50
    $ python3 -m trtutils download --model rtdetrv3_r18 --output rtdetrv3_r18.onnx --imgsz 640 --opset 16

    # For other RT-DETRv3 variants
    $ python3 -m trtutils download --model rtdetrv3_r50 --output rtdetrv3_r50.onnx --imgsz 640 --opset 16

Building TensorRT Engine
------------------------

The model class builds the engine with the build hooks its family needs. It also
sets the input shapes and enables FP16 by default:

.. code-block:: python

    from trtutils.models import RTDETRv3

    RTDETRv3.build("rtdetrv3_r18.onnx", "rtdetrv3_r18.engine")

    # embed_sst=True moves the BGR-to-RGB swap, normalization, and layout
    # conversion into the engine, which then takes uint8 HWC images
    RTDETRv3.build("rtdetrv3_r18.onnx", "rtdetrv3_r18_sst.engine", embed_sst=True)

Building with the CLI or the builder directly skips those hooks, so prefer
the model class where one exists. To build from the ONNX weights directly:

.. code-block:: bash

    # Note we can build directly from the ONNX weights
    # Note: Need to specify the input shapes (namely the batch dimension is
    # left dynamic)
    python3 -m trtutils build \
        --onnx $ONNX_PATH \
        --output $OUTPUT_PATH \
        --fp16 \
        --shape image:1,3,640,640 \
        --shape im_shape:1,2 \
        --shape scale_factor:1,2

Or call the builder directly:

.. code-block:: python

    from trtutils.builder import build_engine

    # Build the engine with FP16 precision
    build_engine(
        onnx="rtdetrv3_r18.onnx",
        output="rtdetrv3_r18.engine",
        fp16=True,
        shapes=[("image", (1, 3, 640, 640)), ("im_shape", (1, 2)), ("scale_factor", (1, 2))],
    )

    # For Jetson devices with DLA support
    build_engine(
        onnx="rtdetrv3_r18.onnx",
        output="rtdetrv3_r18_dla.engine",
        int8=True,  # Orin series optimize for int8
        fp16=True,  # Can use fp16 on Xavier series
        dla_core=0,  # Use DLA core 0
        shapes=[("image", (1, 3, 640, 640)), ("im_shape", (1, 2)), ("scale_factor", (1, 2))],
    )

Running Inference
-----------------

The :py:class:`~trtutils.models.detectors.RTDETRv3` class provides a high-level interface
for running RT-DETRv3 inference:

.. code-block:: python

    import cv2
    from trtutils.models import RTDETRv3

    # Load the RT-DETRv3 model
    model = RTDETRv3("rtdetrv3_r18.engine")

    # Read and process an image
    img = cv2.imread("example.jpg")
    detections = model.end2end(img)

    # Print results
    for bbox, confidence, class_id in detections:
        print(f"Class: {class_id}, Confidence: {confidence}")
        print(f"Bounding Box: {bbox}")
