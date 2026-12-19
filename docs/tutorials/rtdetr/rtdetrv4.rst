.. _tutorials_rtdetrv4:

RT-DETRv4 Tutorial
==================

This tutorial will guide you through using trtutils with RT-DETRv4 models.
We will cover:

1. Downloading ONNX weights from RT-DETRv4
2. Building a TensorRT engine
3. Running inference with the engine
4. Advanced features and optimizations

Downloading ONNX Weights
-------------------------

RT-DETRv4 models can be automatically downloaded and converted to ONNX format using the trtutils CLI:

.. code-block:: bash

    # Download and convert RT-DETRv4 models to ONNX
    # Available models: rtdetrv4_s, rtdetrv4_m, rtdetrv4_l, rtdetrv4_x
    $ python3 -m trtutils download --model rtdetrv4_s --output rtdetrv4_s.onnx --imgsz 640 --opset 17

    # For other RT-DETRv4 variants
    $ python3 -m trtutils download --model rtdetrv4_l --output rtdetrv4_l.onnx --imgsz 640 --opset 17

Building TensorRT Engine
------------------------

The model class builds the engine with the build hooks its family needs. It also
sets the input shapes and enables FP16 by default:

.. code-block:: python

    from trtutils.models import RTDETRv4

    RTDETRv4.build("rtdetrv4_s.onnx", "rtdetrv4_s.engine")

    # embed_sst=True moves the BGR-to-RGB swap, normalization, and layout
    # conversion into the engine, which then takes uint8 HWC images
    RTDETRv4.build("rtdetrv4_s.onnx", "rtdetrv4_s_sst.engine", embed_sst=True)

RT-DETRv4 engines are wrong without these hooks (GridSample handling and FP32
depthwise convolutions), so build with the model class rather than the CLI or
``build_engine`` directly.

Running Inference
-----------------

The :py:class:`~trtutils.models.detectors.RTDETRv4` class provides a high-level interface
for running RT-DETRv4 inference:

.. code-block:: python

    import cv2
    from trtutils.models import RTDETRv4

    # Load the RT-DETRv4 model
    model = RTDETRv4("rtdetrv4_s.engine")

    # Read and process an image
    img = cv2.imread("example.jpg")
    detections = model.end2end(img)

    # Print results
    for bbox, confidence, class_id in detections:
        print(f"Class: {class_id}, Confidence: {confidence}")
        print(f"Bounding Box: {bbox}")
