.. _tutorials_dfine:

D-FINE Tutorial
===============

This tutorial will guide you through using trtutils with D-FINE models.
We will cover:

1. Downloading ONNX weights from D-FINE
2. Building a TensorRT engine
3. Running inference with the engine
4. Advanced features and optimizations

Downloading ONNX Weights
-------------------------

D-FINE models can be automatically downloaded and converted to ONNX format using the trtutils CLI:

.. code-block:: bash

    # Download and convert D-FINE models to ONNX
    # Available models: dfine_n, dfine_s, dfine_m, dfine_l, dfine_x
    $ python3 -m trtutils download --model dfine_n --output dfine_n.onnx --imgsz 640 --opset 17

    # For other D-FINE variants
    $ python3 -m trtutils download --model dfine_s --output dfine_s.onnx --imgsz 640 --opset 17

Building TensorRT Engine
------------------------

The model class builds the engine with the build hooks its family needs. It also
sets the input shapes and enables FP16 by default:

.. code-block:: python

    from trtutils.models import DFINE

    DFINE.build("dfine_n.onnx", "dfine_n.engine")

    # embed_sst=True moves the BGR-to-RGB swap, normalization, and layout
    # conversion into the engine, which then takes uint8 HWC images
    DFINE.build("dfine_n.onnx", "dfine_n_sst.engine", embed_sst=True)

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
        --shape images:1,3,640,640 \
        --shape orig_target_sizes:1,2

Or call the builder directly:

.. code-block:: python

    from trtutils.builder import build_engine

    # Build the engine with FP16 precision
    build_engine(
        onnx="dfine_n.onnx",
        output="dfine_n.engine",
        fp16=True,
        shapes=[("images", (1, 3, 640, 640)), ("orig_target_sizes", (1, 2))],
    )

    # For Jetson devices with DLA support
    build_engine(
        onnx="dfine_n.onnx",
        output="dfine_n.engine",
        int8=True,  # Orin series optimize for int8
        fp16=True,  # Can use fp16 on Xavier series
        dla_core=0,  # Use DLA core 0
        shapes=[("images", (1, 3, 640, 640)), ("orig_target_sizes", (1, 2))],
    )

Running Inference
-----------------

The :py:class:`~trtutils.models.detectors.DFINE` class provides a high-level interface
for running D-FINE inference:

.. code-block:: python

    import cv2
    from trtutils.models import DFINE

    # Load the D-FINE model
    model = DFINE("dfine_n.engine")

    # Read and process an image
    img = cv2.imread("example.jpg")
    detections = model.end2end(img)

    # Print results
    for bbox, confidence, class_id in detections:
        print(f"Class: {class_id}, Confidence: {confidence}")
        print(f"Bounding Box: {bbox}")
