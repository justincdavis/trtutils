.. _tutorials_yolo_v8:

YOLOv8 Tutorial
===============

This tutorial will guide you through using trtutils with YOLOv8 models.
We will cover:

1. Downloading ONNX weights from YOLOv8
2. Building a TensorRT engine
3. Running inference with the engine

Downloading ONNX Weights
-------------------------

YOLOv8 models can be automatically downloaded and converted to ONNX format using the trtutils CLI.
The exporter uses Ultralytics and runs in its own virtual environment:

.. code-block:: bash

    # Available models: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
    $ python3 -m trtutils download --model yolov8n --output yolov8n.onnx --imgsz 640 --opset 17

The same export is available from Python:

.. code-block:: python

    from trtutils.models import YOLOv8

    YOLOv8.download("yolov8n", "yolov8n.onnx")

The ONNX holds the raw detection head, so the engine build adds the NMS.

Building TensorRT Engine
------------------------

The model class builds the engine, including the NMS:

.. code-block:: python

    from trtutils.models import YOLOv8

    YOLOv8.build("yolov8n.onnx", "yolov8n.engine")

    # embed_sst=True moves the BGR-to-RGB swap, normalization, and layout
    # conversion into the engine, which then takes uint8 HWC images
    YOLOv8.build("yolov8n.onnx", "yolov8n_sst.engine", embed_sst=True)

To build with the CLI instead:

.. code-block:: bash

    # build_yolo is the 'build' command with YOLO NMS injected
    python3 -m trtutils build_yolo \
        --onnx PATH_TO_WEIGHTS \
        --output PATH_TO_OUTPUT \
        --fp16 \
        --num_classes 80 \
        --iou_threshold 0.5 \
        --conf_threshold 0.25 \
        --top_k 100

Or call the builder directly:

.. code-block:: python

    from trtutils.builder import build_engine
    from trtutils.image import hooks

    build_engine(
        onnx="yolov8.onnx",
        output="yolov8.engine",
        fp16=True,
        hooks=[hooks.yolo_efficient_nms_hook(
            num_classes=80,
            iou_threshold=0.5,
            conf_threshold=0.25,
            top_k=100,
        )]
    )

Running Inference
-----------------

The :py:class:`~trtutils.models.detectors.YOLO` class provides a high-level interface
for running YOLOv8 inference:

.. code-block:: python

    import cv2
    from trtutils.models import YOLO, YOLOv8

    # Load the YOLOv8 model
    yolo = YOLO("yolov8.engine")

    # OR, use the YOLOv8 class
    yolo = YOLOv8("yolov8.engine")

    # Read and process an image
    img = cv2.imread("example.jpg")
    detections = yolo.end2end(img)

    # Print results
    for bbox, confidence, class_id in detections:
        print(f"Class: {class_id}, Confidence: {confidence}")
        print(f"Bounding Box: {bbox}")
