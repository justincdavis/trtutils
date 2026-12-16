.. _embed_sst:

Embedding Preprocessing in the Engine
=====================================

By default an image engine takes a float ``(batch, 3, height, width)`` tensor that a
preprocessor fills: resize, BGR to RGB, normalize, transpose. ``embed_sst=True`` moves the
last three steps into the network. The engine then takes a uint8 ``(batch, height, width, 3)``
BGR image, which is what a resize kernel already writes, and the preprocessor only resizes.
TensorRT folds the added pointwise operations into the first layer.

Building
--------

``Model.build`` of any ``trtutils.models`` wrapper takes the flag:

.. code-block:: python

    from trtutils.models import YOLOv8

    YOLOv8.build("yolov8n.onnx", "yolov8n_sst.engine", embed_sst=True)

    from trtutils.image import Detector

    detector = Detector("yolov8n_sst.engine", preprocessor="cuda")

The embedded normalization is the wrapper's default ``input_range``, ``mean`` and ``std``
(the defaults of its ``__init__``). If the wrapper sets only one of ``mean`` and ``std``,
``build`` raises ``ValueError``. ``builder.onnx.embed_sst`` does the ONNX rewrite on its own,
for models without a wrapper; it needs the ``onnx`` extra. Nodes that read the image input
keep working: the input keeps its name and position.

Running
-------

``ImageModel`` detects the uint8 input and skips the work that is now in the graph:

- Use ``preprocessor="cuda"``. ``"trt"`` maps to ``"cuda"``; ``"cpu"``, ``"dla0"`` and
  ``"dla1"`` raise ``ValueError``.
- ``input_range``, ``mean`` and ``std`` are fixed at build time, so ``update_input_range`` and
  ``update_mean_std`` raise ``ValueError``.

Image size from the ONNX
------------------------

``Model.build`` reads the static height and width of the ONNX image input when ``imgsz`` is
omitted, falling back to the wrapper's default for dynamic or non-NCHW inputs. If you pass
an ``imgsz`` that differs from a static ONNX size it raises ``ValueError``. ``imgsz`` is an
int for a square input or ``(height, width)``, the ONNX order; ``ImageModel.input_shape``
reports ``(width, height)``. Reading the size needs the ``onnx`` package; without it the
wrapper default is used.
