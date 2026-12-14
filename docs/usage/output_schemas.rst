.. _output_schemas:

Input and Output Schemas
========================

Exports of the same task differ in tensor names and layout: YOLO with EfficientNMS has
``num_dets``, ``det_boxes``, ``det_scores`` and ``det_classes``, while DETR models have
``scores``, ``labels`` and ``boxes``. Each task model matches the tensor names of the
loaded engine against the members of a schema ``Enum`` and decodes the outputs accordingly.
The match ignores tensor order, since TensorRT 8.6 does not keep the ONNX output order, and
the model sets its output order to the schema's.

Auto-detection is the default. Override it with ``output_schema`` (and ``input_schema`` on
``Detector``) when an engine matches more than one member or you want an error instead of a
guess. Pass a member or its name:

.. code-block:: python

    from trtutils.image import Detector

    detector = Detector("model.engine", output_schema="DETR_LBS")
    print(detector.output_schema)

The names still have to match: a schema that does not fit the engine, or an engine that
matches no member, raises ``ValueError`` listing the valid options. A member whose value
contains ``"*"`` matches any other outputs; such ``GENERIC`` members are tried last, so a
named schema always wins.

Schemas by task
---------------

The enums live in ``trtutils.image._schema``; pass the member name as a string.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Task
     - Members
   * - ``Detector`` (``OutputSchema``)
     - ``EFFICIENT_NMS``, ``EFFICIENT_NMS_2``, ``YOLO_V10``, ``RF_DETR``, ``DETR``,
       ``DETR_LBS``, ``RT_DETR_V3``
   * - ``Detector`` (``InputSchema``)
     - ``YOLO``, ``RF_DETR``, ``RT_DETR``, ``RT_DETR_V3``
   * - ``Classifier``
     - ``TORCHVISION``, ``GENERIC``
   * - ``DepthEstimator``
     - ``DEPTH_ANYTHING``, ``DEPTH_PRO``, ``GENERIC``
   * - ``Segmenter``
     - ``YOLO``
   * - ``SemanticSegmenter``
     - ``CLASS_MAP``, ``LOGITS``, ``GENERIC``
   * - ``PoseEstimator``
     - ``YOLO``, ``RTMO``, ``YUNET``
   * - ``OBBDetector``
     - ``YOLO``
   * - ``HandInteractionDetector``
     - ``HOI_DETR``, ``HANDS23``
   * - ``FeatureExtractor``
     - ``EMBEDDING``, ``EMBEDDING_MAP``, ``GENERIC``
   * - ``ImageRestorer``
     - ``REAL_ESRGAN``, ``GENERIC``
   * - ``TextDetector``, ``TextRecognizer``
     - ``PADDLE``, ``GENERIC``
   * - ``ImageEncoder``
     - ``SAM``, ``SAM2``

Each task model exposes the resolved member as its ``output_schema`` property. The
``InputSchema`` of a ``Detector`` also decides which extra inputs it feeds: ``RT_DETR``
takes the original image size and ``RT_DETR_V3`` the size and a scale factor.

Models with a ``GENERIC`` member accept custom exports; what a task reads from them
differs (``FeatureExtractor`` uses the first output as the embedding). The exact tensor names of every member are
in ``src/trtutils/image/_schema.py``.
