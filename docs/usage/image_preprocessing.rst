.. _image_preprocessing:

Image Preprocessing and Postprocessing
======================================

Every model in :py:mod:`trtutils.image` (``Detector``, ``Classifier``, ``Segmenter``, ...)
shares one preprocessing pipeline and takes the same constructor options for it. The
``trtutils.models`` wrappers pass these through and set defaults that match the upstream
model.

.. code-block:: python

    from trtutils.image import Detector

    detector = Detector(
        "model.engine",
        preprocessor="cuda",
        resize_method="letterbox",
        postprocessor="cuda",
        antialias=False,
    )

Preprocessors
-------------

``preprocessor`` picks where images are resized, normalized, and transposed. The default
is ``"cuda"``.

- ``"cpu"``: NumPy and OpenCV on the host.
- ``"cuda"``: CUDA kernels. If the engine input is not float32 or float16, it falls back
  to ``"cpu"`` with a warning.
- ``"trt"``: the normalization runs in a small TensorRT engine. It falls back to
  ``"cuda"`` with a warning when TensorRT has no UINT8 support.
- ``"dla0"``, ``"dla1"``: preprocess on that DLA core, Jetson only. It raises
  ``RuntimeError`` if the system has no DLA.

An invalid name raises ``ValueError``. Use
:py:meth:`~trtutils.image.ImageModel.get_preprocessor` to get the instance for a method;
``preprocess``, ``infer`` and ``prepare_inputs`` take a ``method`` argument to override
the default for one call.

``cpu_resize`` controls where the resize happens. ``True`` always resizes on the CPU and
leaves the channel swap, normalization, and transpose to the preprocessor, which then
uploads only the resized image. ``False`` never does. The default ``None`` resizes on the
CPU only for images the preprocessor cannot resize, which only happens on a
DLA (see :py:meth:`~trtutils.image.preprocessors.DLAPreprocessor.resizes_on_cpu`).
Device Buffers are always resized by the preprocessor, and the ``"cpu"`` preprocessor
ignores the option.

Resize methods
--------------

``resize_method`` is one of:

- ``"letterbox"``: keep the aspect ratio and fill the border with gray (114), centered.
- ``"linear"``: stretch to the input size.
- ``"center_crop"``: resize, then keep the central ``crop_pct`` of the result
  (default 0.875, so resize 256 then crop 224). ``crop_pct`` must be in (0, 1].
- ``"pad"``: like letterbox, but the image sits at the top-left and the gray fill is
  at the bottom and right.

The base default is ``"linear"``; ``Detector`` defaults to ``"letterbox"`` and the
wrappers set the method their upstream model uses. Tasks that map boxes, masks, or
keypoints back onto the image (``Detector``, ``Segmenter``, ``SemanticSegmenter``,
``PoseEstimator``, ``OBBDetector``, ``HandInteractionDetector``) reject ``"pad"`` with
``ValueError``.

``antialias=True`` filters downscales with a tent as wide as the scale factor, per axis,
as PIL ``BILINEAR`` and torchvision ``antialias=True`` do. It applies to every resize
method, and images that are not downscaled resize the same either way. The default is
``False``; some wrappers default to ``True``, see :ref:`models`. ``preprocess`` also takes
``resize`` and ``antialias`` per call.

Normalization
-------------

``input_range`` (default ``(0.0, 1.0)``) maps pixel values onto a range. ``mean`` and
``std`` apply ``(x / 255 - mean) / std`` per channel in RGB order, and both default to
``None`` (no normalization). Change them on a loaded model with ``update_input_range``
and ``update_mean_std``. An engine built with ``embed_sst`` has these baked in, see
:ref:`embed_sst`.

Postprocessors
--------------

``postprocessor`` is ``"cpu"`` or ``"cuda"``. The CUDA postprocessor decodes the engine
outputs on the GPU and copies back only the final results. The default ``None`` picks
``"cuda"`` only when the task has a CUDA postprocessor, that is its default, and the
engine outputs are float32. ``Detector``, ``Classifier`` and ``HandInteractionDetector``
default to ``"cpu"``; ``Segmenter``, ``PoseEstimator``, ``OBBDetector`` and the OCR models
default to ``"cuda"``. Asking for ``"cuda"`` on a task without one, or on outputs it
cannot decode, raises ``ValueError``.

Running
-------

.. code-block:: python

    # preprocess, run, postprocess and decode in one call
    detections = detector.end2end([image])[0]

    # or step by step
    output = detector.run([image])
    detections = detector.get_detections(output)[0]

Images are BGR ``np.ndarray`` (as OpenCV reads them) or :py:class:`~trtutils.core.Buffer`.

See :ref:`examples_detector` for a full script.
