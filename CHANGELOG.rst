1.0.0 (Unreleased)
------------------

Added
^^^^^
* Image pipeline in ``trtutils.image``: ``Detector``, ``Classifier``, ``DepthEstimator``,
  ``HandInteractionDetector``, ``Segmenter``, ``PoseEstimator``, ``OBBDetector``,
  ``TextDetector``, ``TextRecognizer``, ``OCR`` (two-stage detect + recognize) and ``SAHI``
  (sliced inference). All are ``ImageModel`` subclasses with ``preprocess`` / ``run`` /
  ``postprocess`` / ``end2end``
* ``ImageModel`` helpers: ``prepare_inputs``, ``engine_inputs``, ``infer``, ``infer_profile``,
  ``get_preprocessor``, ``mock_run``, ``shape_contexts``
* ``output_schema`` override (enum or name) on the task models, with an ``output_schema``
  property. Outputs are matched to the schema by name, so engines whose outputs TensorRT 8.6
  reorders still work
* ``image.interfaces`` protocols (``SegmenterInterface``, ``PoseEstimatorInterface``,
  ``OBBDetectorInterface``, ``TextDetectorInterface``, ``TextRecognizerInterface``) and
  ``image.types`` result aliases (``Bbox``, ``Detection``, ``Classification``,
  ``HandInteraction``, ``RBox``, ``OBBDetection``, ``Segmentation``, ``Pose``, ``TextBox``,
  ``Text``, ``TextLine``)
* ``postprocessor="cpu" | "cuda"`` on the image models. Defaults: ``"cuda"`` for ``Segmenter``
  (when the engine outputs are float32), ``OBBDetector``, ``PoseEstimator``, ``TextDetector``,
  ``TextRecognizer``, ``OCR`` and the ``models.PPOCR*`` wrappers; ``"cpu"`` for ``Detector``,
  ``Classifier`` and ``HandInteractionDetector``. ``DepthEstimator`` is CPU only. ``Detector``
  CUDA postprocessing covers YOLO-v10 and EfficientNMS engines only
* ``preprocessor`` on the image models: ``"cuda"`` (default), ``"cpu"`` and ``"trt"``.
  ``trtutils detect`` / ``classify`` take the same option
* ``resize_method="center_crop"`` with ``crop_pct`` (default 0.875, the torchvision/timm
  ImageNet eval transform). ``CPUPreprocessor(resize=fn)`` takes a whole-batch preprocess
  function for models whose input shape changes per batch
* ``resize_method="pad"``: aspect-preserving resize to the top-left corner, filling the bottom
  and right with letterbox's gray (114), as SAM-style image encoders expect. Ratios are
  ``(r, r)`` and padding ``(0, 0)``. CPU, CUDA, TensorRT and ``cpu_resize`` resize it; the DLA
  preprocessor resizes it on the CPU. ``Classifier`` and ``DepthEstimator`` accept it;
  ``Detector``, ``Segmenter``, ``PoseEstimator``, ``OBBDetector`` and
  ``HandInteractionDetector`` raise ``ValueError``, since they cannot map results back from it
* ``antialias`` on the preprocessors, ``ImageModel`` and every task model (constructor, and per
  call on ``preprocess``), and ``trtutils detect`` / ``classify --antialias``: a downscale
  filters with a tent as wide as the scale factor, per axis, as PIL's ``BILINEAR`` and
  torchvision's ``antialias=True`` do, within a level of PIL. It applies to every resize method;
  images that are not downscaled on either axis resize exactly as without it. CUDA, TensorRT,
  ``cpu_resize`` and the CPU (Numba-compiled when Numba is installed, else numpy) agree within a
  level. The DLA preprocessor keeps its own antialiased center crop and resizes the other
  methods on the CPU (device ``Buffer`` inputs and ``cpu_resize=False`` raise ``ValueError``).
  Off by default; on for the wrappers listed under Changed and for the new ``DINOv3``,
  ``DeepLabV3`` and ``RTDETRv4`` wrappers, whose upstream resizes are antialiased
* Promptable segmentation: ``image.ImageEncoder`` (an ``ImageModel`` whose ``encode`` leaves
  the embeddings on the GPU; ``resize_method="pad"`` by default), ``image.MaskDecoder`` (a
  SAM-style prompt + mask decoder engine, inputs bound by name, CUDA graphs and 4 shape
  contexts by default) and ``image.PromptableSegmenter`` (``set_image`` once, then
  ``predict(points, labels, boxes, multimask=, mask_thres=)`` per prompt, or ``end2end``),
  returning ``image.types.PromptMask`` ``(mask, predicted IoU)`` per box. Prompts are in image
  pixels; ``boxes (K, 4)`` give K masks, batched in chunks of the decoder profile. Schemas
  ``ImageEncoderOutputSchema``, ``MaskDecoderInputSchema``, ``MaskDecoderOutputSchema``;
  ``preprocessors.encode_prompts`` and ``postprocessors.postprocess_prompt_masks``
* ``models.MobileSAMEncoder`` / ``MobileSAMDecoder`` / ``MobileSAM`` and the downloadable
  ``mobile_sam_encoder`` / ``mobile_sam_decoder`` (Apache-2.0). The export writes every
  ``LayerNorm2d`` as ``LayerNormalization``, which keeps the default FP16 encoder accurate;
  ``MobileSAMDecoder.build`` builds FP32 with a dynamic profile of up to ``batch_size``
  (default 4) prompt sets of ``max_points`` (default 8) points
* ``models.SAMEncoder`` / ``SAMDecoder`` / ``SAM`` and the downloadable ``sam_vit_b_encoder`` /
  ``sam_vit_b_decoder`` / ``sam_vit_l_encoder`` / ``sam_vit_l_decoder`` (Segment Anything,
  Apache-2.0), exported like MobileSAM: FP16 encoder and FP32 decoder by default, same prompts
  and decoder profile. ViT-H is not included
* ``models.SAM2Encoder`` / ``SAM2Decoder`` / ``SAM2`` and the downloadable
  ``sam2_1_hiera_{tiny,small,base_plus,large}_{encoder,decoder}`` (SAM 2.1 image mode,
  Apache-2.0): a stretched (``"linear"``) 1024 input, FP16 encoder and FP32 decoder by default
  (an FP32 encoder build runs in TF32 and loses accuracy), and ``SAM2ImagePredictor``'s
  prompts and single-mask fallback. New schema members
  ``ImageEncoderOutputSchema.SAM2`` / ``MaskDecoderInputSchema.SAM2`` (the embeddings plus two
  high-resolution feature maps); ``ImageEncoder.encode`` returns every encoder output and
  ``MaskDecoder.infer`` takes them as a list; ``encode_prompts(pad_boxes=)`` adds the padding
  point to box prompts too, which SAM 2 decoders expect
* ``Model._input_tensors`` kinds may be a tuple of trailing dims, ``(batch, *dims)``
* Image models accept ``Buffer`` inputs (device, mapped or host), alone or mixed with arrays.
  ``Buffer.wrap`` views CuPy and PyTorch tensors without copying
* ``Detector(class_map=...)`` and ``image.COCO91_TO_COCO80`` for mapping model class ids to
  80-class indices
* ``Classifier(softmax=...)``: skip the softmax when the ONNX head already applies one
* ``Model.build(..., embed_sst=True)`` and ``builder.onnx.embed_sst``: move BGR-to-RGB, normalize
  and HWC-to-CHW into the ONNX graph, so the engine takes uint8 ``(batch, imgsz, imgsz, 3)``.
  ``input_range`` / ``mean`` / ``std`` are fixed at build time
* Non-square image sizes and dynamic batch in ``trtutils.models``: ``Model.build`` /
  ``Model.download`` take ``imgsz`` as an int (square) or ``(height, width)``, and
  ``_default_imgsz`` may be either. ``Model.build(..., dynamic_batch=True)`` (or the class
  attribute ``_dynamic_batch``) builds engines that run any batch from 1 to ``batch_size``.
  ``trtutils download --imgsz`` takes ``HEIGHT WIDTH``, and download configs may give
  ``"imgsz": [height, width]``; only exporters registered with ``hw=True`` accept a
  non-square size. ``builder.onnx.get_static_hw`` reads the static ``(height, width)`` of an
  ONNX image input
* ``trtutils.models``: pre-configured wrappers with ``download()`` / ``build()``. Families:
  detectors (YOLOX, YOLOv3-v13, YOLOv26, RT-DETR / RT-DETRv3, D-FINE, DEIM, RF-DETR),
  classifiers (ResNet, AlexNet, VGG, DenseNet, Inception, GoogLeNet, EfficientNet, MobileNet,
  RegNet, ShuffleNet, SqueezeNet, ConvNeXt, MaxViT, DeiT / DeiT3, YOLO-cls), depth estimators
  (Depth-Anything v1, v2, v3), segmenters, pose estimators and OBB detectors (YOLOv8, v11,
  v26), hand interaction (``Hands23``, ``HOIDETR``), and OCR (``PPOCRDetector``,
  ``PPOCRRecognizer``, ``PPOCR``)
* Depth-Anything-V2 metric models (``models.DepthAnythingV2Metric``; ``indoor`` / ``outdoor``,
  ``small`` / ``base`` / ``large``), which return depth in metres, and Depth-Anything-V3
  ``small``, ``base`` and ``large`` (``DA3-LARGE-1.1``). ``DepthEstimator(normalize=False)`` and
  ``postprocess_depth(normalize=False)`` keep the raw depth values instead of the [0, 1]
  min-max normalization, which stays the default
* Depth Pro 2 (``models.DepthPro2``; ``small`` / ``base`` / ``large`` / ``huge``, Apple's S, B,
  L and H+, single images): metric depth in metres with the focal length from the model's own
  estimator computed in the graph, at any ``(height, width)`` divisible by 32 (default
  ``(576, 1024)``). The ``DEPTH_PRO`` output schema (``depth``, ``focal_length``) gives the
  estimated focal length as each image's second output; ``postprocess_depth`` normalizes only
  the first output. The exporter rescales the encoder's residual stream and the largest
  attention logits (as upstream's Core ML export does) so FP16 engines do not overflow.
  The weights are non-commercial (Apple Machine Learning Research Model License). Exports
  whose weights exceed 2 GB skip simplification (weights in a ``.data`` sidecar)
* Depth Pro (``models.DepthPro``, ``depth_pro``): Apple's first Depth Pro at its fixed
  1536x1536, with the same ``depth`` / ``focal_length`` outputs as Depth Pro 2 (metres, clamped
  to [1e-4, 1e4] as upstream). The weights are non-commercial (Apple Machine Learning Research
  Model License)
* ``download`` / ``download_model`` and ``trtutils download``, with keyword-only ``batch`` and
  ``dynamic`` (CLI ``--batch`` / ``--dynamic``) for static-batch or symbolic-batch exports
* ``models.YOLOE`` and downloads of the YOLOE open-vocabulary segmenters (``yoloe-v8{s,m,l}-seg``,
  ``yoloe-11{s,m,l}-seg``, ``yoloe-26{n,s,m,l,x}-seg`` and their prompt-free ``-pf`` variants).
  The class prompts are fixed at export: ``classes`` on ``download`` / ``download_model`` /
  ``Model.download`` (CLI ``--classes``), default the 80 COCO names, accepted only by
  exporters registered with ``classes=True``. The names are written next to the ONNX as
  ``<output stem>.classes.txt``, one per line in class id order
* ``trtutils.Buffer`` / ``MemoryLocation`` (also ``core.Buffer``): one typed allocation on the
  host (pageable, pinned, or pinned and mapped) or the device, reference counted so views never
  outlive it
* ``core.KernelArgs``: ``Kernel.create_args`` returns an argument array that owns the buffers
  its pointers reference. Build one with ``KernelArgs.from_values(*args)``
* ``TRTEngine(shape_contexts=N)``: opt-in pool of up to ``N`` execution contexts, one per input
  shape tuple, sharing device memory. Creating a context takes ~65 ms on first use of each
  shape, so warm up every shape in use and size ``N`` above the number of shapes. Off by default
* ``TRTEngine`` CUDA graphs (``cuda_graph``): one graph per input configuration (shapes and
  device addresses), captured on the second run at unchanged shapes. The 8 most recent are kept
* ``TRTEngine.active_input_shapes`` / ``active_output_shapes``
* ``TRTEngine.cuda_graph_enabled``: read or toggle CUDA graph capture/replay after construction.
  Captured graphs are kept while disabled
* ``TRTEngine.execute`` / ``raw_exec`` / ``__call__`` / ``mock_execute`` take a mapping of input
  name to ``Buffer`` as well as a sequence in ``input_names`` order. Outputs come back in
  ``output_names`` order, which is not necessarily the ONNX order: TensorRT 8.6 can order
  same-shape outputs differently, so label them with ``zip(engine.output_names, outputs)``
* ``QueuedTRTEngine.retrieve_result``: returns the next output, or the error the engine raised
  for that input, without raising it
* ``parallel.image.ParallelDetector``: runs image detectors in parallel threads
* ``TextDetector`` / ``TextRecognizer`` / ``OCR``: DB text detection and CTC recognition on
  dynamic-shape engines, with ``get_text_boxes`` / ``get_texts``. ``OCR`` with
  ``postprocessor="cuda"`` overlaps the pages of a batch. ``TextRecognizer.end2end_regions``
  cuts text lines out of a device image. ``width_bucket`` (opt-in, default off) rounds recognizer
  widths up to a multiple of N pixels
* ``models.PPOCRDetector`` / ``PPOCRRecognizer`` / ``PPOCR`` (bundled PP-OCR dictionary) and
  OCR pre/postprocessing functions in ``preprocessors`` and ``postprocessors``
* PP-OCRv5 text detection and recognition, mobile and server: download configs
  ``ppocrv5_mobile_det``, ``ppocrv5_server_det``, ``ppocrv5_mobile_rec`` and
  ``ppocrv5_server_rec``, and the bundled v5 dictionary ``models.ocr.PPOCR_KEYS_V5``, which v5
  recognizers take as ``character_dict`` on ``PPOCRRecognizer`` / ``PPOCR``. The ``ppocr``
  exporter checks a download against the config's ``sha256`` when one is given, and divides
  the server detector's neck by 256 (the closing batch norm multiplies it back): its
  activations reach about 1.5e6 and overflowed FP16, so FP16 engines of the upstream file
  detected nothing
* ``models.DeiT`` / ``models.DeiT3`` and a timm exporter for DeiT and DeiT III
* ``models.RTDETRv4`` and downloads of the RT-DETRv4 COCO detectors (``rtdetrv4_s``,
  ``rtdetrv4_m``, ``rtdetrv4_l``, ``rtdetrv4_x``, 640), listed under the repository's
  Apache-2.0 license (upstream states nothing separate for the checkpoints)
* ``models.MobileNetV4`` with the timm ImageNet-1k MobileNetV4 checkpoints
  (``mobilenetv4_conv_small`` / ``_medium`` / ``_large``, ``mobilenetv4_hybrid_medium`` /
  ``_large``). The timm exporter also takes convolutional models: a config ``stride`` entry
  sets the size divisor where ViTs give a ``patch``, and re-parameterisable models are
  exported in their fused deploy form
* ``models.DepthAnythingV1`` / ``V3`` aliases (``DepthAnythingV2`` also present)
* ``models.HOIDETR`` and ``models.Hands23`` aliases of ``HandInteractionDetector``
* ``image.FeatureExtractor``: image -> embedding ``(C,)`` and dense feature map
  ``(C, h, w)``, with ``get_embeddings`` / ``get_feature_maps``, ``end2end`` returning the
  embeddings, and ``normalize`` (L2, off by default, per-call override on ``postprocess`` /
  ``end2end``). ``FeatureExtractorOutputSchema`` (``EMBEDDING``, ``EMBEDDING_MAP``,
  ``GENERIC``), ``image.types.Embedding`` / ``FeatureMap``, and ``postprocess_features`` /
  ``get_embeddings`` / ``get_feature_maps`` in ``postprocessors``. CPU postprocessing only
* ``models.DINOv3`` and the ``dinov3_vits16``, ``dinov3_vits16plus``, ``dinov3_vitb16``,
  ``dinov3_vitl16`` and ``dinov3_vith16plus`` downloads (timm, DINOv3 License, default size
  256, batch-dynamic by default). FP16 builds keep the attention matmul and softmax in FP32.
  The export scales the residual stream by 1/16 (outputs unchanged) so ViT-L and ViT-H+ stay
  inside the FP16 range; ``dinov3_vith16plus`` is over 2GB and keeps its weights in a
  ``.data`` file beside the ONNX
* ``models.DINOv2`` and the ``dinov2_vits14``, ``dinov2_vitb14``, ``dinov2_vitl14``,
  ``dinov2_vits14_reg``, ``dinov2_vitb14_reg`` and ``dinov2_vitl14_reg`` downloads (timm,
  Apache-2.0, default size 224, any multiple of 14, batch-dynamic by default). The fixed-size
  position embedding is resampled to the requested size at export; register tokens are
  dropped from the feature map. FP16 builds pin no layers
* ``models.DINOv3ConvNeXt`` and the ``dinov3_convnext_tiny``, ``dinov3_convnext_small``,
  ``dinov3_convnext_base`` and ``dinov3_convnext_large`` downloads (timm, DINOv3 License,
  default size 224, any multiple of 32, batch-dynamic by default): the same embedding and
  feature map outputs from a convolutional backbone, which suits INT8 and DLA better than the
  ViTs. FP16 builds pin no layers
* ``models.RTMO`` (``rtmo_s``, ``rtmo_m``, ``rtmo_l``): OpenMMLab's one-stage pose estimator.
  ``PoseEstimatorOutputSchema.RTMO`` (``dets``, ``keypoints``) and
  ``postprocessors.postprocess_rtmo_pose`` decode its outputs into the same poses as YOLO-pose.
  Downloads are OpenMMLab's ONNX, checked against a pinned sha256, with the channels flipped
  to RGB and the in-graph NMS padded to a static 50 rows; its score floor is 0.1 (mmpose's,
  was 0.15) and it always keeps one row, so TensorRT 8.6 runs images without people. CPU
  postprocessing only
* ``models.YuNet`` (``yunet``): OpenCV Zoo's face detector, a ``PoseEstimator`` whose results
  are face boxes with five landmarks (eyes, nose tip, mouth corners; their score is the face
  score). ``PoseEstimatorOutputSchema.YUNET`` (the twelve ``cls`` / ``obj`` / ``bbox`` / ``kps``
  heads) and ``postprocessors.postprocess_yunet_pose`` reproduce OpenCV's ``FaceDetectorYN``
  decoding. Downloads are the zoo's ONNX, checked against a pinned sha256, with the channels
  flipped to RGB and the input fixed to ``--imgsz`` (default 640, divisible by 32). CPU
  postprocessing only
* ``models.YOLOv9Seg``: Ultralytics YOLOv9-seg instance segmentation (``yolov9c-seg``,
  ``yolov9e-seg``, the sizes Ultralytics publishes). The Ultralytics exporter now names the
  ``.pt`` file, so weights missing from Ultralytics' built-in asset list download too
* ``models.YOLOv12Seg``: YOLOv12-seg instance segmentation (``yolov12n-seg`` to
  ``yolov12x-seg``) from the YOLOv12 authors' release, exported with the YOLOv12 exporter
* ``FeatureExtractor.end2end_boxes(image, boxes)``: one embedding per (x1, y1, x2, y2) box of
  a frame as an ``(N, D)`` array, e.g. detections for tracking or re-ID. Any number of boxes,
  run in chunks of the engine batch (padded on static-batch engines). Crops come from
  ``preprocessors.crop_boxes``, which clips the boxes to the image and returns views
* ``models.OSNet`` person re-ID (a ``FeatureExtractor``: 512-d embeddings, L2 normalized by
  default) and the ``osnet_{x0_25,x0_5,x0_75,x1_0}_{msmt17,market1501}`` downloads
  (torchreid model zoo, MIT; default size ``(256, 128)`` as ``(height, width)``, other sizes
  accepted; batch-dynamic by default, and ``OSNet.build`` builds a dynamic batch). FP16 builds
  keep the depthwise convolutions in FP32: on TensorRT 10.15 about half of the FP16 builds with
  a fixed batch otherwise pick FP16 depthwise kernels that break every embedding. Example
  ``examples/image/reid.py`` embeds detected people with ``end2end_boxes``
* ``models.FastReID`` person re-ID (a ``FeatureExtractor``: 2048-d embeddings, L2 normalized by
  default) and 14 downloads from the FastReID v0.1.1 model zoo (Apache-2.0):
  ``fastreid_{bot_r50,bot_r50_ibn,agw_r50,sbs_r50,sbs_r50_ibn,sbs_s50,sbs_r101_ibn}`` with
  ``_market1501`` or ``_msmt17``. BoT / AGW default to ``(256, 128)`` and SBS to ``(384, 128)``
  as ``(height, width)``; batch-dynamic by default, and ``FastReID.build`` builds a dynamic
  batch. The export takes ImageNet-normalized input, like OSNet's
  (FastReID normalizes 0-255 RGB in the network with the same mean / std times 255)
* ``image.ImageRestorer``: image restoration / super-resolution task (``get_restored_images``,
  ``image.types.RestoredImage``, ``ImageRestorerOutputSchema``, ``ImageRestorerInterface``,
  ``postprocessors.postprocess_restoration``). Returns ``(scale * height, scale * width, 3)``
  uint8 BGR images; ``scale`` is read from the engine. Images are never rescaled: a smaller
  image is padded at the bottom and right by reflection and its result cropped back, a larger
  one raises ``ValueError``. The default ``postprocessor="cuda"`` converts to uint8 on the GPU
  and copies back a quarter of the float32 output (``"cpu"`` gives the same images)
* ``models.RealESRGAN`` and the ``realesrgan_x4plus``, ``realesrgan_x2plus`` and
  ``realesrgan_general_x4v3`` downloads (BSD-3-Clause), at any ``(height, width)``
  (default 480x640); the exporter checks the weights' sha256
* ``trtutils.profile_engine``, and the CLI commands ``detect``, ``classify``, ``download``,
  ``profile``, ``build_yolo``, ``quantize``, ``generate_calibration`` and ``clear_cache``
* ``trtutils.Device``, ``get_device``, ``set_device`` (top-level exports)
* ``Binding.nbytes``, ``strides``, ``vectorized_dim`` and ``components_per_element`` describe an
  I/O tensor's layout in its TensorRT format. Bindings hold I/O in that format, unconverted; a
  layout larger than the shape is allocated flat, and outputs at the tensor shape hold its
  leading bytes
* INT8 calibration of networks with several inputs. ``AbstractBatcher.get_next_batch`` may
  return a list or tuple of arrays in network input order, or a dict of arrays keyed by input
  name; a single array still feeds a single-input network. ``EngineCalibrator`` copies each
  input to its own device buffer, cast to the dtype TensorRT reads that input as. A batch
  without one array per input raises ``ValueError``
* ``build_engine(calibration_algorithm="minmax")`` and ``builder.MinMaxCalibrator``: INT8
  ranges that cover every calibration value. The default entropy calibration may clip rare
  large values, which breaks detection heads that concatenate box regression with [0, 1]
  scores (YOLOX). ``Model.build`` forwards it. TensorRT allows only entropy calibration for
  networks with DLA layers, so min-max raises ``ValueError`` there
* ``inspect.inspect_placement`` / ``PlacementReport``: where each engine layer runs, DLA or GPU
* ``builder.hooks.fp16_io_hook`` / ``int8_input_hook``: float16 network I/O, int8 inputs at scale 1
* ``builder.hooks.int8_ranges_hook``: INT8 without calibration data, ranges by interval arithmetic
* ``build_engine`` takes a function that defines the network in code in place of the ONNX path
* ``preprocessor="dla0"`` / ``"dla1"`` on the image models (``DLAPreprocessor``):
  whole-factor letterbox and linear resizes, channel swap and normalization on a DLA, no GPU layers
* ``center_crop`` on the DLA preprocessor, antialiased like torchvision's ``Resize`` (the other
  preprocessors' center crop is bilinear), for input widths that are multiples of 16 up to 3840
* ``cpu_resize`` on the image models, ``ParallelDetector`` / ``EngineInfo`` and the CUDA, TRT
  and DLA preprocessors (CLI ``--cpu_resize`` / ``--no_cpu_resize``): ``True`` resizes host
  images on the CPU and leaves the channel swap, normalization and transpose to the chosen
  preprocessor, which uploads only the resized image. ``False`` never does. ``None`` (default)
  resizes on the CPU only what the preprocessor cannot, so ``cuda`` and ``trt`` keep resizing on
  the GPU and ``"dla0"`` / ``"dla1"`` take any input size: the DLA resizes the sizes it can,
  center crops included, and the CPU the rest. ``DLAPreprocessor.resizes_on_cpu`` tells which
  path a size takes. The CPU's center crop is bilinear and the DLA's antialiased, so ``True``
  changes a DLA center crop's pixels slightly
* ``image.SemanticSegmenter`` (semantic segmentation): one ``(H, W)`` uint8 class map per
  image at its original resolution (``image.types.SemanticMask``, at most 256 classes), with
  ``get_class_maps`` and ``SemanticSegmenterOutputSchema`` (``CLASS_MAP``, ``LOGITS``,
  ``GENERIC``). ``models.DeepLabV3`` wraps torchvision DeepLabV3 (``deeplabv3_mobilenet_v3_large``,
  ``deeplabv3_resnet50``, ``deeplabv3_resnet101``; 21 Pascal VOC classes); its ``build()``
  appends the argmax to the engine (``image.hooks.semantic_argmax_hook``), so only the class
  map is copied to the host. ``build(..., argmax=False)`` keeps the logits, argmaxed on the CPU.
  ``resize_method="pad"`` raises ``ValueError``: the class map cannot be mapped back from it
* ``trtutils.research.shift``: the SHIFT paper (context-aware multi-model object detection,
  DATE 2024). ``characterize`` measures (model, accelerator) pairs one at a time, streaming
  labeled images given as paths through a bounded background decoder (``prefetch``,
  ``decode_workers``) instead of holding them all; ``Shift`` runs the pair
  ``ShiftScheduler`` picks per frame and loads pairs in the background under a memory budget;
  ``ConfidenceGraph`` predicts every model's accuracy from one model's confidence and works on
  its own. ``ShiftConfig`` holds the paper's hyperparameters, with
  ``ShiftConfig.shiftdetector()`` for the reference implementation's. CLI:
  ``trtutils research shift characterize`` / ``run``
* ``trtutils.research.drift``: the DRIFT paper (intra-frame parallel object detection on
  multi-accelerator SoCs, ICCAD 2026). ``characterize`` measures each model's end-to-end latency,
  alone and concurrently with every DLA model, plus per-image confidences and F1, streaming the
  labeled images (any iterable, decoded a few ahead by background threads); ``Drift`` crops
  the high-priority region for a GPU model and packs the rest of the frame for a second model
  that runs concurrently on a DLA, with ``DriftScheduler`` picking both per frame.
  ``FramePacker``, ``LinearEstimator`` and ``DriftScheduler`` work on their own. ``DriftConfig``
  holds the paper's hyperparameters, with ``DriftConfig.upstream()`` for the reference
  implementation's. CLI: ``trtutils research drift characterize`` / ``run``
* ``trtutils.research.haxconn``: the HaX-CoNN paper (shared memory-contention-aware
  concurrent DNN execution on GPU + DLA, PPoPP 2024). ``characterize`` splits a DNN into layer
  groups at its transition points and times each group on the GPU and the DLA (FP16 or INT8)
  on engines sliced out of the network with ``slice_hook``, plus transition costs, the DLA
  launch cost and memory throughput from tegrastats; ``calibrate`` measures GPU/DLA
  contention for ``PCCSModel``. ``HaxConnScheduler`` lets Z3 propose mappings that
  ``simulate`` scores with overlap-aware contention until none can be better (or tries every
  mapping with ``solver="exhaustive"``); ``HaxConn`` runs the DNNs concurrently on one mixed
  GPU/DLA engine each. With ``dynamic=True`` (D-HaX-CoNN) the set of running DNNs changes
  with ``HaxConn.set_active``: each set starts on a naive schedule (or the best one found for
  it before) and switches to better ones at the paper's update times while Z3 keeps solving,
  on engines that ``prebuild_engines`` builds for every assignment a schedule can use.
  ``HaxConnConfig`` holds the paper's choices, with ``HaxConnConfig.upstream()`` for the
  reference implementation's. Install with the ``haxconn`` extra. CLI:
  ``trtutils research haxconn characterize`` / ``calibrate`` / ``solve`` / ``run`` /
  ``prebuild`` / ``dynamic``
* ``LayerInfo.inputs``: the input tensor names of each layer from ``inspect_onnx_layers``
* RF-DETR Large (``rfdetr_l``, 704, Apache-2.0) in ``models.RFDETR`` and ``trtutils download``.
  XL / 2XL are left out: their weights are under Roboflow's Platform Model License 1.0, which
  requires an active Roboflow platform plan
* ``models.SegFormer``: Hugging Face SegFormer MiT-B0 to B5 semantic segmenters,
  ``segformer_b{0..5}_ade`` (150 ADE20K classes, 512x512, 640x640 for ``b5``) and
  ``segformer_b{0..5}_cityscapes`` (19 Cityscapes classes, 1024x1024), downloaded through
  the new ``segformer`` exporter. Its ``build()`` upsamples the 1/4-size logits and runs
  the argmax in the engine. The weights are under NVIDIA's non-commercial SegFormer license

Changed
^^^^^^^
* The torchvision classifier wrappers (``ResNet``, ``ResNeXt``, ``WideResNet``, ``AlexNet``,
  ``VGG``, ``DenseNet``, ``Inception``, ``GoogLeNet``, ``EfficientNet``, ``EfficientNetV2``,
  ``MobileNetV2``, ``MobileNetV3``, ``RegNet``, ``ShuffleNetV2``, ``SqueezeNet``, ``ConvNeXt``,
  ``MaxViT``, ``SwinTransformer``, ``SwinTransformerV2``, ``ViT``) and ``DeiT`` / ``DeiT3``
  default to ``antialias=True``. Their outputs for downscaled images move toward the upstream
  PIL / torchvision pipeline (ResNet18 logit cosine to upstream 0.965 -> 1.000 over 14 test
  images). Pass ``antialias=False`` for the previous output
* ``RTDETRv1``, ``RTDETRv2``, ``DFINE``, ``DEIM``, ``DEIMv2`` and ``RFDETR`` default to
  ``antialias=True``, as their upstream resizes PIL images with torchvision. Their detections
  for downscaled images move toward the upstream pipeline (RT-DETRv2-R18: 54 -> 3 detections
  differ from upstream over 14 test images). Pass ``antialias=False`` for the previous output
* **Breaking:** ``TRTEngine`` inputs are ``Buffer`` objects. ``execute``, ``__call__``,
  ``mock_execute``, ``raw_exec``, ``QueuedTRTEngine`` and ``ParallelTRTEngines.submit`` take a
  list of Buffers; wrap numpy arrays with ``Buffer.wrap(array)``. ``get_random_input`` returns
  host Buffers
* **Breaking:** ``TRTEngine.execute`` runs at the shapes of the submitted Buffers and validates
  every input (dtype, rank, static dims, profile bounds). Mismatches raise ``ValueError`` instead
  of copying wrong bytes, and rejected ``set_input_shape`` calls now raise. Dynamic engines return
  outputs at the executed shape
* **Breaking:** ``TRTEngine.raw_exec`` returns device ``Buffer`` views of the outputs instead of
  pointers. Its ``no_warn`` argument is removed
* **Breaking:** ``core.Binding`` wraps a host and a device ``Buffer`` (``host`` / ``device``). Its
  fields are read-only properties. ``min_shape`` / ``max_shape``, ``check``, ``bind``, ``stage``
  and ``fetch`` are new
* **Breaking:** ``Kernel`` no longer takes ``max_arg_cache``
* **Breaking:** ``yolo_efficient_nms_hook`` moved from ``builder.hooks`` to ``image.hooks``
* **Breaking:** ``QueuedTRTEngine`` and ``ParallelTRTEngines`` are no longer exported from the
  top-level ``trtutils``. Import them from ``trtutils.parallel``
* **Breaking:** ``core.cache`` functions are renamed: ``clear_cache`` is ``clear``, ``query_cache``
  is ``query`` and ``store_in_cache`` is ``store``
* **Breaking:** ``preprocessor="hybrid"`` and ``HybridPreprocessor`` are removed. Use
  ``preprocessor="cuda", cpu_resize=True`` (``CUDAPreprocessor(cpu_resize=True)``, CLI
  ``--preprocessor cuda --cpu_resize``)
* ``build_engine(shapes=...)`` accepts ``(min, opt, max)`` triples per input to build a dynamic
  optimization profile. A plain shape still sets a fixed shape, as in 0.6.1
* ``create_stream(non_blocking=True)`` creates a stream that does not synchronize with the
  legacy default stream
* ``build_engine(int8=True)`` without ``data_batcher`` or ``calibration_cache`` attaches no
  calibrator and uses the dynamic ranges set on the network, e.g. by a hook. It used to attach a
  calibrator that never got a batch and to write a temporary cache file. It warns only when some
  tensors have no dynamic range, with their count
* ``read_onnx`` (and so ``build_engine``, ``can_run_on_dla`` and ``inspect_onnx_layers``) raises
  ONNX parse failures with the reason: every TensorRT parser error (node, operator where
  TensorRT reports it, error code, description) and the errors TensorRT logged while parsing,
  such as an LRN bias below 1e-5. The message used to be only "Cannot parse ONNX file"
* ``download_model`` logs one license notice per download, read from the model's new
  ``license`` config field, louder for copyleft and non-commercial licenses (``no_warn`` hides
  it). Depth-Anything-V2 ``base`` / ``large`` are CC-BY-NC-4.0 (were announced as Apache-2.0).
  DEIMv2 is labeled with upstream's current non-commercial DEIMv2 License; upstream was
  Apache-2.0 at the commit the exporter pins and has since relicensed. Torchvision
  classifiers, DeiT / DeiT III and Hands23 now get a notice too; ``regnet_y_128gf`` and
  ``vit_h_14`` (SWAG weights) are CC-BY-NC-4.0
* Download configs name their exporter with an ``exporter`` key (looked up in the exporter
  registry) instead of being routed by model-name substrings, and a ``"_defaults"`` object
  fills keys shared by a config file's entries

Performance
^^^^^^^^^^^
* Buffers already on the device skip the host-to-device copy: 1080p ``Detector.end2end`` on an
  RTX 5080 goes from 1.22 to 0.88 ms
* CPU preprocessing packs a batch in one pass: 8 x 1080p takes 24-34 ms on a Jetson AGX Orin
  and 7-8 ms on an RTX 5080
* ``TRTPreprocessor`` runs at the submitted batch size: one 1080p image takes 0.63 ms on an
  RTX 5080
* ``preprocessor="cuda", cpu_resize=True``: yolo11n end2end 0.86 ms on 1080p (RTX 5080), vs
  0.98 ms without ``cpu_resize``
* PPOCR with the default CUDA postprocessors: 14-line 1080p page about 7.0 ms on an RTX 5080
* Less host work per ``Buffer`` and per ``TRTEngine.raw_exec`` call. On a Jetson AGX Orin, the
  trtutils time of ``raw_exec([Buffer.wrap(tensor)])`` drops from 21.3 to 14.9 us, ``raw_exec``
  with a reused Buffer from 12.0 to 7.7 us, and ``Buffer.from_ptr`` from 4.4 to 2.5 us

Fixed
^^^^^
* ``PlacementReport.network_devices`` places the layers of TensorRT 10 Myelin engines, which
  suffix layer names with ``_myl<graph>_<layer>`` and list fused layers only in the inspector
  ``Metadata``; it was empty for them. New ``EngineLayer.onnx_layers`` holds those names
* ``research.axonn.build_engine`` without ``calibration_cache`` no longer fails its final INT8
  build (TensorRT ``_Map_base::at``) after the DLA profiling build used up the batcher: both builds
  share one temporary calibration cache
* ``ImageBatcher`` (and the CLI's INT8 calibration) feeds RGB images, as the image models do at
  inference. It fed OpenCV's BGR, so INT8 engines were calibrated on swapped channels. New
  ``mean`` / ``std`` normalize like the image models; ``bgr=True`` (``--bgr``) keeps BGR for
  engines that swap channels themselves, such as ``Model.build(embed_sst=True)``
* ``jetson.benchmark_engine`` / ``benchmark_engines`` raise a ``RuntimeError`` naming
  ``tegra_interval`` and ``iterations`` when no tegrastats sample lands inside an inference
  (previously an opaque ``ValueError``), and warn when only some inferences have a sample
* ``benchmark_engine`` / ``benchmark_engines`` and their ``jetson`` versions raise
  ``ValueError`` for ``iterations < 1`` before building engines. ``iterations=0`` used to fail
  after the run with "Raw data cannot be empty"
* ``jetson.profile_engine`` runs without CUDA graphs, then restores the engine's graph flag and
  profiler. Graph replays never call the profiler, so per-layer results could be empty
* ``profile_engine(jetson=True)`` and ``trtutils profile --jetson`` use the Jetson default of 10000 iterations
  unless ``iterations`` is given. The dispatcher always forwarded 100
* ``DFINE`` and ``DEIM`` default to ``mean=None, std=None`` (plain 0-1 input), as upstream
  D-FINE and DEIM evaluate. They applied ImageNet mean/std, which changes their outputs: on the
  five test images, 21 of the 54 upstream detections above 0.5 survived for dfine_n and 31 of 40
  for deim_dfine_s, with 18 and 2 spurious ones added. Detections now match upstream PyTorch.
  Pass the old ``mean`` / ``std`` to keep the previous behavior. ``DEIMv2`` keeps its ImageNet
  default, which only its DINOv3 sizes (s, m, l, x) use; pass ``mean=None, std=None`` for the
  HGNetv2 sizes (atto, femto, pico, n)
* The DEIM export runs with autograd off, like the other exporters
* ``TRTEngine(shape_contexts=N)`` and the OCR ``width_bucket`` option work on TensorRT 8.6
  (Jetson). They failed with ``Assertion mOptimizationProfile >= 0 failed`` at the second
  input shape, because contexts cannot share an optimization profile before TensorRT 10.
  There one context now serves every shape
* ``Model.build(..., dla_core=N)`` (and the PP-OCR builds) put the network on the DLA, with
  GPU fallback for the layers it cannot run. Before, a DLA core alone built a GPU-only engine.
  An explicit ``default_device`` / ``gpu_fallback`` or a ``layer_device`` placement wins
* ``download(..., make_static=True)`` works on models over 2GB: only the graph is rewritten, the
  external ``.data`` weights stay as they are. ``simplify`` is skipped for such models (with a
  warning), since the tools cannot write a model over 2GB
* The CLI now errors on unrecognized arguments instead of silently ignoring them (only
  ``trtexec`` forwards unknown arguments). Fixed the ``--shape`` help text typo
* ``RFDETR.build()`` FP16 engines detect again on TensorRT 8.6 (Jetson). The transformer
  LayerNorms now build in FP32; before, rfdetr_s and rfdetr_m found nothing and rfdetr_n only
  low-confidence noise. The rest of the model stays FP16, about 2x faster than an FP32 build
* ``DEIM``, ``DEIMv2`` and ``DFINE`` ``build()`` FP16 engines detect again on TensorRT 8.6
  (Jetson). The decoder now builds in FP32 there; before, deimv2_n, deimv2_s, deim_dfine_s,
  deim_rtdetrv2_r18 and dfine_s found none of the onnxruntime detections and the n models only
  a few. The backbone and encoder stay FP16. TensorRT 10 builds are unchanged. The fix also
  covers ``RTDETRv4``, whose FP16 rtdetrv4_s engine found nothing there
* ``run(..., preprocessed=True)`` on a batch tensor of N>1 images returns all N results instead of
  only the first
* CPU ``linear`` resize (and ``cpu_resize=True``) returns (width, height) ratios. They were
  swapped, which misplaced boxes, keypoints, and masks on non-square model inputs
* ``JIT``, ``NVTX`` and ``LOG.with_level``/``LOG.suppress`` restore the prior state when nested
  or reused. The library stream handler no longer filters by level, so the logger level alone
  decides what is emitted: ``LOG.with_level`` can raise verbosity and ``LOG.level`` tracks
  ``set_log_level``
* ``CUDAPreprocessor`` with integer ``output_range`` bounds, such as ``(-1, 1)``, matches the
  float bounds. The offset reached the kernel as an integer argument, which it read as a float
* ``CUDAPreprocessor`` float16 no longer overruns its output; other dtypes raise ``ValueError``
* Float16-input image models use the ``cuda`` preprocessor (with or without ``cpu_resize``) instead of
  the CPU one
* The package ships ``image/_kernels/postprocess.cuh``. Without it, every CUDA postprocessor but
  OCR failed to compile (``NVRTC_ERROR_COMPILATION``) in a pip install
* ``build_engine`` writes engine files atomically (temp file, then replace), so readers never see
  a half-written engine
* ``can_run_on_dla`` and ``inspect_onnx_layers`` restore the passed ``config``'s default
  device and DLA core. They left it targeting DLA core 0, so a later build reusing the same
  config targeted the DLA
* ``trtexec.build_engine`` passes every requested precision flag for ``fp16``/``int8``,
  ``fp16``/``fp8`` and ``int8``/``fp8`` combinations. It dropped one of them, so layers without
  support for the remaining precision fell back to fp32
* ``build_dla_engine`` builds models that run fully on the DLA. It did not allow GPU fallback,
  so TensorRT rejected the I/O reformats and the build failed
* ``build_dla_engine`` passes ``optimization_level`` on when the model runs fully on the DLA
  or has no DLA layers. Those builds used the default level 3
* ``build_engine(default_device="dla")`` without ``dla_core`` uses DLA core 0. TensorRT had
  selected no core, so the build failed
* ``read_onnx`` raises ``RuntimeError`` on a file TensorRT 8.6 "parses" into an empty network
* ``build_engine`` no longer enables ``DIRECT_IO`` when ``input_tensor_formats`` /
  ``output_tensor_formats`` are given. It forbade I/O reformats, so DLA builds whose rows are not
  64-byte aligned (e.g. fp16 LINEAR with W=48) failed with "no conformant implementation exists"
* ``memcpy_host_to_device*`` gathers non-contiguous arrays before copying. They copied raw strided
  bytes, which corrupted crops and other views
* ``memcpy_device_to_host*`` raises ``ValueError`` on a non-contiguous destination instead of
  writing raw bytes over its parent array
* ``TRTEngine``: an enqueue rejected by TensorRT raises instead of returning the previous outputs
* ``TRTEngine`` / ``allocate_bindings`` size each I/O binding by the bytes its TensorRT format
  spans, not ``prod(shape) * itemsize``. Formats that pad the tensor (``CHW16``, ``CHW32``,
  ``HWC8`` and other vectorized formats with a partial vector, ``DLA_LINEAR`` / ``DLA_HWC4``
  with unaligned rows) made GPU engines write past their bindings into neighboring allocations
  and DLA engines fail to enqueue. An input Buffer smaller than its layout raises ``ValueError``,
  and the failed-enqueue error names that DLA cause
* ``TRTEngine``: inputs with dynamic non-batch dimensions are allocated at their max profile shape
* ``TRTEngine``: a DLA that reads a device input in place no longer reads stale data after the
  input's memory is freed and its address handed out again (PyTorch does this after
  ``torch.cuda.empty_cache()``). TensorRT keeps the DLA mapping of every input address it has
  seen, so such an input is copied into the engine's binding instead. The check applies to
  engines loaded with ``dla_core``, so pass it for DLA engines; other engines load and run
  unchanged. Built with ``ProfilingVerbosity.DETAILED``, only the inputs a DLA layer reads
  directly are checked; at the default ``LAYER_NAMES_ONLY`` (TensorRT and ``build_engine``),
  which cannot tell DLA layers from GPU ones, every input is
* ``TRTEngine``, ``CUDAPreprocessor`` and ``TRTPreprocessor`` destroy the stream they created
  once. A second ``__del__`` (an explicit call, then garbage collection) destroyed the stale handle
  again, which segfaults on Jetson (CUDA 12.2) or frees another stream that reused the handle
* ``TRTEngine(backend="async_v2")`` / ``"async_v3"`` raises ``ValueError`` at construction when the
  installed TensorRT lacks the backend, instead of failing at the first execute
* Pinned host memory is freed only when no Buffer view or numpy array references it, fixing a
  use-after-free on arrays held past a reallocation
* ``Kernel.create_args``: cached argument arrays no longer point at freed buffers after other
  argument sets are created
* Negative Python int kernel arguments are packed as int64. They were packed as uint64
* ``trtexec`` build and run helpers split the command on spaces, breaking paths with spaces. The
  arguments are passed as a list now
* ``trtexec`` builds use ``--memPoolSize=workspace`` for the workspace size on TensorRT 8.4 and
  later. TensorRT 10 removed ``--workspace``
* ``trtutils build --device`` was parsed but not passed to ``build_engine``
* ``core.cache.clear`` (``clear_cache`` in 0.6.1) no longer raises ``FileNotFoundError`` when the
  cache directory does not exist
* INT8 calibration no longer hangs when an image fails to load. The error is raised from the
  batcher's ``get_next_batch``
* INT8 calibration no longer fails with zero worker threads on a 1-CPU machine
* INT8 calibration reuses one device buffer for its batches. It previously leaked one per batch
* INT8 calibration casts each batch to the dtype of its network input. TensorRT reads the batch
  as raw bytes of that dtype, so float32 batches for a float16 input (set by a hook or
  ``input_tensor_formats``) calibrated on garbage: infinite scales, layers moved off the DLA, or a
  crash during the build
* INT8 calibration copies the batches for an int8 network input as float32, casting int8 batches.
  TensorRT binds an int8 input as float32 while calibrating, so int8 batches were read 4x past
  their end: an illegal memory access, a failed ``min_ <= max_`` assertion, or scales around 1e36
  and wrong engine outputs
* ``build_engine`` raises errors raised while reading calibration batches, e.g. by a batcher.
  TensorRT only printed them and treated them as the end of the data, so the build failed with
  "no scaling factors detected" or calibrated on the batches read so far
* INT8 calibration raises ``ValueError`` on a batch with fewer values than its network input (the
  static shape, or the opt shape in ``shapes``). TensorRT read a whole input from the batch's
  device buffer, so it calibrated on the memory past the end of the batch
* A ``QueuedTRTEngine`` that is not stopped is now garbage collected. Its worker thread used to
  hold a reference to the engine
* ``get_random_input`` no longer fails on float16 inputs
* ``QueuedTRTEngine`` / ``ParallelTRTEngines``: an error in a worker thread no longer leaves
  ``retrieve`` waiting forever. It is raised by ``retrieve`` in the caller's thread, and the worker
  keeps serving later inputs. ``ParallelTRTEngines.retrieve`` takes every engine's result first
* ``benchmark_engine`` / ``benchmark_engines``: ``warmup=None`` warms up as documented; 0.6.1
  skipped warmup
* ``register_jit`` functions run Numba-compiled (the ``jit`` extra previously had no effect), and
  ``with JIT:`` restores the previous JIT state on exit
* ``build_engine`` raises on a tensor-format dtype it cannot set (TensorRT 11) instead of dropping it
* ``profile_engine`` no longer logs a TensorRT error or leaves a ``TRTEngine`` feeding its profiler

Removed
^^^^^^^
* ``trtutils.impls`` package: ``impls.yolo.YOLO``, ``ParallelYOLO``, the YOLO variant classes and
  their preprocessors. Use ``image.Detector`` or the ``trtutils.models`` YOLO wrappers
* ``TRTModel``, ``QueuedTRTModel`` and ``ParallelTRTModels``. Use ``TRTEngine`` for raw engines or
  the ``trtutils.image`` models
* ``trtutils yolo`` CLI subcommand. Use ``trtutils detect`` / ``trtutils classify``
* ``TRTEngine.direct_exec``. ``execute`` reads device Buffers in place
* ``cv2ext`` dependency. The few helpers trtutils used now live in ``trtutils.image``
  (``draw_bboxes``, ``draw_text``) and the CPU preprocessing/postprocessing modules
* ``direct_io`` (``build_engine``, ``build_dla_engine``, AxoNN ``build_engine``) and the CLI
  ``--direct_io`` flag. TRT preprocessors with float16 output now build
* ``update_mean_std`` and ``update_output_range`` on the image preprocessors. The CUDA and TRT
  preprocessors ignored them. Create a new preprocessor instead; ``ImageModel.update_mean_std``
  and ``ImageModel.update_input_range`` already do

0.6.1 (2025-06-17)
------------------

Added
^^^^^
* ``core.cuda_free`` and ``core.cuda_host_free`` for freeing CUDA device and host memory
* ``core.allocate_to_device`` and ``core.free_device_ptrs`` for managing CUDA device memory

Fixed
^^^^^
* ``TRTEngine``: Correctly reset input bindings when using ``direct_exec`` or ``raw_exec``

0.6.0 (2025-06-16)
------------------

Added
^^^^^
* TensorRT-based image preprocessing pipeline (``impls.yolo._preprocessors._trt``)
  * Automatically falls back to CUDA or CPU preprocessors when unsupported
* Engine cache utilities (``core.cache``) enabling on-disk reuse of timing caches and faster start-up
* Just-In-Time kernel generation via ``_jit`` module and ``--jit`` CLI flag
* Managed (Unified) CUDA memory option for ``TRTEngine``
* Device-specific DLA core selection through ``--dla-core`` flag
* Faster scale-swap-transpose (SST) CUDA kernel implementation
* Multi-stream and live-webcam demo applications residing in ``demos/``
* Alternative preprocessing methods measured in benchmarking
* Additional verbose / debug CLI flags and richer ``inspect`` command output

Changed
^^^^^^^
* Lazy loading of TensorRT plugins and YOLO preprocessors reduces import overhead
* Default host-side memory allocator uses pagelocked memory for all allocations; managed memory enabled by additional flag.

Fixed
^^^^^
* Resolved occasional overwrite of benchmark result files
* Miscellaneous stability fixes identified by the expanded CI test-suite


0.5.0 (2025-04-24)
------------------

Added
^^^^^
* Comprehensive engine builder subpackage (``builder``) and ``trtutils build`` CLI command
  * Layer-wise progress bar, timing cache support, and INT8 calibration via ``ImageBatcher`` / ``Calibrator``
  * Dedicated DLA build helpers (``builder._dla``) with per-layer precision and chunk-size specification
* Support for TensorRT ``execute_async_v3`` backend
* Unified logging facility exported through ``trtutils.get_logger``
* Extensive benchmarking scripts with automatic documentation generation
* Continuous Integration pipelines and greatly expanded automated test-suite (#40)

Improved
^^^^^^^^
* Enhanced YOLO CLI (image batching, new convenience flags)
* Build and benchmarking documentation now generated automatically in CI
* Utilization of timing caches when building engines with ``trtexec`` for faster rebuilds

Fixed
^^^^^
* Memory leak in ``CUDAPreprocessor`` due to incorrect explicit free call
* Numerous minor bugs uncovered by the new tests


0.4.1 (2025-03-04)
------------------

Added
^^^^^
* core.init_cuda
  * Use to start CUDA if not using a TRTEngine and only the core setup.
* benchmark_engines and jetson.benchmark_engines
  * Can benchmark TRTEngines in concurrently running mode
* Example yolo CLI program
  * Currently only support video file input and display.
* General CLI fixes for trtexec
* Experimental non-pagelocked memory addressing for TRTengines
  * Unstable, should be used with caution. Will be refined in the future
  * Does not provide performance improvement, simply for testing speedup of pagelocked memory utilization. As such, low-priority
* Basic internal profiling setup for YOLO objects.
  * No current public access, but accessible through: (_pre)(_infer)(_post)_profile attributes
  * Only stores last timestamp tuple
  * No end2end method support yet

Fixed
^^^^^
* yolo.CUDAPreprocessor using the wrong block size during resize call
* Various fixes and extensions to ParallelTRTEngines

0.4.0 (2024-12-05)
------------------

Added
^^^^^
* CUDA-based resize kernels

  * Perform linear or letterbox resizing

* core.create_kernel_args and core.Kernel

0.3.4 (2024-11-12)
------------------

Added
^^^^^
* CUDA-based preprocessing for YOLO:

  * Introduced ``CUDAPreprocessor`` and ``CPUPreprocessor``
  * Additional parameters in YOLO constructor and methods:

    * ``conf_thres``
    * ``extra_nms``, ``agnostic_nms``
    * ``resize_method``, ``preprocessing_unit``

* Runtime CUDA kernel generation with NVRTC:

  * Final transform (transpose from HWC to BCHW) reduced from 50ms to 5ms for 1280x1280, achieving a 10x speedup

Improved
^^^^^^^^
* Multi-threading safety:

  * ``ParallelYOLO`` enforces serial deserialization of engine files
  * ``CUDAProcessor`` now serializes initialization
  * Core CUDA/NVRTC calls use mutexes

0.3.3 (2024-10-31)
------------------

Added
^^^^^
* ``impls.yolo.YOLO``:

  * Added ``input_range`` parameter for specifying the input range
  * ``YOLOX`` uses ``[0:255]``, all others use ``[0:1]``

0.3.2 (2024-10-31)
------------------

Added
^^^^^
* Variations of ``impls.yolo.YOLO``: YOLOv7, YOLOv8, YOLOv9, YOLOv10, and YOLOX

Changed
^^^^^^^
* ``impls.yolo.YOLO``:

  * Version inference is now automatic
  * Postprocessing determined from outputs

0.3.1 (2024-10-29)
------------------

Improved
^^^^^^^^
* Outputs from ``impls.yolo.YOLO`` now use standard Python types:

  * Improved compatibility with JIT compilers like ``numba``

0.3.0 (2024-10-25)
------------------

Added
^^^^^
* ``impls.yolo.ParallelYOLO``: Enables running multiple YOLO models simultaneously

Improved
^^^^^^^^
* ``TRTEngine``:

  * Uses async memory copies and execution
  * Implements pagelocked memory on host

Removed
^^^^^^^
* ``backend`` submodule: Deprecated in favor of CUDA Python engines

0.2.3 (2024-10-17)
------------------

Added
^^^^^
* ``jetson.benchmark_engine`` integrated with ``jetsontools > 0.0.3``

Improved
^^^^^^^^
* ``TRTEngine``: Enhanced threading documentation

Fixed
^^^^^
* ``trtexec.build_engine``: Correctly builds for DLA core 0

0.2.2 (2024-10-17)
------------------

Changed
^^^^^^^
* ``TRTEngine``:

  * Uses ``execute_async_v2`` for inference
  * ``core.create_engine`` now creates a ``cudaStream``

0.2.1 (2024-10-16)
------------------

Added
^^^^^
* Locks for TensorRT engine creation and CUDA memory allocation

0.2.0 (2024-10-02)
------------------

Added
^^^^^
* ``benchmark_engine``: Measures engine latency
* Submodules:

  * ``jetson``
  * ``impls``
  * ``impls.yolo``: Supports YOLO variants (V7 to V10)

Changed
^^^^^^^
* ``trtexec.build_from_onnx`` renamed to ``trtexec.build_engine``

0.1.2 (2024-10-10)
------------------

Added
^^^^^
* Async and parallel execution classes:

  * ``QueuedTRTEngine``, ``QueuedTRTModel``
  * ``ParallelTRTEngine``, ``ParallelTRTModel``

0.1.1 (2024-07-30)
------------------

Fixed
^^^^^
* Resolved ``AttributeError`` during deallocation crashes

0.1.0 (2024-07-30)
------------------

Changed
^^^^^^^
* Default ``TRTEngine`` now uses CUDA Python:

  * Improved stability and compatibility
  * Legacy PyCUDA version available via ``trtutils.backends.PyCudaTRTEngine``

0.0.8 (2024-07-21)
------------------

Added
^^^^^
* ``trtexec`` submodule:

  * Locate and run ``trtexec`` commands programmatically

0.0.3 (2024-02-22)
------------------

Fixed
^^^^^
* Correct package detection as fully typed

Improved
^^^^^^^^
* Examples, documentation, and stricter linting/typing

Added
^^^^^
* PyCUDA install script for Linux
