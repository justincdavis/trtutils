.. _models:

================
Supported Models
================

This page lists all models currently supported by trtutils.

Downloading and building
------------------------

Every wrapper in ``trtutils.models`` (``YOLOv8``, ``RFDETR``, ``DepthAnythingV2``, ...) has
a ``download()`` and a ``build()`` classmethod. Each wrapper's family key and default size are
class attributes (``_model_type``, ``_default_imgsz``); the model names to pass are listed below.

.. code-block:: python

    from trtutils.models import YOLOv8

    YOLOv8.download("yolov8n", "yolov8n.onnx")
    YOLOv8.build("yolov8n.onnx", "yolov8n.engine")
    model = YOLOv8("yolov8n.engine")

- ``Model.download(model, output, imgsz=None, opset=17, *, classes=None, simplify=True,
  no_cache=None, verbose=None)`` exports the model to ONNX. ``imgsz`` is an int (square) or
  ``(height, width)``; the default is the model's size (the ``_default_imgsz`` noted below).
  It raises ``ValueError`` for sizes the model does not allow (a fixed size, or not divisible
  by the patch size or output stride).
- ``Model.build(onnx, output, imgsz=None, batch_size=1, dla_core=None, opt_level=3, *,
  verbose=None, embed_sst=False, dynamic_batch=None, **kwargs)`` builds the engine with the
  model's build hooks. When ``imgsz`` is omitted it is read from the ONNX. ``dynamic_batch``
  builds an engine that runs any batch from 1 to ``batch_size`` (needs an ONNX with a
  symbolic batch axis); some families default to it. Other keyword arguments go to
  :func:`~trtutils.builder.build_engine`.
- The CLI downloads without the wrapper class:

  .. code-block:: console

      $ python -m trtutils download --model yolov8n --output yolov8n.onnx
      $ python -m trtutils download --model osnet_x1_0_msmt17 --output osnet.onnx --imgsz 320 160
      $ python -m trtutils download --model dinov3_vits16 --output dinov3.onnx --dynamic
      $ python -m trtutils download --list_models

  Options are ``--model``, ``--output``, ``--imgsz SIZE`` or ``--imgsz HEIGHT WIDTH``
  (non-square sizes only for exporters that accept them), ``--opset`` (default 17),
  ``--batch``, ``--dynamic`` (a symbolic batch axis; cannot be combined with ``--batch``),
  ``--classes`` (YOLOE), ``--simplify [TOOL ...]``, ``--no_cache``, ``--requirements_export``
  and ``--list_models``. Exporters run in their own virtual environment.

Antialiased resizing
--------------------

The wrappers resize like their upstream preprocessing. Where upstream resizes PIL images with
PIL or torchvision (an antialiased resize), the wrapper defaults to ``antialias=True``: a
downscale filters with a tent as wide as the scale factor, per axis, as PIL's ``BILINEAR`` and
torchvision's ``antialias=True`` do. That is the torchvision classifiers and DeepLabV3,
DeiT / DeiT III, DINOv3, and RT-DETRv1, RT-DETRv2, RT-DETRv4, D-FINE, DEIM, DEIMv2 and RF-DETR.
The other wrappers (Ultralytics YOLO, YOLOv7/v9/v10/v12/v13, YOLOX, RT-DETRv3, RTMO, YuNet,
Depth Anything, hand interaction) default to
``antialias=False``, plain bilinear like their upstream ``cv2.resize``. Pass ``antialias`` to
the constructor, or to ``preprocess``, to change it; images that are not downscaled resize the
same either way.

Object Detection
-----------------

YOLO Models
~~~~~~~~~~~

All detectors default to 640x640 unless noted. Wrapper classes are in ``trtutils.models``;
``YOLO`` and ``DETR`` are the generic presets they build on.

1. **Ultralytics YOLO** (``YOLOv3``, ``YOLOv5``, ``YOLOv8``, ``YOLOv11``, ``YOLOv26``)

   - YOLOv3: ``yolov3tu``, ``yolov3u``, ``yolov3sppu``
   - YOLOv5: ``yolov5nu``, ``yolov5su``, ``yolov5mu``, ``yolov5lu``, ``yolov5xu`` (and the ``6u`` variants)
   - YOLOv8: ``yolov8n``, ``yolov8s``, ``yolov8m``, ``yolov8l``, ``yolov8x``
   - YOLOv11: ``yolov11n``, ``yolov11s``, ``yolov11m``, ``yolov11l``, ``yolov11x``
   - YOLOv26: ``yolov26n``, ``yolov26s``, ``yolov26m``, ``yolov26l``, ``yolov26x``
   - GitHub: `ultralytics/ultralytics <https://github.com/ultralytics/ultralytics>`_

2. **YOLOv7** (``YOLOv7``): ``yolov7t``, ``yolov7m``, ``yolov7x``, ``yolov7w6``, ``yolov7e6``,
   ``yolov7d6``, ``yolov7e6e``

   - GitHub: `WongKinYiu/yolov7 <https://github.com/WongKinYiu/yolov7>`_

3. **YOLOv9** (``YOLOv9``): ``yolov9t``, ``yolov9s``, ``yolov9m``, ``yolov9c``, ``yolov9e`` and
   the Ultralytics ``u`` variants (``yolov9tu`` ... ``yolov9eu``)

   - GitHub: `WongKinYiu/yolov9 <https://github.com/WongKinYiu/yolov9>`_

4. **YOLOv10** (``YOLOv10``): ``yolov10n``, ``yolov10s``, ``yolov10m``, ``yolov10b``,
   ``yolov10l``, ``yolov10x`` and the ``u`` variants (``yolov10nu``, ``yolov10su``,
   ``yolov10mu``, ``yolov10lu``, ``yolov10xu``)

   - GitHub: `THU-MIG/yolov10 <https://github.com/THU-MIG/yolov10>`_

5. **YOLOv12** (``YOLOv12``): ``yolov12n``, ``yolov12s``, ``yolov12m``, ``yolov12l``,
   ``yolov12x`` and the ``u`` variants (``yolov12nu`` ... ``yolov12xu``)

   - GitHub: `sunsmarterjie/yolov12 <https://github.com/sunsmarterjie/yolov12>`_

6. **YOLOv13** (``YOLOv13``): ``yolov13n``, ``yolov13s``, ``yolov13l``, ``yolov13x``

   - GitHub: `iMoonLab/yolov13 <https://github.com/iMoonLab/yolov13>`_

7. **YOLOX** (``YOLOX``): ``yoloxn``, ``yoloxt``, ``yoloxs``, ``yoloxm``, ``yoloxl``,
   ``yoloxx``, ``yolox_darknet``

   - GitHub: `Megvii-BaseDetection/YOLOX <https://github.com/Megvii-BaseDetection/YOLOX>`_

DETR Models
~~~~~~~~~~~

8. **RT-DETRv1** (``RTDETRv1``): ``rtdetrv1_r18``, ``rtdetrv1_r34``, ``rtdetrv1_r50m``,
   ``rtdetrv1_r50``, ``rtdetrv1_r101``, ``rtdetrv1_lu``, ``rtdetrv1_xu`` (the last two are
   Ultralytics' RT-DETR-L and X). Size 640 only.

   - GitHub: `lyuwenyu/RT-DETR <https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetr_pytorch>`_

9. **RT-DETRv2** (``RTDETRv2``): ``rtdetrv2_r18``, ``rtdetrv2_r34``, ``rtdetrv2_r50m``,
   ``rtdetrv2_r50``, ``rtdetrv2_r101``. Size 640 only.

   - GitHub: `lyuwenyu/RT-DETR <https://github.com/lyuwenyu/RT-DETR/tree/main/rtdetrv2_pytorch>`_

10. **RT-DETRv3** (``RTDETRv3``): ``rtdetrv3_r18``, ``rtdetrv3_r34``, ``rtdetrv3_r50``.
    Size 640 only.

    - GitHub: `clxia12/RT-DETRv3 <https://github.com/clxia12/RT-DETRv3>`_

11. **RT-DETRv4** (``RTDETRv4``): ``rtdetrv4_s``, ``rtdetrv4_m``, ``rtdetrv4_l``,
    ``rtdetrv4_x``. Size 640 only.

    - GitHub: `RT-DETRs/RT-DETRv4 <https://github.com/RT-DETRs/RT-DETRv4>`_

12. **D-FINE** (``DFINE``): ``dfine_n``, ``dfine_s``, ``dfine_m``, ``dfine_l``, ``dfine_x``.
    Size 640 only.

    - GitHub: `Peterande/D-FINE <https://github.com/Peterande/D-FINE>`_
    - Input: stretched resize, scaled to 0-1, no mean/std (the default)

13. **DEIM** (``DEIM``): ``deim_dfine_{n,s,m,l,x}`` and ``deim_rtdetrv2_{r18,r34,r50m,r50,r101}``.
    Size 640 only.

    - GitHub: `Intellindust-AI-Lab/DEIM <https://github.com/Intellindust-AI-Lab/DEIM>`_
    - Input: stretched resize, scaled to 0-1, no mean/std (the default)

14. **DEIMv2** (``DEIMv2``): ``deimv2_atto`` (320), ``deimv2_femto`` (416), ``deimv2_pico``,
    ``deimv2_n``, ``deimv2_s``, ``deimv2_m``, ``deimv2_l``, ``deimv2_x`` (640). Each model
    accepts only its own size.

    - GitHub: `Intellindust-AI-Lab/DEIMv2 <https://github.com/Intellindust-AI-Lab/DEIMv2>`_
    - Input: stretched resize, scaled to 0-1. The DINOv3 sizes (s, m, l, x) then apply ImageNet
      mean/std (the default); the HGNetv2 sizes (atto, femto, pico, n) do not, so pass
      ``mean=None, std=None`` for them

15. **RF-DETR** (``RFDETR``): ``rfdetr_n`` (384), ``rfdetr_s`` (512), ``rfdetr_m`` (576),
    ``rfdetr_l`` (704); ``n``, ``s`` and ``l`` accept only their own size, sizes must be
    divisible by 32

    - GitHub: `roboflow/rf-detr <https://github.com/roboflow/rf-detr>`_
    - Sizes: Nano, Small, Medium, Large

Depth Estimation
----------------

All Depth Anything wrappers default to 518x518.

1. **Depth-Anything-V1** (``DepthAnythingV1``)

   - GitHub: `LiheYoung/Depth-Anything <https://github.com/LiheYoung/Depth-Anything>`_

2. **Depth-Anything-V2** (``DepthAnythingV2``)

   - GitHub: `DepthAnything/Depth-Anything-V2 <https://github.com/DepthAnything/Depth-Anything-V2>`_
   - Metric models (``DepthAnythingV2Metric``): the indoor (Hypersim, up to 20 m) and outdoor
     (Virtual KITTI 2, up to 80 m) checkpoints from upstream's ``metric_depth``. They output
     depth in metres, so the wrapper returns the maps as is (``normalize=False``); the maps
     have the engine's input size, resize them to the image for per-pixel metres.

3. **Depth-Anything-V3** (``DepthAnythingV3``)

   - GitHub: `ByteDance-Seed/depth-anything-3 <https://github.com/ByteDance-Seed/depth-anything-3>`_
   - ``small``, ``base`` and ``large`` are the any-view main series (``large`` is the
     ``DA3-LARGE-1.1`` checkpoint) run on a single image; ``mono_large`` and
     ``metric_large`` are the monocular models.
   - ``metric_large`` is not in metres by itself: upstream gives
     ``metric_depth = focal * output / 300`` with ``focal`` in pixels. Pass
     ``normalize=False`` to ``DepthAnythingV3`` to get the raw output for that.

4. **Depth Pro 2** (``DepthPro2``)

   - GitHub: `apple-aiml-research/ml-depth-pro-2 <https://github.com/apple-aiml-research/ml-depth-pro-2>`_
   - ``DepthPro2``, sizes ``small``, ``base``, ``large`` and ``huge`` (upstream's S, B, L
     and H+), single images only: the video mode's cross-frame attention is not exported.
   - The engine outputs ``depth``, metric depth in metres along the optical axis, and
     ``focal_length``, the focal length in pixels of the engine input that upstream's
     field-of-view estimator predicts inside the graph (depth is
     ``focal_length / (width * inverse_depth)``). The wrapper returns the metres as is
     (``normalize=False``). As upstream, depth is infinite where the inverse depth is zero,
     e.g. the sky. The focal length is the second output of each image from ``run``:
     ``model.run(image)[1]`` (``model.run(images)[i][1]`` for a list). A known focal
     length (camera intrinsics) cannot be passed in yet.
   - Upstream runs at the image's own resolution; any ``(height, width)`` divisible by 32
     exports, the default is ``(576, 1024)``. The image is resized without padding, so pick
     the camera's aspect ratio: a squashed image also changes the estimated focal length.
   - The weights are for non-commercial research use only, see the license table.

5. **Depth Pro** (``DepthPro``)

   - GitHub: `apple/ml-depth-pro <https://github.com/apple/ml-depth-pro>`_
   - ``DepthPro``, one model (``depth_pro``): DINOv2 ViT-L encoders over a pyramid of
     384-pixel patches, an image encoder and a field-of-view head, at a fixed 1536x1536.
     Depth Pro 2 is its successor; upstream does not mark Depth Pro deprecated.
   - Same outputs as Depth Pro 2: ``depth`` in metres (clamped to [1e-4, 1e4] as upstream)
     and ``focal_length`` in pixels of the 1536x1536 input, from the model's own
     field-of-view estimate; ``normalize=False`` by default. The image is resized to a
     square without padding, as upstream's ``infer`` does (bilinear, no antialiasing).
   - The weights are for non-commercial research use only, see the license table.

Relative-depth models return each depth map min-max normalized to [0, 1]
(``DepthEstimator(normalize=True)``, the default). Upstream resizes with a bicubic filter
that keeps the aspect ratio; trtutils resizes linearly to the square engine input, so
expect small differences against upstream's own ``infer_image``.

Feature Extraction
------------------

Every feature extractor also embeds the boxes of a frame with ``end2end_boxes(image, boxes)``,
one ``(N, D)`` row per box (e.g. detections for tracking or re-ID), whatever the engine batch.

1. **DINOv3** (``DINOv3``) - self-supervised ViT backbones (LVD-1689M weights), exported
   through timm with a class-token embedding and a dense patch feature map

   - GitHub: `facebookresearch/dinov3 <https://github.com/facebookresearch/dinov3>`_
   - Images are resized with ``linear`` and antialiased (``antialias=True``, the default),
     as upstream's timm transform resizes PIL images bicubic: embeddings of heavily
     downscaled images match that resize to cosine similarity 0.997 or better (0.93 to
     0.98 with ``antialias=False``). Embed queries and galleries with the same pipeline
   - The export scales the residual stream by 1/16 (and each LayerNorm epsilon by 1/256), which
     leaves the outputs unchanged but keeps ViT-L and ViT-H+ inside the FP16 range
   - ``dinov3_vith16plus`` is over 2GB: its weights are written to ``dinov3_vith16plus.onnx.data``
     beside the ONNX (keep the two together) and it is not simplified

2. **DINOv3 ConvNeXt** (``DINOv3ConvNeXt``) - the ConvNeXt distillations of DINOv3 (tiny,
   small, base, large), exported through timm with a pooled embedding and the last-stage
   feature map (stride 32)

   - GitHub: `facebookresearch/dinov3 <https://github.com/facebookresearch/dinov3>`_
   - Convolutional throughout (no attention), so a better candidate than the ViTs for INT8
     and DLA builds on Jetson; FP16 builds need no layers pinned to FP32
   - Images are resized with ``linear`` and antialiased (``antialias=True``), as for DINOv3

Person Re-Identification
------------------------

Re-ID models are ``FeatureExtractor`` models: ``end2end_boxes(frame, boxes)`` embeds the person
detections of a frame, and a tracker matches them across frames by cosine similarity.

1. **OSNet** (``OSNet``) - Omni-Scale Network person re-ID from torchreid, 512-d embeddings
   from a ``(height, width) = (256, 128)`` crop, L2 normalized by default

   - Widths ``x0_25``, ``x0_5``, ``x0_75``, ``x1_0``, trained on MSMT17 (``osnet_<width>_msmt17``)
     or Market-1501 (``osnet_<width>_market1501``)
   - GitHub: `KaiyangZhou/deep-person-reid <https://github.com/KaiyangZhou/deep-person-reid>`_
   - FP16 builds keep the depthwise convolutions in FP32: on TensorRT 10.15 many FP16 builds
     with a fixed batch otherwise pick depthwise kernels that make every embedding wrong
   - Engines are built with a dynamic batch (1 to ``batch_size``); build with a batch that
     fits your detections per frame, e.g. ``OSNet.build(onnx, engine, batch_size=32)``
   - Fully convolutional: other ``(height, width)`` sizes can be downloaded
     (``--imgsz 320 160``)

2. **FastReID** (``FastReID``) - BoT, AGW and SBS person re-ID baselines from FastReID,
   2048-d embeddings (the feature after the BN neck, as FastReID evaluates), L2 normalized by
   default

   - ``fastreid_<method>_<backbone>_<dataset>``: BoT (``bot_r50``, ``bot_r50_ibn``), AGW
     (``agw_r50``) and SBS (``sbs_r50``, ``sbs_r50_ibn``, ``sbs_s50``, ``sbs_r101_ibn``),
     each trained on Market-1501 (``_market1501``) or MSMT17 (``_msmt17``)
   - BoT and AGW take ``(height, width) = (256, 128)`` crops, SBS ``(384, 128)``; ``build``
     reads the size from the ONNX
   - GitHub: `JDAI-CV/fast-reid <https://github.com/JDAI-CV/fast-reid>`_ (exported with the
     v0.1.1 code the model zoo weights were released with)
   - FastReID normalizes 0-255 RGB inside the network; the export starts after that step and
     the wrapper applies the same ImageNet mean / std on a 0-1 range
   - Upstream resizes crops with bicubic interpolation (BoT-SORT uses bilinear, like
     trtutils' ``linear``); embeddings of small, heavily upscaled crops depend on the filter
   - Engines are built with a dynamic batch (1 to ``batch_size``), as for OSNet
   - FP16 builds need no precision pins: unlike OSNet, 48 fixed-batch FP16 builds without a
     hook (12 per process; ResNet, ResNet-IBN and ResNeSt backbones) all matched onnxruntime on
     TensorRT 10.15

3. **DINOv2** (``DINOv2``) - self-supervised ViT-S, B and L /14 backbones (LVD-142M weights),
   with and without registers, exported through timm with a class-token embedding and a
   dense patch feature map (stride 14, register tokens dropped)

   - GitHub: `facebookresearch/dinov2 <https://github.com/facebookresearch/dinov2>`_
   - Apache-2.0 weights, ungated: the permissive choice among the feature extractors
   - The position embedding has a fixed size: the download resamples the pretrained one
     (trained at 518) to the requested size, so build each size from its own ONNX
   - FP16 builds need no layers pinned to FP32
   - The same ``linear`` resize caveat as DINOv3 applies

Image Restoration / Super-Resolution
------------------------------------

1. **Real-ESRGAN** (``RealESRGAN``) - ``realesrgan_x4plus`` (RRDBNet, 23 blocks),
   ``realesrgan_x2plus`` (RRDBNet, 2x), ``realesrgan_general_x4v3`` (SRVGGNetCompact, small
   and fast)

   - GitHub: `xinntao/Real-ESRGAN <https://github.com/xinntao/Real-ESRGAN>`_
   - BSD-3-Clause licensed
   - The engine input is static and images are never rescaled: download and build at the
     size of your images (``--imgsz 480 640`` is the default). Smaller images are padded at
     the bottom and right by reflection and the result cropped back; larger images raise
     ``ValueError`` (tiled inference is not supported yet). ``realesrgan_x2plus`` needs an even
     height and width.
   - ``realesrgan_general_x4v3`` is upstream's ``-dn 1`` (no blend with the denoise weights).
   - Results are ``(scale * height, scale * width, 3)`` uint8 BGR images, see
     :class:`~trtutils.image.ImageRestorer`. Memory grows with the output: on an RTX 5080
     (TensorRT 10.15, FP16) ``realesrgan_x4plus`` needs 1.7 GB of device memory at 480x640,
     2.6 GB at 600x800, 5.0 GB at 720x1280 and 11.2 GB at 1080x1920 (about 1 s per image).
     Builds above about 600x800 fail with the default 4 GB builder workspace; pass a larger
     one, e.g. ``RealESRGAN.build(onnx, engine, workspace=14)``.

Classification
--------------

1. **Torchvision Classifiers** (``AlexNet``, ``ConvNeXt``, ``DenseNet``, ``EfficientNet``,
   ``EfficientNetV2``, ``GoogLeNet``, ``Inception``, ``MaxViT``, ``MNASNet``, ``MobileNetV2``,
   ``MobileNetV3``, ``RegNet``, ``ResNet``, ``ResNeXt``, ``ShuffleNetV2``, ``SqueezeNet``,
   ``SwinTransformer``, ``SwinTransformerV2``, ``VGG``, ``ViT``, ``WideResNet``)

   - Default size 224 (299 for ``Inception``)
   - Model names are torchvision's, e.g. ``resnet18``, ``vit_b_16``, ``efficientnet_v2_s``,
     ``regnet_y_400mf``; the full set is in ``download/configs/torchvision_classifier.json``
   - See: `PyTorch Vision Classification Models <https://docs.pytorch.org/vision/main/models.html#classification>`_

2. **DeiT** (``DeiT``) - ImageNet-1k classifiers, exported through timm

   - ``deit_tiny``, ``deit_small``, ``deit_base``, ``deit_base_hr``
   - Distilled: ``deit_tiny_distilled``, ``deit_small_distilled``, ``deit_base_distilled``,
     ``deit_base_distilled_hr`` (class and distillation heads averaged, one output)
   - GitHub: `facebookresearch/deit <https://github.com/facebookresearch/deit>`_
   - Apache-2.0 licensed

3. **DeiT III** (``DeiT3``) - ImageNet-1k classifiers, exported through timm

   - ``deit3_small``, ``deit3_medium``, ``deit3_base``, ``deit3_large``, ``deit3_huge``,
     ``deit3_small_hr``, ``deit3_base_hr``, ``deit3_large_hr``
   - ImageNet-22k pretrained: the same names with ``_in22k`` (e.g. ``deit3_base_in22k``,
     ``deit3_base_in22k_hr``)
   - GitHub: `facebookresearch/deit <https://github.com/facebookresearch/deit>`_
   - Apache-2.0 licensed

   DeiT and DeiT III download at any ``imgsz`` divisible by the patch size (16, or 14 for
   ``deit3_huge``); timm resamples the position embeddings. ``_hr`` models are fine-tuned at
   384 and default to it, the others to 224. Both wrappers preprocess with ``center_crop`` and
   ``crop_pct=0.9``; the ``_hr`` and ``_in22k`` weights were evaluated with ``crop_pct=1.0``.

4. **MobileNetV4** (``MobileNetV4``) - ImageNet-1k classifiers, exported through timm

   - ``mobilenetv4_conv_small`` (224), ``mobilenetv4_conv_medium`` (256),
     ``mobilenetv4_conv_large`` (384), ``mobilenetv4_hybrid_medium`` (256),
     ``mobilenetv4_hybrid_large`` (384); the hybrid models add attention blocks
   - GitHub: `huggingface/pytorch-image-models <https://github.com/huggingface/pytorch-image-models>`_
   - Apache-2.0 licensed

   Each model defaults to its timm train size (in brackets) and downloads at any ``imgsz``
   divisible by 32. The wrapper preprocesses with ``center_crop`` and ``crop_pct=0.95``, the
   timm value at the train size; pass ``crop_pct=0.875`` for ``mobilenetv4_conv_small``.
   timm also evaluates at a larger test size (``conv_small`` 256, the 256 models 320, the
   384 models 448) with ``crop_pct=1.0`` (0.95 for ``conv_small``): download at that
   ``imgsz`` and pass that ``crop_pct``. timm resizes bicubic, trtutils bilinear.

5. **Ultralytics YOLO** (``YOLOv8Cls``, ``YOLOv11Cls``, ``YOLOv26Cls``) - classification heads, default size 224

   - YOLOv8: ``yolov8n-cls``, ``yolov8s-cls``, ``yolov8m-cls``, ``yolov8l-cls``, ``yolov8x-cls``
   - YOLOv11: ``yolov11n-cls``, ``yolov11s-cls``, ``yolov11m-cls``, ``yolov11l-cls``, ``yolov11x-cls``
   - YOLOv26: ``yolov26n-cls``, ``yolov26s-cls``, ``yolov26m-cls``, ``yolov26l-cls``, ``yolov26x-cls``
   - GitHub: `ultralytics/ultralytics <https://github.com/ultralytics/ultralytics>`_
   - AGPL-3.0 and commercial licensed, be aware of license restrictions

Instance Segmentation
----------------------

1. **Ultralytics YOLO** (``YOLOv8Seg``, ``YOLOv9Seg``, ``YOLOv11Seg``, ``YOLOv26Seg``) - segmentation heads, default size 640

   - YOLOv8: ``yolov8n-seg``, ``yolov8s-seg``, ``yolov8m-seg``, ``yolov8l-seg``, ``yolov8x-seg``
   - YOLOv9: ``yolov9c-seg``, ``yolov9e-seg`` (the only sizes Ultralytics publishes)
   - YOLOv11: ``yolov11n-seg``, ``yolov11s-seg``, ``yolov11m-seg``, ``yolov11l-seg``, ``yolov11x-seg``
   - YOLOv26: ``yolov26n-seg``, ``yolov26s-seg``, ``yolov26m-seg``, ``yolov26l-seg``, ``yolov26x-seg``
   - GitHub: `ultralytics/ultralytics <https://github.com/ultralytics/ultralytics>`_
   - AGPL-3.0 and commercial licensed, be aware of license restrictions

2. **YOLOv12-seg** (``YOLOv12Seg``) - the YOLOv12 authors' segmentation models (Ultralytics publishes none)

   - ``yolov12n-seg``, ``yolov12s-seg``, ``yolov12m-seg``, ``yolov12l-seg``, ``yolov12x-seg``
   - GitHub: `sunsmarterjie/yolov12 <https://github.com/sunsmarterjie/yolov12/tree/Seg>`_
   - AGPL-3.0 licensed, be aware of license restrictions

3. **YOLOE** (``models.YOLOE``) - open-vocabulary instance segmentation, see
   :ref:`Open-Vocabulary Detection <open-vocabulary>`

   - YOLOE-v8: ``yoloe-v8s-seg``, ``yoloe-v8m-seg``, ``yoloe-v8l-seg``
   - YOLOE-11: ``yoloe-11s-seg``, ``yoloe-11m-seg``, ``yoloe-11l-seg``
   - YOLOE-26: ``yoloe-26n-seg``, ``yoloe-26s-seg``, ``yoloe-26m-seg``, ``yoloe-26l-seg``, ``yoloe-26x-seg``
   - Prompt-free: each of the above with ``-pf`` (e.g. ``yoloe-11s-seg-pf``)
   - Docs: `docs.ultralytics.com/models/yoloe <https://docs.ultralytics.com/models/yoloe/>`_
   - AGPL-3.0 and commercial licensed, be aware of license restrictions

Semantic Segmentation
----------------------

:class:`~trtutils.image.SemanticSegmenter` returns one class map per image: an ``(H, W)``
uint8 array of class ids at the original resolution (so at most 256 classes). For one mask
per detected object, use the instance segmentation models above
(:class:`~trtutils.image.Segmenter`).

1. **DeepLabV3** (torchvision) - MobileNetV3-Large, ResNet50, and ResNet101 backbones

   - ``deeplabv3_mobilenet_v3_large``, ``deeplabv3_resnet50``, ``deeplabv3_resnet101``
   - 21 Pascal VOC classes (0 is background), trained on a COCO subset
   - Default input 520x520 (torchvision evaluates at a 520 short side) with letterbox
     resizing; ``DeepLabV3.build()`` runs the argmax in the engine (``argmax=False`` keeps
     the logits)
   - GitHub: `pytorch/vision <https://github.com/pytorch/vision>`_

2. **SegFormer** (Hugging Face transformers) - MiT-B0 to MiT-B5 encoders

   - ``segformer_b0_ade`` ... ``segformer_b5_ade``: 150 ADE20K classes (no background
     class), default input 512x512 (640x640 for ``b5``)
   - ``segformer_b0_cityscapes`` ... ``segformer_b5_cityscapes``: 19 Cityscapes classes,
     default input 1024x1024 (the training crop size)
   - Linear (stretch) resizing to the square input by default, as the Hugging Face image
     processor does; sizes must be divisible by 32
   - The logits are at 1/4 of the input size. ``SegFormer.build()`` upsamples them
     bilinearly and runs the argmax in the engine; with ``argmax=False`` the CPU argmaxes
     the 1/4-size logits without upsampling, which moves 1-3% of the pixels along class
     borders
   - The exporter rewrites the Mix-FFN and decode-head projections with 4D permutes (same
     math), because TensorRT 10.15 miscomputes the upstream transposes for batches above 1
   - **Non-commercial license**: the weights are under the NVIDIA Source Code License for
     SegFormer, research or evaluation use only
   - Hugging Face: `nvidia/segformer-b0-finetuned-ade-512-512
     <https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512>`_ and siblings;
     GitHub: `NVlabs/SegFormer <https://github.com/NVlabs/SegFormer>`_

Pose Estimation
----------------

1. **Ultralytics YOLO** (``YOLOv8Pose``, ``YOLOv11Pose``, ``YOLOv26Pose``) - pose heads, default size 640

   - YOLOv8: ``yolov8n-pose``, ``yolov8s-pose``, ``yolov8m-pose``, ``yolov8l-pose``, ``yolov8x-pose``
   - YOLOv11: ``yolov11n-pose``, ``yolov11s-pose``, ``yolov11m-pose``, ``yolov11l-pose``, ``yolov11x-pose``
   - YOLOv26: ``yolov26n-pose``, ``yolov26s-pose``, ``yolov26m-pose``, ``yolov26l-pose``, ``yolov26x-pose``
   - GitHub: `ultralytics/ultralytics <https://github.com/ultralytics/ultralytics>`_
   - AGPL-3.0 and commercial licensed, be aware of license restrictions

2. **RTMO** - one-stage COCO-17 body keypoints (``models.RTMO``): ``rtmo_s``, ``rtmo_m``,
   ``rtmo_l`` (640x640, trained on body7)

   - GitHub: `open-mmlab/mmpose (projects/rtmo) <https://github.com/open-mmlab/mmpose/tree/main/projects/rtmo>`_
   - Downloads are OpenMMLab's ready ONNX (checked against a pinned sha256). The exporter flips
     the BGR input to RGB in the graph and pads the in-graph NMS output (IoU 0.65, at most 50
     people) to a static 50 rows, so engines allocate their outputs up front. The engine keeps
     the people scoring at least 0.1 (mmpose's ``score_thr``; OpenMMLab's export used 0.15) plus
     the next-best row: an NMS that selects nothing breaks TensorRT 8.6 on images without people.
     ``conf_thres`` (default 0.1) filters the rows
   - Preprocessing is mmpose's: a centred letterbox with gray (114) padding, 0-255 pixels,
     no mean / std. Postprocessing runs on the CPU and CUDA graphs default to off (the NMS
     inside the engine has data-dependent shapes)

Face Detection
~~~~~~~~~~~~~~

Face detectors run through ``PoseEstimator``: each result is a face box, its score and five
landmarks as ``(x, y, score)``, in the order right eye, left eye, nose tip, right mouth corner,
left mouth corner. The landmarks have no scores of their own, so their third value repeats the
face score.

1. **YuNet** - OpenCV Zoo's face detector (``models.YuNet``): ``yunet`` (640x640 by default,
   any size divisible by 32 through ``--imgsz``)

   - GitHub: `opencv/opencv_zoo (models/face_detection_yunet) <https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet>`_,
     trained with `ShiqiYu/libfacedetection.train <https://github.com/ShiqiYu/libfacedetection.train>`_
   - Downloads are the zoo's ready ONNX (``face_detection_yunet_2026may.onnx``, checked against a
     pinned sha256). The exporter flips the BGR input to RGB in the graph and fixes the input
     size, batch 1
   - Preprocessing is a centred letterbox to the engine size, 0-255 pixels, no mean / std.
     OpenCV's ``FaceDetectorYN`` runs on the image at its own size; letterboxing keeps the
     aspect ratio the faces were trained with. Postprocessing reproduces ``FaceDetectorYN``
     (score ``sqrt(cls * obj)``, per-stride decode, NMS) on the CPU, with its default
     thresholds: ``conf_thres=0.9``, ``nms_iou_thres=0.3``

Oriented Bounding Boxes
-------------------------

1. **Ultralytics YOLO** (``YOLOv8OBB``, ``YOLOv11OBB``, ``YOLOv26OBB``) - OBB heads, default size 1024

   - YOLOv8: ``yolov8n-obb``, ``yolov8s-obb``, ``yolov8m-obb``, ``yolov8l-obb``, ``yolov8x-obb``
   - YOLOv11: ``yolov11n-obb``, ``yolov11s-obb``, ``yolov11m-obb``, ``yolov11l-obb``, ``yolov11x-obb``
   - YOLOv26: ``yolov26n-obb``, ``yolov26s-obb``, ``yolov26m-obb``, ``yolov26l-obb``, ``yolov26x-obb``
   - GitHub: `ultralytics/ultralytics <https://github.com/ultralytics/ultralytics>`_
   - AGPL-3.0 and commercial licensed, be aware of license restrictions

Note: YOLOv12 has no pose or OBB weights upstream, and its classification weights (published
by the YOLOv12 authors, not by Ultralytics) are not packaged yet, so it is absent from the pose,
OBB, and classification lists.

Note: YOLOv26 segmentation, pose, and OBB heads are exported raw (``end2end=False``): the
one-to-many head decoded with NMS in trtutils. Ultralytics' default ``.pt`` predict uses the
NMS-free one-to-one head, so results can differ slightly from it (they match ultralytics run
on the same raw export).

.. _open-vocabulary:

Open-Vocabulary Detection
-------------------------

YOLOE detects and segments objects named by text prompts. trtutils supports it in its
fixed-prompt form: the class names are chosen when the model is downloaded, embedded by
Ultralytics' text encoder (MobileCLIP) at export time and baked into the ONNX, so the engine is
an ordinary closed-set segmentation model run by ``Segmenter`` (``models.YOLOE``). Changing
the classes means exporting the ONNX again and rebuilding the engine. Text prompts at run time
(a text encoder engine feeding the image engine) are not supported yet.

- ``--classes`` (``download(..., classes=[...])``, ``YOLOE.download(..., classes=[...])``)
  sets the prompts in class id order. Without it, text-prompt models get the 80 COCO class
  names, so their class ids line up with the COCO-trained YOLO models. Models with a fixed
  vocabulary (every other model, and the prompt-free ``-pf`` YOLOE models) reject it.
- The download writes the class names next to the ONNX, one per line in class id order:
  ``yoloe.onnx`` gets ``yoloe.classes.txt``. Results carry class ids; look the names up there:

  .. code-block:: python

      from pathlib import Path

      from trtutils.models import YOLOE

      YOLOE.download("yoloe-11s-seg", "yoloe.onnx", classes=["person", "forklift", "pallet"])
      YOLOE.build("yoloe.onnx", "yoloe.engine")
      names = Path("yoloe.classes.txt").read_text().splitlines()
      model = YOLOE("yoloe.engine")
      for bbox, score, class_id, mask in model.end2end(image):
          print(names[class_id], score)

- Prompt-free (``-pf``) models keep their built-in vocabulary of 4585 names (also written to
  the ``.classes.txt`` file). Their head has one output row per name: on an RTX 5080 their
  ``end2end`` takes about 1.1-2 ms longer than the same model with prompts. The number of
  prompts itself (6 or 80) makes no measurable difference.
- The released YOLOE weights are segmentation checkpoints only (no detection-only weights);
  the boxes come with the segmentation results.
- YOLOE-26 heads export raw (``end2end=False``) and are decoded with NMS, as for YOLOv26-seg.

Hand-Object Interaction
------------------------

1. **HOI-DETR** (``HOIDETR``) - ``hoi_detr_vitl``, default size 640 (divisible by 32)

   - GitHub: `AhmadDarKhalil/HOI-DETR <https://github.com/AhmadDarKhalil/HOI-DETR>`_

2. **Hands23** (``Hands23``) - ``hands23_x101``, default size 800 (divisible by 32)

   - GitHub: `EvaCheng-cty/hands23_detector <https://github.com/EvaCheng-cty/hands23_detector>`_
   - Downloads drop the ``NonZero`` ops automatically (about 5-9% faster ``end2end``); re-download
     older Hands23 ONNX files. Assumes at least 1000 valid RPN proposals per image (1700+ seen
     at 800 px).

Text Detection and Recognition (OCR)
------------------------------------

1. **PaddleOCR (PP-OCR)** - DB text detection, CTC text recognition, and the combined
   two-stage pipeline (``models.PPOCRDetector``, ``models.PPOCRRecognizer``, ``models.PPOCR``).
   Engines are built with dynamic input shapes, so any image size and text line width
   can be processed without rebuilding. PP-OCRv4 and PP-OCRv5 (mobile and server) are
   supported. The bundled character dictionaries and the model weights are from PaddleOCR
   (Apache-2.0): ``ppocr_keys_v1.txt`` is the default and fits PP-OCRv4; PP-OCRv5 recognizers
   need ``character_dict=models.ocr.PPOCR_KEYS_V5`` (``ppocrv5_dict.txt``) on
   ``PPOCRRecognizer`` and ``PPOCR``.

   - GitHub: `PaddlePaddle/PaddleOCR <https://github.com/PaddlePaddle/PaddleOCR>`_

Promptable Segmentation
-----------------------

1. **MobileSAM** - SAM-style segmentation from point and box prompts as two engines: a
   TinyViT image encoder run once per image and a prompt + mask decoder run per prompt
   (``models.MobileSAMEncoder``, ``models.MobileSAMDecoder``, ``models.MobileSAM``). The
   decoder engine takes a dynamic number of prompts and points (up to 4 boxes and 8 points
   per call by default; more boxes run in chunks).

   - GitHub: `ChaoningZhang/MobileSAM <https://github.com/ChaoningZhang/MobileSAM>`_

2. **SAM** - the original Segment Anything ViT-B and ViT-L models, with the same two-engine
   layout, prompts and decoder profile as MobileSAM (``models.SAMEncoder``,
   ``models.SAMDecoder``, ``models.SAM``). Each checkpoint has its own decoder, so the encoder
   and decoder must come from the same model. ViT-H is not supported.

   - GitHub: `facebookresearch/segment-anything <https://github.com/facebookresearch/segment-anything>`_

3. **SAM 2.1** - Segment Anything 2.1 in image mode (Hiera tiny, small, base+ and large;
   ``models.SAM2Encoder``, ``models.SAM2Decoder``, ``models.SAM2``), with the same prompts
   and decoder profile. The image is stretched to 1024 x 1024 instead of padded, the encoder
   also hands the decoder two high-resolution feature maps, and the single-mask output falls
   back to the best multimask output when it is unstable, as ``SAM2ImagePredictor`` does.
   Keep the encoder's FP16 default: an FP32 build (``fp16=False``) runs in TF32, which
   TensorRT enables by default, and loses accuracy. Video and memory tracking are not
   supported.

   - GitHub: `facebookresearch/sam2 <https://github.com/facebookresearch/sam2>`_

Model Download Support
----------------------

The following models can be automatically downloaded and converted to ONNX format using the
:ref:`download CLI command <cli>` or the ``download()`` classmethod of the wrapper above:

YOLO Models
~~~~~~~~~~~

- **YOLOv3**: ``yolov3tu``, ``yolov3u``, ``yolov3sppu`` (via Ultralytics)
- **YOLOv5**: ``yolov5nu``, ``yolov5su``, ``yolov5mu``, ``yolov5lu``, ``yolov5xu`` and the ``6u`` variants (via Ultralytics)
- **YOLOv7**: ``yolov7t``, ``yolov7m``, ``yolov7x``, ``yolov7w6``, ``yolov7e6``, ``yolov7d6``, ``yolov7e6e``
- **YOLOv8**: ``yolov8n``, ``yolov8s``, ``yolov8m``, ``yolov8l``, ``yolov8x`` (via Ultralytics)
- **YOLOv9**: ``yolov9t``, ``yolov9s``, ``yolov9m``, ``yolov9c``, ``yolov9e`` and the ``u`` variants of each (via Ultralytics)
- **YOLOv10**: ``yolov10n``, ``yolov10s``, ``yolov10m``, ``yolov10b``, ``yolov10l``, ``yolov10x`` and the ``u`` variants of each except ``b``
- **YOLOv11**: ``yolov11n``, ``yolov11s``, ``yolov11m``, ``yolov11l``, ``yolov11x`` (via Ultralytics)
- **YOLOv12**: ``yolov12n``, ``yolov12s``, ``yolov12m``, ``yolov12l``, ``yolov12x`` and the ``u`` variants of each
- **YOLOv13**: ``yolov13n``, ``yolov13s``, ``yolov13l``, ``yolov13x``
- **YOLOv26**: ``yolov26n``, ``yolov26s``, ``yolov26m``, ``yolov26l``, ``yolov26x`` (via Ultralytics)
- **YOLOX**: ``yoloxn``, ``yoloxt``, ``yoloxs``, ``yoloxm``, ``yoloxl``, ``yoloxx``, ``yolox_darknet``

DETR Models
~~~~~~~~~~~

- **RT-DETRv1**: ``rtdetrv1_r18``, ``rtdetrv1_r34``, ``rtdetrv1_r50m``, ``rtdetrv1_r50``, ``rtdetrv1_r101``, ``rtdetrv1_lu``, ``rtdetrv1_xu``
- **RT-DETRv2**: ``rtdetrv2_r18``, ``rtdetrv2_r34``, ``rtdetrv2_r50m``, ``rtdetrv2_r50``, ``rtdetrv2_r101``
- **RT-DETRv3**: ``rtdetrv3_r18``, ``rtdetrv3_r34``, ``rtdetrv3_r50``
- **RT-DETRv4**: ``rtdetrv4_s``, ``rtdetrv4_m``, ``rtdetrv4_l``, ``rtdetrv4_x``
- **D-FINE**: ``dfine_n``, ``dfine_s``, ``dfine_m``, ``dfine_l``, ``dfine_x``
- **DEIM**: ``deim_dfine_n``, ``deim_dfine_s``, ``deim_dfine_m``, ``deim_dfine_l``, ``deim_dfine_x``, ``deim_rtdetrv2_r18``, ``deim_rtdetrv2_r34``, ``deim_rtdetrv2_r50m``, ``deim_rtdetrv2_r50``, ``deim_rtdetrv2_r101``
- **DEIMv2**: ``deimv2_atto``, ``deimv2_femto``, ``deimv2_pico``, ``deimv2_n``, ``deimv2_s``, ``deimv2_m``, ``deimv2_l``, ``deimv2_x``
- **RF-DETR**: ``rfdetr_n``, ``rfdetr_s``, ``rfdetr_m``, ``rfdetr_l``. The XL and 2XL sizes
  are not offered: their weights are under Roboflow's Platform Model License 1.0, which
  requires an active Roboflow platform plan

Classification Models
~~~~~~~~~~~~~~~~~~~~~

- **Torchvision classifiers**: torchvision's model names, e.g. ``alexnet``, ``resnet18``,
  ``resnet50``, ``vit_b_16``, ``convnext_tiny``, ``efficientnet_b0``, ``mobilenet_v3_large``,
  ``swin_t``, ``vgg16``, ``wide_resnet50_2``; the full list is in
  ``download/configs/torchvision_classifier.json``
- **DeiT**: ``deit_tiny``, ``deit_small``, ``deit_base``, ``deit_base_hr`` and the
  ``_distilled`` versions of each (via timm; default size 224, 384 for ``_hr``)
- **DeiT III**: ``deit3_small``, ``deit3_medium``, ``deit3_base``, ``deit3_large``,
  ``deit3_huge``, ``deit3_small_hr``, ``deit3_base_hr``, ``deit3_large_hr`` and the
  ``_in22k`` version of each (via timm; default size 224, 384 for ``_hr``)
- **MobileNetV4**: ``mobilenetv4_conv_small``, ``mobilenetv4_conv_medium``,
  ``mobilenetv4_conv_large``, ``mobilenetv4_hybrid_medium``, ``mobilenetv4_hybrid_large``
  (via timm; default sizes 224, 256, 384, 256, 384)
- **YOLOv8-cls**: ``yolov8n-cls``, ``yolov8s-cls``, ``yolov8m-cls``, ``yolov8l-cls``, ``yolov8x-cls`` (via Ultralytics)
- **YOLOv11-cls**: ``yolov11n-cls``, ``yolov11s-cls``, ``yolov11m-cls``, ``yolov11l-cls``, ``yolov11x-cls`` (via Ultralytics)
- **YOLOv26-cls**: ``yolov26n-cls``, ``yolov26s-cls``, ``yolov26m-cls``, ``yolov26l-cls``, ``yolov26x-cls`` (via Ultralytics)

Depth Estimation Models
~~~~~~~~~~~~~~~~~~~~~~~

- **Depth-Anything-V1**: ``depth_anything_v1_small``, ``depth_anything_v1_base``, ``depth_anything_v1_large``
- **Depth-Anything-V2**: ``depth_anything_v2_small``, ``depth_anything_v2_base``, ``depth_anything_v2_large``
- **Depth-Anything-V2 metric**: ``depth_anything_v2_metric_indoor_small``, ``depth_anything_v2_metric_indoor_base``, ``depth_anything_v2_metric_indoor_large``, ``depth_anything_v2_metric_outdoor_small``, ``depth_anything_v2_metric_outdoor_base``, ``depth_anything_v2_metric_outdoor_large``
- **Depth-Anything-V3**: ``depth_anything_v3_small``, ``depth_anything_v3_base``, ``depth_anything_v3_large``, ``depth_anything_v3_mono_large``, ``depth_anything_v3_metric_large``
- **Depth Pro 2**: ``depth_pro_2_small``, ``depth_pro_2_base``, ``depth_pro_2_large``, ``depth_pro_2_huge``
- **Depth Pro**: ``depth_pro``

Feature Extraction Models
~~~~~~~~~~~~~~~~~~~~~~~~~

- **DINOv3**: ``dinov3_vits16``, ``dinov3_vits16plus``, ``dinov3_vitb16``, ``dinov3_vitl16``,
  ``dinov3_vith16plus`` (via timm; default size
  256, any multiple of 16; batch-dynamic by default)
- **DINOv3 ConvNeXt**: ``dinov3_convnext_tiny``, ``dinov3_convnext_small``,
  ``dinov3_convnext_base``, ``dinov3_convnext_large`` (via timm; default size 224, any
  multiple of 32; batch-dynamic by default)
- **DINOv2**: ``dinov2_vits14``, ``dinov2_vitb14``, ``dinov2_vitl14`` and the register
  variants ``dinov2_vits14_reg``, ``dinov2_vitb14_reg``, ``dinov2_vitl14_reg`` (via timm;
  default size 224, any multiple of 14; batch-dynamic by default)

Person Re-Identification Models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **OSNet**: ``osnet_x0_25_msmt17``, ``osnet_x0_5_msmt17``, ``osnet_x0_75_msmt17``,
  ``osnet_x1_0_msmt17``, ``osnet_x0_25_market1501``, ``osnet_x0_5_market1501``,
  ``osnet_x0_75_market1501``, ``osnet_x1_0_market1501`` (torchreid model zoo; default size
  256x128 as ``(height, width)``; batch-dynamic by default)
- **FastReID**: ``fastreid_bot_r50_market1501``, ``fastreid_bot_r50_ibn_market1501``,
  ``fastreid_agw_r50_market1501``, ``fastreid_sbs_r50_market1501``,
  ``fastreid_sbs_r50_ibn_market1501``, ``fastreid_sbs_s50_market1501``,
  ``fastreid_sbs_r101_ibn_market1501``, and the same seven with ``_msmt17`` (FastReID v0.1.1
  model zoo; default size 256x128 for BoT / AGW and 384x128 for SBS as ``(height, width)``;
  batch-dynamic by default)

Image Restoration Models
~~~~~~~~~~~~~~~~~~~~~~~~

- **Real-ESRGAN**: ``realesrgan_x4plus``, ``realesrgan_x2plus``, ``realesrgan_general_x4v3``
  (``--imgsz HEIGHT WIDTH``, default 480 640)

Hand-Object Interaction Models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **HOI-DETR**: ``hoi_detr_vitl``
- **Hands23**: ``hands23_x101``

OCR Models
~~~~~~~~~~

- **PP-OCR**: ``ppocrv4_det``, ``ppocrv4_rec`` (PP-OCRv4 Chinese/English, ready-made ONNX);
  ``ppocrv5_mobile_det``, ``ppocrv5_server_det``, ``ppocrv5_mobile_rec``,
  ``ppocrv5_server_rec`` (PP-OCRv5 simplified/traditional Chinese, English and
  Japanese; RapidOCR's ONNX conversions, checked against a pinned sha256). The server
  detector's neck is rescaled at download so it fits FP16, which needs ``onnx``
  (``trtutils[onnx]``)

Promptable Segmentation Models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **MobileSAM**: ``mobile_sam_encoder``, ``mobile_sam_decoder`` (download both)
- **SAM**: ``sam_vit_b_encoder``, ``sam_vit_b_decoder``, ``sam_vit_l_encoder``,
  ``sam_vit_l_decoder`` (download the encoder and decoder of one size)
- **SAM 2.1**: ``sam2_1_hiera_tiny_encoder``, ``sam2_1_hiera_tiny_decoder``,
  ``sam2_1_hiera_small_encoder``, ``sam2_1_hiera_small_decoder``,
  ``sam2_1_hiera_base_plus_encoder``, ``sam2_1_hiera_base_plus_decoder``,
  ``sam2_1_hiera_large_encoder``, ``sam2_1_hiera_large_decoder`` (download the encoder and
  decoder of one size)

Instance Segmentation Models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **YOLOv8-seg**: ``yolov8n-seg``, ``yolov8s-seg``, ``yolov8m-seg``, ``yolov8l-seg``, ``yolov8x-seg`` (via Ultralytics)
- **YOLOv9-seg**: ``yolov9c-seg``, ``yolov9e-seg`` (via Ultralytics)
- **YOLOv12-seg**: ``yolov12n-seg``, ``yolov12s-seg``, ``yolov12m-seg``, ``yolov12l-seg``, ``yolov12x-seg``
- **YOLOv11-seg**: ``yolov11n-seg``, ``yolov11s-seg``, ``yolov11m-seg``, ``yolov11l-seg``, ``yolov11x-seg`` (via Ultralytics)
- **YOLOv26-seg**: ``yolov26n-seg``, ``yolov26s-seg``, ``yolov26m-seg``, ``yolov26l-seg``, ``yolov26x-seg`` (via Ultralytics)
- **YOLOE** (open-vocabulary, ``--classes``): ``yoloe-v8s-seg``, ``yoloe-v8m-seg``, ``yoloe-v8l-seg``, ``yoloe-11s-seg``, ``yoloe-11m-seg``, ``yoloe-11l-seg``, ``yoloe-26n-seg``, ``yoloe-26s-seg``, ``yoloe-26m-seg``, ``yoloe-26l-seg``, ``yoloe-26x-seg``, and the prompt-free ``-pf`` variant of each (via Ultralytics)

Semantic Segmentation Models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **DeepLabV3**: ``deeplabv3_mobilenet_v3_large``, ``deeplabv3_resnet50``, ``deeplabv3_resnet101`` (via torchvision)
- **SegFormer**: ``segformer_b0_ade``, ``segformer_b1_ade``, ``segformer_b2_ade``, ``segformer_b3_ade``, ``segformer_b4_ade``, ``segformer_b5_ade``, ``segformer_b0_cityscapes``, ``segformer_b1_cityscapes``, ``segformer_b2_cityscapes``, ``segformer_b3_cityscapes``, ``segformer_b4_cityscapes``, ``segformer_b5_cityscapes`` (via Hugging Face transformers)

Pose Estimation Models
~~~~~~~~~~~~~~~~~~~~~~~

- **YOLOv8-pose**: ``yolov8n-pose``, ``yolov8s-pose``, ``yolov8m-pose``, ``yolov8l-pose``, ``yolov8x-pose`` (via Ultralytics)
- **YOLOv11-pose**: ``yolov11n-pose``, ``yolov11s-pose``, ``yolov11m-pose``, ``yolov11l-pose``, ``yolov11x-pose`` (via Ultralytics)
- **YOLOv26-pose**: ``yolov26n-pose``, ``yolov26s-pose``, ``yolov26m-pose``, ``yolov26l-pose``, ``yolov26x-pose`` (via Ultralytics)
- **RTMO**: ``rtmo_s``, ``rtmo_m``, ``rtmo_l`` (OpenMMLab's ONNX)
- **YuNet** (face detection): ``yunet`` (OpenCV Zoo's ONNX)

Oriented Bounding Box Models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **YOLOv8-obb**: ``yolov8n-obb``, ``yolov8s-obb``, ``yolov8m-obb``, ``yolov8l-obb``, ``yolov8x-obb`` (via Ultralytics)
- **YOLOv11-obb**: ``yolov11n-obb``, ``yolov11s-obb``, ``yolov11m-obb``, ``yolov11l-obb``, ``yolov11x-obb`` (via Ultralytics)
- **YOLOv26-obb**: ``yolov26n-obb``, ``yolov26s-obb``, ``yolov26m-obb``, ``yolov26l-obb``, ``yolov26x-obb`` (via Ultralytics)

Model Licenses
~~~~~~~~~~~~~~

Downloaded weights keep their upstream license; trtutils' MIT license does not cover them.
Every download logs the model's license (``download(..., no_warn=True)`` hides it), with a louder
notice for copyleft and non-commercial licenses. ``unknown`` means upstream states no license
for the weights: check the source before using them.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Family
     - License
   * - Ultralytics YOLO (YOLOv3, v5, v8, v11, v26 and their seg / cls / pose / obb heads;
       YOLOv9-seg; the ``u`` variants of YOLOv9, v10, v12; ``rtdetrv1_lu`` / ``rtdetrv1_xu``; YOLOE)
     - AGPL-3.0 (Ultralytics also sells an enterprise license)
   * - YOLOv7, YOLOv9
     - GPL-3.0
   * - YOLOv10, YOLOv12 (detection and seg), YOLOv13
     - AGPL-3.0
   * - YOLOX
     - Apache-2.0
   * - RT-DETRv1, RT-DETRv2, RT-DETRv3
     - Apache-2.0
   * - RT-DETRv4
     - Apache-2.0 (RT-DETRv4's license; the checkpoints, hosted on Google Drive, have no
       separate statement)
   * - D-FINE
     - Apache-2.0 (upstream notes that Objects365-pretrained checkpoints such as
       ``*_obj2coco`` may carry the dataset's terms)
   * - DEIM
     - Apache-2.0
   * - DEIMv2
     - DEIMv2 License: weights for non-commercial use only (upstream relicensed; it was
       Apache-2.0 at the commit the exporter pins)
   * - RF-DETR (``rfdetr_n``, ``rfdetr_s``, ``rfdetr_m``, ``rfdetr_l``)
     - Apache-2.0 (RF-DETR XL / 2XL are PML-1.0 upstream and not offered)
   * - Torchvision classifiers
     - unknown (torchvision states no license for its weights), except ``regnet_y_128gf``
       and ``vit_h_14`` (SWAG weights): CC-BY-NC-4.0
   * - DeepLabV3 (torchvision)
     - unknown (torchvision states no license for its weights)
   * - SegFormer (Hugging Face ``nvidia/segformer-*``)
     - NVIDIA Source Code License for SegFormer: non-commercial, "for research or
       evaluation purposes only"
   * - DeiT, DeiT III (timm)
     - Apache-2.0
   * - MobileNetV4 (timm)
     - Apache-2.0
   * - Depth-Anything-V1
     - Apache-2.0
   * - Depth-Anything-V2
     - ``small``: Apache-2.0; ``base``, ``large``: CC-BY-NC-4.0
   * - Depth-Anything-V2 metric
     - ``small``: Apache-2.0; ``base``, ``large``: CC-BY-NC-4.0 (the Hugging Face model
       cards say Apache-2.0, but upstream's README puts the Base / Large models under
       CC-BY-NC-4.0, and the metric models are fine-tuned from them)
   * - Depth-Anything-V3
     - ``small``, ``base``, ``mono_large``, ``metric_large``: Apache-2.0; ``large``:
       CC-BY-NC-4.0 (upstream's README; the ``DA3-LARGE-1.1`` model card says Apache-2.0)
   * - DINOv3 (timm mirrors of the LVD-1689M ViT-S, S+, B, L, H+)
     - DINOv3 License: Meta's custom license, commercial use allowed; read its terms
       (the upstream Meta repositories are gated, the timm mirrors are not)
   * - Depth Pro 2
     - Apple Machine Learning Research Model License: weights for "Research Purposes" only,
       defined as "non-commercial scientific research and academic development activities"
       (no commercial use or product development). Upstream's code is under a separate,
       permissive Apple license
   * - Depth Pro
     - Apple Machine Learning Research Model License (non-commercial), the license file in
       the Hugging Face repository that hosts ``depth_pro.pt`` (``apple/DepthPro``). The
       GitHub README puts the weights under the repository's permissive sample-code LICENSE;
       the more restrictive of the two is listed
   * - OSNet (torchreid model zoo)
     - MIT (torchreid's license; the weights have no separate statement). They were trained
       on the MSMT17 and Market-1501 research datasets, whose own terms apply
   * - FastReID (v0.1.1 model zoo)
     - Apache-2.0 (FastReID's license; the release states nothing separate for the weights).
       They were trained on the Market-1501 and MSMT17 research datasets, whose own terms apply
   * - DINOv3 ConvNeXt (timm mirrors of the LVD-1689M ConvNeXt-T, S, B, L)
     - DINOv3 License: as above
   * - DINOv2 (timm mirrors of the LVD-142M ViT-S, B, L /14, with and without registers)
     - Apache-2.0 (code and weights, ungated)
   * - HOI-DETR
     - MIT
   * - Hands23
     - unknown (the code is MIT; the weights state no license)
   * - PP-OCR (v4, v5)
     - Apache-2.0
   * - RTMO
     - Apache-2.0 (mmpose's license; upstream states no separate license for the weights,
       which are trained on body7, seven public datasets with their own terms)
   * - YuNet
     - MIT (the license of the OpenCV Zoo model directory)
   * - Real-ESRGAN
     - BSD-3-Clause (the repository's license; the weights are its GitHub release assets and
       state no other)
   * - MobileSAM
     - Apache-2.0
   * - SAM (ViT-B, ViT-L)
     - Apache-2.0
   * - SAM 2.1 (Hiera tiny, small, base+, large)
     - Apache-2.0

Example Usage
~~~~~~~~~~~~~

Download models using the CLI:

.. code-block:: console

    $ python -m trtutils download --model yolov8n --output yolov8n.onnx
    $ python -m trtutils download --model yolov11m --output yolov11m.onnx --imgsz 640 --opset 17
    $ python -m trtutils download --model yoloxs --output yoloxs.onnx --imgsz 640 --opset 17
    $ python -m trtutils download --model yoloe-11s-seg --output yoloe.onnx --classes person car "traffic light"

For more information on the download command, see the :ref:`CLI Reference <cli>`.
