# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""Build hooks shared by the model wrappers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from trtutils._flags import FLAGS
from trtutils._log import LOG
from trtutils.builder._onnx import read_onnx
from trtutils.compat._libs import trt
from trtutils.image.hooks import semantic_argmax_hook, yolo_efficient_nms_hook

if TYPE_CHECKING:
    from pathlib import Path


def nms_build_hook(
    *,
    num_classes: int = 80,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.5,
    top_k: int = 100,
    **_: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """
    Build hook that adds EfficientNMS to a YOLO network.

    Parameters
    ----------
    num_classes : int
        Number of classes for EfficientNMS.
    conf_threshold : float
        Confidence threshold for EfficientNMS.
    iou_threshold : float
        IoU threshold for EfficientNMS.
    top_k : int
        Maximum number of detections to keep.

    Returns
    -------
    dict[str, Any]
        Build engine overrides containing hooks list.

    """
    return {
        "hooks": [
            yolo_efficient_nms_hook(
                num_classes=num_classes,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                top_k=top_k,
            ),
        ],
    }


def rtdetr_build_hook(
    *,
    onnx: Path | str,
    imgsz: int,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.5,
    top_k: int = 100,
    **_: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """
    Build hook that adds EfficientNMS to an Ultralytics RT-DETR export.

    The Ultralytics exports (rtdetr-l, rtdetr-x) have a single ``output0`` head of normalized
    (cx, cy, w, h) boxes plus class scores. The boxes are scaled to pixels and passed through
    EfficientNMS. Exports from the original RT-DETR repository already decode their
    boxes, so they get no overrides.

    Parameters
    ----------
    onnx : Path | str
        Path to the ONNX model.
    imgsz : int
        Input image size, the factor that turns normalized boxes into pixels.
    conf_threshold : float
        Confidence threshold for EfficientNMS.
    iou_threshold : float
        IoU threshold for EfficientNMS.
    top_k : int
        Maximum number of detections to keep.

    Returns
    -------
    dict[str, Any]
        Build engine overrides containing hooks list, or an empty dict.

    """
    network, _, _, _ = read_onnx(onnx)
    if network.get_output(0).name != "output0":
        return {}
    return {
        "hooks": [
            yolo_efficient_nms_hook(
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                top_k=top_k,
                box_scale=imgsz,
            ),
        ],
    }


def depthwise_fp32_build_hook(*, onnx: Path | str, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
    """
    Build hook that forces FP32 for the depthwise convolutions.

    In FP16 the builder sometimes picks depthwise kernels that break the output (seen on
    TensorRT 10.15, RTX 5080): YOLOv10 loses large objects in about one build in seven,
    YOLOv13 detects nothing in about one in fifty. Depthwise convolutions are cheap, so
    FP32 costs little. A strongly typed build returns no overrides: those networks take
    precision from the ONNX graph, and ``build_engine`` rejects layer precision in that mode.

    Parameters
    ----------
    onnx : Path | str
        Path to the ONNX model.
    **kwargs : Any
        Extra arguments from ``Model.build``. ``strongly_typed`` is read here and still
        forwarded, because it is not a named parameter of this hook.

    Returns
    -------
    dict[str, Any]
        Build engine overrides containing the layer_precision list, or an empty dict.

    """
    # unnamed so Model.build does not consume strongly_typed before build_engine sees it;
    # trt 11 has no per-layer precision, the build is FP32 from the onnx
    if kwargs.get("strongly_typed") or not FLAGS.WEAK_TYPING:
        return {}
    network, _, _, _ = read_onnx(onnx)
    layer_precision = []
    for idx in range(network.num_layers):
        layer = network.get_layer(idx)
        if layer.type != trt.LayerType.CONVOLUTION:
            continue
        layer.__class__ = trt.IConvolutionLayer
        if layer.num_groups > 1:
            layer_precision.append((idx, trt.DataType.FLOAT))
    return {"layer_precision": layer_precision or None, "prefer_precision_constraints": True}


def hands23_fp32_build_hook(*, onnx: Path | str, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
    """
    Build hook that forces FP32 for the proposal, box head and relation heads of Hands23.

    A full FP16 build flips the hand side (left/right) of many detections and adds spurious
    ones (seen on TensorRT 10.15, RTX 5080). Pinning every float layer from the proposal
    decoding (after the RPN head convolutions) through the z-head pair scores to FP32 fixes
    it. The backbone, FPN and RPN head convolutions, which hold nearly all the compute, stay
    FP16. A strongly typed build returns no overrides: those networks take precision from the
    ONNX graph, and ``build_engine`` rejects layer precision in that mode.

    Parameters
    ----------
    onnx : Path | str
        Path to the ONNX model.
    **kwargs : Any
        Extra arguments from ``Model.build``. ``strongly_typed`` is read here and still
        forwarded, because it is not a named parameter of this hook.

    Returns
    -------
    dict[str, Any]
        Build engine overrides containing the layer_precision list, or an empty dict.

    """
    # unnamed so Model.build does not consume strongly_typed before build_engine sees it
    if kwargs.get("strongly_typed") or not FLAGS.WEAK_TYPING:
        return {}
    network, _, _, _ = read_onnx(onnx)
    names = [network.get_layer(idx).name for idx in range(network.num_layers)]
    start_name = "/proposal_generator/Transpose"
    if start_name not in names:
        LOG.warning("Hands23 FP32 hook: layer names not found, building the whole model in FP16")
        return {}
    start = names.index(start_name)
    # the first /Greater is the v_norm check mid-geometry; pair_probs is the z-head output
    stop = None
    for idx in range(start, network.num_layers):
        layer = network.get_layer(idx)
        for out_idx in range(layer.num_outputs):
            if layer.get_output(out_idx).name == "pair_probs":
                stop = idx
    if stop is None:
        LOG.warning("Hands23 FP32 hook: layer names not found, building the whole model in FP16")
        return {}
    layer_precision = []
    for idx in range(start, stop + 1):
        layer = network.get_layer(idx)
        if layer.num_outputs and layer.get_output(0).dtype == trt.DataType.FLOAT:
            layer_precision.append((idx, trt.DataType.FLOAT))
    return {"layer_precision": layer_precision, "prefer_precision_constraints": True}


def _mark_gridsample_inputs(network: trt.INetworkDefinition) -> trt.INetworkDefinition:
    for idx in range(network.num_layers):
        layer = network.get_layer(idx)
        if layer.type == trt.LayerType.GRID_SAMPLE:
            network.mark_debug(layer.get_input(0))
    return network


def gridsample_debug_build_hook(**_: Any) -> dict[str, Any]:  # noqa: ANN401
    """
    Build hook that keeps the value input of every GridSample out of fused kernels.

    TensorRT 10.15 (RTX 5080) miscompiles the deformable cross attention of the larger D-FINE
    and DEIMv2 models (dfine_l/x, deimv2_l) and of every RT-DETRv4 size: the decoder reads
    wrong values and the engine returns junk in FP16 and FP32 while onnxruntime is right.
    Marking the GridSample value tensors as debug tensors forces TensorRT to materialize
    them, which avoids the bad fusion at the cost of a few small copies.

    Returns
    -------
    dict[str, Any]
        Build engine overrides containing the network hook.

    """
    # mark_debug arrived in TensorRT 10
    if not hasattr(getattr(trt, "INetworkDefinition", None), "mark_debug"):
        return {}
    return {"hooks": [_mark_gridsample_inputs]}


def vit_attention_fp32_build_hook(*, onnx: Path | str, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
    """
    Build hook that forces FP32 for the QK matmul and softmax of ViT attention blocks.

    The DINOv3 backbones of the larger DEIMv2 models produce attention logits in the
    millions (2.6e6 in deimv2_l), which overflow FP16 to inf and then NaN. The ``attn/MatMul``
    and ``attn/Softmax`` layers are pinned to FP32; the rest of the backbone stays FP16. A
    strongly typed build returns no overrides, because ``build_engine`` rejects layer
    precision in that mode. Neither does a build before TensorRT 10: TensorRT 8.6 (Jetson
    AGX Orin) turns the outputs of the timm DINOv3 exports to NaN when these layers are
    pinned, and matches onnxruntime in plain FP16 (embedding cosine 0.99998).

    Parameters
    ----------
    onnx : Path | str
        Path to the ONNX model.
    **kwargs : Any
        Extra arguments from ``Model.build``. ``strongly_typed`` is read here.

    Returns
    -------
    dict[str, Any]
        Build engine overrides containing the layer_precision list, or an empty dict.

    """
    # unnamed so Model.build does not consume strongly_typed before build_engine sees it
    if kwargs.get("strongly_typed") or not FLAGS.WEAK_TYPING or FLAGS.TRT_VERSION < (10, 0):
        return {}
    network, _, _, _ = read_onnx(onnx)
    layer_precision = []
    for idx in range(network.num_layers):
        layer = network.get_layer(idx)
        is_qk = layer.type == trt.LayerType.MATRIX_MULTIPLY and layer.name.endswith("/attn/MatMul")
        is_softmax = layer.type == trt.LayerType.SOFTMAX and layer.name.endswith("/attn/Softmax")
        if is_qk or is_softmax:
            layer_precision.append((idx, trt.DataType.FLOAT))
    if not layer_precision:
        return {}
    return {"layer_precision": layer_precision, "prefer_precision_constraints": True}


def rfdetr_layernorm_fp32_build_hook(*, onnx: Path | str, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
    """
    Build hook that forces FP32 for the LayerNorms of the RF-DETR transformer.

    On TensorRT 8.6 (Jetson AGX Orin) a full FP16 RF-DETR build loses its detections:
    rfdetr_m finds nothing and rfdetr_n only low-confidence noise. Pinning the LayerNorms
    after the backbone (the two-stage encoder output norm and the decoder norms) to FP32
    matches the FP32 engine. The DINOv2 backbone LayerNorms are not the cause and stay FP16,
    as does everything else, so the cost is a handful of small layers. A strongly typed
    build returns no overrides, because ``build_engine`` rejects layer precision in that mode.

    Parameters
    ----------
    onnx : Path | str
        Path to the ONNX model.
    **kwargs : Any
        Extra arguments from ``Model.build``. ``strongly_typed`` is read here.

    Returns
    -------
    dict[str, Any]
        Build engine overrides containing the layer_precision list, or an empty dict.

    """
    # unnamed so Model.build does not consume strongly_typed before build_engine sees it
    if kwargs.get("strongly_typed") or not FLAGS.WEAK_TYPING:
        return {}
    network, _, _, _ = read_onnx(onnx)
    # the onnx parser leaves the LayerNorms unnamed, so find them by position
    start = next(
        (
            idx
            for idx in range(network.num_layers)
            if network.get_layer(idx).name.startswith("/transformer")
        ),
        None,
    )
    if start is None:
        LOG.warning("RF-DETR FP32 hook: transformer layers not found, building all in FP16")
        return {}
    layer_precision = [
        (idx, trt.DataType.FLOAT)
        for idx in range(start, network.num_layers)
        if network.get_layer(idx).type == trt.LayerType.NORMALIZATION
    ]
    if not layer_precision:
        return {}
    return {"layer_precision": layer_precision, "prefer_precision_constraints": True}


def dfine_decoder_fp32_build_hook(*, onnx: Path | str, **kwargs: Any) -> dict[str, Any]:  # noqa: ANN401
    """
    Build hook that forces FP32 for the decoder of D-FINE-style DETRs before TensorRT 10.

    The D-FINE, DEIM, DEIMv2 and RT-DETRv4 wrappers attach it. On TensorRT 8.6 (Jetson AGX
    Orin) a full FP16 build of these models loses its detections: deim_dfine_s,
    deim_rtdetrv2_r18, deimv2_n, deimv2_s, dfine_s and rtdetrv4_s match none of the
    onnxruntime detections above 0.5, deim_dfine_n 2 of 39 and dfine_n 12 of 39. Pinning
    every float layer from the first ``/model/decoder`` layer on to FP32 matches the FP32
    engine; the backbone and encoder stay FP16, so the engine is about as fast as a full FP16
    one. Pinning only the decoder LayerNorms fixes D-FINE and DEIM but not the RMSNorm
    decoder of DEIMv2. TensorRT 10 builds are right in FP16 and get no overrides, nor does a
    strongly typed build, because ``build_engine`` rejects layer precision in that mode.

    Parameters
    ----------
    onnx : Path | str
        Path to the ONNX model.
    **kwargs : Any
        Extra arguments from ``Model.build``. ``strongly_typed`` is read here.

    Returns
    -------
    dict[str, Any]
        Build engine overrides containing the layer_precision list, or an empty dict.

    """
    # unnamed so Model.build does not consume strongly_typed before build_engine sees it
    if kwargs.get("strongly_typed") or not FLAGS.WEAK_TYPING or FLAGS.TRT_VERSION >= (10, 0):
        return {}
    network, _, _, _ = read_onnx(onnx)
    start = next(
        (
            idx
            for idx in range(network.num_layers)
            if network.get_layer(idx).name.startswith("/model/decoder")
        ),
        None,
    )
    if start is None:
        LOG.warning("D-FINE FP32 hook: decoder layers not found, building all in FP16")
        return {}
    layer_precision = []
    for idx in range(start, network.num_layers):
        layer = network.get_layer(idx)
        if layer.num_outputs and layer.get_output(0).dtype == trt.DataType.FLOAT:
            layer_precision.append((idx, trt.DataType.FLOAT))
    return {"layer_precision": layer_precision, "prefer_precision_constraints": True}


def argmax_build_hook(
    *,
    imgsz: int | tuple[int, int],
    argmax: bool = True,
    **_: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """
    Build hook that runs the argmax of a semantic segmentation network in the engine.

    Appends a bilinear resize to the input size (when the logits are smaller) and a TopK
    over the class axis, so the engine outputs a ``class_map`` of int32 class ids instead
    of the logits (see :func:`trtutils.image.hooks.semantic_argmax_hook`). The ONNX keeps
    its logits output.

    Parameters
    ----------
    imgsz : int | tuple[int, int]
        Input image size, the size of the class map: an int for square, or
        ``(height, width)``.
    argmax : bool
        Whether to add the argmax. False keeps the logits output, which
        :class:`~trtutils.image.SemanticSegmenter` reduces on the CPU. Default is True.

    Returns
    -------
    dict[str, Any]
        Build engine overrides containing the network hook, or an empty dict.

    """
    if not argmax:
        return {}
    height, width = (imgsz, imgsz) if isinstance(imgsz, int) else imgsz
    return {"hooks": [semantic_argmax_hook(height, width)]}
