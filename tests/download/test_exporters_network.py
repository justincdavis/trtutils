# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""Tests for src/trtutils/download -- real downloads and exports per exporter family (opt-in)."""

from __future__ import annotations

import shutil

import numpy as np
import onnx
import onnxruntime as ort
import pytest

from trtutils.download import download
from trtutils.download._make_static import make_static
from trtutils.download._simplify import simplify

pytestmark = [pytest.mark.download, pytest.mark.slow]

# None marks a dimension that must be symbolic
_BATCH = None
_YOLO = {"images": [1, 3, 320, 320]}
_YOLO_DYN = {"images": [_BATCH, 3, None, None]}
_YOLO_B2 = {"images": [2, 3, 320, 320]}

# (model, download kwargs, expected input shapes keyed by input name)
EXPORT_CASES = [
    pytest.param("yolov8n", {"imgsz": 320}, _YOLO, id="ultralytics-static"),
    pytest.param("yolov8n", {"imgsz": 320, "dynamic": True}, _YOLO_DYN, id="ultralytics-dynamic"),
    pytest.param("yolov8n", {"imgsz": 320, "batch": 2}, _YOLO_B2, id="ultralytics-batch2"),
    pytest.param("yolov5nu", {"imgsz": 320}, _YOLO, id="ultralytics-yolov5"),
    pytest.param("yolov3tu", {"imgsz": 320}, _YOLO, id="ultralytics-yolov3"),
    pytest.param("yolov26n", {"imgsz": 320}, _YOLO, id="ultralytics-yolov26"),
    pytest.param("yolov11n-seg", {"imgsz": 320}, _YOLO, id="ultralytics-seg"),
    pytest.param("yolov9c-seg", {"imgsz": 320}, _YOLO, id="ultralytics-yolov9-seg"),
    pytest.param("yolov8n-pose", {"imgsz": 320}, _YOLO, id="ultralytics-pose"),
    pytest.param(
        "yoloe-11s-seg", {"imgsz": 320, "classes": ["person", "car"]}, _YOLO, id="yoloe-classes"
    ),
    pytest.param("yoloe-26n-seg", {"imgsz": 320, "batch": 2}, _YOLO_B2, id="yoloe26-default"),
    pytest.param("yoloe-v8s-seg-pf", {"imgsz": 320}, _YOLO, id="yoloe-prompt-free"),
    pytest.param(
        "yolov26n-obb", {}, {"images": [1, 3, 1024, 1024]}, id="ultralytics-obb-default-imgsz"
    ),
    pytest.param(
        "yolov8n-cls", {}, {"images": [1, 3, 224, 224]}, id="ultralytics-cls-default-imgsz"
    ),
    pytest.param("yolov7t", {"imgsz": 320}, _YOLO, id="yolov7"),
    pytest.param("yolov9t", {"imgsz": 320}, _YOLO, id="yolov9"),
    pytest.param("yolov10n", {"imgsz": 320}, _YOLO, id="yolov10-static"),
    pytest.param("yolov10n", {"imgsz": 320, "dynamic": True}, _YOLO_DYN, id="yolov10-dynamic"),
    pytest.param("yolov10n", {"imgsz": 320, "batch": 2}, _YOLO_B2, id="yolov10-batch2"),
    pytest.param("yolov12n", {"imgsz": 320, "dynamic": True}, _YOLO_DYN, id="yolov12-dynamic"),
    pytest.param("yolov12n-seg", {"imgsz": 320}, _YOLO, id="yolov12-seg"),
    pytest.param("yolov13n", {"imgsz": 320, "batch": 2}, _YOLO_B2, id="yolov13-batch2"),
    pytest.param("yoloxn", {"imgsz": 320}, _YOLO, id="yolox"),
    pytest.param(
        "rtdetrv1_r18",
        {"imgsz": 640},
        {"images": [None, 3, 640, 640], "orig_target_sizes": [None, 2]},
        id="rtdetrv1",
    ),
    pytest.param(
        "rtdetrv2_r18",
        {"imgsz": 640},
        {"images": [1, 3, 640, 640], "orig_target_sizes": [1, 2]},
        id="rtdetrv2",
    ),
    pytest.param(
        "rtdetrv3_r18",
        {"imgsz": 640},
        {"image": [None, 3, 640, 640], "im_shape": [None, 2], "scale_factor": [None, 2]},
        id="rtdetrv3",
    ),
    pytest.param(
        "rtdetrv4_s",
        {"imgsz": 640},
        {"images": [None, 3, 640, 640], "orig_target_sizes": [None, 2]},
        id="rtdetrv4",
    ),
    pytest.param(
        "dfine_n",
        {"imgsz": 640},
        {"images": [None, 3, 640, 640], "orig_target_sizes": [None, 2]},
        id="dfine",
    ),
    pytest.param(
        "deim_dfine_n",
        {"imgsz": 640},
        {"images": [None, 3, 640, 640], "orig_target_sizes": [None, 2]},
        id="deim",
    ),
    pytest.param(
        "deimv2_atto",
        {"imgsz": 320},
        {"images": [None, 3, 320, 320], "orig_target_sizes": [None, 2]},
        id="deimv2",
    ),
    pytest.param("rfdetr_n", {}, {"input": [1, 3, 384, 384]}, id="rfdetr"),
    pytest.param(
        "mobilenet_v3_small",
        {"imgsz": 224},
        {"input": [_BATCH, 3, 224, 224]},
        id="torchvision-default-dynamic",
    ),
    pytest.param(
        "mobilenet_v3_small",
        {"imgsz": 224, "batch": 2},
        {"input": [2, 3, 224, 224]},
        id="torchvision-batch2",
    ),
    pytest.param(
        "deeplabv3_mobilenet_v3_large",
        {},
        {"input": [_BATCH, 3, 520, 520]},
        id="torchvision-segmentation-default",
    ),
    pytest.param("segformer_b0_ade", {}, {"input": [_BATCH, 3, 512, 512]}, id="segformer-default"),
    pytest.param(
        "segformer_b0_cityscapes",
        {"imgsz": 512, "batch": 2},
        {"input": [2, 3, 512, 512]},
        id="segformer-custom-imgsz-batch2",
    ),
    pytest.param("deit_tiny", {}, {"input": [1, 3, 224, 224]}, id="timm-deit-default-imgsz"),
    pytest.param(
        "deit_small_distilled", {"imgsz": 256}, {"input": [1, 3, 256, 256]}, id="timm-deit-custom"
    ),
    pytest.param(
        "deit3_small_hr", {"dynamic": True}, {"input": [_BATCH, 3, 384, 384]}, id="timm-deit3-hr"
    ),
    pytest.param(
        "mobilenetv4_conv_small", {}, {"input": [1, 3, 224, 224]}, id="timm-mobilenetv4-conv"
    ),
    pytest.param(
        "mobilenetv4_hybrid_medium",
        {"imgsz": 320, "dynamic": True},
        {"input": [_BATCH, 3, 320, 320]},
        id="timm-mobilenetv4-hybrid-custom",
    ),
    pytest.param(
        "depth_anything_v1_small",
        {},
        {"input": [_BATCH, 3, 518, 518]},
        id="depth_anything_v1",
    ),
    pytest.param(
        "depth_anything_v2_small",
        {},
        {"input": [_BATCH, 3, 518, 518]},
        id="depth_anything_v2",
    ),
    pytest.param(
        "depth_anything_v2_metric_outdoor_small",
        {},
        {"input": [_BATCH, 3, 518, 518]},
        id="depth_anything_v2_metric",
    ),
    pytest.param(
        "depth_anything_v3_small",
        {"imgsz": 252},
        {"input": [_BATCH, 3, 252, 252]},
        id="depth_anything_v3_small",
    ),
    pytest.param(
        "depth_anything_v3_mono_large",
        {"imgsz": 252},
        {"input": [_BATCH, 3, 252, 252]},
        id="depth_anything_v3",
    ),
    pytest.param(
        "dinov3_vits16", {}, {"input": [_BATCH, 3, 256, 256]}, id="timm-features-default-dynamic"
    ),
    pytest.param(
        "dinov3_vits16",
        {"imgsz": 224, "batch": 2},
        {"input": [2, 3, 224, 224]},
        id="timm-features-b2",
    ),
    pytest.param("depth_pro_2_small", {}, {"input": [1, 3, 576, 1024]}, id="depth_pro_2_default_hw"),
    pytest.param(
        "depth_pro_2_small",
        {"imgsz": (384, 512)},
        {"input": [1, 3, 384, 512]},
        id="depth_pro_2_custom_hw",
    ),
    pytest.param("depth_pro", {}, {"input": [1, 3, 1536, 1536]}, id="depth_pro"),
    pytest.param(
        "osnet_x0_25_msmt17", {}, {"input": [_BATCH, 3, 256, 128]}, id="osnet-default-dynamic"
    ),
    pytest.param(
        "osnet_x0_25_market1501",
        {"imgsz": (320, 160), "batch": 2},
        {"input": [2, 3, 320, 160]},
        id="osnet-hw-b2",
    ),
    pytest.param(
        "fastreid_bot_r50_market1501",
        {},
        {"input": [_BATCH, 3, 256, 128]},
        id="fastreid-default-dynamic",
    ),
    pytest.param(
        "fastreid_sbs_s50_msmt17", {"batch": 2}, {"input": [2, 3, 384, 128]}, id="fastreid-sbs-b2"
    ),
    # over 2GB: weights in a .data sidecar, simplify skipped
    pytest.param(
        "dinov3_vith16plus",
        {"simplify": True},
        {"input": [_BATCH, 3, 256, 256]},
        id="timm-features-external-data",
    ),
    # convnext snaps to its total stride (32), not a patch size
    pytest.param(
        "dinov3_convnext_tiny",
        {"imgsz": 250},
        {"input": [_BATCH, 3, 224, 224]},
        id="timm-features-convnext",
    ),
    # dinov2 has a fixed-size position embedding, resampled to the size snapped to the patch (14)
    pytest.param(
        "dinov2_vits14_reg",
        {"imgsz": 300},
        {"input": [_BATCH, 3, 294, 294]},
        id="timm-features-dinov2",
    ),
    pytest.param("hands23_x101", {}, {"input": [1, 3, 800, 800]}, id="hands23"),
    pytest.param("ppocrv4_det", {}, {"x": [None, 3, None, None]}, id="ppocr-det"),
    pytest.param("ppocrv4_rec", {}, {"x": [None, 3, None, None]}, id="ppocr-rec"),
    pytest.param("rtmo_s", {}, {"input": [None, 3, 640, 640]}, id="rtmo"),
    pytest.param("yunet", {}, {"input": [1, 3, 640, 640]}, id="yunet"),
    pytest.param("yunet", {"imgsz": 330}, {"input": [1, 3, 320, 320]}, id="yunet-adjusted"),
    pytest.param("ppocrv5_mobile_det", {}, {"x": [None, 3, None, None]}, id="ppocrv5-mobile-det"),
    pytest.param("ppocrv5_server_det", {}, {"x": [None, 3, None, None]}, id="ppocrv5-server-det"),
    pytest.param("ppocrv5_mobile_rec", {}, {"x": [None, 3, 48, None]}, id="ppocrv5-mobile-rec"),
    pytest.param("ppocrv5_server_rec", {}, {"x": [None, 3, 48, None]}, id="ppocrv5-server-rec"),
    pytest.param(
        "realesrgan_general_x4v3", {"imgsz": (64, 96)}, {"input": [1, 3, 64, 96]}, id="realesrgan"
    ),
    pytest.param("mobile_sam_encoder", {}, {"images": [1, 3, 1024, 1024]}, id="mobile-sam-encoder"),
    pytest.param(
        "mobile_sam_decoder",
        {},
        {
            "image_embeddings": [1, 256, 64, 64],
            "point_coords": [None, None, 2],
            "point_labels": [None, None],
            "mask_input": [1, 1, 256, 256],
            "has_mask_input": [1],
        },
        id="mobile-sam-decoder",
    ),
    pytest.param("sam_vit_b_encoder", {}, {"images": [1, 3, 1024, 1024]}, id="sam-vit-b-encoder"),
    pytest.param(
        "sam_vit_b_decoder",
        {},
        {
            "image_embeddings": [1, 256, 64, 64],
            "point_coords": [None, None, 2],
            "point_labels": [None, None],
            "mask_input": [1, 1, 256, 256],
            "has_mask_input": [1],
        },
        id="sam-vit-b-decoder",
    ),
    pytest.param(
        "sam2_1_hiera_tiny_encoder", {}, {"images": [1, 3, 1024, 1024]}, id="sam2-1-tiny-encoder"
    ),
    pytest.param(
        "sam2_1_hiera_tiny_decoder",
        {},
        {
            "image_embeddings": [1, 256, 64, 64],
            "high_res_feats_0": [1, 32, 256, 256],
            "high_res_feats_1": [1, 64, 128, 128],
            "point_coords": [None, None, 2],
            "point_labels": [None, None],
            "mask_input": [1, 1, 256, 256],
            "has_mask_input": [1],
        },
        id="sam2-1-tiny-decoder",
    ),
]


def _input_shapes(path):
    model = onnx.load(str(path), load_external_data=False)
    return {
        v.name: [
            d.dim_value if d.HasField("dim_value") else None for d in v.type.tensor_type.shape.dim
        ]
        for v in model.graph.input
    }


def _check_shapes(path, expected) -> None:
    onnx.checker.check_model(str(path))
    actual = _input_shapes(path)
    assert actual.keys() == expected.keys()
    for name, dims in expected.items():
        assert len(actual[name]) == len(dims)
        for got, want in zip(actual[name], dims):
            if want is None:
                assert got is None
            else:
                assert got == want


def _node_count(path) -> int:
    return len(onnx.load(str(path), load_external_data=False).graph.node)


@pytest.mark.parametrize(("model", "kwargs", "expected"), EXPORT_CASES)
def test_export_family(tmp_path, model, kwargs, expected) -> None:
    """A real download + export produces a valid ONNX with the requested input shapes."""
    out = tmp_path / f"{model}.onnx"
    download(model, out, **kwargs)
    _check_shapes(out, expected)


def test_rtmo_export_keeps_rows_without_people(tmp_path) -> None:
    """A blank image still decodes one (low-scoring) row, so TensorRT never sees zero rows."""
    out = tmp_path / "rtmo_s.onnx"
    download("rtmo_s", out)
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    blank = np.full((1, 3, 640, 640), 114, dtype=np.float32)
    dets, keypoints = session.run(None, {"input": blank})
    assert dets.shape == (1, 50, 5)
    assert keypoints.shape == (1, 50, 17, 3)
    assert 0 < dets[0, 0, 4] < 0.1
    assert (dets[0, 1:, 4] == 0).all()


@pytest.mark.parametrize(
    ("model", "classes", "expected"),
    [
        pytest.param("yoloe-11s-seg", ["horse", "traffic light"], None, id="text-prompts"),
        pytest.param("yoloe-26n-seg", None, 80, id="default-coco"),
        pytest.param("yoloe-v8s-seg-pf", None, 4585, id="prompt-free"),
    ],
)
def test_yoloe_export_writes_class_names(tmp_path, model, classes, expected) -> None:
    """The names file holds one name per class of output0 (4 box + classes + 32 mask rows)."""
    out = tmp_path / f"{model}.onnx"
    download(model, out, imgsz=320, classes=classes)
    names = out.with_suffix(".classes.txt").read_text().splitlines()
    assert len(names) == (len(classes) if classes is not None else expected)
    assert classes is None or names == classes
    output0 = onnx.load(str(out), load_external_data=False).graph.output[0]
    assert output0.name == "output0"
    assert output0.type.tensor_type.shape.dim[1].dim_value == 4 + len(names) + 32


@pytest.fixture(scope="module")
def baseline_onnx(tmp_path_factory):
    """yolov8n exported without any post-processing."""
    out = tmp_path_factory.mktemp("baseline") / "yolov8n.onnx"
    download("yolov8n", out, imgsz=320)
    return out


@pytest.mark.parametrize(
    "tools",
    [
        pytest.param(True, id="default-tools"),
        pytest.param(["polygraphy"], id="polygraphy"),
        pytest.param(["onnxslim"], id="onnxslim"),
        pytest.param(["onnxsim"], id="onnxsim"),
        pytest.param(["onnxslim", "polygraphy"], id="chain-reversed"),
    ],
)
def test_simplify_via_download(tmp_path, baseline_onnx, tools) -> None:
    """download(simplify=...) runs each tool and leaves a valid, no larger ONNX."""
    out = tmp_path / "simplified.onnx"
    download("yolov8n", out, imgsz=320, simplify=tools)
    _check_shapes(out, _YOLO)
    assert _node_count(out) <= _node_count(baseline_onnx)


def test_simplify_standalone_and_unknown_tool(tmp_path, baseline_onnx) -> None:
    """simplify() builds its own venv without a directory and rejects unknown tools."""
    model = tmp_path / "model.onnx"
    shutil.copy(baseline_onnx, model)
    simplify(model, tools=["onnxslim"])
    _check_shapes(model, _YOLO)
    with pytest.raises(ValueError, match="Unknown simplification tools"):
        simplify(model, tools=["not_a_tool"])


@pytest.mark.parametrize(
    ("model", "kwargs", "expected"),
    [
        pytest.param(
            "mobilenet_v3_small",
            {"imgsz": 224},
            {"input": [1, 3, 224, 224]},
            id="torchvision-batch",
        ),
        pytest.param(
            "rtdetrv1_r18",
            {"imgsz": 640},
            {"images": [1, 3, 640, 640], "orig_target_sizes": [1, 2]},
            id="rtdetrv1-batch",
        ),
        pytest.param(
            "ppocrv4_det",
            {},
            {"x": [1, 3, 1, 1]},
            id="ppocr-all-dims",
        ),
    ],
)
def test_make_static_via_download(tmp_path, model, kwargs, expected) -> None:
    """download(make_static=True) fixes every dynamic input dimension to 1."""
    out = tmp_path / f"{model}.onnx"
    download(model, out, make_static=True, **kwargs)
    _check_shapes(out, expected)


def test_make_static_standalone(tmp_path) -> None:
    """make_static() builds its own venv without a directory and fixes dynamic dims."""
    model = tmp_path / "model.onnx"
    download("mobilenet_v3_small", model, imgsz=224)
    make_static(model)
    _check_shapes(model, {"input": [1, 3, 224, 224]})


def test_requirements_export_and_no_cache(tmp_path) -> None:
    """requirements_export writes the venv freeze and no_cache re-fetches the weights."""
    out = tmp_path / "yolov8n.onnx"
    reqs = tmp_path / "requirements.txt"
    download("yolov8n", out, imgsz=320, requirements_export=reqs, no_cache=True, verbose=True)
    _check_shapes(out, _YOLO)
    assert "ultralytics" in reqs.read_text().lower()
