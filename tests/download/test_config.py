# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""Tests for src/trtutils/download/_download.py -- config loading and model listing."""

from __future__ import annotations

import pytest

from trtutils.download._models import EXPORTERS
from trtutils.download._tools import normalize_imgsz

pytestmark = pytest.mark.cpu

_EXPECTED_FAMILIES = [
    "yolov3",
    "yolov5",
    "yolov7",
    "yolov8",
    "yolov9",
    "yolov10",
    "yolov11",
    "yolov12",
    "yolov13",
    "yolov26",
    "yolox",
    "rtdetrv1",
    "rtdetrv2",
    "rtdetrv3",
    "rtdetrv4",
    "dfine",
    "deim",
    "deimv2",
    "rfdetr",
    "torchvision_classifier",
    "deeplabv3",
    "segformer",
    "deit",
    "deit3",
    "mobilenetv4",
    "depth_anything_v1",
    "depth_anything_v2",
    "depth_anything_v2_metric",
    "depth_anything_v3",
    "dinov3",
    "depth_pro",
    "depth_pro_2",
    "osnet",
    "fastreid",
    "dinov3_convnext",
    "dinov2",
    "hoi_detr",
    "hands23",
    "ppocr_det",
    "ppocr_rec",
    "rtmo",
    "yunet",
    "realesrgan",
    "mobile_sam_encoder",
    "mobile_sam_decoder",
    "sam_encoder",
    "sam_decoder",
    "sam2_encoder",
    "sam2_decoder",
    "yolov8_seg",
    "yolov8_cls",
    "yolov8_pose",
    "yolov8_obb",
    "yolov9_seg",
    "yolov11_seg",
    "yolov11_cls",
    "yolov11_pose",
    "yolov11_obb",
    "yolov12_seg",
    "yolov26_seg",
    "yolov26_cls",
    "yolov26_pose",
    "yolov26_obb",
    "yoloe",
]

_EXPECTED_MODELS = [
    "yolov8n",
    "yolov8s",
    "yolov8m",
    "yolov8l",
    "yolov8x",
    "yolov10n",
    "yolov11n",
    "yolov12n",
    "yolov13n",
    "yolov26n",
    "rtdetrv1_r18",
    "rtdetrv2_r18",
    "rtdetrv3_r18",
    "rtdetrv4_s",
    "dfine_n",
    "deim_dfine_n",
    "deimv2_atto",
    "rfdetr_n",
    "rfdetr_s",
    "rfdetr_m",
    "rfdetr_l",
    "yoloxn",
    "yolov3tu",
    "alexnet",
    "resnet18",
    "vgg11",
    "deeplabv3_mobilenet_v3_large",
    "deeplabv3_resnet50",
    "deeplabv3_resnet101",
    "segformer_b0_ade",
    "segformer_b5_ade",
    "segformer_b0_cityscapes",
    "segformer_b5_cityscapes",
    "deit_tiny",
    "deit_base_hr",
    "deit_base_distilled",
    "deit_base_distilled_hr",
    "deit3_medium",
    "deit3_huge",
    "deit3_large_in22k_hr",
    "deit3_huge_in22k",
    "mobilenetv4_conv_small",
    "mobilenetv4_hybrid_large",
    "depth_anything_v1_small",
    "depth_anything_v2_small",
    "depth_anything_v2_metric_indoor_small",
    "depth_anything_v2_metric_outdoor_large",
    "depth_anything_v3_small",
    "depth_anything_v3_base",
    "depth_anything_v3_large",
    "depth_anything_v3_mono_large",
    "dinov3_vits16",
    "dinov3_vits16plus",
    "dinov3_vitb16",
    "depth_pro",
    "depth_pro_2_small",
    "depth_pro_2_huge",
    "osnet_x0_25_msmt17",
    "osnet_x0_5_msmt17",
    "osnet_x0_75_msmt17",
    "osnet_x1_0_msmt17",
    "osnet_x0_25_market1501",
    "osnet_x0_5_market1501",
    "osnet_x0_75_market1501",
    "osnet_x1_0_market1501",
    "fastreid_bot_r50_market1501",
    "fastreid_bot_r50_ibn_market1501",
    "fastreid_agw_r50_market1501",
    "fastreid_sbs_r50_market1501",
    "fastreid_sbs_r50_ibn_market1501",
    "fastreid_sbs_s50_market1501",
    "fastreid_sbs_r101_ibn_market1501",
    "fastreid_bot_r50_msmt17",
    "fastreid_bot_r50_ibn_msmt17",
    "fastreid_agw_r50_msmt17",
    "fastreid_sbs_r50_msmt17",
    "fastreid_sbs_r50_ibn_msmt17",
    "fastreid_sbs_s50_msmt17",
    "fastreid_sbs_r101_ibn_msmt17",
    "dinov3_vitl16",
    "dinov3_vith16plus",
    "dinov3_convnext_tiny",
    "dinov3_convnext_small",
    "dinov3_convnext_base",
    "dinov3_convnext_large",
    "dinov2_vits14",
    "dinov2_vitb14",
    "dinov2_vitl14",
    "dinov2_vits14_reg",
    "dinov2_vitb14_reg",
    "dinov2_vitl14_reg",
    "hoi_detr_vitl",
    "hands23_x101",
    "ppocrv4_det",
    "ppocrv4_rec",
    "rtmo_s",
    "rtmo_m",
    "rtmo_l",
    "yunet",
    "ppocrv5_mobile_det",
    "ppocrv5_server_det",
    "ppocrv5_mobile_rec",
    "ppocrv5_server_rec",
    "realesrgan_x4plus",
    "realesrgan_x2plus",
    "realesrgan_general_x4v3",
    "mobile_sam_encoder",
    "mobile_sam_decoder",
    "sam_vit_b_encoder",
    "sam_vit_b_decoder",
    "sam_vit_l_encoder",
    "sam_vit_l_decoder",
    "sam2_1_hiera_tiny_encoder",
    "sam2_1_hiera_tiny_decoder",
    "sam2_1_hiera_small_encoder",
    "sam2_1_hiera_small_decoder",
    "sam2_1_hiera_base_plus_encoder",
    "sam2_1_hiera_base_plus_decoder",
    "sam2_1_hiera_large_encoder",
    "sam2_1_hiera_large_decoder",
    "yolov8n-seg",
    "yolov8n-cls",
    "yolov8n-pose",
    "yolov8n-obb",
    "yolov9c-seg",
    "yolov9e-seg",
    "yolov11n-seg",
    "yolov11n-cls",
    "yolov11n-pose",
    "yolov11n-obb",
    "yolov12n-seg",
    "yolov12x-seg",
    "yolov26n-seg",
    "yolov26n-cls",
    "yolov26n-pose",
    "yolov26n-obb",
    "yoloe-v8s-seg",
    "yoloe-11s-seg",
    "yoloe-11s-seg-pf",
    "yoloe-26n-seg",
    "yoloe-26x-seg-pf",
]


def test_config_structure(model_configs) -> None:
    """Every family is a non-empty dict-of-dicts with string keys."""
    for family_name, family in model_configs.items():
        assert isinstance(family_name, str)
        assert isinstance(family, dict)
        assert len(family) > 0, f"Family {family_name} is empty"
        for model_name, config in family.items():
            assert isinstance(model_name, str)
            assert isinstance(config, dict)


@pytest.mark.parametrize("family", _EXPECTED_FAMILIES)
def test_family_loaded(model_configs, family) -> None:
    """Each expected family exists in the loaded configs."""
    assert family in model_configs


@pytest.mark.parametrize("model_name", _EXPECTED_MODELS)
def test_supported_model_present(supported_models, model_name) -> None:
    """Each expected model name is present in the supported list."""
    assert model_name in supported_models


def test_supported_models_unique(supported_models) -> None:
    """get_supported_models returns no duplicate names."""
    assert len(supported_models) == len(set(supported_models))


@pytest.mark.parametrize(
    "version",
    [
        pytest.param("yolov8", id="yolov8"),
        pytest.param("yolov11", id="yolov11"),
        pytest.param("yolov26", id="yolov26"),
    ],
)
def test_task_config_export_args(model_configs, version) -> None:
    """Task heads export at their trained size, and YOLOv26 task heads export raw (no end2end)."""
    for task, imgsz in [("seg", None), ("pose", None), ("obb", "1024"), ("cls", "224")]:
        for config in model_configs[f"{version}_{task}"].values():
            assert config.get("imgsz") == imgsz
            raw_head = version == "yolov26" and task != "cls"
            assert config.get("end2end") == ("False" if raw_head else None)


def test_vit_h_14_config_imgsz(model_configs) -> None:
    """vit_h_14 exports at 518, the fixed size of its default (SWAG) torchvision weights."""
    assert model_configs["torchvision_classifier"]["vit_h_14"]["imgsz"] == "518"


@pytest.mark.parametrize("family", ["deit", "deit3"])
def test_timm_configs(model_configs, family) -> None:
    """DeiT configs name a pretrained timm model and its trained size and patch size."""
    for model, config in model_configs[family].items():
        assert config["url"] == "timm"
        assert model.startswith(f"{family}_")
        assert "_patch" not in model
        trained = "384" if model.endswith("_hr") else "224"
        assert config["imgsz"] == trained
        assert config["name"].split(".")[0].endswith(f"_{trained}")
        assert config["patch"] == ("14" if "huge" in model else "16")
        assert ("in22k" in config["name"]) == ("_in22k" in model)


def test_dinov3_convnext_configs(model_configs) -> None:
    """DINOv3 ConvNeXt configs name a timm LVD-1689M ConvNeXt at 224 and switch the exporter arch."""
    for model, config in model_configs["dinov3_convnext"].items():
        assert config["exporter"] == "timm_features"
        assert config["license"] == "DINOv3 License"
        size = model.split("_")[-1]
        assert config["name"] == f"convnext_{size}.dinov3_lvd1689m", model
        assert (config["imgsz"], config["arch"]) == ("224", "convnext")
        assert "patch" not in config


def test_dinov3_configs(model_configs) -> None:
    """DINOv3 configs name a timm LVD-1689M ViT/16, the timm default size and the DINOv3 License."""
    for model, config in model_configs["dinov3"].items():
        assert config["exporter"] == "timm_features"
        assert config["license"] == "DINOv3 License"
        assert config["name"].endswith("_patch16_dinov3.lvd1689m"), model
        assert (config["imgsz"], config["patch"]) == ("256", "16")


def test_osnet_configs(model_configs) -> None:
    """OSNet configs pin a torchreid width, a (256, 128) size, MSMT17 or Market-1501 weights only."""
    for model, config in model_configs["osnet"].items():
        assert config["exporter"] == "osnet"
        assert config["license"] == "MIT"
        assert normalize_imgsz(config["imgsz"]) == (256, 128)
        arch, dataset = model.rsplit("_", 1)
        assert (config["arch"], config["name"]) == (arch, model)
        assert dataset in ("msmt17", "market1501"), model
        assert config["id"]


def test_fastreid_configs(model_configs) -> None:
    """FastReID configs pin a v0.1.1 release asset, its upstream yml, and the yml's test size."""
    datasets = {"market1501": ("market", "Market1501"), "msmt17": ("msmt", "MSMT17")}
    methods = {"bot": ("bot", "bagtricks"), "agw": ("agw", "AGW"), "sbs": ("sbs", "sbs")}
    for model, config in model_configs["fastreid"].items():
        assert config["exporter"] == "fastreid"
        assert config["license"] == "Apache-2.0"
        _, method, *backbone, dataset = model.split("_")
        # no DukeMTMC weights: that dataset was withdrawn
        prefix, config_dir = datasets[dataset]
        name_prefix, yml_prefix = methods[method]
        upstream = backbone[0].upper() + ("-ibn" if backbone[1:] == ["ibn"] else "")
        assert config["name"] == f"{prefix}_{name_prefix}_{upstream}"
        assert config["url"] == (
            f"https://github.com/JDAI-CV/fast-reid/releases/download/v0.1.1/{config['name']}.pth"
        )
        assert config["config"] == f"{config_dir}/{yml_prefix}_{upstream}.yml"
        # the sbs ymls test at 384x128, bot and agw at 256x128
        expected = (384, 128) if method == "sbs" else (256, 128)
        assert normalize_imgsz(config["imgsz"]) == expected


def test_dinov2_configs(model_configs) -> None:
    """DINOv2 configs name a timm LVD-142M ViT/14, Apache-2.0, and the fixed-size ViT arch."""
    for model, config in model_configs["dinov2"].items():
        assert config["exporter"] == "timm_features"
        assert config["license"] == "Apache-2.0"
        registers = "_reg4" if model.endswith("_reg") else ""
        size = {"s": "small", "b": "base", "l": "large"}[model.split("_")[1][3]]
        assert config["name"] == f"vit_{size}_patch14{registers}_dinov2.lvd142m", model
        assert (config["imgsz"], config["patch"], config["arch"]) == ("224", "14", "vit")


def test_mobilenetv4_configs(model_configs) -> None:
    """MobileNetV4 configs name an ImageNet-1k timm checkpoint, its train size and stride 32."""
    for model, config in model_configs["mobilenetv4"].items():
        assert config["url"] == "timm"
        timm_name, tag = config["name"].split(".")
        assert timm_name == model
        assert tag.endswith(f"_r{config['imgsz']}_in1k")
        assert config["stride"] == "32"
        assert "patch" not in config


def test_dfine_obj2coco_configs_in_objects365_dir(model_configs) -> None:
    """Upstream keeps the obj2coco yml files in configs/dfine/objects365/, the coco ones at top."""
    for config in model_configs["dfine"].values():
        in_dir = config["config"].startswith("objects365/")
        assert in_dir == ("obj2coco" in config["config"]), config["config"]


def test_dfine_weight_names_match_urls(model_configs) -> None:
    """The exporter loads <name>.pth, which run_download saves under the URL's filename."""
    for config in model_configs["dfine"].values():
        assert config["url"].rsplit("/", 1)[1] == config["name"] + ".pth"


def test_every_entry_names_exporter_and_license(model_configs) -> None:
    """Every model names a registered exporter and a non-empty license, and no _defaults leaks."""
    for family_name, family in model_configs.items():
        assert "_defaults" not in family, family_name
        for model_name, config in family.items():
            assert config.get("exporter") in EXPORTERS, model_name
            assert isinstance(config.get("license"), str), model_name
            assert config["license"].strip(), model_name


@pytest.mark.parametrize(
    ("family", "model", "exporter", "license_name"),
    [
        pytest.param("yolov9", "yolov9t", "yolov9", "GPL-3.0", id="default"),
        pytest.param("yolov9", "yolov9tu", "ultralytics", "AGPL-3.0", id="entry-overrides"),
        pytest.param("rtdetrv1", "rtdetrv1_lu", "ultralytics", "AGPL-3.0", id="rtdetr-ultralytics"),
        pytest.param(
            "depth_anything_v2",
            "depth_anything_v2_base",
            "depth_anything_v2",
            "CC-BY-NC-4.0",
            id="license-only-override",
        ),
    ],
)
def test_defaults_merge(model_configs, family, model, exporter, license_name) -> None:
    """A file's _defaults fill each entry, entry keys win, and the entry's own keys survive."""
    config = model_configs[family][model]
    assert (config["exporter"], config["license"]) == (exporter, license_name)
    assert "name" in config


def test_config_imgsz_parses_and_matches_exporter(model_configs) -> None:
    """Every config imgsz is one size or (height, width), non-square only for hw exporters."""
    for family in model_configs.values():
        for model_name, config in family.items():
            if "imgsz" not in config:
                continue
            imgsz = normalize_imgsz(config["imgsz"])
            assert isinstance(imgsz, int) or EXPORTERS[config["exporter"]].hw, model_name
