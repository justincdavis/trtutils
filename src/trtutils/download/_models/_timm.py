# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
from __future__ import annotations

from typing import TYPE_CHECKING

from trtutils.download._tools import handle_imgsz, run_cmd, run_uv_pip_install

if TYPE_CHECKING:
    from pathlib import Path


def export_timm_classifier(
    directory: Path,
    config: dict[str, str],
    python_path: Path,
    bin_path: Path,
    model: str,
    opset: int,
    imgsz: int | None = None,
    *,
    batch: int = 1,
    dynamic: bool = False,
    no_cache: bool | None = None,  # noqa: ARG001
    no_uv_cache: bool | None = None,
    no_warn: bool | None = None,  # noqa: ARG001
    verbose: bool | None = None,
) -> Path:
    # vision transformers (a "patch" entry) take any multiple of the patch size, timm
    # resamples the position embeddings of the pretrained weights to the requested size;
    # convnets (a "stride" entry) take any multiple of their output stride as they are
    patch = config.get("patch")
    divisor = int(patch if patch is not None else config["stride"])
    imgsz = handle_imgsz(imgsz, int(config["imgsz"]), model, adjust_div=divisor)
    img_size_arg = ", img_size=imgsz" if patch is not None else ""
    dynamic_axes = '{"input": {0: "batch_size"}, "output": {0: "batch_size"}}' if dynamic else "None"
    run_uv_pip_install(
        directory,
        bin_path.parent,
        "timm_classifier",
        no_cache=no_uv_cache,
        verbose=verbose,
    )
    output_name = f"{model}.onnx"
    script_content = f"""\
import onnx
import onnxslim
import timm
import torch

imgsz = {imgsz}
output_path = "{output_name}"

# distilled models average their class and distillation heads in eval mode
model = timm.create_model("{config["name"]}", pretrained=True{img_size_arg})
model.eval()
# fuse re-parameterisable branches into their deploy form, a no-op for other models
model = timm.models.reparameterize_model(model)
# exports never need gradients
torch.set_grad_enabled(False)
dummy_input = torch.randn({batch}, 3, imgsz, imgsz)
torch.onnx.export(
    model,
    dummy_input,
    output_path,
    opset_version={opset},
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={dynamic_axes},
)

slim_model = onnxslim.slim(output_path)
onnx.save(slim_model, output_path)
"""
    script_path = directory / "_export_timm_classifier.py"
    script_path.write_text(script_content)
    run_cmd(
        [python_path, str(script_path)],
        cwd=directory,
        verbose=verbose,
    )
    return directory / output_name


def export_timm_features(
    directory: Path,
    config: dict[str, str],
    python_path: Path,
    bin_path: Path,
    model: str,
    opset: int,
    imgsz: int | None = None,
    *,
    batch: int = 1,
    dynamic: bool = False,
    no_cache: bool | None = None,  # noqa: ARG001
    no_uv_cache: bool | None = None,
    no_warn: bool | None = None,  # noqa: ARG001
    verbose: bool | None = None,
) -> Path:
    # convnext downsamples by 32 in total and takes any multiple of it, vision transformers
    # take any multiple of the patch size (the timm dinov3 vits resample their rope)
    convnext = config.get("arch") == "convnext"
    # a timm VisionTransformer (dinov2) has a fixed-size position embedding: it is made at
    # the requested size and timm resamples the pretrained embedding when loading it
    fixed_vit = config.get("arch") == "vit"
    divisor = 32 if convnext else int(config["patch"])
    imgsz = handle_imgsz(imgsz, int(config["imgsz"]), model, adjust_div=divisor)
    dynamic_axes = (
        '{"input": {0: "batch_size"}, "embedding": {0: "batch_size"}, '
        '"feature_map": {0: "batch_size"}}'
        if dynamic
        else "None"
    )
    run_uv_pip_install(
        directory,
        bin_path.parent,
        "timm_classifier",
        no_cache=no_uv_cache,
        verbose=verbose,
    )
    output_name = f"{model}.onnx"
    script_content = f"""\
import os
import shutil

import onnx
import onnxslim
import timm
import torch

imgsz = {imgsz}
output_path = "{output_name}"


class ViTFeatures(torch.nn.Module):
    # class token and patch token map, both after the final norm
    def __init__(self, model):
        super().__init__()
        self.model = model
        # class + register tokens
        self.num_prefix_tokens = model.num_prefix_tokens
        self.grid = tuple(model.patch_embed.dynamic_feat_size((imgsz, imgsz)))

    def forward(self, x):
        tokens = self.model.forward_features(x)
        embedding = tokens[:, 0]
        patches = tokens[:, self.num_prefix_tokens :]
        h, w = self.grid
        feature_map = patches.reshape(-1, h, w, patches.shape[-1]).permute(0, 3, 1, 2)
        return embedding, feature_map


class ConvNeXtFeatures(torch.nn.Module):
    # last stage map (stride 32) and its average pool after the head norm
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        feature_map = self.model.forward_features(x)
        embedding = self.model.forward_head(feature_map, pre_logits=True)
        return embedding, feature_map


def rescale_residual_stream(model, wrapper):
    # a register-token channel drives the residual stream of vit-l / vit-h+ past the fp16
    # maximum (~1.6e5 > 65504). every layernorm is scale invariant, so scaling everything
    # that writes into the stream by s and each eps by s * s leaves the outputs unchanged
    scale = 1.0 / 16
    check_input = torch.randn(1, 3, imgsz, imgsz)
    expected = wrapper(check_input)
    model.patch_embed.proj.weight.mul_(scale)
    model.patch_embed.proj.bias.mul_(scale)
    for name in ("cls_token", "reg_token", "pos_embed"):
        token = getattr(model, name, None)
        if token is not None:
            token.mul_(scale)
    for block in model.blocks:
        for gamma, linear in ((block.gamma_1, block.attn.proj), (block.gamma_2, block.mlp.fc2)):
            if gamma is not None:
                gamma.mul_(scale)
            else:
                linear.weight.mul_(scale)
                linear.bias.mul_(scale)
    for module in model.modules():
        if isinstance(module, torch.nn.LayerNorm):
            module.eps = module.eps * scale * scale
    # fails loudly if a timm change leaves part of the stream unscaled
    for before, after in zip(expected, wrapper(check_input)):
        torch.testing.assert_close(after, before, rtol=1e-4, atol=1e-4)


# exports never need gradients (the in-place rescale also requires it)
torch.set_grad_enabled(False)
# timm builds dinov3 with a dynamic image size, convnext rejects an img_size argument
create_kwargs = {{"img_size": imgsz}} if {fixed_vit} else {{}}
model = timm.create_model("{config["name"]}", pretrained=True, **create_kwargs)
model.eval()
if {convnext}:
    wrapper = ConvNeXtFeatures(model).eval()
else:
    wrapper = ViTFeatures(model).eval()
    # the dinov2 residual stream stays far below the fp16 maximum (under 700 for vit-l)
    if not {fixed_vit}:
        rescale_residual_stream(model, wrapper)

dummy_input = torch.randn({batch}, 3, imgsz, imgsz)
# models over 2 GB spill their weights into one file per tensor: keep those apart
os.makedirs("raw", exist_ok=True)
raw_path = os.path.join("raw", output_path)
# the dynamo exporter fails on a dynamic batch at opset 17
torch.onnx.export(
    wrapper,
    dummy_input,
    raw_path,
    dynamo=False,
    opset_version={opset},
    input_names=["input"],
    output_names=["embedding", "feature_map"],
    dynamic_axes={dynamic_axes},
)

onnx_model = onnx.load(raw_path)
# sized per tensor: the whole model cannot be serialized to measure it
weight_bytes = sum(tensor.ByteSize() for tensor in onnx_model.graph.initializer)
if weight_bytes >= onnx.checker.MAXIMUM_PROTOBUF:
    # onnxslim cannot serialize a model over 2 GB: save unslimmed, weights in one sidecar
    onnx.save(
        onnx_model,
        output_path,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=output_path + ".data",
    )
else:
    onnx.save(onnxslim.slim(onnx_model), output_path)
shutil.rmtree("raw")
"""
    script_path = directory / "_export_timm_features.py"
    script_path.write_text(script_content)
    run_cmd(
        [python_path, str(script_path)],
        cwd=directory,
        verbose=verbose,
    )
    return directory / output_name
