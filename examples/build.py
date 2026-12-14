# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""
File showcasing how to build a TensorRT engine from an ONNX model.

Demonstrates :func:`trtutils.builder.read_onnx` for peeking at the network
before building, then :func:`trtutils.build_engine` to produce a serialized
engine file. Bootstraps its own ONNX via :func:`trtutils.download.download`.

Also shows a dynamic-batch build (a ``(min, opt, max)`` shape triple per input) and,
when a directory of calibration images is given as the first argument, an INT8 build
calibrated with :class:`trtutils.builder.ImageBatcher`. The batcher feeds RGB images
scaled to ``input_scale`` (or normalized with ``mean``/``std``; ``bgr=True`` keeps
OpenCV's BGR order), so match the preprocessing of the model.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from trtutils import FLAGS, build_engine, set_log_level
from trtutils.builder import ImageBatcher, read_onnx
from trtutils.download import download


def main() -> None:
    tmp_dir = Path(tempfile.gettempdir())
    onnx_path = tmp_dir / "yolov8n.onnx"
    engine_path = tmp_dir / "yolov8n.engine"

    if not onnx_path.exists():
        print("Downloading yolov8n ONNX model...")
        download("yolov8n", onnx_path, imgsz=640, simplify=True)

    # peek at the parsed network before we build
    network, _builder, _config, _parser = read_onnx(onnx_path)
    print(f"ONNX network: {network.num_layers} layers")
    for i in range(network.num_inputs):
        t = network.get_input(i)
        print(f"  input {t.name}: shape={tuple(t.shape)}, dtype={t.dtype}")
    for i in range(network.num_outputs):
        t = network.get_output(i)
        print(f"  output {t.name}: shape={tuple(t.shape)}, dtype={t.dtype}")
    # release the parser-side handles before building
    del network, _builder, _config, _parser

    if engine_path.exists():
        engine_path.unlink()

    t0 = time.perf_counter()
    build_engine(
        onnx_path,
        engine_path,
        fp16=True,
        shapes=[("images", (1, 3, 640, 640))],
    )
    t1 = time.perf_counter()

    size_mb = engine_path.stat().st_size / (1024 * 1024)
    print(f"Built FP16 engine in {t1 - t0:.2f} s -> {engine_path} ({size_mb:.2f} MB)")

    # dynamic batch: needs an ONNX exported with a dynamic batch dimension
    dyn_onnx_path = tmp_dir / "yolov8n_dynamic.onnx"
    dyn_engine_path = tmp_dir / "yolov8n_dynamic.engine"
    if not dyn_onnx_path.exists():
        print("Downloading yolov8n ONNX model with dynamic axes...")
        download("yolov8n", dyn_onnx_path, imgsz=640, dynamic=True)
    # batch 1 to 8, kernels tuned for batch 4
    profile = ((1, 3, 640, 640), (4, 3, 640, 640), (8, 3, 640, 640))
    build_engine(dyn_onnx_path, dyn_engine_path, fp16=True, shapes=[("images", profile)])
    print(f"Built dynamic-batch engine -> {dyn_engine_path}")

    # INT8: calibrate with real images, passed as the first command line argument
    if len(sys.argv) <= 1:
        print("Pass a directory of images to also build an INT8 engine.")
        return
    if not FLAGS.INT8_CALIBRATION:
        print("Skipping INT8: TensorRT 11 removed implicit calibration, use strongly_typed.")
        return
    # one image per batch, as the static engine input has batch size 1
    batcher = ImageBatcher(
        image_dir=sys.argv[1],
        shape=(640, 640, 3),
        dtype=np.float32,
        batch_size=1,
        order="NCHW",
        max_images=100,
        input_scale=(0.0, 1.0),
    )
    int8_path = tmp_dir / "yolov8n_int8.engine"
    build_engine(
        onnx_path,
        int8_path,
        int8=True,
        fp16=True,
        data_batcher=batcher,
        calibration_cache=tmp_dir / "yolov8n_calib.cache",
        shapes=[("images", (1, 3, 640, 640))],
    )
    print(f"Built INT8 engine -> {int8_path}")


if __name__ == "__main__":
    set_log_level("ERROR")
    main()
