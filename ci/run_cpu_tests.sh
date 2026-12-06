#!/usr/bin/env bash
# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
TRTUTILS_IGNORE_MISSING_CUDA=1 python3 -m pytest -m cpu tests/benchmark/ tests/core/test_cache.py tests/core/test_bindings.py tests/core/test_buffer.py tests/parallel/test_parallel_detector.py tests/parallel/test_parallel_engines.py tests/core/test_engine_inputs.py tests/core/test_kernels.py tests/inspect/test_placement.py tests/test_packaging.py tests/download/test_classes.py tests/download/test_config.py tests/download/test_imgsz.py tests/image/test_promptable.py tests/image/test_semantic.py tests/image/test_postproc_features.py tests/image/preprocessors/ tests/image/test_pose.py tests/image/test_postproc_restoration.py tests/research/shift/ tests/research/drift/ tests/research/haxconn/ -rP -v "$@"
