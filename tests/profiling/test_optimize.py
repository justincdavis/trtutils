# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""Tests for src/trtutils/profiling/_optimize.py -- layer chunking and speedup search."""

from __future__ import annotations

from pathlib import Path

import pytest

from trtutils.profiling import _optimize
from trtutils.profiling._optimize import _build_chunk_map
from trtutils.profiling._profiler import LayerTiming, ProfilerResult

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    ("layers", "keys", "times"),
    [
        pytest.param([], [], {}, id="empty"),
        pytest.param(
            [("reformat", 1.0), ("pad", 0.5)],
            ["__prologue__"],
            {"__prologue__": 1.5},
            id="prologue-only",
        ),
        pytest.param(
            [("reformat", 1.0), ("/a", 2.0), ("copy", 0.25), ("/b", 3.0)],
            ["__prologue__", "/a", "/b"],
            {"__prologue__": 1.0, "/a": 2.25, "/b": 3.0},
            id="prologue-and-anchors",
        ),
        pytest.param(
            [("/a", 1.0), ("x", 1.0), ("y", 1.0), ("/b", 2.0)],
            ["/a", "/b"],
            {"/a": 3.0, "/b": 2.0},
            id="non-anchors-join-previous",
        ),
        pytest.param(
            [("/a_myl0_1", 1.0), ("tmp", 1.0), ("/a_myl0_2", 2.0)],
            ["/a"],
            {"/a": 4.0},
            id="myelin-anchors-merge",
        ),
        pytest.param(
            [("/a", 1.0), ("/b", 2.0), ("/a", 4.0)],
            ["/a", "/b"],
            {"/a": 5.0, "/b": 2.0},
            id="repeated-anchor-accumulates",
        ),
        pytest.param(
            [("a", 1.0), ("/a", 1.0)],
            ["__prologue__", "/a"],
            {"__prologue__": 1.0, "/a": 1.0},
            id="no-leading-slash-is-not-anchor",
        ),
    ],
)
def test_build_chunk_map(layers, keys, times) -> None:
    """Layers are grouped under the most recent anchor, in first-seen order."""
    out_keys, out_times = _build_chunk_map(layers)
    assert out_keys == keys
    assert out_times == times


def _timing(name: str, mean: float) -> LayerTiming:
    return LayerTiming(name=name, mean=mean, median=mean, min=mean, max=mean, raw=[mean])


def test_identify_quantize_speedups_cleans_up(monkeypatch, tmp_path) -> None:
    """Engines are built and profiled by keyword in a temp dir that is removed afterward."""
    built: list[Path] = []

    def build_func(*, onnx_path, output_path, fp16, int8) -> None:
        assert onnx_path == tmp_path / "model.onnx"
        assert fp16 is True
        Path(output_path).write_bytes(b"int8" if int8 else b"fp16")
        built.append(Path(output_path))

    def profile_engine(engine_path, **_kwargs: object) -> ProfilerResult:
        mean = 1.0 if Path(engine_path).read_bytes() == b"int8" else 2.0
        layer = _timing("/conv", mean)
        return ProfilerResult(layers=[layer], total_time=_timing("TOTAL", mean), iterations=1)

    monkeypatch.setattr(_optimize, "profile_engine", profile_engine)
    _, _, deltas = _optimize.identify_quantize_speedups_by_layer(
        tmp_path / "model.onnx", build_func=build_func
    )
    assert deltas == [("/conv", 50.0)]
    assert len(built) == 2
    assert not built[0].parent.exists()
