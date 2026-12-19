# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""Tests for src/trtutils/download/_tools.py -- handle_batch, git_clone, patches."""

from __future__ import annotations

import subprocess

import pytest

from trtutils.download import _simplify, _tools
from trtutils.download._tools import (
    get_patches_dir,
    get_repo_cache_dir,
    git_clone,
    handle_batch,
    run_patch,
)

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    ("batch", "dynamic", "supported", "expected"),
    [
        pytest.param(None, None, True, (1, False), id="defaults"),
        pytest.param(None, None, False, (1, False), id="defaults-unsupported"),
        pytest.param(1, False, False, (1, False), id="batch-1-unsupported"),
        pytest.param(8, None, True, (8, False), id="batch-8"),
        pytest.param(8, False, True, (8, False), id="batch-8-static"),
        pytest.param(None, True, True, (1, True), id="dynamic"),
        pytest.param(1, True, True, (1, True), id="dynamic-batch-1"),
    ],
)
def test_handle_batch(batch, dynamic, supported, expected) -> None:
    """None means batch 1 / static; supported exporters accept any batch or dynamic."""
    assert handle_batch(batch, "fam", dynamic=dynamic, supported=supported) == expected


@pytest.mark.parametrize(
    ("batch", "dynamic", "supported", "error", "match"),
    [
        pytest.param(0, None, True, ValueError, "positive", id="zero"),
        pytest.param(-1, None, True, ValueError, "positive", id="negative"),
        pytest.param(0, None, False, ValueError, "positive", id="zero-unsupported"),
        pytest.param(4, True, True, ValueError, "fam", id="dynamic-with-batch"),
        pytest.param(2, None, False, NotImplementedError, "fam", id="batch-unsupported"),
        pytest.param(None, True, False, NotImplementedError, "fam", id="dynamic-unsupported"),
        pytest.param(4, True, False, NotImplementedError, "fam", id="both-unsupported"),
    ],
)
def test_handle_batch_rejects(batch, dynamic, supported, error, match) -> None:
    """Non-positive batches, dynamic plus a batch, or anything above 1 on an unsupported exporter."""
    with pytest.raises(error, match=match):
        handle_batch(batch, "fam", dynamic=dynamic, supported=supported)


@pytest.mark.parametrize(
    ("repo_name", "pin", "family", "batch"),
    [
        pytest.param(
            "DEIMv2",
            "19d5b19a58c229dd7ad5f079947bbe398e005d01",
            "deimv2",
            "torch.rand(2, 3, *img_size)",
            id="deimv2",
        ),
        pytest.param(
            "RT-DETRv4",
            "55fefaaed7efe2a5f72d0a18fd4e05965e35c292",
            "rtdetrv4",
            "torch.rand(1, 3, args.imgsz, args.imgsz)",
            id="rtdetrv4",
        ),
    ],
)
def test_patch_exports_small_batch_without_grad(tmp_path, repo_name, pin, family, batch) -> None:
    """The export patch applies to the pinned script, traces a small batch and disables autograd."""
    repo = get_repo_cache_dir() / repo_name
    if not repo.exists():
        pytest.skip(f"{repo_name} repo is not cached")
    script = tmp_path / "export_onnx.py"
    shown = subprocess.run(  # noqa: S603
        ["git", "-C", str(repo), "show", f"{pin}:tools/deployment/export_onnx.py"],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
    )
    if shown.returncode != 0:
        pytest.skip(f"pinned {repo_name} commit is not cached")
    script.write_text(shown.stdout)
    run_patch(tmp_path, str(get_patches_dir() / f"{family}_export_onnx.patch"), script.name)
    patched = script.read_text()
    assert batch in patched
    assert "torch.rand(32" not in patched
    assert "torch.set_grad_enabled(False)" in patched


def test_simplify_failure_names_each_tool(monkeypatch, tmp_path) -> None:
    """When every tool fails, the error carries each tool's own output."""

    def _fail(cmd, *, stdout, **_: object):
        stdout.write(f"boom from {cmd[0].name}")
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(_simplify, "run_uv_pip_install", lambda *_a, **_k: None)
    monkeypatch.setattr(_simplify, "run_cmd", _fail)
    model = tmp_path / "m.onnx"
    model.write_bytes(b"")
    with pytest.raises(RuntimeError, match="polygraphy: boom from polygraphy") as exc:
        _simplify._run_simplify(model, tmp_path, tmp_path, ["polygraphy", "onnxslim"])
    assert "onnxslim: boom from onnxslim" in str(exc.value)


def _git(*args: str) -> str:
    return subprocess.run(  # noqa: S603
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_git_clone_fetches_commit_missing_from_cache(monkeypatch, tmp_path) -> None:
    """A cached clone older than the pin is fetched, checked out, and the cache refreshed."""
    origin = tmp_path / "origin" / "repo"
    origin.mkdir(parents=True)
    _git("init", "-q", str(origin))
    _git("-C", str(origin), "commit", "-q", "--allow-empty", "-m", "old")
    cache = tmp_path / "cache"
    cache.mkdir()
    _git("clone", "-q", str(origin), str(cache / "repo"))
    _git("-C", str(origin), "commit", "-q", "--allow-empty", "-m", "new")
    pin = _git("-C", str(origin), "rev-parse", "HEAD")
    monkeypatch.setattr(_tools, "get_repo_cache_dir", lambda: cache)
    work = tmp_path / "work"
    work.mkdir()

    git_clone(str(origin), work, pin)

    assert _git("-C", str(work / "repo"), "rev-parse", "HEAD") == pin
    _git("-C", str(cache / "repo"), "cat-file", "-e", f"{pin}^{{commit}}")
