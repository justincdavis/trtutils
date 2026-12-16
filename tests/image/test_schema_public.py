# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""Tests for src/trtutils/image/schema.py -- the public schema enums."""

from __future__ import annotations

from enum import Enum

import pytest

from trtutils.image import _schema, schema


@pytest.mark.cpu
def test_schema_exports_every_schema_enum() -> None:
    """Every schema enum the models accept is importable from trtutils.image.schema."""
    enums = {
        name
        for name, value in vars(_schema).items()
        if isinstance(value, type)
        and issubclass(value, Enum)
        and value.__module__ == _schema.__name__
    }
    assert set(schema.__all__) == enums
    for name in enums:
        assert getattr(schema, name) is getattr(_schema, name)
