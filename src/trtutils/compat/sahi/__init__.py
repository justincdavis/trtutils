# Copyright (c) 2025 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""
Compatibility wrappers for the SAHI library.

Classes
-------
:class:`TRTDetectionModel`
    A wrapper to use for SAHI's DetectionModel.


"""

from __future__ import annotations

from ._detector import TRTDetectionModel

__all__ = ["TRTDetectionModel"]
