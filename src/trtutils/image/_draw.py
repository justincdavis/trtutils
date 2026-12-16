# Copyright (c) 2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""Helpers for drawing detections on images."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

_RED = (0, 0, 255)


def draw_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int] = _RED,
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw text with its bottom-left corner at origin, in place, and return the image.

    Parameters
    ----------
    image : np.ndarray
        The BGR image to draw on, modified in place.
    text : str
        The text to draw.
    origin : tuple[int, int]
        The (x, y) pixel of the bottom-left corner of the text.
    color : tuple[int, int, int]
        The BGR color of the text. By default red, (0, 0, 255).
    thickness : int
        The line thickness in pixels. By default 2.

    Returns
    -------
    np.ndarray
        The same image, with the text drawn.

    """
    return cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_bboxes(
    image: np.ndarray,
    bboxes: Sequence[tuple[int, int, int, int]],
    scores: Sequence[float] | None = None,
    classes: Sequence[int] | None = None,
    color: tuple[int, int, int] = _RED,
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw (x1, y1, x2, y2) boxes on an image, in place, and return the image.

    When scores and/or classes are given, each box is tagged "class: score" above its top-left.

    Parameters
    ----------
    image : np.ndarray
        The BGR image to draw on, modified in place.
    bboxes : Sequence[tuple[int, int, int, int]]
        The (x1, y1, x2, y2) boxes in image pixels.
    scores : Sequence[float], optional
        The score of each box, drawn with two decimals. By default None, no scores.
    classes : Sequence[int], optional
        The class id of each box. By default None, no class ids.
    color : tuple[int, int, int]
        The BGR color of the boxes and tags. By default red, (0, 0, 255).
    thickness : int
        The line thickness of the boxes in pixels (tags use 1). By default 2.

    Returns
    -------
    np.ndarray
        The same image, with the boxes drawn.

    """
    for i, (x1, y1, x2, y2) in enumerate(bboxes):
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        tag = "" if scores is None else f"{scores[i]:.2f}"
        if classes is not None:
            tag = f"{classes[i]}: {tag}"
        if tag:
            draw_text(image, tag, (x1, y1), color, thickness=1)
    return image
