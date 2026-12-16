# Copyright (c) 2025-2026 Justin Davis (davisjustin302@gmail.com)
#
# MIT License
"""
Interfaces for the image models.

Classes
-------
ClassifierInterface
    Interface for image classifiers.
DepthEstimatorInterface
    Interface for depth estimators.
DetectorInterface
    Interface for image detectors.
FeatureExtractorInterface
    Interface for feature extractors.
ImageEncoderInterface
    Interface for image encoders.
HandInteractionDetectorInterface
    Interface for hand-object interaction detectors.
ImageRestorerInterface
    Interface for image restoration / super-resolution models.
OBBDetectorInterface
    Interface for oriented bounding box detectors.
PoseEstimatorInterface
    Interface for pose estimators.
SegmenterInterface
    Interface for instance segmentation models.
SemanticSegmenterInterface
    Interface for semantic segmentation models.
TextDetectorInterface
    Interface for text detectors.
TextRecognizerInterface
    Interface for text recognizers.

"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, overload

from typing_extensions import Literal

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    from typing_extensions import Self

    from trtutils._engine import TRTEngine
    from trtutils.core._buffer import Buffer
    from trtutils.image._schema import InputSchema, OutputSchema
    from trtutils.image.types import (
        Bbox,
        Classification,
        Detection,
        Embedding,
        FeatureMap,
        HandInteraction,
        OBBDetection,
        Pose,
        RestoredImage,
        Segmentation,
        SemanticMask,
        Text,
        TextBox,
    )


class ClassifierInterface(ABC):
    """Interface for image classifiers."""

    @property
    @abstractmethod
    def engine(self: Self) -> TRTEngine:
        """Get the underlying TRTEngine."""

    @property
    @abstractmethod
    def name(self: Self) -> str:
        """Get the name of the engine."""

    @property
    @abstractmethod
    def input_shape(self: Self) -> tuple[int, int]:
        """Get the input shape of the model."""

    @property
    @abstractmethod
    def dtype(self: Self) -> np.dtype:
        """Get the dtype required by the model."""

    # preprocess overloads
    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer,
        resize: str | None = ...,
        method: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        resize: str | None = ...,
        method: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        resize: str | None = None,
        method: str | None = None,
        *,
        antialias: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]:
        """Preprocess the input images."""

    @abstractmethod
    def postprocess(
        self: Self,
        outputs: list[np.ndarray],
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Postprocess the outputs."""

    # __call__ overloads
    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # run overloads - batch input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[np.ndarray]]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    # run overloads - single image input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # get_classifications overloads
    @overload
    @abstractmethod
    def get_classifications(
        self: Self,
        outputs: list[np.ndarray],
        top_k: int = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[Classification]: ...

    @overload
    @abstractmethod
    def get_classifications(
        self: Self,
        outputs: list[list[np.ndarray]],
        top_k: int = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[list[Classification]]: ...

    @abstractmethod
    def get_classifications(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        top_k: int = 5,
        *,
        verbose: bool | None = None,
    ) -> list[Classification] | list[list[Classification]]:
        """Get the classifications for each image."""

    # end2end overloads
    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer,
        top_k: int = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[Classification]: ...

    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        top_k: int = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[list[Classification]]: ...

    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        top_k: int = 5,
        *,
        verbose: bool | None = None,
    ) -> list[Classification] | list[list[Classification]]:
        """Perform end to end inference for a batch of images."""


class DepthEstimatorInterface(ABC):
    """Interface for depth estimators."""

    @property
    @abstractmethod
    def engine(self: Self) -> TRTEngine:
        """Get the underlying TRTEngine."""

    @property
    @abstractmethod
    def name(self: Self) -> str:
        """Get the name of the engine."""

    @property
    @abstractmethod
    def input_shape(self: Self) -> tuple[int, int]:
        """Get the input shape of the model."""

    @property
    @abstractmethod
    def dtype(self: Self) -> np.dtype:
        """Get the dtype required by the model."""

    # preprocess overloads
    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer,
        resize: str | None = ...,
        method: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        resize: str | None = ...,
        method: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        resize: str | None = None,
        method: str | None = None,
        *,
        antialias: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]:
        """Preprocess the input images."""

    @abstractmethod
    def postprocess(
        self: Self,
        outputs: list[np.ndarray],
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Postprocess the outputs."""

    # __call__ overloads
    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # run overloads - batch input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[np.ndarray]]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    # run overloads - single image input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # get_depth_maps overloads
    @overload
    @abstractmethod
    def get_depth_maps(
        self: Self,
        outputs: list[np.ndarray],
        *,
        verbose: bool | None = ...,
    ) -> np.ndarray: ...

    @overload
    @abstractmethod
    def get_depth_maps(
        self: Self,
        outputs: list[list[np.ndarray]],
        *,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def get_depth_maps(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        *,
        verbose: bool | None = None,
    ) -> np.ndarray | list[np.ndarray]:
        """Get the depth maps for each image."""

    # end2end overloads
    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        verbose: bool | None = ...,
    ) -> np.ndarray: ...

    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        verbose: bool | None = None,
    ) -> np.ndarray | list[np.ndarray]:
        """Perform end to end inference for a batch of images."""


class FeatureExtractorInterface(ABC):
    """Interface for feature extractors."""

    @property
    @abstractmethod
    def engine(self: Self) -> TRTEngine:
        """Get the underlying TRTEngine."""

    @property
    @abstractmethod
    def name(self: Self) -> str:
        """Get the name of the engine."""

    @property
    @abstractmethod
    def input_shape(self: Self) -> tuple[int, int]:
        """Get the input shape of the model."""

    @property
    @abstractmethod
    def dtype(self: Self) -> np.dtype:
        """Get the dtype required by the model."""

    # preprocess overloads
    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer,
        resize: str | None = ...,
        method: str | None = ...,
        *,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        resize: str | None = ...,
        method: str | None = ...,
        *,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        resize: str | None = None,
        method: str | None = None,
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]:
        """Preprocess the input images."""

    @abstractmethod
    def postprocess(
        self: Self,
        outputs: list[np.ndarray],
        *,
        normalize: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Postprocess the outputs."""

    # __call__ overloads
    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # run overloads - batch input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[np.ndarray]]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    # run overloads - single image input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # get_embeddings overloads
    @overload
    @abstractmethod
    def get_embeddings(
        self: Self,
        outputs: list[np.ndarray],
        *,
        verbose: bool | None = ...,
    ) -> Embedding: ...

    @overload
    @abstractmethod
    def get_embeddings(
        self: Self,
        outputs: list[list[np.ndarray]],
        *,
        verbose: bool | None = ...,
    ) -> list[Embedding]: ...

    @abstractmethod
    def get_embeddings(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        *,
        verbose: bool | None = None,
    ) -> Embedding | list[Embedding]:
        """Get the embedding for each image."""

    # get_feature_maps overloads
    @overload
    @abstractmethod
    def get_feature_maps(
        self: Self,
        outputs: list[np.ndarray],
        *,
        verbose: bool | None = ...,
    ) -> FeatureMap: ...

    @overload
    @abstractmethod
    def get_feature_maps(
        self: Self,
        outputs: list[list[np.ndarray]],
        *,
        verbose: bool | None = ...,
    ) -> list[FeatureMap]: ...

    @abstractmethod
    def get_feature_maps(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        *,
        verbose: bool | None = None,
    ) -> FeatureMap | list[FeatureMap]:
        """Get the dense feature map for each image."""

    # end2end overloads
    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        normalize: bool | None = ...,
        verbose: bool | None = ...,
    ) -> Embedding: ...

    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        normalize: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[Embedding]: ...

    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        normalize: bool | None = None,
        verbose: bool | None = None,
    ) -> Embedding | list[Embedding]:
        """Perform end to end inference for a batch of images."""

    @abstractmethod
    def end2end_boxes(
        self: Self,
        image: np.ndarray | Buffer,
        boxes: np.ndarray | Sequence[Bbox],
        *,
        normalize: bool | None = None,
        verbose: bool | None = None,
    ) -> np.ndarray:
        """Embed the crop of each box in an image, as an (N, D) matrix."""


class ImageRestorerInterface(ABC):
    """Interface for image restoration / super-resolution models."""

    @property
    @abstractmethod
    def engine(self: Self) -> TRTEngine:
        """Get the underlying TRTEngine."""

    @property
    @abstractmethod
    def name(self: Self) -> str:
        """Get the name of the engine."""

    @property
    @abstractmethod
    def input_shape(self: Self) -> tuple[int, int]:
        """Get the input shape of the model."""

    @property
    @abstractmethod
    def dtype(self: Self) -> np.dtype:
        """Get the dtype required by the model."""

    @property
    @abstractmethod
    def scale(self: Self) -> int:
        """Get the upscale factor of the model."""

    # preprocess overloads
    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer,
        resize: str | None = ...,
        method: str | None = ...,
        *,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        resize: str | None = ...,
        method: str | None = ...,
        *,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        resize: str | None = None,
        method: str | None = None,
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]:
        """Preprocess the input images."""

    @abstractmethod
    def postprocess(
        self: Self,
        outputs: list[np.ndarray],
        sizes: list[tuple[int, int]] | None = None,
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[list[np.ndarray]]:
        """Postprocess the outputs."""

    # __call__ overloads
    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer,
        sizes: tuple[int, int] | list[tuple[int, int]] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        sizes: tuple[int, int] | list[tuple[int, int]] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        sizes: tuple[int, int] | list[tuple[int, int]] | None = None,
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # run overloads - batch input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        sizes: tuple[int, int] | list[tuple[int, int]] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        sizes: tuple[int, int] | list[tuple[int, int]] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[np.ndarray]]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        sizes: tuple[int, int] | list[tuple[int, int]] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    # run overloads - single image input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        sizes: tuple[int, int] | list[tuple[int, int]] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        sizes: tuple[int, int] | list[tuple[int, int]] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        sizes: tuple[int, int] | list[tuple[int, int]] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        sizes: tuple[int, int] | list[tuple[int, int]] | None = None,
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # get_restored_images overloads
    @overload
    @abstractmethod
    def get_restored_images(
        self: Self,
        outputs: list[np.ndarray],
        *,
        verbose: bool | None = ...,
    ) -> RestoredImage: ...

    @overload
    @abstractmethod
    def get_restored_images(
        self: Self,
        outputs: list[list[np.ndarray]],
        *,
        verbose: bool | None = ...,
    ) -> list[RestoredImage]: ...

    @abstractmethod
    def get_restored_images(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        *,
        verbose: bool | None = None,
    ) -> RestoredImage | list[RestoredImage]:
        """Get the restored image for each image."""

    # end2end overloads
    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        verbose: bool | None = ...,
    ) -> RestoredImage: ...

    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        verbose: bool | None = ...,
    ) -> list[RestoredImage]: ...

    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        verbose: bool | None = None,
    ) -> RestoredImage | list[RestoredImage]:
        """Perform end to end inference for a batch of images."""


class ImageEncoderInterface(ABC):
    """Interface for image encoders (e.g. the encoder of a promptable segmenter)."""

    @property
    @abstractmethod
    def engine(self: Self) -> TRTEngine:
        """Get the underlying TRTEngine."""

    @property
    @abstractmethod
    def name(self: Self) -> str:
        """Get the name of the engine."""

    @property
    @abstractmethod
    def input_shape(self: Self) -> tuple[int, int]:
        """Get the input shape of the model."""

    @property
    @abstractmethod
    def dtype(self: Self) -> np.dtype:
        """Get the dtype required by the model."""

    # preprocess overloads
    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer,
        resize: str | None = ...,
        method: str | None = ...,
        *,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        resize: str | None = ...,
        method: str | None = ...,
        *,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        resize: str | None = None,
        method: str | None = None,
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]:
        """Preprocess the input images."""

    @abstractmethod
    def postprocess(
        self: Self,
        outputs: list[np.ndarray],
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Postprocess the outputs."""

    # __call__ overloads
    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # run overloads - batch input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[np.ndarray]]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    # run overloads - single image input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # get_image_embeddings overloads
    @overload
    @abstractmethod
    def get_image_embeddings(
        self: Self,
        outputs: list[np.ndarray],
        *,
        verbose: bool | None = ...,
    ) -> np.ndarray: ...

    @overload
    @abstractmethod
    def get_image_embeddings(
        self: Self,
        outputs: list[list[np.ndarray]],
        *,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def get_image_embeddings(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        *,
        verbose: bool | None = None,
    ) -> np.ndarray | list[np.ndarray]:
        """Get the image embeddings for each image."""

    # end2end overloads
    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        verbose: bool | None = ...,
    ) -> np.ndarray: ...

    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        verbose: bool | None = None,
    ) -> np.ndarray | list[np.ndarray]:
        """Perform end to end inference for a batch of images."""

    @abstractmethod
    def encode(
        self: Self,
        image: np.ndarray | Buffer,
        *,
        verbose: bool | None = None,
    ) -> tuple[list[Buffer], tuple[float, float], tuple[float, float]]:
        """Encode one image, leaving its outputs (the embeddings first) on the device."""


class HandInteractionDetectorInterface(ABC):
    """
    Interface for hand-object interaction detectors.

    Implementations wrap engines following the unified hand-object interaction
    output contract: [boxes (B,K,4), scores (B,K), labels (B,K), pair_probs
    (B,K,K,C), side (B,K)]; side is optional. Postprocessed per-image outputs
    pair hands (label 0) with a first object (label 1) and optionally a second
    object (label 2) into ``HandInteraction`` tuples of the form
    ``((hand_bbox, hand_score), (obj_bbox, obj_score) | None, (second_bbox,
    second_score) | None, side | None, contact | None)``, where each bbox is
    an int ``(x1, y1, x2, y2)`` in original image coordinates.
    """

    @property
    @abstractmethod
    def engine(self: Self) -> TRTEngine:
        """Get the underlying TRTEngine."""

    @property
    @abstractmethod
    def name(self: Self) -> str:
        """Get the name of the engine."""

    @property
    @abstractmethod
    def input_shape(self: Self) -> tuple[int, int]:
        """Get the input shape of the model."""

    @property
    @abstractmethod
    def dtype(self: Self) -> np.dtype:
        """Get the dtype required by the model."""

    # preprocess overloads
    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer,
        resize: str | None = ...,
        method: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        resize: str | None = ...,
        method: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        resize: str | None = None,
        method: str | None = None,
        *,
        antialias: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]:
        """Preprocess the input images."""

    @abstractmethod
    def postprocess(
        self: Self,
        outputs: list[np.ndarray],
        ratios: list[tuple[float, float]],
        padding: list[tuple[float, float]],
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Postprocess the outputs."""

    # run overloads - batch input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[np.ndarray]]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    # run overloads - single image input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        ratios: tuple[float, float] | list[tuple[float, float]] | None = None,
        padding: tuple[float, float] | list[tuple[float, float]] | None = None,
        conf_thres: float | None = None,
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # __call__ overloads
    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        ratios: tuple[float, float] | list[tuple[float, float]] | None = None,
        padding: tuple[float, float] | list[tuple[float, float]] | None = None,
        conf_thres: float | None = None,
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # get_interactions overloads
    @overload
    @abstractmethod
    def get_interactions(
        self: Self,
        outputs: list[np.ndarray],
        pair_thres: float | None = ...,
        second_pair_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[HandInteraction]: ...

    @overload
    @abstractmethod
    def get_interactions(
        self: Self,
        outputs: list[list[np.ndarray]],
        pair_thres: float | None = ...,
        second_pair_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[list[HandInteraction]]: ...

    @abstractmethod
    def get_interactions(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        pair_thres: float | None = None,
        second_pair_thres: float | None = None,
        *,
        verbose: bool | None = None,
    ) -> list[HandInteraction] | list[list[HandInteraction]]:
        """Get the hand-object interactions for each image."""

    # end2end overloads
    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        pair_thres: float | None = ...,
        second_pair_thres: float | None = ...,
        verbose: bool | None = ...,
    ) -> list[HandInteraction]: ...

    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        pair_thres: float | None = ...,
        second_pair_thres: float | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[HandInteraction]]: ...

    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        pair_thres: float | None = None,
        second_pair_thres: float | None = None,
        verbose: bool | None = None,
    ) -> list[HandInteraction] | list[list[HandInteraction]]:
        """Perform end to end inference for a batch of images."""


class DetectorInterface(ABC):
    """Interface for image detectors."""

    @property
    @abstractmethod
    def engine(self: Self) -> TRTEngine:
        """Get the underlying TRTEngine."""

    @property
    @abstractmethod
    def name(self: Self) -> str:
        """Get the name of the engine."""

    @property
    @abstractmethod
    def input_shape(self: Self) -> tuple[int, int]:
        """Get the input shape of the model."""

    @property
    @abstractmethod
    def dtype(self: Self) -> np.dtype:
        """Get the dtype required by the model."""

    @property
    @abstractmethod
    def input_schema(self: Self) -> InputSchema:
        """Get the input schema used by this detector."""

    @property
    @abstractmethod
    def output_schema(self: Self) -> OutputSchema:
        """Get the output schema used by this detector."""

    # preprocess overloads
    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer,
        resize: str | None = ...,
        method: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        resize: str | None = ...,
        method: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        resize: str | None = None,
        method: str | None = None,
        *,
        antialias: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]:
        """Preprocess the input images."""

    @abstractmethod
    def postprocess(
        self: Self,
        outputs: list[np.ndarray],
        ratios: list[tuple[float, float]],
        padding: list[tuple[float, float]],
        conf_thres: float | None = None,
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Postprocess the outputs."""

    # run overloads - batch input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[np.ndarray]]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    # run overloads - single image input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        ratios: tuple[float, float] | list[tuple[float, float]] | None = None,
        padding: tuple[float, float] | list[tuple[float, float]] | None = None,
        conf_thres: float | None = None,
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # __call__ overloads
    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        ratios: tuple[float, float] | list[tuple[float, float]] | None = None,
        padding: tuple[float, float] | list[tuple[float, float]] | None = None,
        conf_thres: float | None = None,
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # get_detections overloads
    @overload
    @abstractmethod
    def get_detections(
        self: Self,
        outputs: list[np.ndarray],
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        extra_nms: bool | None = ...,
        agnostic_nms: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[Detection]: ...

    @overload
    @abstractmethod
    def get_detections(
        self: Self,
        outputs: list[list[np.ndarray]],
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        extra_nms: bool | None = ...,
        agnostic_nms: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[Detection]]: ...

    @abstractmethod
    def get_detections(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        extra_nms: bool | None = None,
        agnostic_nms: bool | None = None,
        verbose: bool | None = None,
    ) -> list[Detection] | list[list[Detection]]:
        """Get the detections for each image."""

    # end2end overloads
    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        extra_nms: bool | None = ...,
        agnostic_nms: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[Detection]: ...

    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        extra_nms: bool | None = ...,
        agnostic_nms: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[Detection]]: ...

    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        extra_nms: bool | None = None,
        agnostic_nms: bool | None = None,
        verbose: bool | None = None,
    ) -> list[Detection] | list[list[Detection]]:
        """Perform end to end inference for a batch of images."""


class TextDetectorInterface(ABC):
    """Interface for text detectors."""

    @property
    @abstractmethod
    def engine(self: Self) -> TRTEngine:
        """Get the underlying TRTEngine."""

    @property
    @abstractmethod
    def name(self: Self) -> str:
        """Get the name of the engine."""

    @property
    @abstractmethod
    def input_shape(self: Self) -> tuple[int, int]:
        """Get the input shape of the model."""

    @property
    @abstractmethod
    def dtype(self: Self) -> np.dtype:
        """Get the dtype required by the model."""

    # preprocess overloads
    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer,
        resize: str | None = ...,
        method: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        resize: str | None = ...,
        method: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        resize: str | None = None,
        method: str | None = None,
        *,
        antialias: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]:
        """Preprocess the input images."""

    @abstractmethod
    def postprocess(
        self: Self,
        outputs: list[np.ndarray],
        ratios: list[tuple[float, float]],
        padding: list[tuple[float, float]],
        conf_thres: float | None = None,
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Postprocess the outputs."""

    # run overloads - batch input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[np.ndarray]]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    # run overloads - single image input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        ratios: tuple[float, float] | list[tuple[float, float]] | None = None,
        padding: tuple[float, float] | list[tuple[float, float]] | None = None,
        conf_thres: float | None = None,
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # __call__ overloads
    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        ratios: tuple[float, float] | list[tuple[float, float]] | None = None,
        padding: tuple[float, float] | list[tuple[float, float]] | None = None,
        conf_thres: float | None = None,
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # get_text_boxes overloads
    @overload
    @abstractmethod
    def get_text_boxes(
        self: Self,
        outputs: list[np.ndarray],
        *,
        verbose: bool | None = ...,
    ) -> list[TextBox]: ...

    @overload
    @abstractmethod
    def get_text_boxes(
        self: Self,
        outputs: list[list[np.ndarray]],
        *,
        verbose: bool | None = ...,
    ) -> list[list[TextBox]]: ...

    @abstractmethod
    def get_text_boxes(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        *,
        verbose: bool | None = None,
    ) -> list[TextBox] | list[list[TextBox]]:
        """Get the text boxes for each image."""

    # end2end overloads
    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer,
        conf_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[TextBox]: ...

    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        conf_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[list[TextBox]]: ...

    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        conf_thres: float | None = None,
        *,
        verbose: bool | None = None,
    ) -> list[TextBox] | list[list[TextBox]]:
        """Perform end to end inference for a batch of images."""


class TextRecognizerInterface(ABC):
    """Interface for text recognizers."""

    @property
    @abstractmethod
    def engine(self: Self) -> TRTEngine:
        """Get the underlying TRTEngine."""

    @property
    @abstractmethod
    def name(self: Self) -> str:
        """Get the name of the engine."""

    @property
    @abstractmethod
    def input_shape(self: Self) -> tuple[int, int]:
        """Get the input shape of the model."""

    @property
    @abstractmethod
    def dtype(self: Self) -> np.dtype:
        """Get the dtype required by the model."""

    # preprocess overloads
    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer,
        resize: str | None = ...,
        method: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        resize: str | None = ...,
        method: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        resize: str | None = None,
        method: str | None = None,
        *,
        antialias: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]:
        """Preprocess the input images."""

    @abstractmethod
    def postprocess(
        self: Self,
        outputs: list[np.ndarray],
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Postprocess the outputs."""

    # __call__ overloads
    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # run overloads - batch input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[np.ndarray]]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    # run overloads - single image input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    @abstractmethod
    def get_texts(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        *,
        verbose: bool | None = None,
    ) -> list[Text]:
        """Get the text for each image."""

    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        verbose: bool | None = None,
    ) -> list[Text]:
        """Perform end to end inference for a batch of images."""


class _TaskModelInterface(ABC):
    """Shared contract of the YOLO task model interfaces."""

    @property
    @abstractmethod
    def engine(self: Self) -> TRTEngine:
        """Get the underlying TRTEngine."""

    @property
    @abstractmethod
    def name(self: Self) -> str:
        """Get the name of the engine."""

    @property
    @abstractmethod
    def input_shape(self: Self) -> tuple[int, int]:
        """Get the input shape of the model."""

    @property
    @abstractmethod
    def dtype(self: Self) -> np.dtype:
        """Get the dtype required by the model."""

    # preprocess overloads
    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer,
        resize: str | None = ...,
        method: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        resize: str | None = ...,
        method: str | None = ...,
        *,
        antialias: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        resize: str | None = None,
        method: str | None = None,
        *,
        antialias: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]:
        """Preprocess the input images."""

    @abstractmethod
    def postprocess(
        self: Self,
        outputs: list[np.ndarray],
        ratios: list[tuple[float, float]],
        padding: list[tuple[float, float]],
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Postprocess the outputs."""

    # run overloads - batch input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[np.ndarray]]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    # run overloads - single image input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        ratios: tuple[float, float] | list[tuple[float, float]] | None = None,
        padding: tuple[float, float] | list[tuple[float, float]] | None = None,
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # __call__ overloads
    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        ratios: tuple[float, float] | list[tuple[float, float]] | None = None,
        padding: tuple[float, float] | list[tuple[float, float]] | None = None,
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""


class OBBDetectorInterface(_TaskModelInterface):
    """Interface for oriented bounding box detectors."""

    # get_obbs overloads
    @overload
    @abstractmethod
    def get_obbs(
        self: Self,
        outputs: list[np.ndarray],
        conf_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[OBBDetection]: ...

    @overload
    @abstractmethod
    def get_obbs(
        self: Self,
        outputs: list[list[np.ndarray]],
        conf_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[list[OBBDetection]]: ...

    @abstractmethod
    def get_obbs(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        conf_thres: float | None = None,
        *,
        verbose: bool | None = None,
    ) -> list[OBBDetection] | list[list[OBBDetection]]:
        """Get the oriented boxes for each image."""

    # end2end overloads
    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[OBBDetection]: ...

    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[list[OBBDetection]]: ...

    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        verbose: bool | None = None,
    ) -> list[OBBDetection] | list[list[OBBDetection]]:
        """Perform end to end inference for a batch of images."""


class PoseEstimatorInterface(_TaskModelInterface):
    """Interface for pose estimators."""

    # get_poses overloads
    @overload
    @abstractmethod
    def get_poses(
        self: Self,
        outputs: list[np.ndarray],
        conf_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[Pose]: ...

    @overload
    @abstractmethod
    def get_poses(
        self: Self,
        outputs: list[list[np.ndarray]],
        conf_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[list[Pose]]: ...

    @abstractmethod
    def get_poses(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        conf_thres: float | None = None,
        *,
        verbose: bool | None = None,
    ) -> list[Pose] | list[list[Pose]]:
        """Get the poses for each image."""

    # end2end overloads
    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[Pose]: ...

    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[list[Pose]]: ...

    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        verbose: bool | None = None,
    ) -> list[Pose] | list[list[Pose]]:
        """Perform end to end inference for a batch of images."""


class SegmenterInterface(_TaskModelInterface):
    """Interface for instance segmentation models."""

    @abstractmethod
    def postprocess(
        self: Self,
        outputs: list[np.ndarray],
        ratios: list[tuple[float, float]],
        padding: list[tuple[float, float]],
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        mask_thres: float | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Postprocess the outputs."""

    # run overloads - batch input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[np.ndarray]]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    # run overloads - single image input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        ratios: tuple[float, float] | list[tuple[float, float]] | None = None,
        padding: tuple[float, float] | list[tuple[float, float]] | None = None,
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        mask_thres: float | None = None,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # __call__ overloads
    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        ratios: tuple[float, float] | list[tuple[float, float]] | None = None,
        padding: tuple[float, float] | list[tuple[float, float]] | None = None,
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        mask_thres: float | None = None,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # get_segmentations overloads
    @overload
    @abstractmethod
    def get_segmentations(
        self: Self,
        outputs: list[np.ndarray],
        conf_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[Segmentation]: ...

    @overload
    @abstractmethod
    def get_segmentations(
        self: Self,
        outputs: list[list[np.ndarray]],
        conf_thres: float | None = ...,
        *,
        verbose: bool | None = ...,
    ) -> list[list[Segmentation]]: ...

    @abstractmethod
    def get_segmentations(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        conf_thres: float | None = None,
        *,
        verbose: bool | None = None,
    ) -> list[Segmentation] | list[list[Segmentation]]:
        """Get the segmentations for each image."""

    # end2end overloads
    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer,
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        verbose: bool | None = ...,
    ) -> list[Segmentation]: ...

    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        conf_thres: float | None = ...,
        nms_iou_thres: float | None = ...,
        *,
        mask_thres: float | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[Segmentation]]: ...

    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        conf_thres: float | None = None,
        nms_iou_thres: float | None = None,
        *,
        mask_thres: float | None = None,
        verbose: bool | None = None,
    ) -> list[Segmentation] | list[list[Segmentation]]:
        """Perform end to end inference for a batch of images."""


class SemanticSegmenterInterface(ABC):
    """Interface for semantic segmentation models."""

    @property
    @abstractmethod
    def engine(self: Self) -> TRTEngine:
        """Get the underlying TRTEngine."""

    @property
    @abstractmethod
    def name(self: Self) -> str:
        """Get the name of the engine."""

    @property
    @abstractmethod
    def input_shape(self: Self) -> tuple[int, int]:
        """Get the input shape of the model."""

    @property
    @abstractmethod
    def dtype(self: Self) -> np.dtype:
        """Get the dtype required by the model."""

    # preprocess overloads
    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer,
        resize: str | None = ...,
        method: str | None = ...,
        *,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @overload
    @abstractmethod
    def preprocess(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        resize: str | None = ...,
        method: str | None = ...,
        *,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]: ...

    @abstractmethod
    def preprocess(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        resize: str | None = None,
        method: str | None = None,
        *,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> tuple[np.ndarray, list[tuple[float, float]], list[tuple[float, float]]]:
        """Preprocess the input images."""

    @abstractmethod
    def postprocess(
        self: Self,
        outputs: list[np.ndarray],
        ratios: list[tuple[float, float]],
        padding: list[tuple[float, float]],
        *,
        image_shapes: list[tuple[int, int]] | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[list[np.ndarray]]:
        """Postprocess the outputs."""

    # run overloads - batch input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[list[np.ndarray]]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    # run overloads - single image input (3 overloads)
    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[False],
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: Literal[True] | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @abstractmethod
    def run(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        ratios: tuple[float, float] | list[tuple[float, float]] | None = None,
        padding: tuple[float, float] | list[tuple[float, float]] | None = None,
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # __call__ overloads
    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer,
        ratios: tuple[float, float] | None = ...,
        padding: tuple[float, float] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray]: ...

    @overload
    @abstractmethod
    def __call__(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        ratios: list[tuple[float, float]] | None = ...,
        padding: list[tuple[float, float]] | None = ...,
        *,
        preprocessed: bool | None = ...,
        postprocess: bool | None = ...,
        no_copy: bool | None = ...,
        verbose: bool | None = ...,
    ) -> list[np.ndarray] | list[list[np.ndarray]]: ...

    @abstractmethod
    def __call__(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        ratios: tuple[float, float] | list[tuple[float, float]] | None = None,
        padding: tuple[float, float] | list[tuple[float, float]] | None = None,
        *,
        preprocessed: bool | None = None,
        postprocess: bool | None = None,
        no_copy: bool | None = None,
        verbose: bool | None = None,
    ) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Run the model on input."""

    # get_class_maps overloads
    @overload
    @abstractmethod
    def get_class_maps(
        self: Self,
        outputs: list[np.ndarray],
        *,
        verbose: bool | None = ...,
    ) -> SemanticMask: ...

    @overload
    @abstractmethod
    def get_class_maps(
        self: Self,
        outputs: list[list[np.ndarray]],
        *,
        verbose: bool | None = ...,
    ) -> list[SemanticMask]: ...

    @abstractmethod
    def get_class_maps(
        self: Self,
        outputs: list[np.ndarray] | list[list[np.ndarray]],
        *,
        verbose: bool | None = None,
    ) -> SemanticMask | list[SemanticMask]:
        """Get the class map for each image."""

    # end2end overloads
    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer,
        *,
        verbose: bool | None = ...,
    ) -> SemanticMask: ...

    @overload
    @abstractmethod
    def end2end(
        self: Self,
        images: Sequence[np.ndarray | Buffer],
        *,
        verbose: bool | None = ...,
    ) -> list[SemanticMask]: ...

    @abstractmethod
    def end2end(
        self: Self,
        images: np.ndarray | Buffer | Sequence[np.ndarray | Buffer],
        *,
        verbose: bool | None = None,
    ) -> SemanticMask | list[SemanticMask]:
        """Perform end to end inference for a batch of images."""
