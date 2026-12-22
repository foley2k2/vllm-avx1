# SPDX-License-Identifier: Apache-2.0
"""Standalone multimodal configuration for Qwen3.5 compatibility."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class BaseDummyOptions:
    """Base class for multimodal dummy options."""
    count: int = 1


@dataclass
class VideoDummyOptions(BaseDummyOptions):
    """Video dummy options."""
    fps: Optional[list[float]] = None
    duration: Optional[float] = None
    num_frames: Optional[int] = None


@dataclass
class ImageDummyOptions(BaseDummyOptions):
    """Image dummy options."""
    width: Optional[int] = None
    height: Optional[int] = None


@dataclass
class AudioDummyOptions(BaseDummyOptions):
    """Audio dummy options."""
    duration: Optional[float] = None

