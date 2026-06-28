"""
Corruption package for visual corruption processing.

Exports:
    CorruptionProcessor - Abstract base class
    All concrete processor implementations
    DISTORTION_PROCESSORS - Registry dict mapping names to classes
    pipeline - Main processing pipeline function
"""

from .base import (
    CorruptionProcessor,
    # Blur processors
    DefocusBlurProcessor,
    GaussianBlurProcessor,
    GlassBlurProcessor,
    MotionBlurProcessor,
    ZoomBlurProcessor,
    # Noise processors
    GaussianNoiseProcessor,
    ImpulseNoiseProcessor,
    ShotNoiseProcessor,
    SpeckleNoiseProcessor,
    # Color processors
    BrightnessProcessor,
    ContrastProcessor,
    SaturateProcessor,
    # Weather processors
    FogProcessor,
    FrostProcessor,
    SnowProcessor,
    SpatterProcessor,
    # Compression processors
    JpegCompressionProcessor,
    PixelateProcessor,
    # Elastic transform
    ElasticTransformProcessor,
    # Utilities
    disk_kernel,
    motion_kernel,
    CORRUPTION_PROCESSORS,
)

_PIPELINE_EXPORTS = {
    "process_all_distortions",
    "process_distortion_level",
    "verify_output_structure",
    "ALL_DISTORTIONS",
    "DEFAULT_LEVELS",
}


def __getattr__(name):
    """Load pipeline exports lazily so `python -m src.corruption.pipeline` is clean."""
    if name in _PIPELINE_EXPORTS:
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    # Base
    "CorruptionProcessor",
    # Blur
    "DefocusBlurProcessor",
    "GaussianBlurProcessor",
    "GlassBlurProcessor",
    "MotionBlurProcessor",
    "ZoomBlurProcessor",
    # Noise
    "GaussianNoiseProcessor",
    "ImpulseNoiseProcessor",
    "ShotNoiseProcessor",
    "SpeckleNoiseProcessor",
    # Color
    "BrightnessProcessor",
    "ContrastProcessor",
    "SaturateProcessor",
    # Weather
    "FogProcessor",
    "FrostProcessor",
    "SnowProcessor",
    "SpatterProcessor",
    # Compression
    "JpegCompressionProcessor",
    "PixelateProcessor",
    # Elastic
    "ElasticTransformProcessor",
    # Utilities
    "disk_kernel",
    "motion_kernel",
    "CORRUPTION_PROCESSORS",
    # Pipeline
    "process_all_distortions",
    "process_distortion_level",
    "verify_output_structure",
    "ALL_DISTORTIONS",
    "DEFAULT_LEVELS",
]
