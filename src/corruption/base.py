"""
Base class and utilities for visual corruption processing.

This module provides a base class for applying visual corruptions to images,
with parameterized severity levels. Each corruption type implements the
`severity_to_params` mapping and `apply` method.
"""

import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------

def disk_kernel(radius: float, alias_blur: float = 0.1, dtype=np.float32) -> np.ndarray:
    """
    Generate a circular (disk) blur kernel.

    Args:
        radius: Radius of the disk.
        alias_blur: Gaussian blur amount for anti-aliasing.
        dtype: Output numpy dtype.

    Returns:
        2D kernel array.
    """
    if radius <= 8:
        L = np.arange(-8, 9)
        ksize = (3, 3)
    else:
        L = np.arange(-radius, radius + 1)
        ksize = (5, 5)

    X, Y = np.meshgrid(L, L)
    aliased_disk = ((X ** 2 + Y ** 2) <= radius ** 2).astype(dtype)
    aliased_disk /= np.sum(aliased_disk)
    return cv2.GaussianBlur(aliased_disk, ksize=ksize, sigmaX=alias_blur)


def motion_kernel(size: int, angle: float) -> np.ndarray:
    """
    Generate a motion blur kernel.

    Args:
        size: Kernel size (odd integer).
        angle: Motion angle in degrees.

    Returns:
        2D motion blur kernel.
    """
    size = int(size)
    if size % 2 == 0:
        size += 1
    kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    angle_rad = np.deg2rad(angle)
    dx = np.cos(angle_rad)
    dy = np.sin(angle_rad)
    for i in range(size):
        x = int(round(center + (i - center) * dx))
        y = int(round(center + (i - center) * dy))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1.0
    kernel /= kernel.sum()
    return kernel


# ---------------------------------------------------------------------------
# CorruptionProcessor (Abstract Base)
# ---------------------------------------------------------------------------

class CorruptionProcessor(ABC):
    """
    Abstract base class for visual corruption processors.

    Subclasses must implement `severity_to_params` property and `apply_channel` method.

    Attributes:
        input_folder: Root folder containing source images.
        output_root: Root folder for corrupted outputs.
        severity_level: Specific severity level to process (optional).
        valid_extensions: Tuple of valid image extensions.
    """

    valid_extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png")

    def __init__(
        self,
        input_folder: str,
        output_root: str,
        severity_level: Optional[int] = None,
        valid_extensions: Optional[Tuple[str, ...]] = None
    ):
        """
        Initialize the corruption processor.

        Args:
            input_folder: Directory containing source images.
            output_root: Root directory for outputs.
            severity_level: Specific severity level to process (default: process all).
            valid_extensions: Override default image extensions.
        """
        self.input_folder = input_folder
        self.output_root = output_root
        self.severity_level = severity_level
        if valid_extensions is not None:
            self.valid_extensions = valid_extensions

    @property
    @abstractmethod
    def severity_to_params(self) -> Dict[int, Tuple[Any, ...]]:
        """
        Return mapping from severity level (1-5) to corruption parameters.

        Must be implemented by subclass.

        Returns:
            Dict mapping severity -> tuple of parameters.
        """
        pass

    @abstractmethod
    def apply_channel(self, channel: np.ndarray, params: Tuple[Any, ...]) -> np.ndarray:
        """
        Apply corruption to a single image channel.

        Args:
            channel: Single channel of an RGB image (H x W).
            params: Corruption parameters from severity_to_params.

        Returns:
            Corrupted channel array.
        """
        pass

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """
        Apply corruption to a full BGR image.

        Args:
            img: BGR image as numpy array (H x W x 3).
            severity: Severity level (1-5).

        Returns:
            Corrupted BGR image.
        """
        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        params = self.severity_to_params[severity]

        blurred_channels = []
        for i in range(3):
            channel = img[:, :, i]
            blurred = self.apply_channel(channel, params)
            blurred_channels.append(blurred)

        return np.stack(blurred_channels, axis=-1)

    def process(
        self,
        severity_levels: Optional[List[int]] = None,
        save_quality: int = 95,
        visualize: bool = False
    ) -> Dict[str, List[str]]:
        """
        Process all images in input_folder at specified severity levels.

        Args:
            severity_levels: List of severity levels to process (default: 1-5).
            save_quality: JPEG quality for saving (1-100).
            visualize: If True, display comparison plots.

        Returns:
            Dict mapping severity -> list of processed image paths.
        """
        if severity_levels is None:
            severity_levels = [1, 2, 3, 4, 5]

        processed: Dict[str, List[str]] = {}

        for severity in severity_levels:
            folder_name = self._severity_folder_name(severity)
            output_folder = os.path.join(self.output_root, folder_name)
            print(f"Severity {severity} → {folder_name}")

            severity_outputs = []
            for root, _, files in os.walk(self.input_folder):
                for filename in files:
                    if not filename.lower().endswith(self.valid_extensions):
                        continue

                    input_path = os.path.join(root, filename)
                    rel_path = os.path.relpath(input_path, self.input_folder)
                    output_path = os.path.join(output_folder, rel_path)
                    os.makedirs(os.path.dirname(output_path), exist_ok=True)

                    try:
                        img = cv2.imread(input_path)
                        if img is None:
                            raise ValueError("Image reading failed")

                        corrupted = self.apply_to_image(img, severity)
                        corrupted = np.clip(corrupted, 0, 255).astype(np.uint8)

                        cv2.imwrite(
                            output_path,
                            corrupted,
                            [cv2.IMWRITE_JPEG_QUALITY, save_quality]
                        )
                        severity_outputs.append(output_path)
                        print(f"  OK: {rel_path}")

                    except Exception as e:
                        print(f"  FAIL: {rel_path} → {e}")

            processed[f"severity_{severity}"] = severity_outputs

        if visualize:
            self._visualize_comparison(severity_levels)

        return processed

    def _severity_folder_name(self, severity: int) -> str:
        """Generate folder name for a severity level from params."""
        params = self.severity_to_params[severity]
        # Format params for folder name (e.g., "3_0_1" for (3, 0.1))
        parts = []
        for p in params:
            if isinstance(p, float):
                parts.append(str(p).replace(".", "_"))
            else:
                parts.append(str(p))
        return "_".join(parts)

    def _visualize_comparison(self, severity_levels: List[int]) -> None:
        """Visualize comparison of different severity levels."""
        import matplotlib.pyplot as plt
        from PIL import Image

        filename = "0.jpg"  # Sample filename for visualization
        dirs = [
            os.path.join(self.output_root, self._severity_folder_name(s))
            for s in severity_levels
        ]

        imgs = []
        for out_dir in dirs:
            found = None
            if os.path.exists(out_dir):
                for root, _, files in os.walk(out_dir):
                    if filename in files:
                        found = os.path.join(root, filename)
                        break
            if found:
                imgs.append(Image.open(found).convert("RGB"))

        if not imgs:
            print("No images found for visualization")
            return

        plt.figure(figsize=(4 * len(imgs), 4))
        for i, img in enumerate(imgs, 1):
            ax = plt.subplot(1, len(imgs), i)
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(f"Severity {i}")
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Concrete Implementations
# ---------------------------------------------------------------------------

class DefocusBlurProcessor(CorruptionProcessor):
    """
    Defocus blur corruption processor.

    Severity params: (radius, alias_blur)
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float, float]]:
        return {
            1: (3, 0.1),
            2: (4, 0.5),
            3: (6, 0.5),
            4: (8, 0.5),
            5: (10, 0.5),
        }

    def apply_channel(self, channel: np.ndarray, params: Tuple[float, float]) -> np.ndarray:
        radius, alias_blur = params
        kernel = disk_kernel(radius, alias_blur)
        return cv2.filter2D(channel, -1, kernel)


class GaussianBlurProcessor(CorruptionProcessor):
    """
    Gaussian blur corruption processor using skimage.filters.gaussian.

    Severity params: (sigma,) - Gaussian kernel sigma
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float]]:
        # From images_c/Blur/Gaussian_blur/Gaussian_blur.ipynb
        # Uses skimage.filters.gaussian with channel_axis=-1
        return {
            1: (1,),
            2: (2,),
            3: (3,),
            4: (4,),
            5: (6,),
        }

    def apply_channel(self, channel: np.ndarray, params: Tuple[float]) -> np.ndarray:
        sigma, = params
        from skimage.filters import gaussian
        # gaussian expects 2D array, returns blurred result
        # channel_axis=-1 doesn't apply to single channel, so we handle manually
        result = gaussian(channel.astype(np.float32) / 255.0, sigma=sigma)
        return (result * 255).astype(np.uint8)

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """Override to use skimage gaussian on RGB image."""
        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        sigma, = self.severity_to_params[severity]
        from skimage.filters import gaussian
        img_f = img.astype(np.float32) / 255.0
        blurred = gaussian(img_f, sigma=sigma, channel_axis=-1)
        return (np.clip(blurred * 255, 0, 255)).astype(np.uint8)


class MotionBlurProcessor(CorruptionProcessor):
    """
    Motion blur corruption processor using ImageMagick motion_blur.

    Severity params: (radius, sigma)
    From images_c/Blur/Motion_Blur/Motion_Blur.ipynb
    Note: Uses wand library (ImageMagick) for authentic motion blur with random angle.
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float, float]]:
        # From notebook: {(10,3),(15,5),(15,8),(15,12),(20,15)} = (radius, sigma)
        return {
            1: (10, 3),
            2: (15, 5),
            3: (15, 8),
            4: (15, 12),
            5: (20, 15),
        }

    def apply_channel(self, channel: np.ndarray, params: Tuple[float, float]) -> np.ndarray:
        # Fallback to simple motion blur if wand is unavailable
        radius, sigma = params
        try:
            import wand
            from wand.image import Image as WandImage
            from wand.api import library as wandlibrary
            import ctypes
            wandlibrary.MagickMotionBlurImage.argtypes = (
                ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double
            )
            img = Image.fromarray(channel)
            _, blob = cv2.imencode(".png", cv2.cvtColor(channel, cv2.COLOR_GRAY2BGR))
            with WandImage(blob=blob.tobytes(), format="png") as wand_img:
                angle = float(np.random.uniform(-45, 45))
                wand_img.motion_blur(radius=radius, sigma=sigma, angle=angle)
                result = wand_img
        except ImportError:
            # Fallback: simple linear kernel with random angle
            angle = float(np.random.uniform(-45, 45))
            kernel = motion_kernel(int(radius), angle)
            return cv2.filter2D(channel, -1, kernel)


class GlassBlurProcessor(CorruptionProcessor):
    """
    Glass blur corruption processor (spatial shuffling within local windows).

    Severity params: (sigma, max_delta, iterations)
    From images_c/Blur/Glass_blur/Glass_blur.ipynb
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float, int, int]]:
        # From notebook: {(0.7,1,2),(0.9,2,1),(1.0,2,3),(1.1,3,2),(1.5,4,2)}
        return {
            1: (0.7, 1, 2),
            2: (0.9, 2, 1),
            3: (1.0, 2, 3),
            4: (1.1, 3, 2),
            5: (1.5, 4, 2),
        }

    def apply_channel(self, channel: np.ndarray, params: Tuple[float, int, int]) -> np.ndarray:
        sigma, max_delta, iterations = params
        # Use cv2.GaussianBlur for sigma-based blur, then local shuffling
        h, w = channel.shape
        src = channel.copy().astype(np.float32)
        for _ in range(iterations):
            for i in range(max_delta, h - max_delta, max_delta):
                for j in range(max_delta, w - max_delta, max_delta):
                    ri = i + np.random.randint(-max_delta, max_delta + 1)
                    rj = j + np.random.randint(-max_delta, max_delta + 1)
                    if 0 <= ri < h and 0 <= rj < w:
                        src[i, j] = channel[ri, rj]
        # Apply gaussian blur with sigma
        result = cv2.GaussianBlur(src.astype(np.uint8), (0, 0), sigma)
        return result


class ZoomBlurProcessor(CorruptionProcessor):
    """
    Zoom blur corruption processor.

    Severity params: (zoom_factors_array,)
    From images_c/Blur/Zoom_blur/Zoom_blur.ipynb
    Uses scipy.ndimage.zoom for zoom-out operations.
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[Any, ...]]:
        # From notebook: zoom_factors arrays
        # severity_to_zoom_array = {
        #     1: np.arange(1, 1.11, 0.01),
        #     2: np.arange(1, 1.16, 0.01),
        #     3: np.arange(1, 1.21, 0.02),
        #     4: np.arange(1, 1.26, 0.02),
        #     5: np.arange(1, 1.31, 0.03),
        # }
        return {
            1: (np.arange(1, 1.11, 0.01),),
            2: (np.arange(1, 1.16, 0.01),),
            3: (np.arange(1, 1.21, 0.02),),
            4: (np.arange(1, 1.26, 0.02),),
            5: (np.arange(1, 1.31, 0.03),),
        }

    def apply_channel(self, channel: np.ndarray, params: Tuple[Any]) -> np.ndarray:
        # This operates on the whole image, not per-channel
        return channel

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """Override to apply zoom blur using scipy.ndimage.zoom."""
        from scipy.ndimage import zoom as scizoom

        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        zoom_factors, = self.severity_to_params[severity]

        img_f = img.astype(np.float32) / 255.0
        h, w = img_f.shape[:2]

        out = np.zeros_like(img_f)

        for zoom_factor in zoom_factors:
            # Zoom out
            zh = int(np.ceil(h / zoom_factor))
            zw = int(np.ceil(w / zoom_factor))
            top = (h - zh) // 2
            left = (w - zw) // 2

            zoomed = scizoom(img_f, (zoom_factor, zoom_factor, 1), order=1)
            zh2, zw2 = zoomed.shape[:2]
            trim_top = (zh2 - h) // 2
            trim_left = (zw2 - w) // 2

            if trim_top >= 0 and trim_top + h <= zh2 and trim_left >= 0 and trim_left + w <= zw2:
                zoomed_crop = zoomed[trim_top:trim_top + h, trim_left:trim_left + w]
            else:
                zoomed_crop = zoomed[:h, :w]

            out += zoomed_crop

        blurred_img = (img_f + out) / (len(zoom_factors) + 1)
        return (np.clip(blurred_img * 255, 0, 255)).astype(np.uint8)


class GaussianNoiseProcessor(CorruptionProcessor):
    """
    Gaussian noise corruption processor.

    Severity params: (std,)
    From images_c/Noise_Corruptions/Gaussian_noise/Gaussian_noise.ipynb
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float]]:
        # From notebook: severity_to_std = {1: 0.08, 2: 0.12, 3: 0.18, 4: 0.26, 5: 0.38}
        return {
            1: (0.08,),
            2: (0.12,),
            3: (0.18,),
            4: (0.26,),
            5: (0.38,),
        }

    def apply_channel(self, channel: np.ndarray, params: Tuple[float]) -> np.ndarray:
        std, = params
        img_array = channel.astype(np.float32) / 255.0
        noise = np.random.normal(0, std, img_array.shape)
        noisy = np.clip(img_array + noise, 0, 1)
        return (noisy * 255).astype(np.uint8)


class ImpulseNoiseProcessor(CorruptionProcessor):
    """
    Impulse (salt-and-pepper) noise corruption processor.

    Severity params: (prob,)
    From images_c/Noise_Corruptions/Impulse_noise/Impulse_noise.ipynb
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float]]:
        # From notebook: severity_to_prob = {1: 0.03, 2: 0.06, 3: 0.09, 4: 0.17, 5: 0.27}
        return {
            1: (0.03,),
            2: (0.06,),
            3: (0.09,),
            4: (0.17,),
            5: (0.27,),
        }

    def apply_channel(self, channel: np.ndarray, params: Tuple[float]) -> np.ndarray:
        prob, = params
        img_array = channel.astype(np.float32) / 255.0
        noisy = img_array.copy()

        mask = np.random.uniform(size=img_array.shape[:2])
        black = (mask < prob / 2)
        white = (mask > 1 - prob / 2)

        for c in range(3):
            noisy[..., c][black] = 0.0
            noisy[..., c][white] = 1.0

        return (np.clip(noisy, 0, 1) * 255).astype(np.uint8)

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """Override to apply impulse noise per-channel."""
        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        prob, = self.severity_to_params[severity]

        img_array = img.astype(np.float32) / 255.0
        noisy = img_array.copy()
        h, w = img_array.shape[:2]

        mask = np.random.uniform(size=(h, w))
        black = (mask < prob / 2)
        white = (mask > 1 - prob / 2)

        for c in range(3):
            noisy[..., c][black] = 0.0
            noisy[..., c][white] = 1.0

        return (np.clip(noisy, 0, 1) * 255).astype(np.uint8)


class ShotNoiseProcessor(CorruptionProcessor):
    """
    Shot (Poisson) noise corruption processor.

    Severity params: (c,) - Poisson noise parameter
    From images_c/Noise_Corruptions/Shot_noise/Shot_noise.ipynb
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[int]]:
        # From notebook: severity_to_c = {1: 60, 2: 25, 3: 12, 4: 5, 5: 3}
        return {
            1: (60,),
            2: (25,),
            3: (12,),
            4: (5,),
            5: (3,),
        }

    def apply_channel(self, channel: np.ndarray, params: Tuple[int]) -> np.ndarray:
        c, = params
        img_array = channel.astype(np.float32) / 255.0
        noisy = np.random.poisson(img_array * c) / float(c)
        return np.clip(noisy, 0, 1) * 255

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """Override for shot noise on RGB image."""
        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        c, = self.severity_to_params[severity]

        img_array = img.astype(np.float32) / 255.0
        noisy = np.random.poisson(img_array * c) / float(c)
        return (np.clip(noisy, 0, 1) * 255).astype(np.uint8)


class SpeckleNoiseProcessor(CorruptionProcessor):
    """
    Speckle noise corruption processor.

    Severity params: (std,)
    From images_c/Noise_Corruptions/Speckle_noise/Speckle_noise.ipynb
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float]]:
        # From notebook: severity_to_std = {1: 0.15, 2: 0.2, 3: 0.35, 4: 0.45, 5: 0.6}
        return {
            1: (0.15,),
            2: (0.2,),
            3: (0.35,),
            4: (0.45,),
            5: (0.6,),
        }

    def apply_channel(self, channel: np.ndarray, params: Tuple[float]) -> np.ndarray:
        std, = params
        img_array = channel.astype(np.float32) / 255.0
        noise = np.random.normal(loc=0.0, scale=std, size=img_array.shape)
        noisy = np.clip(img_array + img_array * noise, 0, 1)
        return (noisy * 255).astype(np.uint8)

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """Override for speckle noise on RGB image."""
        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        std, = self.severity_to_params[severity]

        img_array = img.astype(np.float32) / 255.0
        noise = np.random.normal(loc=0.0, scale=std, size=img_array.shape)
        noisy = np.clip(img_array + img_array * noise, 0, 1)
        return (noisy * 255).astype(np.uint8)



# ---------------------------------------------------------------------------
# Color Distortion Processors
# ---------------------------------------------------------------------------

class BrightnessProcessor(CorruptionProcessor):
    """
    Brightness adjustment corruption processor.

    Severity params: (beta,) - brightness offset (-1 to 1 range)
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float]]:
        return {
            1: (0.1,),
            2: (0.2,),
            3: (0.3,),
            4: (0.4,),
            5: (0.5,),
        }

    def apply_channel(self, channel: np.ndarray, params: Tuple[float]) -> np.ndarray:
        beta, = params
        adjusted = channel.astype(np.float32) + beta * 255.0
        return np.clip(adjusted, 0, 255)

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """Override to apply to all channels uniformly."""
        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        params = self.severity_to_params[severity]
        beta, = params
        adjusted = img.astype(np.float32) + beta * 255.0
        return np.clip(adjusted, 0, 255).astype(np.uint8)


class ContrastProcessor(CorruptionProcessor):
    """
    Contrast adjustment corruption processor.

    Severity params: (contrast_factor,)
    From images_c/Color_Distortion/Contrast/Contrast.ipynb
    Formula: (image - mean) * contrast_factor + mean
    Lower factor = less contrast (severity 5 has lowest factor = most reduced contrast)
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float]]:
        # From notebook: {1: 0.4, 2: 0.3, 3: 0.2, 4: 0.1, 5: 0.05}
        return {
            1: (0.4,),
            2: (0.3,),
            3: (0.2,),
            4: (0.1,),
            5: (0.05,),
        }

    def apply_channel(self, channel: np.ndarray, params: Tuple[float]) -> np.ndarray:
        factor, = params
        img_f = channel.astype(np.float32) / 255.0
        means = np.mean(img_f, axis=(0, 1), keepdims=True)
        adjusted = (img_f - means) * factor + means
        adjusted = np.clip(adjusted, 0, 1)
        return (adjusted * 255).astype(np.uint8)

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """Override to apply contrast adjustment to RGB image."""
        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        factor, = self.severity_to_params[severity]

        img_f = img.astype(np.float32) / 255.0
        means = np.mean(img_f, axis=(0, 1), keepdims=True)
        adjusted = (img_f - means) * factor + means
        adjusted = np.clip(adjusted, 0, 1)
        return (adjusted * 255).astype(np.uint8)


class SaturateProcessor(CorruptionProcessor):
    """
    Saturation adjustment corruption processor.

    Severity params: (scale, offset) - saturation multiplier and offset
    From images_c/Color_Distortion/Saturate/Saturate.ipynb
    Formula: hsv[:, :, 1] = clip(hsv[:, :, 1] * scale + offset, 0, 1)
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float, float]]:
        # From notebook: {(0.3,0),(0.1,0),(2,0),(5,0.1),(20,0.2)} = (scale, offset)
        return {
            1: (0.3, 0.0),
            2: (0.1, 0.0),
            3: (2.0, 0.0),
            4: (5.0, 0.1),
            5: (20.0, 0.2),
        }

    def apply_channel(self, channel: np.ndarray, params: Tuple[float, float]) -> np.ndarray:
        # Saturation operates on RGB, not individual channels
        return channel

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """Override to convert to HSV, adjust S channel, convert back."""
        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        scale, offset = self.severity_to_params[severity]

        # Convert to HSV using skimage (RGB mode)
        from skimage import color
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        hsv = color.rgb2hsv(img_rgb)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * scale + offset, 0, 1)
        rgb = color.hsv2rgb(hsv)
        bgr = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        return bgr


# ---------------------------------------------------------------------------
# Weather Processors
# ---------------------------------------------------------------------------

class FogProcessor(CorruptionProcessor):
    """
    Fog corruption processor using plasma fractal mask.

    Severity params: (strength, wibbledecay)
    From images_c/Weather/Fog/Fog.ipynb
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float, float]]:
        # From notebook: {(1.5,2),(2,2),(2.5,1.7),(2.5,1.5),(3,1.4)} = (strength, wibbledecay)
        return {
            1: (1.5, 2.0),
            2: (2.0, 2.0),
            3: (2.5, 1.7),
            4: (2.5, 1.5),
            5: (3.0, 1.4),
        }

    def _plasma_fractal(self, mapsize: int = 256, wibbledecay: float = 3) -> np.ndarray:
        """Generate plasma fractal fog mask."""
        assert mapsize & (mapsize - 1) == 0
        maparray = np.empty((mapsize, mapsize), dtype=np.float32)
        maparray[0, 0] = 0
        stepsize = mapsize
        wibble = 100

        def wibbledmean(a):
            return a / 4 + wibble * np.random.uniform(-wibble, wibble, a.shape)

        while stepsize >= 2:
            halfstep = stepsize // 2
            for y in range(0, mapsize, stepsize):
                for x in range(0, mapsize, stepsize):
                    corners = maparray[y % mapsize, x % mapsize] + \
                              maparray[(y + stepsize) % mapsize, x % mapsize] + \
                              maparray[y % mapsize, (x + stepsize) % mapsize] + \
                              maparray[(y + stepsize) % mapsize, (x + stepsize) % mapsize]
                    maparray[(y + halfstep) % mapsize, (x + halfstep) % mapsize] = wibbledmean(corners)

            for y in range(0, mapsize, halfstep):
                for x in range((y + halfstep) % stepsize, mapsize, stepsize):
                    square = maparray[(y - halfstep) % mapsize, x % mapsize] + \
                             maparray[(y + halfstep) % mapsize, x % mapsize] + \
                             maparray[y % mapsize, (x + halfstep) % mapsize] + \
                             maparray[y % mapsize, (x - halfstep) % mapsize]
                    maparray[y % mapsize, x % mapsize] = wibbledmean(square)

            stepsize //= 2
            wibble /= wibbledecay

        maparray -= maparray.min()
        maparray /= maparray.max()
        return maparray

    def _add_fog(self, image_bgr: np.ndarray, strength: float, wibbledecay: float) -> np.ndarray:
        """Apply fog to image using plasma fractal mask."""
        h, w = image_bgr.shape[:2]
        fog_mask = self._plasma_fractal(mapsize=512, wibbledecay=wibbledecay)[:h, :w]
        fog_mask = cv2.resize(fog_mask, (w, h), interpolation=cv2.INTER_LINEAR)

        image = image_bgr.astype(np.float32) / 255.0
        max_val = image.max()

        fogged = image + strength * fog_mask[..., np.newaxis]
        fogged = np.clip(fogged * max_val / (max_val + strength), 0, 1)
        return (fogged * 255).astype(np.uint8)

    def apply_channel(self, channel: np.ndarray, params: Tuple[float, float]) -> np.ndarray:
        return channel

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """Override to apply fog with plasma fractal mask."""
        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        strength, wibbledecay = self.severity_to_params[severity]
        return self._add_fog(img, strength, wibbledecay)


class FrostProcessor(CorruptionProcessor):
    """
    Frost corruption processor using frost texture overlays.

    Severity params: (alpha, beta) - blending coefficients
    From images_c/Weather/Frost/Frost.ipynb
    Formula: result = clip(alpha * image + beta * frost_crop, 0, 255)
    """

    # Frost texture files expected in frost_dir
    FROST_TEXTURES = [
        "frost1.png", "frost2.png", "frost3.png",
        "frost4.jpg", "frost5.jpg", "frost6.jpg"
    ]

    def __init__(
        self,
        input_folder: str,
        output_root: str,
        severity_level: Optional[int] = None,
        valid_extensions: Optional[Tuple[str, ...]] = None,
        frost_dir: Optional[str] = None,
    ):
        super().__init__(
            input_folder=input_folder,
            output_root=output_root,
            severity_level=severity_level,
            valid_extensions=valid_extensions,
        )
        self.frost_dir = frost_dir

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float, float]]:
        # From notebook: {(1.0,0.4),(0.8,0.6),(0.7,0.7),(0.65,0.7),(0.6,0.75)} = (alpha, beta)
        return {
            1: (1.0, 0.4),
            2: (0.8, 0.6),
            3: (0.7, 0.7),
            4: (0.65, 0.7),
            5: (0.6, 0.75),
        }

    def _add_frost(self, image_bgr: np.ndarray, alpha: float, beta: float) -> np.ndarray:
        """Apply frost overlay using frost texture images."""
        h, w = image_bgr.shape[:2]

        # Try to find frost textures
        frost_dir = self.frost_dir
        if frost_dir is None:
            # Look for frost directory relative to this file
            frost_dir = os.path.join(os.path.dirname(__file__), "..", "..", "images_c", "Weather", "Frost", "frost")

        import random
        frost_path = os.path.join(frost_dir, random.choice(self.FROST_TEXTURES))
        frost_img = cv2.imread(frost_path)

        if frost_img is None:
            # Fallback: simple white overlay
            frost_color = np.array([220, 240, 255], dtype=np.float32)
            img_f = image_bgr.astype(np.float32)
            frost_layer = np.full_like(img_f, frost_color)
            blended = img_f * alpha + frost_layer * beta
            return np.clip(blended, 0, 255).astype(np.uint8)

        H, W = frost_img.shape[:2]
        if H < h or W < w:
            scale = max(h / H, w / W)
            frost_img = cv2.resize(frost_img, (int(W * scale + 1), int(H * scale + 1)), interpolation=cv2.INTER_LINEAR)

        y_start = random.randint(0, frost_img.shape[0] - h)
        x_start = random.randint(0, frost_img.shape[1] - w)
        frost_crop = frost_img[y_start:y_start + h, x_start:x_start + w]

        image = image_bgr.astype(np.float32)
        frost_crop = frost_crop.astype(np.float32)
        frost_result = np.clip(alpha * image + beta * frost_crop, 0, 255)
        return frost_result.astype(np.uint8)

    def apply_channel(self, channel: np.ndarray, params: Tuple[float, float]) -> np.ndarray:
        return channel

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """Override to add frost overlay."""
        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        alpha, beta = self.severity_to_params[severity]
        return self._add_frost(img, alpha, beta)


class SnowProcessor(CorruptionProcessor):
    """
    Snow corruption processor using motion blur snow layer.

    Severity params: (loc, scale, zoom_factor, threshold, blur_radius, blur_sigma, blend_ratio)
    From images_c/Weather/Snow/Snow.ipynb
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float, float, float, float, float, float, float]]:
        # From notebook: 7-element tuples
        # (loc, scale, zoom_factor, threshold, blur_radius, blur_sigma, blend_ratio)
        return {
            1: (0.1, 0.3, 3, 0.5, 10, 4, 0.8),
            2: (0.2, 0.3, 2, 0.5, 12, 4, 0.7),
            3: (0.55, 0.3, 4, 0.9, 12, 8, 0.7),
            4: (0.55, 0.3, 4.5, 0.85, 12, 8, 0.65),
            5: (0.55, 0.3, 2.5, 0.85, 12, 12, 0.55),
        }

    def _add_snow(self, img_bgr: np.ndarray, loc: float, scale: float, zoom_factor: float,
                  threshold: float, blur_radius: float, blur_sigma: float, blend_ratio: float) -> np.ndarray:
        """Add snow effect to image using motion-blurred snow layer."""
        from scipy.ndimage import zoom as scizoom
        from io import BytesIO

        h, w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Generate snow layer
        snow_layer = np.random.normal(loc=loc, scale=scale, size=(h, w)).astype(np.float32)
        snow_layer = scizoom(snow_layer[..., np.newaxis], (zoom_factor, zoom_factor, 1), order=1)
        snow_layer[snow_layer < threshold] = 0
        snow_layer = np.clip(snow_layer.squeeze(), 0, 1)

        # Try to apply motion blur using ImageMagick/wand
        try:
            from wand.image import Image as WandImage
            from wand.api import library as wandlibrary
            import ctypes
            wandlibrary.MagickMotionBlurImage.argtypes = (
                ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double
            )

            snow_img = (snow_layer * 255).astype(np.uint8)
            snow_pil = cv2.cvtColor(snow_img, cv2.COLOR_GRAY2RGB)

            output = BytesIO()
            wand_img_temp = WandImage.from_array(snow_pil)
            wand_img_temp.format = 'png'
            wand_img_temp.save(file=output)
            wand_img_temp.destroy()

            output.seek(0)
            blob = output.getvalue()
            wand_img = WandImage(blob=blob)
            angle = np.random.uniform(-135, -45)
            wand_img.motion_blur(radius=blur_radius, sigma=blur_sigma, angle=angle)
            blurred_blob = wand_img.make_blob(format='png')
            wand_img.destroy()

            snow_blurred = cv2.imdecode(np.frombuffer(blurred_blob, np.uint8), cv2.IMREAD_UNCHANGED)
            if snow_blurred is None:
                raise ValueError("Failed to decode blob")

            snow_blurred = snow_blurred.astype(np.float32) / 255.
            snow_blurred = cv2.resize(snow_blurred, (w, h), interpolation=cv2.INTER_LINEAR)
            if snow_blurred.ndim == 2:
                snow_blurred = np.stack([snow_blurred] * 3, axis=-1)
        except ImportError:
            # Fallback: simple gaussian blur
            from scipy.ndimage import gaussian_filter
            snow_blurred = gaussian_filter(snow_layer, sigma=blur_sigma)
            snow_blurred = np.stack([snow_blurred] * 3, axis=-1)

        # Light enhancement
        gray = cv2.cvtColor((img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.
        light_enhance = np.maximum(img_rgb, gray[..., np.newaxis] * 1.5 + 0.5)

        # Blend
        final = np.clip(blend_ratio * img_rgb + (1 - blend_ratio) * light_enhance + snow_blurred, 0, 1)
        final_bgr = cv2.cvtColor((final * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        return final_bgr

    def apply_channel(self, channel: np.ndarray, params: Tuple) -> np.ndarray:
        return channel

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """Override to add snow effect."""
        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        params = self.severity_to_params[severity]
        loc, scale, zoom_factor, threshold, blur_radius, blur_sigma, blend_ratio = params
        return self._add_snow(img, loc, scale, zoom_factor, threshold, blur_radius, blur_sigma, blend_ratio)


class SpatterProcessor(CorruptionProcessor):
    """
    Spatter (rain/splatter) corruption processor.

    Severity params: (loc, scale, sigma, threshold, blur, mode)
    From images_c/Weather/Spatter/Spatter.ipynb
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float, float, float, float, float, int]]:
        # From notebook: 6-element tuples
        # (loc, scale, sigma, threshold, blur, mode)
        return {
            1: (0.65, 0.3, 4, 0.69, 0.6, 0),
            2: (0.65, 0.3, 3, 0.68, 0.6, 0),
            3: (0.65, 0.3, 2, 0.68, 0.5, 0),
            4: (0.65, 0.3, 1, 0.65, 1.5, 1),
            5: (0.67, 0.4, 1, 0.65, 1.5, 1),
        }

    def _add_spatter(self, img_bgr: np.ndarray, loc: float, scale: float, sigma: float,
                     threshold: float, blur: float, mode: int) -> np.ndarray:
        """Apply spatter effect to image."""
        from skimage.filters import gaussian

        h, w = img_bgr.shape[:2]
        img = img_bgr.astype(np.float32) / 255.0

        # Generate liquid layer
        liquid_layer = np.random.normal(loc=loc, scale=scale, size=(h, w)).astype(np.float32)
        liquid_layer = gaussian(liquid_layer, sigma=sigma)
        liquid_layer[liquid_layer < threshold] = 0

        if mode == 0:
            # Mode 0: ice/clear spatter
            layer = (liquid_layer * 255).astype(np.uint8)
            dist = 255 - cv2.Canny(layer, 50, 150)
            dist = cv2.distanceTransform(dist, cv2.DIST_L2, 5)
            _, dist = cv2.threshold(dist, 20, 20, cv2.THRESH_TRUNC)
            dist = cv2.blur(dist, (3, 3)).astype(np.uint8)
            dist = cv2.equalizeHist(dist)
            dist = cv2.filter2D(dist, -1, np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]]))
            dist = cv2.blur(dist, (3, 3)).astype(np.float32)
            m = cv2.cvtColor(liquid_layer * dist, cv2.COLOR_GRAY2BGR)
            m /= np.max(m, axis=(0, 1))
            m *= blur
            color = np.ones_like(m)
            color[..., 0] *= 175 / 255.0
            color[..., 1] *= 238 / 255.0
            color[..., 2] *= 238 / 255.0
            out = np.clip(img + m * color, 0, 1)
        else:
            # Mode 1: mud spatter
            m = (liquid_layer > threshold).astype(np.float32)
            m = gaussian(m, sigma=blur)
            m[m < 0.8] = 0
            mud = np.ones_like(img)
            mud[..., 0] *= 63 / 255.0
            mud[..., 1] *= 42 / 255.0
            mud[..., 2] *= 20 / 255.0
            color = mud * m[..., np.newaxis]
            out = img * (1 - m[..., np.newaxis]) + color
            out = np.clip(out, 0, 1)

        return (out * 255).astype(np.uint8)

    def apply_channel(self, channel: np.ndarray, params: Tuple) -> np.ndarray:
        return channel

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """Override to apply spatter effect."""
        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        params = self.severity_to_params[severity]
        loc, scale, sigma, threshold, blur, mode = params
        return self._add_spatter(img, loc, scale, sigma, threshold, blur, mode)


# ---------------------------------------------------------------------------
# Compression Processors
# ---------------------------------------------------------------------------

class JpegCompressionProcessor(CorruptionProcessor):
    """
    JPEG compression artifact processor.

    Severity params: (quality,) - JPEG quality (0-100, lower = more artifacts)
    From images_c/Compression/Jpeg_Compression/Jpeg_Compression.ipynb
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[int]]:
        # From notebook: {25, 18, 15, 10, 7} (lower quality = more compression)
        return {
            1: (25,),
            2: (18,),
            3: (15,),
            4: (10,),
            5: (7,),
        }

    def apply_channel(self, channel: np.ndarray, params: Tuple[int]) -> np.ndarray:
        # JPEG compression operates on the whole image, not individual channels
        return channel

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """Override to compress and decompress the image."""
        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        quality, = self.severity_to_params[severity]

        # Encode to JPEG at specified quality, decode back
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        _, encoded = cv2.imencode('.jpg', img, encode_params)

        # Decode back
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return decoded


class PixelateProcessor(CorruptionProcessor):
    """
    Pixelation corruption processor.

    Severity params: (scale,) - downscale ratio (0.25-0.6)
    From images_c/Compression/Pixelate/Pixelate.ipynb
    Formula: small = img.resize((int(w*scale), int(h*scale)), resample=Image.BOX)
             pixelated = small.resize((w, h), resample=Image.BOX)
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float]]:
        # From notebook: {0.6, 0.5, 0.4, 0.3, 0.25} (downscale factor)
        return {
            1: (0.6,),
            2: (0.5,),
            3: (0.4,),
            4: (0.3,),
            5: (0.25,),
        }

    def apply_channel(self, channel: np.ndarray, params: Tuple[float]) -> np.ndarray:
        # Pixelation operates on the whole image
        return channel

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """Override to pixelate the image using scale factor."""
        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        scale, = self.severity_to_params[severity]

        # Use PIL for Box resize (matches notebook exactly)
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        w, h = pil_img.size

        # Downsample then upsample with Box resampling
        small = pil_img.resize((int(w * scale), int(h * scale)), resample=Image.BOX)
        pixelated = small.resize((w, h), resample=Image.BOX)

        # Convert back to BGR
        return cv2.cvtColor(np.array(pixelated), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# Elastic Transform Processor
# ---------------------------------------------------------------------------

class ElasticTransformProcessor(CorruptionProcessor):
    """
    Elastic deformation corruption processor.

    Severity params: (alpha, sigma, alpha_affine) - pixel-based deformation parameters
    From images_c/Elastic_Transform/Elastic_Transform.ipynb

    The parameters are scaled by image size (using 244 as reference).
    alpha: displacement magnitude
    sigma: Gaussian filter smoothing
    alpha_affine: affine transformation range
    """

    @property
    def severity_to_params(self) -> Dict[int, Tuple[float, float, float]]:
        # From notebook (pixel values based on 244 reference image):
        # {(244*2, 244*0.7, 244*0.1), (244*2, 244*0.08, 244*0.2),
        #  (244*0.05, 244*0.01, 244*0.02), (244*0.07, 244*0.01, 244*0.02),
        #  (244*0.12, 244*0.01, 244*0.02)}
        return {
            1: (244 * 2, 244 * 0.7, 244 * 0.1),   # (488, 170.8, 24.4)
            2: (244 * 2, 244 * 0.08, 244 * 0.2),  # (488, 19.52, 48.8)
            3: (244 * 0.05, 244 * 0.01, 244 * 0.02),  # (12.2, 2.44, 4.88)
            4: (244 * 0.07, 244 * 0.01, 244 * 0.02),  # (17.08, 2.44, 4.88)
            5: (244 * 0.12, 244 * 0.01, 244 * 0.02),   # (29.28, 2.44, 4.88)
        }

    def _elastic_transform(self, image: np.ndarray, alpha: float, sigma: float,
                           alpha_affine: float) -> np.ndarray:
        """Apply elastic transform with affine preprocessing."""
        from scipy.ndimage import map_coordinates, gaussian_filter

        image = np.array(image, dtype=np.float32) / 255.0
        shape = image.shape
        shape_size = shape[:2]

        # Affine transformation
        center_square = np.float32(shape_size) // 2
        square_size = min(shape_size) // 3
        pts1 = np.float32([
            center_square + square_size,
            [center_square[0] + square_size, center_square[1] - square_size],
            center_square - square_size
        ])
        pts2 = pts1 + np.random.uniform(-alpha_affine, alpha_affine, pts1.shape).astype(np.float32)
        M = cv2.getAffineTransform(pts1, pts2)
        image = cv2.warpAffine(image, M, shape_size[::-1], borderMode=cv2.BORDER_REFLECT_101)

        # Elastic displacement
        dx = gaussian_filter(np.random.uniform(-1, 1, shape[:2]), sigma, mode="reflect") * alpha
        dy = gaussian_filter(np.random.uniform(-1, 1, shape[:2]), sigma, mode="reflect") * alpha
        dx, dy = dx[..., np.newaxis], dy[..., np.newaxis]

        # Apply displacement
        x, y, z = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]), np.arange(shape[2]), indexing='xy')
        indices = np.reshape(y + dy, (-1,)), np.reshape(x + dx, (-1,)), np.reshape(z, (-1,))
        distorted = map_coordinates(image, indices, order=1, mode='reflect').reshape(shape)
        return (np.clip(distorted, 0, 1) * 255).astype(np.uint8)

    def apply_channel(self, channel: np.ndarray, params: Tuple[float, float, float]) -> np.ndarray:
        return channel

    def apply_to_image(self, img: np.ndarray, severity: int) -> np.ndarray:
        """Override to apply elastic transform to RGB image."""
        if severity not in self.severity_to_params:
            raise ValueError(f"Invalid severity: {severity}")
        alpha, sigma, alpha_affine = self.severity_to_params[severity]
        return self._elastic_transform(img, alpha, sigma, alpha_affine)

# Registry for easy instantiation
CORRUPTION_PROCESSORS = {
    "defocus_blur": DefocusBlurProcessor,
    "gaussian_blur": GaussianBlurProcessor,
    "motion_blur": MotionBlurProcessor,
    "glass_blur": GlassBlurProcessor,
    "zoom_blur": ZoomBlurProcessor,
    "gaussian_noise": GaussianNoiseProcessor,
    "impulse_noise": ImpulseNoiseProcessor,
    "shot_noise": ShotNoiseProcessor,
    "speckle_noise": SpeckleNoiseProcessor,
    "brightness": BrightnessProcessor,
    "contrast": ContrastProcessor,
    "saturate": SaturateProcessor,
    "fog": FogProcessor,
    "frost": FrostProcessor,
    "snow": SnowProcessor,
    "spatter": SpatterProcessor,
    "jpeg_compression": JpegCompressionProcessor,
    "pixelate": PixelateProcessor,
    "elastic_transform": ElasticTransformProcessor,
}


# ---------------------------------------------------------------------------
# CLI / Demo Entry Point
# ---------------------------------------------------------------------------

def main():
    """
    Demo/test for corruption processors.

    Creates a simple test image and applies corruption at all severity levels.
    """
    import argparse
    import tempfile

    parser = argparse.ArgumentParser(description="Test corruption processors")
    parser.add_argument(
        "--processor",
        type=str,
        default="gaussian_blur",
        choices=list(CORRUPTION_PROCESSORS.keys()),
        help="Corruption processor to test"
    )
    parser.add_argument(
        "--severity",
        type=int,
        default=3,
        choices=[1, 2, 3, 4, 5],
        help="Severity level (1-5)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output image path (optional)"
    )

    args = parser.parse_args()

    print(f"Corruption Processor Demo: {args.processor} (severity={args.severity})")
    print("=" * 50)

    # Create a simple test image (colorful gradient)
    test_img = np.zeros((256, 256, 3), dtype=np.uint8)
    for i in range(256):
        test_img[i, :, 0] = i  # Red gradient
        test_img[:, i, 1] = 255 - i  # Green gradient
        test_img[:, :, 2] = 128  # Blue constant

    # Get processor class
    processor_cls = CORRUPTION_PROCESSORS[args.processor]
    if processor_cls is None:
        print(f"Error: {args.processor} not yet implemented")
        return

    # Create processor
    with tempfile.TemporaryDirectory() as tmpdir:
        processor = processor_cls(
            input_folder=tmpdir,
            output_root=tmpdir,
            severity_level=args.severity
        )

        # Apply corruption
        corrupted = processor.apply_to_image(test_img, severity=args.severity)

        print(f"Original shape: {test_img.shape}, dtype: {test_img.dtype}")
        print(f"Corrupted shape: {corrupted.shape}, dtype: {corrupted.dtype}")
        print(f"Original range: [{test_img.min()}, {test_img.max()}]")
        print(f"Corrupted range: [{corrupted.min()}, {corrupted.max()}]")

        # Save if output path provided
        if args.output:
            cv2.imwrite(args.output, corrupted)
            print(f"Saved corrupted image to: {args.output}")
        else:
            # Show params used
            params = processor.severity_to_params[args.severity]
            print(f"Parameters used: {params}")

        print("Demo complete.")


if __name__ == "__main__":
    main()

