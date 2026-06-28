"""
Corruption Pipeline: Process candidate images through all corruption types.

This module processes images from candidate_sets through all visual corruptions
at severity levels 1-5, producing corrupted image sets that can be used for
robustness evaluation.

Output Structure:
    {output_root}/
        {distortion}/
            {level}/
                {image_name}.jpg

Example:
    output/gaussian_noise/1/1234.jpg
    output/gaussian_noise/2/1234.jpg
    ...

Distortions supported (matching extract.py expectations):
    - brightness, contrast, saturate
    - defocus_blur, gaussian_blur, glass_blur, motion_blur, zoom_blur
    - elastic_transform
    - gaussian_noise, impulse_noise, shot_noise, speckle_noise
    - fog, frost, snow, spatter
    - jpeg_compression, pixelate
"""

import os
import json
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .base import (
    CorruptionProcessor,
    DefocusBlurProcessor,
    GaussianBlurProcessor,
    GlassBlurProcessor,
    MotionBlurProcessor,
    ZoomBlurProcessor,
    GaussianNoiseProcessor,
    ImpulseNoiseProcessor,
    ShotNoiseProcessor,
    SpeckleNoiseProcessor,
    # Color corruptions
    BrightnessProcessor,
    ContrastProcessor,
    SaturateProcessor,
    # Weather
    FogProcessor,
    FrostProcessor,
    SnowProcessor,
    SpatterProcessor,
    # Compression
    JpegCompressionProcessor,
    PixelateProcessor,
    # Elastic
    ElasticTransformProcessor,
)


# ---------------------------------------------------------------------------
# Distortion Configuration
# ---------------------------------------------------------------------------

# Public registry for the official single-corruption protocol. The folder names
# produced here are part of the released data contract:
# data/bench_c_corrupted/{distortion}/{severity}/{image_id}.jpg
DISTORTION_PROCESSORS: Dict[str, type] = {
    # Blur
    "defocus_blur": DefocusBlurProcessor,
    "gaussian_blur": GaussianBlurProcessor,
    "glass_blur": GlassBlurProcessor,
    "motion_blur": MotionBlurProcessor,
    "zoom_blur": ZoomBlurProcessor,
    # Noise
    "gaussian_noise": GaussianNoiseProcessor,
    "impulse_noise": ImpulseNoiseProcessor,
    "shot_noise": ShotNoiseProcessor,
    "speckle_noise": SpeckleNoiseProcessor,
    # Color
    "brightness": BrightnessProcessor,
    "contrast": ContrastProcessor,
    "saturate": SaturateProcessor,
    # Weather
    "fog": FogProcessor,
    "frost": FrostProcessor,
    "snow": SnowProcessor,
    "spatter": SpatterProcessor,
    # Compression
    "jpeg_compression": JpegCompressionProcessor,
    "pixelate": PixelateProcessor,
    # Elastic
    "elastic_transform": ElasticTransformProcessor,
}

# Official severity grid for Bench-C corrupted images.
DEFAULT_LEVELS = [1, 2, 3, 4, 5]

# All official single-corruption names in expected order (matching extract.py).
ALL_DISTORTIONS = [
    "brightness", "contrast", "saturate",
    "defocus_blur", "gaussian_blur", "glass_blur", "motion_blur", "zoom_blur",
    "elastic_transform",
    "gaussian_noise", "impulse_noise", "shot_noise", "speckle_noise",
    "fog", "frost", "snow", "spatter",
    "jpeg_compression", "pixelate",
]

# Supplementary-only mixed/task-oriented recipes.
# The official Bench-C protocol remains the fixed 19 single corruptions in
# ALL_DISTORTIONS. These recipes reuse existing processors and write to separate
# distortion folders, so single-corruption outputs remain unchanged.
MIXED_DISTORTION_RECIPES: Dict[str, List[str]] = {
    "mixed_noise_blur": ["gaussian_noise", "gaussian_blur"],
    "mixed_blur_jpeg": ["motion_blur", "jpeg_compression"],
    "ocr_low_quality": ["pixelate", "jpeg_compression"],
    "chart_map_fog_blur": ["fog", "defocus_blur"],
}


# ---------------------------------------------------------------------------
# Core Pipeline Functions
# ---------------------------------------------------------------------------

def get_image_paths_from_tsv(tsv_path: str) -> Dict[str, str]:
    """
    Extract image paths from TSV file.

    Args:
        tsv_path: Path to TSV file with 'index' and 'image_path' columns.

    Returns:
        Dict mapping normalized index -> image path.
    """
    df = pd.read_csv(tsv_path, sep="\t", dtype={"index": str})
    index_to_path = {}

    for _, row in df.iterrows():
        idx = str(row.get("index", "")).strip()
        img_path = row.get("image_path", "")

        if not idx:
            continue

        # Handle list format in image_path column
        if isinstance(img_path, str) and img_path.startswith("["):
            try:
                paths = json.loads(img_path.replace("'", '"'))
                if paths:
                    img_path = paths[0]
            except (json.JSONDecodeError, ValueError):
                pass

        if img_path:
            index_to_path[idx] = img_path

    return index_to_path


def resolve_image_path(relative_path: str, base_folder: str) -> str:
    """
    Resolve a relative image path to an absolute path.

    Args:
        relative_path: Relative path from TSV (e.g., '/5.jpg' or 'picture/5.jpg')
        base_folder: Base folder containing images.

    Returns:
        Absolute path to the image file.
    """
    relative_path = relative_path.strip()

    # If already absolute, return as-is
    if os.path.isabs(relative_path):
        return relative_path

    # Remove leading slash if present
    if relative_path.startswith("/"):
        relative_path = relative_path[1:]

    # Try as-is first
    full_path = os.path.join(base_folder, relative_path)
    if os.path.exists(full_path):
        return full_path

    # Try just the filename
    filename = os.path.basename(relative_path)
    filename_path = os.path.join(base_folder, filename)
    if os.path.exists(filename_path):
        return filename_path

    # Return the joined path (even if doesn't exist, for error reporting)
    return full_path


def process_single_image(
    processor: CorruptionProcessor,
    image_path: str,
    output_path: str,
    severity: int = 1,
) -> Tuple[str, bool, Optional[str]]:
    """
    Process a single image with the given processor.

    Args:
        processor: CorruptionProcessor instance.
        image_path: Path to input image.
        output_path: Path to save corrupted image.
        severity: Corruption severity level (1-5).

    Returns:
        Tuple of (image_path, success, error_message).
    """
    try:
        # Load image
        img = Image.open(image_path).convert("RGB")
        img_np = np.array(img)

        # Apply corruption
        corrupted_np = processor.apply_to_image(img_np, severity)

        # Convert back to PIL and save
        corrupted_img = Image.fromarray(corrupted_np)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        corrupted_img.save(output_path, quality=95)

        return (image_path, True, None)
    except Exception as e:
        return (image_path, False, str(e))


def process_single_image_mixed(
    processors: List[CorruptionProcessor],
    image_path: str,
    output_path: str,
    severity: int = 1,
) -> Tuple[str, bool, Optional[str]]:
    """Apply multiple corruptions sequentially to one image."""
    try:
        img = Image.open(image_path).convert("RGB")
        img_np = np.array(img)

        corrupted_np = img_np
        for processor in processors:
            corrupted_np = processor.apply_to_image(corrupted_np, severity)
            corrupted_np = np.clip(corrupted_np, 0, 255).astype(np.uint8)

        corrupted_img = Image.fromarray(corrupted_np)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        corrupted_img.save(output_path, quality=95)

        return (image_path, True, None)
    except Exception as e:
        return (image_path, False, str(e))


def process_distortion_level(
    image_dir: str,
    output_root: str,
    distortion: str,
    level: int,
    processor_class: type,
    image_indices: Optional[List[str]] = None,
    num_workers: int = 8,
    skip_existing: bool = False,
) -> Dict[str, any]:
    """
    Process all images for a single distortion type and severity level.

    Args:
        image_dir: Directory containing original images.
        output_root: Root directory for corrupted outputs.
        distortion: Distortion name (e.g., 'gaussian_noise').
        level: Severity level (1-5).
        processor_class: CorruptionProcessor subclass.
        image_indices: Optional list of specific indices to process.
        num_workers: Number of parallel workers.
        skip_existing: If True, do not reprocess images whose output already exists.

    Returns:
        Dict with processing statistics.
    """
    processor = processor_class(
        input_folder=image_dir,
        output_root=output_root,
        severity_level=level,
    )

    # Find all images to process
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp")
    image_paths = {}

    if image_indices:
        # Process specific indices
        for idx in image_indices:
            for ext in valid_exts:
                path = os.path.join(image_dir, f"{idx}{ext}")
                if os.path.exists(path):
                    image_paths[idx] = path
                    break
    else:
        # Process all images
        for fname in sorted(os.listdir(image_dir)):
            if fname.lower().endswith(valid_exts):
                idx = os.path.splitext(fname)[0]
                # Remove common suffixes like _1, _2
                idx_base = idx.split("_")[0]
                image_paths[idx] = os.path.join(image_dir, fname)

    # Create output directory
    output_dir = os.path.join(output_root, distortion, str(level))
    os.makedirs(output_dir, exist_ok=True)

    # Process images
    success_count = 0
    failed_count = 0
    skipped_count = 0
    errors = []

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {}

        for idx, img_path in image_paths.items():
            output_path = os.path.join(output_dir, f"{idx}.jpg")
            # Reproduction runs can be resumed safely: existing outputs are
            # counted and left untouched when --skip-existing is set.
            if skip_existing and os.path.exists(output_path):
                skipped_count += 1
                continue
            future = executor.submit(
                process_single_image,
                processor,
                img_path,
                output_path,
                level,
            )
            futures[future] = idx

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"{distortion}_{level}",
        ):
            idx = futures[future]
            img_path, success, error = future.result()

            if success:
                success_count += 1
            else:
                failed_count += 1
                errors.append((idx, error))

    return {
        "distortion": distortion,
        "level": level,
        "success": success_count,
        "failed": failed_count,
        "skipped_existing": skipped_count,
        "errors": errors[:10],  # Keep first 10 errors
    }


def process_mixed_distortion_level(
    image_dir: str,
    output_root: str,
    recipe_name: str,
    level: int,
    component_distortions: List[str],
    image_indices: Optional[List[str]] = None,
    num_workers: int = 8,
) -> Dict[str, any]:
    """Process all images for one mixed corruption recipe and severity level."""
    processors = [
        DISTORTION_PROCESSORS[name](
            input_folder=image_dir,
            output_root=output_root,
            severity_level=level,
        )
        for name in component_distortions
    ]

    valid_exts = (".jpg", ".jpeg", ".png", ".bmp")
    image_paths = {}
    if image_indices:
        for idx in image_indices:
            for ext in valid_exts:
                path = os.path.join(image_dir, f"{idx}{ext}")
                if os.path.exists(path):
                    image_paths[idx] = path
                    break
    else:
        for fname in sorted(os.listdir(image_dir)):
            if fname.lower().endswith(valid_exts):
                idx = os.path.splitext(fname)[0]
                image_paths[idx] = os.path.join(image_dir, fname)

    output_dir = os.path.join(output_root, recipe_name, str(level))
    os.makedirs(output_dir, exist_ok=True)

    success_count = 0
    failed_count = 0
    errors = []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = {}
        for idx, img_path in image_paths.items():
            output_path = os.path.join(output_dir, f"{idx}.jpg")
            futures[executor.submit(
                process_single_image_mixed,
                processors,
                img_path,
                output_path,
                level,
            )] = idx

        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc=f"{recipe_name}_{level}",
        ):
            idx = futures[future]
            _img_path, success, error = future.result()
            if success:
                success_count += 1
            else:
                failed_count += 1
                errors.append((idx, error))

    return {
        "distortion": recipe_name,
        "components": component_distortions,
        "level": level,
        "success": success_count,
        "failed": failed_count,
        "errors": errors[:10],
    }


def process_all_distortions(
    tsv_path: str,
    image_dir: str,
    output_root: str,
    distortions: Optional[List[str]] = None,
    levels: Optional[List[int]] = None,
    image_indices: Optional[List[str]] = None,
    num_workers: int = 8,
    include_mixed: bool = False,
    mixed_recipes: Optional[List[str]] = None,
    skip_existing: bool = False,
) -> List[Dict]:
    """
    Process images through all distortion types and severity levels.

    Args:
        tsv_path: Path to TSV file with image indices.
        image_dir: Directory containing original images.
        output_root: Root directory for corrupted outputs.
        distortions: List of distortion names to process.
        levels: List of severity levels to process.
        image_indices: Optional list of specific indices to process.
        num_workers: Number of parallel workers.

    Returns:
        List of processing statistics per distortion/level.
    """
    if distortions is None:
        distortions = ALL_DISTORTIONS

    if levels is None:
        levels = DEFAULT_LEVELS

    results = []

    for distortion in distortions:
        if distortion not in DISTORTION_PROCESSORS:
            print(f"Warning: Unknown distortion '{distortion}', skipping.")
            continue

        processor_class = DISTORTION_PROCESSORS[distortion]

        for level in levels:
            print(f"\nProcessing: {distortion} level {level}")
            result = process_distortion_level(
                image_dir=image_dir,
                output_root=output_root,
                distortion=distortion,
                level=level,
                processor_class=processor_class,
                image_indices=image_indices,
                num_workers=num_workers,
                skip_existing=skip_existing,
            )
            results.append(result)

            print(f"  Success: {result['success']}, Failed: {result['failed']}, "
                  f"Skipped existing: {result.get('skipped_existing', 0)}")
            if result['errors']:
                print(f"  Sample errors: {result['errors'][:3]}")

    if include_mixed:
        recipe_names = mixed_recipes or list(MIXED_DISTORTION_RECIPES.keys())
        for recipe_name in recipe_names:
            if recipe_name not in MIXED_DISTORTION_RECIPES:
                print(f"Warning: Unknown mixed recipe '{recipe_name}', skipping.")
                continue
            components = MIXED_DISTORTION_RECIPES[recipe_name]
            for level in levels:
                print(f"\nProcessing mixed: {recipe_name} level {level} ({components})")
                result = process_mixed_distortion_level(
                    image_dir=image_dir,
                    output_root=output_root,
                    recipe_name=recipe_name,
                    level=level,
                    component_distortions=components,
                    image_indices=image_indices,
                    num_workers=num_workers,
                )
                results.append(result)
                print(f"  Success: {result['success']}, Failed: {result['failed']}")
                if result['errors']:
                    print(f"  Sample errors: {result['errors'][:3]}")

    return results


def verify_output_structure(output_root: str) -> Dict[str, any]:
    """
    Verify that the output structure matches extract.py expectations.

    Args:
        output_root: Root directory to verify.

    Returns:
        Dict with verification results.
    """
    verification = {
        "valid": True,
        "distortions": {},
        "missing": [],
        "extra": [],
    }

    for distortion in ALL_DISTORTIONS:
        dist_path = os.path.join(output_root, distortion)
        if not os.path.exists(dist_path):
            verification["missing"].append(distortion)
            verification["distortions"][distortion] = None
            continue

        levels_found = []
        for level in DEFAULT_LEVELS:
            level_path = os.path.join(dist_path, str(level))
            if os.path.exists(level_path):
                count = len([f for f in os.listdir(level_path) if f.endswith(".jpg")])
                levels_found.append({"level": level, "images": count})
            else:
                levels_found.append({"level": level, "images": 0})

        verification["distortions"][distortion] = levels_found

    # Check for extra folders
    if os.path.exists(output_root):
        for folder in os.listdir(output_root):
            if folder not in ALL_DISTORTIONS:
                verification["extra"].append(folder)

    verification["valid"] = (
        len(verification["missing"]) == 0 and
        len(verification["extra"]) == 0
    )

    return verification


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main():
    """
    Main function for command-line usage.

    Example:
        python -m src.corruption.pipeline \\
            --tsv data/candidate_sets/candidate_sets.tsv \\
            --image-dir data/candidate_sets/candidate_sets_pictures/end_bench5_4000_pictures/picture \\
            --output-root data/corrupted_images \\
            --num-workers 16
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Process candidate images through all corruptions"
    )
    parser.add_argument(
        "--tsv",
        required=True,
        help="Path to TSV file with image indices",
    )
    parser.add_argument(
        "--image-dir",
        required=True,
        help="Directory containing original images",
    )
    parser.add_argument(
        "--output-root",
        required=True,
        help="Root directory for corrupted outputs",
    )
    parser.add_argument(
        "--distortions",
        nargs="+",
        default=None,
        help=f"Distortion types to process (default: all {len(ALL_DISTORTIONS)})",
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5],
        help="Severity levels to process (default: 1 2 3 4 5)",
    )
    parser.add_argument(
        "--indices",
        nargs="+",
        default=None,
        help="Specific image indices to process (default: all)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of parallel workers (default: 8)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify output structure after processing",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip images whose corrupted output file already exists",
    )
    parser.add_argument(
        "--include-mixed",
        action="store_true",
        help="Also process supplementary-only mixed/task-oriented recipes",
    )
    parser.add_argument(
        "--mixed-recipes",
        nargs="+",
        default=None,
        help=f"Mixed recipes to process (default: {list(MIXED_DISTORTION_RECIPES)})",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("CORRUPTION PIPELINE")
    print("=" * 60)
    print(f"TSV: {args.tsv}")
    print(f"Image dir: {args.image_dir}")
    print(f"Output root: {args.output_root}")
    print(f"Distortions: {args.distortions or ALL_DISTORTIONS}")
    print(f"Levels: {args.levels}")
    print(f"Workers: {args.num_workers}")
    print()

    results = process_all_distortions(
        tsv_path=args.tsv,
        image_dir=args.image_dir,
        output_root=args.output_root,
        distortions=args.distortions,
        levels=args.levels,
        image_indices=args.indices,
        num_workers=args.num_workers,
        include_mixed=args.include_mixed,
        mixed_recipes=args.mixed_recipes,
        skip_existing=args.skip_existing,
    )

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    total_success = sum(r["success"] for r in results)
    total_failed = sum(r["failed"] for r in results)

    for r in results:
        status = "OK" if r["failed"] == 0 else "WARN"
        print(f"  [{status}] {r['distortion']}_{r['level']}: "
              f"{r['success']} success, {r['failed']} failed, "
              f"{r.get('skipped_existing', 0)} skipped existing")

    print(f"\nTotal: {total_success} success, {total_failed} failed")

    # Verify if requested
    if args.verify:
        print("\n" + "=" * 60)
        print("VERIFICATION")
        print("=" * 60)
        verification = verify_output_structure(args.output_root)

        if verification["valid"]:
            print("Output structure is VALID")
        else:
            print("Output structure has ISSUES:")
            if verification["missing"]:
                print(f"  Missing distortions: {verification['missing']}")
            if verification["extra"]:
                print(f"  Extra folders: {verification['extra']}")

        for dist, levels in verification["distortions"].items():
            if levels is None:
                print(f"  {dist}: MISSING")
            else:
                total = sum(l["images"] for l in levels)
                print(f"  {dist}: {total} images across {len(levels)} levels")


if __name__ == "__main__":
    main()
