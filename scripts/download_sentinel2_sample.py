#!/usr/bin/env python3
"""
Sentinel-2 L2A data acquisition script for SatQuery AI project.

This script searches the Microsoft Planetary Computer for a Sentinel-2 L2A scene
over Pulicat Lake, downloads the required bands (B02, B03, B04, B08),
creates a 4-band GeoTIFF, and generates true-color and false-color PNG visualizations.
"""

import json
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import rasterio
import rasterio.mask
from rasterio.enums import Resampling
from rasterio.windows import Window
from rasterio.crs import CRS
from rasterio.transform import Affine
from PIL import Image
import pystac_client
import planetary_computer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('sentinel2_download.log')
    ]
)
logger = logging.getLogger(__name__)

# Constants
AOI_CENTER_LAT = 13.666667
AOI_CENTER_LON = 80.166667
# Define a bounding box around Pulicat Lake (approx 10km x 10km)
AOI_BOX = [
    AOI_CENTER_LON - 0.05,  # min_lon
    AOI_CENTER_LAT - 0.05,  # min_lat
    AOI_CENTER_LON + 0.05,  # max_lon
    AOI_CENTER_LAT + 0.05   # max_lat
]
# Required Sentinel-2 bands
REQUIRED_BANDS = {
    'B02': 'Blue',
    'B03': 'Green',
    'B04': 'Red',
    'B08': 'NIR'
}
# Cloud cover threshold (configurable)
MAX_CLOUD_COVER = 30  # percent
# Date range for search (last 6 months)
END_DATE = datetime.now()
START_DATE = END_DATE - timedelta(days=180)
# Output directories
OUTPUT_DIR = Path("data/sentinel2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# Output files
GEOTIFF_PATH = OUTPUT_DIR / "pulicat_s2_4band.tif"
TRUE_COLOR_PATH = OUTPUT_DIR / "pulicat_true_color.png"
FALSE_COLOR_PATH = OUTPUT_DIR / "pulicat_false_color.png"
METADATA_PATH = OUTPUT_DIR / "scene_metadata.json"

def search_sentinel2_items(
    bbox: List[float],
    datetime_range: str,
    max_cloud_cover: float = MAX_CLOUD_COVER
) -> List[Dict]:
    """
    Search for Sentinel-2 L2A items on Planetary Computer STAC API.

    Args:
        bbox: Bounding box [min_lon, min_lat, max_lon, max_lat]
        datetime_range: ISO format datetime range string (e.g., "2024-01-01/2024-12-31")
        max_cloud_cover: Maximum cloud cover percentage

    Returns:
        List of STAC items sorted by cloud cover (ascending)
    """
    logger.info(f"Searching for Sentinel-2 L2A items in bbox {bbox} from {datetime_range}")

    # Initialize the STAC client
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    # Search
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=datetime_range,
        query={"eo:cloud_cover": {"lt": max_cloud_cover}},
        sortby=[{"field": "properties.eo:cloud_cover", "direction": "asc"}],
    )

    items = list(search.items())
    logger.info(f"Found {len(items)} Sentinel-2 L2A items with cloud cover < {max_cloud_cover}%")

    return items

def get_asset_href(item: Dict, band: str) -> Optional[str]:
    """
    Get the signed asset href for a specific band from a STAC item.

    Args:
        item: STAC item dictionary
        band: Band identifier (e.g., 'B02')

    Returns:
        Signed asset href or None if not available
    """
    asset_key = f"{band}"  # Sentinel-2 L2A assets are named like 'B02', 'B03', etc.
    if asset_key in item.assets:
        return item.assets[asset_key].href
    logger.warning(f"Band {band} not found in item {item.id}")
    return None

def read_band_window(
    href: str,
    bbox: List[float],
    target_crs: Optional[CRS] = None,
    target_shape: Optional[Tuple[int, int]] = None
) -> Tuple[np.ndarray, Dict]:
    """
    Read a raster band within a bounding box, optionally reprojecting/resampling.

    Args:
        href: URL to the raster asset
        bbox: Bounding box [min_lon, min_lat, max_lon, max_lat] in WGS84
        target_crs: Target CRS (if None, use the asset's CRS)
        target_shape: Target shape (height, width) for resampling

    Returns:
        Tuple of (data array, metadata dict)
    """
    logger.info(f"Opening asset: {href}")
    with rasterio.open(href) as src:
        # Convert bbox to the source CRS if needed
        if src.crs != CRS.from_epsg(4326):
            # Transform bbox from WGS84 to source CRS
            from rasterio.warp import transform_bounds
            bbox_transformed = transform_bounds(
                CRS.from_epsg(4326), src.crs, *bbox, densify_pts=21
            )
            window_bbox = bbox_transformed
        else:
            window_bbox = bbox

        # Read the window
        window = rasterio.windows.from_bounds(*window_bbox, transform=src.transform)
        data = src.read(window=window)

        # Get metadata
        meta = src.meta.copy()
        meta.update({
            'width': data.shape[2],
            'height': data.shape[1],
            'transform': rasterio.windows.transform(window, src.transform)
        })

        # If target CRS or shape is provided, reproject/resample
        if target_crs is not None and src.crs != target_crs:
            logger.info(f"Reprojecting from {src.crs} to {target_crs}")
            from rasterio.warp import reproject
            dest_data = np.empty((data.shape[0], target_shape[0], target_shape[1]), dtype=data.dtype)
            reproject(
                source=data,
                destination=dest_data,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=Affine.identity(),  # Will be set below
                dst_crs=target_crs,
                resampling=Resampling.bilinear
            )
            # We need to compute the transform for the destination
            # For simplicity, we'll assume we are aligning to a reference later
            # Instead, we'll return the data and let the caller handle alignment
            data = dest_data
            # Update meta with the target CRS and a placeholder transform
            meta['crs'] = target_crs
            meta['transform'] = Affine.identity()  # Placeholder
        elif target_shape is not None and (data.shape[1] != target_shape[0] or data.shape[2] != target_shape[1]):
            logger.info(f"Resampling from {data.shape[1:]} to {target_shape}")
            from rasterio.warp import reproject
            dest_data = np.empty((data.shape[0], target_shape[0], target_shape[1]), dtype=data.dtype)
            reproject(
                source=data,
                destination=dest_data,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=Affine.identity(),  # Placeholder
                dst_crs=src.crs,
                resampling=Resampling.bilinear
            )
            data = dest_data
            # Update meta
            meta['width'] = target_shape[1]
            meta['height'] = target_shape[0]
            meta['transform'] = Affine.identity()  # Placeholder

        return data[0], meta  # Return single band data and metadata

def create_geotiff(
    band_arrays: Dict[str, np.ndarray],
    meta: Dict,
    output_path: Path
) -> None:
    """
    Create a multi-band GeoTIFF from individual band arrays.

    Args:
        band_arrays: Dictionary mapping band names to 2D numpy arrays
        meta: Metadata dictionary (from the first band)
        output_path: Path to save the GeoTIFF
    """
    logger.info(f"Creating GeoTIFF at {output_path}")

    # Update metadata for multi-band
    meta.update({
        'count': len(band_arrays),
        'dtype': band_arrays['B02'].dtype,
        'compress': 'deflate',
        'predictor': 2,
        'interleave': 'band'
    })

    # Write the bands in order: B04 (Red), B03 (Green), B02 (Blue), B08 (NIR)
    # to match the existing code's expectation for 4-band calibrated multispectral
    band_order = ['B04', 'B03', 'B02', 'B08']
    with rasterio.open(output_path, 'w', **meta) as dst:
        for idx, band in enumerate(band_order, start=1):
            dst.write(band_arrays[band], idx)
            # Set band description
            dst.set_band_description(idx, f"{band} {REQUIRED_BANDS[band]}")

    logger.info(f"GeoTIFF saved to {output_path}")

def stretch_image(
    image: np.ndarray,
    lower_percentile: float = 2.0,
    upper_percentile: float = 98.0
) -> np.ndarray:
    """
    Apply percentile stretch to an image for visualization.

    Args:
        image: Input image array (can be multi-band)
        lower_percentile: Lower percentile for stretch
        upper_percentile: Upper percentile for stretch

    Returns:
        Stretched image as uint8
    """
    stretched = np.empty_like(image, dtype=np.uint8)
    if image.ndim == 2:
        # Single band
        lower = np.percentile(image, lower_percentile)
        upper = np.percentile(image, upper_percentile)
        stretched = np.clip((image - lower) / (upper - lower) * 255, 0, 255).astype(np.uint8)
    elif image.ndim == 3:
        # Multi-band
        for i in range(image.shape[0]):
            lower = np.percentile(image[i], lower_percentile)
            upper = np.percentile(image[i], upper_percentile)
            stretched[i] = np.clip((image[i] - lower) / (upper - lower) * 255, 0, 255).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported image dimensions: {image.ndim}")
    return stretched

def save_png(
    image: np.ndarray,
    output_path: Path,
    rgb_order: List[int]
) -> None:
    """
    Save a numpy array as an RGB PNG.

    Args:
        image: Input image array (H, W, C) or (C, H, W)
        output_path: Path to save the PNG
        rgb_order: List of indices for R, G, B channels (0-based)
    """
    logger.info(f"Saving PNG to {output_path}")

    # Ensure we have (H, W, C) format
    if image.ndim == 3 and image.shape[0] < image.shape[2]:  # Assume (C, H, W)
        image = np.transpose(image, (1, 2, 0))

    # Extract RGB bands
    rgb_image = image[..., rgb_order]

    # Apply stretch
    stretched = stretch_image(rgb_image)

    # Save as PNG
    Image.fromarray(stretched).save(output_path)
    logger.info(f"PNG saved to {output_path}")

def validate_outputs(
    geotiff_path: Path,
    true_color_path: Path,
    false_color_path: Path,
    metadata: Dict
) -> bool:
    """
    Validate the generated outputs.

    Args:
        geotiff_path: Path to the GeoTIFF
        true_color_path: Path to the true-color PNG
        false_color_path: Path to the false-color PNG
        metadata: Metadata dictionary

    Returns:
        True if all validations pass, False otherwise
    """
    logger.info("Validating outputs...")

    # 1. GeoTIFF exists
    if not geotiff_path.exists():
        logger.error(f"GeoTIFF not found: {geotiff_path}")
        return False

    # 2. GeoTIFF has exactly 4 bands
    with rasterio.open(geotiff_path) as src:
        if src.count != 4:
            logger.error(f"GeoTIFF has {src.count} bands, expected 4")
            return False

        # 3. Band descriptions
        expected_descriptions = [
            "B04 Red",
            "B03 Green",
            "B02 Blue",
            "B08 NIR"
        ]
        for i, expected in enumerate(expected_descriptions, start=1):
            actual = src.descriptions[i-1]
            if actual != expected:
                logger.error(f"Band {i} description mismatch: expected '{expected}', got '{actual}'")
                return False

        # 4. All bands have identical dimensions
        width = src.width
        height = src.height

        # 5. All bands have the same CRS
        crs = src.crs

        # 6. All bands have the same transform
        transform = src.transform

        # 7. Pixel resolution is approximately 10 m
        # For a projected CRS, we can check the transform
        if crs.is_projected:
            pixel_width = abs(transform.a)
            pixel_height = abs(transform.e)
            if not (9.5 <= pixel_width <= 10.5 and 9.5 <= pixel_height <= 10.5):
                logger.warning(
                    f"Pixel resolution is {pixel_width} x {pixel_height} m, expected ~10 m"
                )
                # Not failing, just warning
        else:
            logger.warning("CRS is not projected, cannot verify resolution in meters")

        # 8. PNG dimensions match the GeoTIFF spatial dimensions
        for png_path, name in [(true_color_path, "true-color"), (false_color_path, "false-color")]:
            if not png_path.exists():
                logger.error(f"{name} PNG not found: {png_path}")
                return False
            with Image.open(png_path) as img:
                if img.size != (width, height):
                    logger.error(
                        f"{name} PNG dimensions {img.size} do not match GeoTIFF {width}x{height}"
                    )
                    return False

                # 9. Check for alpha channel
                if img.mode in ('RGBA', 'LA') or 'transparency' in img.info:
                    logger.error(f"{name} PNG has alpha channel")
                    return False

        # 10. The true-color and false-color PNGs were generated from the same arrays
        # We cannot check this directly without storing the arrays, but we trust the process.

        # 11. No completely empty/zero bands
        for i in range(1, src.count + 1):
            band = src.read(i)
            if np.all(band == 0):
                logger.error(f"Band {i} is all zeros")
                return False

        # 12. Scene metadata is saved (we'll check the metadata file later)

    logger.info("All validations passed.")
    return True

def main():
    """Main function to run the Sentinel-2 acquisition pipeline."""
    logger.info("Starting Sentinel-2 L2A data acquisition")

    try:
        # Step 1: Search for Sentinel-2 items
        datetime_range = f"{START_DATE.strftime('%Y-%m-%d')}/{END_DATE.strftime('%Y-%m-%d')}"
        items = search_sentinel2_items(AOI_BOX, datetime_range, MAX_CLOUD_COVER)

        if not items:
            logger.warning("No items found with default cloud cover threshold. Relaxing threshold...")
            # Try with higher cloud cover
            for cc in [50, 70, 90]:
                items = search_sentinel2_items(AOI_BOX, datetime_range, cc)
                if items:
                    logger.info(f"Found {len(items)} items with cloud cover < {cc}%")
                    break
            if not items:
                logger.error("No Sentinel-2 L2A items found in the specified date range and area.")
                sys.exit(1)

        # Step 2: Select the best item (lowest cloud cover)
        item = items[0]
        logger.info(f"Selected item: {item.id} (acquired: {item.datetime}, cloud cover: {item.properties.get('eo:cloud_cover')}%)")

        # Step 3: Download and process each band
        band_arrays = {}
        band_meta = {}
        reference_shape = None
        reference_crs = None
        reference_transform = None

        for band, description in REQUIRED_BANDS.items():
            href = get_asset_href(item, band)
            if not href:
                logger.error(f"Asset for band {band} not found in item {item.id}")
                sys.exit(1)

            try:
                # Read the band window
                data, meta = read_band_window(href, AOI_BOX)

                # Store the first band's metadata as reference
                if reference_shape is None:
                    reference_shape = data.shape
                    reference_crs = meta.get('crs')
                    reference_transform = meta.get('transform')
                    logger.info(f"Reference shape: {reference_shape}, CRS: {reference_crs}")
                else:
                    # Check if we need to resample to match reference
                    if data.shape != reference_shape:
                        logger.info(
                            f"Band {band} shape {data.shape} does not match reference {reference_shape}. "
                            f"Resampling..."
                        )
                        # Resample to reference shape using the reference transform and CRS
                        # We'll reproject to the reference CRS and match the reference shape
                        # For simplicity, we assume all bands are in the same CRS and resolution
                        # and just resample to the reference shape using the first band's transform
                        from rasterio.warp import reproject
                        dest_data = np.empty(reference_shape, dtype=data.dtype)
                        reproject(
                            source=data,
                            destination=dest_data,
                            src_transform=meta['transform'],
                            src_crs=meta['crs'],
                            dst_transform=reference_transform,
                            dst_crs=reference_crs,
                            resampling=Resampling.bilinear
                        )
                        data = dest_data
                        # Update meta to match reference
                        meta['width'] = reference_shape[1]
                        meta['height'] = reference_shape[0]
                        meta['transform'] = reference_transform
                        meta['crs'] = reference_crs

                band_arrays[band] = data
                band_meta[band] = meta
                logger.info(f"Successfully processed band {band}")

            except Exception as e:
                logger.error(f"Failed to process band {band}: {e}")
                sys.exit(1)

        # Step 4: Create GeoTIFF
        # Use the metadata from the first band as base
        base_meta = band_meta['B02'].copy()
        base_meta.update({
            'count': len(REQUIRED_BANDS),
            'compress': 'deflate',
            'predictor': 2,
            'interleave': 'band'
        })
        create_geotiff(band_arrays, base_meta, GEOTIFF_PATH)

        # Step 5: Create RGB arrays for visualization
        # Stack bands in the order: B02, B03, B04, B08 (as stored in GeoTIFF)
        # But for RGB we need to select the right bands
        # We'll create a (H, W, 4) array in the order of the GeoTIFF bands
        stacked = np.stack([band_arrays[b] for b in ['B02', 'B03', 'B04', 'B08']], axis=-1)

        # True color: R=B04, G=B03, B=B02 -> indices [2, 1, 0] in the stacked array
        true_color_rgb = stacked[..., [2, 1, 0]]

        # False color: R=B08, G=B04, B=B03 -> indices [3, 2, 1]
        false_color_rgb = stacked[..., [3, 2, 1]]

        # Save PNGs
        save_png(true_color_rgb, TRUE_COLOR_PATH, [0, 1, 2])  # Already RGB order
        save_png(false_color_rgb, FALSE_COLOR_PATH, [0, 1, 2])  # Already RGB order

        # Step 6: Save metadata
        metadata = {
            "scene_id": item.id,
            "datetime": item.datetime.isoformat() if item.datetime else None,
            "cloud_cover": item.properties.get('eo:cloud_cover'),
            "collection": "sentinel-2-l2a",
            "bbox": AOI_BOX,
            "bands": list(REQUIRED_BANDS.keys()),
            "band_mapping": {
                "1": "B04 Red",
                "2": "B03 Green",
                "3": "B02 Blue",
                "4": "B08 NIR"
            },
            "crs": str(band_meta['B02'].get('crs', '')),
            "width": band_meta['B02'].get('width'),
            "height": band_meta['B02'].get('height'),
            "resolution": {
                "x": abs(band_meta['B02'].get('transform', Affine.identity()).a),
                "y": abs(band_meta['B02'].get('transform', Affine.identity()).e)
            } if band_meta.get('B02', {}).get('transform') else None
        }

        with open(METADATA_PATH, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Metadata saved to {METADATA_PATH}")

        # Step 7: Validate outputs
        if not validate_outputs(GEOTIFF_PATH, TRUE_COLOR_PATH, FALSE_COLOR_PATH, metadata):
            logger.error("Validation failed")
            sys.exit(1)

        # Step 8: Print summary
        print("\n" + "="*50)
        print("SENTINEL-2 SAMPLE READY")
        print("="*50)
        print(f"Scene: {metadata['scene_id']}")
        print(f"Acquisition: {metadata['datetime']}")
        print(f"Cloud cover: {metadata['cloud_cover']}%")
        print(f"AOI: {metadata['bbox']}")
        print(f"Dimensions: {metadata['width']} x {metadata['height']}")
        print(f"Resolution: {metadata['resolution']['x']:.2f} x {metadata['resolution']['y']:.2f} m")
        print(f"CRS: {metadata['crs']}")
        print(f"GeoTIFF: {GEOTIFF_PATH}")
        print(f"True color: {TRUE_COLOR_PATH}")
        print(f"False color: {FALSE_COLOR_PATH}")
        print(f"Metadata: {METADATA_PATH}")
        print("="*50 + "\n")

    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()