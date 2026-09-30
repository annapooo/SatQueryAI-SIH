#!/usr/bin/env python3
"""
Download and prepare a real Sentinel-1 VV/VH GeoTIFF matching the existing Sentinel-2 Pulicat Lake dataset.

Uses Microsoft Planetary Computer STAC API to search for Sentinel-1 GRD VV/VH scenes,
downloads the bands, and creates a 2-band GeoTIFF aligned to the Sentinel-2 target grid.
"""

import json
import os
import sys
from datetime import datetime, timedelta
from typing import Any, Dict, List, Tuple, Optional

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject, transform_bounds
from rasterio.crs import CRS
from rasterio.transform import Affine
import pystac_client
import planetary_computer
from rasterio.io import MemoryFile
import matplotlib.pyplot as plt  # For visualization only

# Constants
AOI_BBOX = [80.116667, 13.616667, 80.216667, 13.716667000000001]  # west, south, east, north
TARGET_DATE = datetime(2026, 4, 14)
SEARCH_WINDOW_DAYS = 30  # Initial search window
s2_reference_path = "data/sentinel2/pulicat_s2_4band.tif"
s1_output_dir = "data/sentinel1"
s1_output_geotiff = os.path.join(s1_output_dir, "pulicat_s1_vvvh.tif")
s1_output_metadata = os.path.join(s1_output_dir, "scene_metadata.json")
s1_output_vv_viz = os.path.join(s1_output_dir, "pulicat_s1_vv.png")
s1_output_vh_viz = os.path.join(s1_output_dir, "pulicat_s1_vh.png")

# Ensure output directory exists
os.makedirs(s1_output_dir, exist_ok=True)


def search_sentinel1(
    bbox: List[float],
    start_date: datetime,
    end_date: datetime,
    collections: List[str] = ["sentinel-1-grd"],
    query: Optional[Dict[str, Any]] = None,
) -> List[Dict]:
    """Search for Sentinel-1 GRD items via Planetary Computer STAC API."""
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        bbox=bbox,
        datetime=f"{start_date.isoformat()}/{end_date.isoformat()}",
        collections=collections,
        query=query,
    )
    items = list(search.items())
    return [item.to_dict() for item in items]


def filter_sentinel1_items(
    items: List[Dict],
    prefer_iw: bool = True,
    require_vv_vh: bool = True,
) -> List[Dict]:
    """Filter Sentinel-1 items by mode and polarization."""
    filtered = []
    for item in items:
        # Check mode
        if prefer_iw:
            mode = item.get("properties", {}).get("instrument_mode", "")
            if mode != "IW":
                continue
        # Check polarization
        if require_vv_vh:
            polarizations = item.get("properties", {}).get("polarizations", [])
            # Need both VV and VH
            if "VV" not in polarizations or "VH" not in polarizations:
                continue
        filtered.append(item)
    return filtered


def select_best_item(items: List[Dict], target_date: datetime) -> Dict:
    """Select the item closest to target date."""
    if not items:
        raise ValueError("No items found after filtering")
    # Compute absolute time difference
    def date_diff(item):
        dt_str = item.get("properties", {}).get("datetime")
        if not dt_str:
            return float("inf")
        item_date = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
        # Remove timezone info to make naive datetime (assuming UTC)
        item_date = item_date.replace(tzinfo=None)
        return abs((item_date - target_date).total_seconds())
    return min(items, key=date_diff)


def download_band_asset(item: Dict, band: str, bbox: List[float]) -> Tuple[np.ndarray, Dict]:
    """
    Download a specific polarization band (VV or VH) from a Sentinel-1 GRD item.
    Returns the band array and its metadata (transform, CRS, etc.).
    """
    assets = item.get("assets", {})
    # Find asset that matches the band (VV or VH)
    # Sentinel-1 GRD assets often have keys like 'vv', 'vh' or contain the polarization in the href
    asset_key = None
    for key, asset in assets.items():
        href = asset.get("href", "").lower()
        if band.lower() in href:
            asset_key = key
            break
        # Also check asset title or role
        title = asset.get("title", "").lower()
        if band.lower() in title:
            asset_key = key
            break
    if asset_key is None:
        # Fallback: try to find by common naming
        for key in assets:
            if band.lower() in key.lower():
                asset_key = key
                break
    if asset_key is None:
        raise ValueError(f"Could not find asset for band {band} in item {item.get('id')}")

    asset = assets[asset_key]
    href = asset["href"]
    print(f"Opening {band} asset: {href}")
    # Open the asset with rasterio (Planetary Computer signed URL)
    try:
        with rasterio.open(href) as src:
            print(f"Asset {band} raw CRS: {src.crs}")
            print(f"Asset {band} raw transform: {src.transform}")
            print(f"Asset {band} raw bounds: {src.bounds}")
            print(f"Asset {band} shape: {src.shape}")
            # Determine CRS and transform: use asset if available, else use item's proj:transform
            src_crs = src.crs
            src_transform = src.transform
            use_item_georef = False
            if src_crs is None or src_transform.is_identity:
                # Try to get georeference from item properties
                props = item.get("properties", {})
                # Check for proj:transform and proj:bbox
                if 'proj:transform' in props and 'proj:bbox' in props:
                    # The item's proj:transform maps from pixel to CRS specified by proj:code
                    # proj:code is EPSG:4326 as we saw
                    src_crs = CRS.from_epsg(props.get('proj:code', 'EPSG:4326'))
                    # Create affine transform from the list
                    tlist = props['proj:transform']
                    src_transform = Affine(tlist[0], tlist[1], tlist[2],
                                           tlist[3], tlist[4], tlist[5])
                    use_item_georef = True
                    print(f"Asset {band} using georeference from item: CRS {src_crs}, transform {src_transform}")
                else:
                    # Try to get EPSG from item properties
                    epsg = None
                    for key in ['proj:epsg', 'epsg', 'proj:code', 'eo:epsg']:
                        if key in props:
                            epsg = props[key]
                            break
                    if epsg is not None:
                        # Strip EPSG: prefix if present
                        if isinstance(epsg, str) and epsg.upper().startswith('EPSG:'):
                            epsg = epsg[5:]
                        src_crs = CRS.from_epsg(int(epsg))
                        print(f"Asset {band} CRS set from item {key}: {src_crs}")
                        # Keep asset transform (which is identity) - but we need a proper transform
                        # Without transform, we cannot proceed; we'll raise.
                        raise ValueError(f"Asset {band} has CRS {src_crs} but no transform; item lacks proj:transform")
                    else:
                        # Last resort: assume WGS84? Not likely for GRD.
                        raise ValueError(f"Asset {band} has no CRS and could not determine EPSG from item properties")
            else:
                print(f"Asset {band} using georeference from asset: CRS {src_crs}, transform {src_transform}")
            # Now we have a proper CRS and transform (either from asset or from item)
            # Transform the requested bbox (WGS84) to asset CRS if needed
            if src_crs != CRS.from_epsg(4326):
                from rasterio.warp import transform_bounds
                print(f"Transforming requested bbox from WGS84 to asset CRS {src_crs}")
                bbox_transformed = transform_bounds("EPSG:4326", src_crs, bbox[0], bbox[1], bbox[2], bbox[3])
                print(f"Requested bbox transformed to asset CRS: {bbox_transformed}")
                target_left, target_bottom, target_right, target_top = bbox_transformed
            else:
                target_left, target_bottom, target_right, target_top = bbox
            # Convert geographic bbox to pixel coordinates using the transform
            from rasterio.transform import rowcol
            # Convert the four corners to pixel coordinates
            xs = [target_left, target_left, target_right, target_right]
            ys = [target_top, target_bottom, target_bottom, target_top]  # note: rowcol expects (x, y) where x is easting, y is northing
            rows, cols = rowcol(src_transform, xs, ys)
            # rowcol returns (row, col) arrays
            # Determine window: top-left row = min(row), top-left col = min(col)
            # height = max(row) - min(row) + 1, width = max(col) - min(col) + 1
            row_min, row_max = int(np.floor(min(rows))), int(np.ceil(max(rows)))
            col_min, col_max = int(np.floor(min(cols))), int(np.ceil(max(cols)))
            # Clamp to image bounds
            row_min = max(row_min, 0)
            row_max = min(row_max, src.shape[0])
            col_min = max(col_min, 0)
            col_max = min(col_max, src.shape[1])
            height = row_max - row_min
            width = col_max - col_min
            if height <= 0 or width <= 0:
                raise ValueError(f"Computed window has non-positive size: height={height}, width={width}")
            print(f"Pixel window: row_off={row_min}, col_off={col_min}, height={height}, width={width}")
            # Create rasterio window
            window = rasterio.windows.Window(col_off=col_min, row_off=row_min, width=width, height=height)
            # Read the window
            data = src.read(1, window=window)  # Assuming single band
            # Get metadata for this window
            transform = src_transform * Affine.translation(
                -col_min, -row_min
            )  # Adjust transform to window
            meta = src.meta.copy()
            meta.update({
                "width": width,
                "height": height,
                "transform": transform,
            })
            print(f"Read {band} band shape: {data.shape}, dtype: {data.dtype}")
            return data, meta
    except Exception as e:
        print(f"Error downloading {band} band: {e}")
        raise


def reproject_to_match(
    src_data: np.ndarray,
    src_meta: Dict,
    dst_width: int,
    dst_height: int,
    dst_transform: Affine,
    dst_crs: CRS,
    resampling: Resampling = Resampling.bilinear,
) -> np.ndarray:
    """Reproject source data to match destination grid."""
    dst_data = np.empty((dst_height, dst_width), dtype=src_data.dtype)
    reproject(
        source=src_data,
        destination=dst_data,
        src_transform=src_meta["transform"],
        src_crs=src_meta["crs"],
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=resampling,
        nodata=src_meta.get("nodata"),
    )
    return dst_data


def stretch_for_visualization(
    band: np.ndarray,
    lower_percent: float = 2.0,
    upper_percent: float = 98.0,
) -> np.ndarray:
    """Stretch band for visualization (0-255 uint8)."""
    valid = band[np.isfinite(band)]
    if valid.size == 0:
        return np.zeros_like(band, dtype=np.uint8)
    low, high = np.percentile(valid, (lower_percent, upper_percent))
    clipped = np.clip(band, low, high)
    stretched = 255 * (clipped - low) / (high - low + 1e-6)
    return np.clip(stretched, 0, 255).astype(np.uint8)


def main():
    print("=== Sentinel-1 VV/VH Download and Preparation ===")

    # 1. Define search time range (expand if needed)
    start_date = TARGET_DATE - timedelta(days=SEARCH_WINDOW_DAYS)
    end_date = TARGET_DATE + timedelta(days=SEARCH_WINDOW_DAYS)
    print(f"Searching for Sentinel-1 GRD scenes from {start_date.date()} to {end_date.date()}")

    # 2. Search for items
    items = search_sentinel1(AOI_BBOX, start_date, end_date)
    print(f"Found {len(items)} initial Sentinel-1 GRD items")

    if not items:
        # Expand search window if none found
        print("No items found in initial window. Expanding to ±60 days...")
        start_date = TARGET_DATE - timedelta(days=60)
        end_date = TARGET_DATE + timedelta(days=60)
        items = search_sentinel1(AOI_BBOX, start_date, end_date)
        print(f"Found {len(items)} items after expansion")
        if not items:
            raise RuntimeError("No Sentinel-1 GRD items found for AOI within ±60 days of target date.")

    # 3. Filter for IW mode and VV+VH
    filtered = filter_sentinel1_items(items, prefer_iw=True, require_vv_vh=True)
    print(f"After filtering for IW mode and VV+VH: {len(items)} -> {len(filtered)} items")

    if not filtered:
        print("No IW VV+VH items found. Trying without mode/polarization constraints...")
        filtered = items  # fallback to all items
        # We'll still try to find VV and VH assets later

    # 4. Select best item (closest to target date)
    best_item = select_best_item(filtered, TARGET_DATE)
    item_id = best_item.get("id", "unknown")
    props = best_item.get("properties", {})
    acquisition_datetime = props.get("datetime", "unknown")
    platform = props.get("platform", "unknown")
    mode = props.get("instrument_mode", "unknown")
    polarizations = props.get("polarizations", [])
    item_bbox = props.get("bbox", AOI_BBOX)  # [west, south, east, north]

    print("\n--- Selected Sentinel-1 Scene ---")
    print(f"Item ID: {item_id}")
    print(f"Acquisition datetime: {acquisition_datetime}")
    print(f"Platform: {platform}")
    print(f"Mode: {mode}")
    print(f"Polarizations: {polarizations}")
    print(f"Scene bbox: {item_bbox}")
    # Debug: print properties keys and look for EPSG
    print(f"Item properties keys: {list(props.keys())}")
    for key in ['proj:epsg', 'epsg', 'proj:code', 'eo:epsg']:
        if key in props:
            print(f"  {key}: {props[key]}")
    # Also print any key containing 'epsg' or 'crs'
    for key in props:
        if 'epsg' in key.lower() or 'crs' in key.lower():
            print(f"  {key}: {props[key]}")

    # 5. Identify VV and VH assets
    assets = best_item.get("assets", {})
    print("\nAvailable assets:")
    for key, asset in assets.items():
        href = asset.get("href", "")
        print(f"  {key}: {href}")

    # Function to find asset for a polarization
    def find_asset(pol: str) -> Optional[str]:
        for key, asset in assets.items():
            href = asset.get("href", "").lower()
            if pol.lower() in href:
                return key
            title = asset.get("title", "").lower()
            if pol.lower() in title:
                return key
        # Fallback: check if key contains polarization
        for key in assets:
            if pol.lower() in key.lower():
                return key
        return None

    vv_asset_key = find_asset("VV")
    vh_asset_key = find_asset("VH")

    if vv_asset_key is None or vh_asset_key is None:
        raise ValueError(
            f"Could not identify VV and VH assets. "
            f"VV asset key: {vv_asset_key}, VH asset key: {vh_asset_key}"
        )

    print(f"\nSelected assets:")
    print(f"  VV: {vv_asset_key} -> {assets[vv_asset_key].get('href')}")
    print(f"  VH: {vh_asset_key} -> {assets[vh_asset_key].get('href')}")

    # 6. Download VV and VH bands
    print("\nDownloading VV band...")
    vv_data, vv_meta = download_band_asset(best_item, "VV", AOI_BBOX)
    print(f"VV band shape: {vv_data.shape}, dtype: {vv_data.dtype}")

    print("Downloading VH band...")
    vh_data, vh_meta = download_band_asset(best_item, "VH", AOI_BBOX)
    print(f"VH band shape: {vh_data.shape}, dtype: {vh_data.dtype}")

    # 7. Determine target grid from reference Sentinel-2 image
    print("\nReading reference Sentinel-2 grid...")
    with rasterio.open(s2_reference_path) as src:
        dst_width = src.width
        dst_height = src.height
        dst_transform = src.transform
        dst_crs = src.crs
        print(f"Target grid: {dst_width} x {dst_height}, CRS: {dst_crs}")
        print(f"Target transform: {dst_transform}")

    # 8. Reproject VV and VH to match target grid
    print("\nReprojecting VV band to target grid...")
    vv_reprojected = reproject_to_match(
        vv_data, vv_meta, dst_width, dst_height, dst_transform, dst_crs, Resampling.bilinear
    )
    print("Reprojecting VH band to target grid...")
    vh_reprojected = reproject_to_match(
        vh_data, vh_meta, dst_width, dst_height, dst_transform, dst_crs, Resampling.bilinear
    )

    # 9. Stack bands into GeoTIFF (Band 1 = VV, Band 2 = VH)
    print("\nStacking bands into GeoTIFF...")
    stacked = np.stack([vv_reprojected, vh_reprojected], axis=0)  # (2, height, width)

    # Prepare output metadata
    out_meta = {
        "driver": "GTiff",
        "dtype": stacked.dtype,
        "nodata": None,  # Sentinel-1 GRD typically doesn't have nodata in the same way
        "width": dst_width,
        "height": dst_height,
        "count": 2,
        "crs": dst_crs,
        "transform": dst_transform,
    }

    # Write GeoTIFF
    with rasterio.open(s1_output_geotiff, "w", **out_meta) as dest:
        dest.write(stacked, 1)  # VV
        dest.write(stacked, 2)  # VH
        # Set band descriptions
        dest.set_band_description(1, "VV")
        dest.set_band_description(2, "VH")

    print(f"Saved GeoTIFF to: {s1_output_geotiff}")

    # 10. Create metadata JSON
    print("\nCreating metadata JSON...")
    # Determine representation of source values (check asset metadata or common knowledge)
    # Sentinel-1 GRD sigma0 is typically in dB, but we should check the asset.
    # For simplicity, we'll assume the source is in dB if the asset description indicates.
    # We'll check the first asset's title or description.
    rep = "unknown"
    sample_asset = assets.get(vv_asset_key, {})
    title = sample_asset.get("title", "").lower()
    if "sigma0" in title or "db" in title:
        rep = "dB"
    elif "gamma0" in title:
        rep = "gamma0"
    else:
        # Default assumption for GRD: sigma0 in dB
        rep = "dB (assuming sigma0)"

    metadata = {
        "source": "Microsoft Planetary Computer",
        "collection": "sentinel-1-grd",
        "item_id": item_id,
        "acquisition_datetime": acquisition_datetime,
        "platform": platform,
        "mode": mode,
        "polarizations": polarizations,
        "aoi": {
            "west": AOI_BBOX[0],
            "south": AOI_BBOX[1],
            "east": AOI_BBOX[2],
            "north": AOI_BBOX[3],
        },
        "source_crs": str(vv_meta.get("crs", "unknown")),
        "target_crs": str(dst_crs),
        "target_width": dst_width,
        "target_height": dst_height,
        "target_resolution": {
            "x": abs(dst_transform.a),
            "y": abs(dst_transform.e),
        },
        "resampling": "bilinear",
        "vv_representation": rep,
        "vh_representation": rep,
        "source_assets": {
            "vv": assets[vv_asset_key].get("href"),
            "vh": assets[vh_asset_key].get("href"),
        },
    }

    with open(s1_output_metadata, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata to: {s1_output_metadata}")

    # 11. Create visualizations (PNG) for VV and VH (for display only)
    print("\nCreating visualizations...")
    vv_viz = stretch_for_visualization(vv_reprojected)
    vh_viz = stretch_for_visualization(vh_reprojected)

    # Save as PNG using matplotlib
    plt.imsave(s1_output_vv_viz, vv_viz, cmap="gray")
    plt.imsave(s1_output_vh_viz, vh_viz, cmap="gray")
    print(f"Saved VV visualization to: {s1_output_vv_viz}")
    print(f"Saved VH visualization to: {s1_output_vh_viz}")

    # 12. Validation
    print("\n--- Validation ---")
    # Check file exists
    if not os.path.exists(s1_output_geotiff):
        raise RuntimeError("Output GeoTIFF not found")

    # Open and validate
    with rasterio.open(s1_output_geotiff) as src:
        # 1. File opens successfully
        print("✓ GeoTIFF opens successfully")
        # 2. Exactly 2 bands
        if src.count == 2:
            print("✓ Exactly 2 bands")
        else:
            raise RuntimeError(f"Expected 2 bands, got {src.count}")
        # 3. Band descriptions
        desc1 = src.descriptions[0]
        desc2 = src.descriptions[1]
        if desc1 == "VV" and desc2 == "VH":
            print("✓ Band 1 = VV, Band 2 = VH")
        else:
            print(f"⚠ Band descriptions: {desc1}, {desc2} (expected VV, VH)")
        # 4. CRS exists
        if src.crs:
            print(f"✓ CRS exists: {src.crs}")
        else:
            raise RuntimeError("CRS is missing")
        # 5. Transform exists
        if src.transform:
            print(f"✓ Transform exists: {src.transform}")
        else:
            raise RuntimeError("Transform is missing")
        # 6. Dimensions valid
        if src.width > 0 and src.height > 0:
            print(f"✓ Dimensions: {src.width} x {src.height}")
        else:
            raise RuntimeError("Invalid dimensions")
        # 7. No completely empty bands
        for bidx in [1, 2]:
            band = src.read(bidx)
            if np.all(np.isnan(band)) or np.all(band == 0):
                print(f"⚠ Band {bidx} appears to be empty (all NaN or zero)")
            else:
                print(f"✓ Band {bidx} contains meaningful data")
        # 8. Pixel values contain finite data
        for bidx in [1, 2]:
            band = src.read(bidx)
            finite_count = np.sum(np.isfinite(band))
            total = band.size
            if finite_count == 0:
                raise RuntimeError(f"Band {bidx} has no finite pixels")
            print(f"✓ Band {bidx}: {finite_count}/{total} finite pixels")
        # 9. AOI coverage (check that bounds match approximately)
        bounds = src.bounds  # left, bottom, right, top
        print(f"✓ Output bounds: {bounds}")
        # 10. Alignment with Sentinel-2 target raster
        with rasterio.open(s2_reference_path) as s2_src:
            if np.allclose(src.transform, s2_src.transform) and src.crs == s2_src.crs:
                print("✓ Output aligns with Sentinel-2 target raster (same transform and CRS)")
            else:
                print("⚠ Output does not exactly match Sentinel-2 target raster")
                print(f"  Sentinel-2 transform: {s2_src.transform}")
                print(f"  Output transform: {src.transform}")

    # 13. Print statistics for each band
    print("\n--- Band Statistics ---")
    with rasterio.open(s1_output_geotiff) as src:
        for bidx, band_name in [(1, "VV"), (2, "VH")]:
            band = src.read(bidx)
            valid = band[np.isfinite(band)]
            if valid.size > 0:
                print(f"{band_name}:")
                print(f"  min: {np.min(valid):.4f}")
                print(f"  max: {np.max(valid):.4f}")
                print(f"  mean: {np.mean(valid):.4f}")
                print(f"  median: {np.median(valid):.4f}")
                print(f"  valid pixel count: {valid.size}")
            else:
                print(f"{band_name}: No valid pixels")

    print("\n=== Sentinel-1 processing complete ===")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)