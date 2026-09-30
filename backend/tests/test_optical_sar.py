import pytest
import numpy as np
from PIL import Image
from pathlib import Path

from app.agent.controller import Controller
from app.agent.router import QueryRouter
from app.agent.context import AnalysisContext
from app.tools.optical_sar.features import (
    extract_optical_features,
    extract_sar_features,
)
from app.tools.optical_sar.fusion import (
    align_optical_sar_rasters,
    classify_regions_heuristic,
    fuse_features,
    generate_fused_overlay,
)
from app.tools.optical_sar.mock_model import (
    BaselineHeuristicOpticalSARModel,
    OpticalSARModelAdapter,
)
from app.tools.optical_sar.tool import OpticalSARTool


@pytest.fixture
def optical_sar_sample_files(tmp_path):
    """Generate sample optical RGB and SAR rasters for testing."""
    opt_path = str(tmp_path / "sample_optical_rgb.png")
    sar_path = str(tmp_path / "sample_sar_vv.png")

    # Optical RGB (64x64x3)
    opt_data = np.zeros((64, 64, 3), dtype=np.uint8)
    opt_data[:32, :32, 1] = 200  # Green top-left (vegetation)
    opt_data[32:, 32:, 0] = 180  # Red bottom-right (built-up)
    opt_data[:32, 32:, 2] = 220  # Blue top-right (water)
    Image.fromarray(opt_data).save(opt_path)

    # SAR intensity / VV (64x64)
    sar_data = np.zeros((64, 64), dtype=np.uint8)
    sar_data[:32, 32:] = 10   # Very low backscatter top-right (specular water)
    sar_data[32:, 32:] = 240  # Very high backscatter bottom-right (double-bounce built-up)
    sar_data[:32, :32] = 100  # Moderate backscatter top-left (volume vegetation)
    Image.fromarray(sar_data).save(sar_path)

    return opt_path, sar_path


def test_optical_feature_extraction_multiband():
    # 5-band multispectral array: Red, Green, Blue, NIR, SWIR (5, 32, 32)
    arr_5b = np.ones((5, 32, 32), dtype=np.float32) * 0.2
    arr_5b[3] = 0.8  # NIR
    arr_5b[0] = 0.1  # Red
    arr_5b[1] = 0.5  # Green
    arr_5b[4] = 0.3  # SWIR

    features = extract_optical_features(arr_5b)
    assert features["channel_count"] == 5
    assert "indices" in features

    # NDVI should be calculated
    ndvi = features["indices"]["NDVI"]
    assert ndvi["status"] == "calculated"
    assert ndvi["statistics"]["mean"] > 0.5

    # NDWI should be calculated
    ndwi = features["indices"]["NDWI"]
    assert ndwi["status"] == "calculated"

    # NDBI should be calculated
    ndbi = features["indices"]["NDBI"]
    assert ndbi["status"] == "calculated"


def test_optical_feature_extraction_missing_bands():
    # 3-band standard RGB array: Red, Green, Blue without NIR
    arr_rgb = np.ones((3, 32, 32), dtype=np.float32) * 120.0

    features = extract_optical_features(arr_rgb)
    assert features["channel_count"] == 3

    # NDVI must be unavailable
    ndvi = features["indices"]["NDVI"]
    assert ndvi["status"] == "unavailable"
    assert "rendered" in ndvi["reason"] or "not present" in ndvi["reason"]

    # NDWI must be unavailable
    ndwi = features["indices"]["NDWI"]
    assert ndwi["status"] == "unavailable"

    # NDBI must be unavailable
    ndbi = features["indices"]["NDBI"]
    assert ndbi["status"] == "unavailable"


def test_optical_feature_extraction_rgb_png(tmp_path):
    # RGB PNG -> 3 channels, no NIR
    from app.preprocessing.loader import ImageLoader
    img_path = str(tmp_path / "test_rgb.png")
    Image.new("RGB", (32, 32), color=(100, 150, 200)).save(img_path)
    
    arr, meta = ImageLoader.load(img_path)
    assert arr.shape == (32, 32, 3)
    assert meta["alpha_removed"] is False
    
    features = extract_optical_features(arr, is_multispectral=meta.get("is_multispectral", False))
    assert features["channel_count"] == 3
    assert features["indices"]["NDVI"]["status"] == "unavailable"
    assert features["indices"]["NDWI"]["status"] == "unavailable"
    assert features["indices"]["NDBI"]["status"] == "unavailable"


def test_optical_feature_extraction_rgba_png_alpha_removal(tmp_path):
    # RGBA PNG -> alpha removed, 3 channels, no NIR
    from app.preprocessing.loader import ImageLoader
    img_path = str(tmp_path / "test_rgba.png")
    Image.new("RGBA", (32, 32), color=(100, 150, 200, 255)).save(img_path)
    
    arr, meta = ImageLoader.load(img_path)
    assert arr.shape == (32, 32, 3)
    assert meta["alpha_removed"] is True
    
    features = extract_optical_features(arr, is_multispectral=meta.get("is_multispectral", False))
    assert features["channel_count"] == 3
    assert features["indices"]["NDVI"]["status"] == "unavailable"
    assert features["indices"]["NDWI"]["status"] == "unavailable"
    assert features["indices"]["NDBI"]["status"] == "unavailable"


def test_sentinel2_false_color_png_product(tmp_path):
    # A. Sentinel-2 false-color PNG -> rendered false-color, no calibrated NDVI, vegetation visual evidence available
    from app.preprocessing.loader import ImageLoader
    img_path = str(tmp_path / "sample_Sentinel-2_L2A_False_color.png")
    # Red-dominant image representing vegetation in false-color NIR->Red
    fc_data = np.zeros((32, 32, 4), dtype=np.uint8)
    fc_data[..., 0] = 220  # Strong Red channel (rendered NIR)
    fc_data[..., 1] = 60   # Green
    fc_data[..., 2] = 50   # Blue
    fc_data[..., 3] = 255  # Alpha
    Image.fromarray(fc_data).save(img_path)

    arr, meta = ImageLoader.load(img_path)
    assert arr.shape == (32, 32, 3)
    assert meta["alpha_removed"] is True
    assert meta["representation"] == "sentinel2_false_color_render"
    assert meta["calibrated_spectral"] is False

    features = extract_optical_features(
        arr,
        representation=meta["representation"],
        filename=Path(img_path).name,
    )
    assert features["channel_count"] == 3
    assert features["representation"] == "sentinel2_false_color_render"
    assert features["calibrated_spectral"] is False
    assert features["nir_available"] is False
    assert features["swir_available"] is False
    assert features["indices"]["NDVI"]["status"] == "unavailable"
    assert features["indices"]["NDWI"]["status"] == "unavailable"
    assert features["indices"]["NDBI"]["status"] == "unavailable"
    assert features["false_color_vegetation_evidence"]["status"] == "calculated"
    assert features["false_color_vegetation_evidence"]["statistics"]["mean"] > 0.4


def test_sentinel1_rendered_png_product(tmp_path):
    # B. Sentinel-1 rendered PNG -> rendered SAR, no calibrated dB claim, relative SAR intensity available
    from app.preprocessing.loader import ImageLoader
    img_path = str(tmp_path / "sample_Sentinel-1_IW_VV_VH_VV_-_decibel_gamma0.png")
    sar_data = np.full((32, 32, 4), 82, dtype=np.uint8)
    sar_data[..., 3] = 255
    Image.fromarray(sar_data).save(img_path)

    arr, meta = ImageLoader.load(img_path)
    assert meta["representation"] == "sentinel1_rendered_gamma0"
    assert meta["calibrated_backscatter"] is False

    features = extract_sar_features(
        arr,
        representation=meta["representation"],
        filename=Path(img_path).name,
    )
    assert features["representation"] == "sentinel1_rendered_gamma0"
    assert features["calibrated_backscatter"] is False
    assert "relative_intensity_statistics" in features
    assert features["polarizations"]["VV"]["status"] == "calculated"
    assert features["polarizations"]["VV"]["linear_statistics"]["mean"] == 82.0


def test_optical_feature_extraction_4band_multispectral():
    # C. Genuine 4-band multispectral input -> spectral indices remain available
    arr_4b = np.ones((4, 32, 32), dtype=np.float32) * 50.0
    arr_4b[3] = 200.0  # NIR
    arr_4b[0] = 50.0   # Red
    arr_4b[1] = 60.0   # Green

    features = extract_optical_features(arr_4b, is_multispectral=True)
    assert features["channel_count"] == 4
    assert features["calibrated_spectral"] is True
    assert features["nir_available"] is True
    assert features["indices"]["NDVI"]["status"] == "calculated"
    assert features["indices"]["NDWI"]["status"] == "calculated"
    assert features["indices"]["NDBI"]["status"] == "unavailable"


def test_sar_feature_extraction_single_and_dual_pol():
    # 1. Single channel SAR (VV)
    arr_single = np.ones((1, 32, 32), dtype=np.float32) * 50.0
    sar_single = extract_sar_features(arr_single)
    assert sar_single["polarizations"]["VV"]["status"] == "calculated"
    assert sar_single["polarizations"]["VH"]["status"] == "unavailable"
    assert sar_single["polarizations"]["VV_VH_ratio"]["status"] == "unavailable"

    # 2. Dual channel SAR (VV, VH)
    arr_dual = np.ones((2, 32, 32), dtype=np.float32)
    arr_dual[0] = 100.0  # VV
    arr_dual[1] = 25.0   # VH
    sar_dual = extract_sar_features(arr_dual)
    assert sar_dual["polarizations"]["VV"]["status"] == "calculated"
    assert sar_dual["polarizations"]["VH"]["status"] == "calculated"
    assert sar_dual["polarizations"]["VV_VH_ratio"]["status"] == "calculated"
    assert sar_dual["polarizations"]["VV_VH_ratio"]["statistics"]["mean"] == 4.0


def test_spatial_alignment_and_overlay_generation(tmp_path):
    opt_arr = np.zeros((3, 60, 60), dtype=np.float32)
    sar_arr = np.zeros((1, 40, 40), dtype=np.float32)  # Different resolution

    opt_aligned, sar_aligned = align_optical_sar_rasters(opt_arr, sar_arr)
    assert opt_aligned.shape[1:] == sar_aligned.shape[1:] == (60, 60)

    class_map = np.zeros((60, 60), dtype=np.uint8)
    class_map[:30, :30] = 1  # Water
    class_map[30:, 30:] = 3  # Built-up

    overlay_out = str(tmp_path / "test_overlay.png")
    saved_path = generate_fused_overlay(opt_aligned, sar_aligned, class_map, overlay_out)
    assert Path(saved_path).exists()


def test_classify_regions_heuristic_ndbi_handling():
    # 1. 4-band optical (RGB + NIR, no SWIR)
    opt_4b = np.ones((4, 32, 32), dtype=np.float32) * 50.0
    opt_4b[3] = 200.0  # NIR
    sar_arr = np.ones((1, 32, 32), dtype=np.float32) * 20.0
    sar_arr[0, 16:, 16:] = 220.0  # High SAR backscatter

    opt_feat_4b = extract_optical_features(opt_4b, is_multispectral=True)
    sar_feat = extract_sar_features(sar_arr)

    res_4b = classify_regions_heuristic(opt_4b, sar_arr, opt_feat_4b, sar_feat)
    assert res_4b["ndbi_available"] is False
    assert opt_feat_4b["indices"]["NDBI"]["status"] == "unavailable"

    # 2. 5-band optical (RGB + NIR + SWIR)
    opt_5b = np.ones((5, 32, 32), dtype=np.float32) * 50.0
    opt_5b[3] = 100.0  # NIR
    opt_5b[4] = 150.0  # SWIR
    opt_feat_5b = extract_optical_features(opt_5b)

    res_5b = classify_regions_heuristic(opt_5b, sar_arr, opt_feat_5b, sar_feat)
    assert res_5b["ndbi_available"] is True
    assert opt_feat_5b["indices"]["NDBI"]["status"] == "calculated"



@pytest.mark.asyncio
async def test_optical_sar_tool_end_to_end(optical_sar_sample_files, tmp_path):
    opt_path, sar_path = optical_sar_sample_files
    tool = OpticalSARTool()

    ctx = AnalysisContext.create(
        query="Use the optical and SAR images together to identify built-up and water-covered regions.",
        image_paths=[opt_path, sar_path],
        output_dir=str(tmp_path),
    )

    result = await tool.run(ctx)
    assert result.status == "success"
    assert result.confidence > 0.70
    assert "water" in result.answer.lower() or "built-up" in result.answer.lower()
    assert "structured_output" in result.model_dump()

    struct = result.structured_output
    assert "measured_features" in struct
    assert "heuristic_inference" in struct
    assert "regions" in struct
    assert len(result.evidence.get("visual_artifacts", [])) >= 2


@pytest.mark.asyncio
async def test_agent_controller_optical_sar_routing(optical_sar_sample_files):
    opt_path, sar_path = optical_sar_sample_files
    controller = Controller()

    query = "Use the optical and SAR images together to identify built-up and water-covered regions."
    result = await controller.run(query=query, image_paths=[opt_path, sar_path])

    assert result["task"] == "optical_sar"
    assert result["routed_tool"] == "optical_sar_tool"
    assert result["confidence"] >= 0.80
    assert "answer" in result
    assert "execution_trace" in result

    steps = result["execution_trace"]["steps"]
    step_components = [s["component"] for s in steps]
    assert "query_router" in step_components
    assert "tool_execution" in step_components


@pytest.mark.asyncio
async def test_api_integration_optical_sar(async_client, optical_sar_sample_files):
    opt_path, sar_path = optical_sar_sample_files
    payload = {
        "query": "Perform optical and SAR radar cross-modal fusion to detect water bodies and infrastructure.",
        "image_paths": [opt_path, sar_path]
    }
    response = await async_client.post("/api/v1/analyze", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["task"] == "optical_sar"
    assert data["routed_tool"] == "optical_sar_tool"
    assert "confidence" in data
    assert "evidence" in data
    assert "execution_trace" in data
