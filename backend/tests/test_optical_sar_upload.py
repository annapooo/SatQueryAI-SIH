import io
import pytest
import numpy as np
from PIL import Image
from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app
from app.agent.controller import Controller
from app.core.config import settings

client = TestClient(app)


def create_png_bytes(color: str = "green", mode: str = "RGB", size=(64, 64)) -> bytes:
    """Helper to generate in-memory PNG bytes."""
    buf = io.BytesIO()
    if mode == "L":
        img = Image.new("L", size, color=128)
    else:
        img = Image.new("RGB", size, color=color)
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def sample_optical_sar_files():
    optical_bytes = create_png_bytes(color="green", mode="RGB")
    sar_bytes = create_png_bytes(mode="L")
    return optical_bytes, sar_bytes


def test_optical_sar_paired_upload_success(sample_optical_sar_files):
    """Test successful paired Optical + SAR image upload and analytical execution."""
    optical_bytes, sar_bytes = sample_optical_sar_files

    response = client.post(
        f"{settings.API_V1_STR}/analyze/upload",
        data={"query": "Analyze this area and identify vegetation, water and built-up regions."},
        files=[
            ("files", ("sentinel2_optical.png", optical_bytes, "image/png")),
            ("files", ("sentinel1_sar.png", sar_bytes, "image/png")),
        ],
    )

    assert response.status_code == 200
    data = response.json()

    assert data["task"] == "optical_sar"
    assert data["routed_tool"] == "optical_sar_tool"
    assert "answer" in data and len(data["answer"]) > 10
    assert 0.0 <= data["confidence"] <= 1.0
    assert "execution_trace" in data

    # Structured features verification
    so = data["structured_output"]
    assert "measured_features" in so
    assert "optical" in so["measured_features"]
    assert "sar" in so["measured_features"]
    assert "heuristic_inference" in so
    assert "region_statistics" in so["heuristic_inference"]

    reg_stats = so["heuristic_inference"]["region_statistics"]
    assert "likely_water_percentage" in reg_stats
    assert "likely_vegetation_percentage" in reg_stats
    assert "likely_built_up_percentage" in reg_stats
    assert "uncertain_percentage" in reg_stats

    # Spatial sector quadrants
    assert "regions" in so
    assert len(so["regions"]) >= 4

    # Visual artifact verification
    assert "overlay_url" in so or "overlay_path" in so
    overlay_path = so.get("overlay_path")
    if overlay_path:
        assert Path(overlay_path).exists()
        # Verify static file serving
        filename = Path(overlay_path).name
        get_res = client.get(f"/outputs/{filename}")
        assert get_res.status_code == 200
        assert get_res.headers["content-type"].startswith("image/")


def test_optical_upload_rgb_missing_nir_graceful_handling(sample_optical_sar_files):
    """Test that 3-band RGB optical input marks NDVI as unavailable without failing."""
    optical_bytes, sar_bytes = sample_optical_sar_files

    response = client.post(
        f"{settings.API_V1_STR}/analyze/upload",
        data={"query": "Cross-modal Optical SAR spectral feature analysis"},
        files=[
            ("files", ("optical_rgb.png", optical_bytes, "image/png")),
            ("files", ("sar_single_channel.png", sar_bytes, "image/png")),
        ],
    )

    assert response.status_code == 200
    data = response.json()
    opt_indices = data["structured_output"]["measured_features"]["optical"]["indices"]

    # NDVI should report unavailable because NIR is not in standard 3-band RGB
    assert opt_indices["NDVI"]["status"] == "unavailable"
    assert "rendered" in opt_indices["NDVI"]["reason"] or "required bands" in opt_indices["NDVI"]["reason"]
    assert opt_indices["NDWI"]["status"] == "unavailable"


def test_sar_upload_single_band_missing_vh_graceful_handling(sample_optical_sar_files):
    """Test that single-band SAR reports VH polarization unavailable without failing."""
    optical_bytes, sar_bytes = sample_optical_sar_files

    response = client.post(
        f"{settings.API_V1_STR}/analyze/upload",
        data={"query": "Analyze radar backscatter and optical features"},
        files=[
            ("files", ("optical.png", optical_bytes, "image/png")),
            ("files", ("sar_vv_only.png", sar_bytes, "image/png")),
        ],
    )

    assert response.status_code == 200
    data = response.json()
    sar_pols = data["structured_output"]["measured_features"]["sar"]["polarizations"]

    # VV should be calculated
    assert sar_pols["VV"]["status"] == "calculated"
    # VH should be unavailable
    assert sar_pols["VH"]["status"] == "unavailable"
    assert "not present" in sar_pols["VH"]["reason"]


def test_unsupported_image_format():
    """Test rejection of unsupported file types."""
    dummy_text = b"Not a real satellite raster image."

    response = client.post(
        f"{settings.API_V1_STR}/analyze/upload",
        data={"query": "Analyze this file"},
        files=[
            ("files", ("document.txt", dummy_text, "text/plain")),
        ],
    )

    assert response.status_code == 422
    assert "Unsupported image format" in response.json()["detail"]


def test_missing_optical_or_single_image():
    """Test single image upload defaults to VQA task correctly."""
    optical_bytes = create_png_bytes(color="blue", mode="RGB")

    response = client.post(
        f"{settings.API_V1_STR}/analyze/upload",
        data={"query": "How many ships are in this port?"},
        files=[
            ("files", ("single_port.png", optical_bytes, "image/png")),
        ],
    )

    assert response.status_code == 200
    data = response.json()
    assert data["task"] == "vqa"
    assert data["routed_tool"] == "rsvqa_tool"


def test_empty_query_rejected(sample_optical_sar_files):
    """Test validation failure for empty query string."""
    optical_bytes, sar_bytes = sample_optical_sar_files

    response = client.post(
        f"{settings.API_V1_STR}/analyze/upload",
        data={"query": "   "},
        files=[
            ("files", ("opt.png", optical_bytes, "image/png")),
            ("files", ("sar.png", sar_bytes, "image/png")),
        ],
    )

    assert response.status_code == 422
    assert "Query string cannot be empty" in response.json()["detail"]
