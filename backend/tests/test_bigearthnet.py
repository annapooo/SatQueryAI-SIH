import pytest
import numpy as np
from PIL import Image
from pathlib import Path

from app.data.bigearthnet.config import BigEarthNetConfig, bigearthnet_config
from app.data.bigearthnet.dataset import BigEarthNetDataset
from app.data.bigearthnet.metadata import BigEarthNetResolver
from app.data.bigearthnet.schemas import BigEarthNetSample
from app.tools.optical_sar.model import (
    AnalyticalOpticalSARModel,
    FutureDeepOpticalSARModel,
)
from app.tools.optical_sar.tool import OpticalSARTool
from app.agent.context import AnalysisContext
from app.models.registry import model_registry


@pytest.fixture
def temp_bigearthnet_roots(tmp_path):
    """Fixture simulating Sentinel-1 and Sentinel-2 directory structure on disk."""
    s1_dir = tmp_path / "Sentinel-1" / "S1B_IW_GRDH_1SDV_20170612T165809_33UUP_26_57"
    s2_dir = tmp_path / "Sentinel-2" / "S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57"

    s1_dir.mkdir(parents=True)
    s2_dir.mkdir(parents=True)

    # Create synthetic test rasters
    s1_img = np.zeros((64, 64), dtype=np.uint8)
    s1_img[32:, 32:] = 220
    Image.fromarray(s1_img).save(s1_dir / "VV.png")

    s2_img = np.zeros((64, 64, 3), dtype=np.uint8)
    s2_img[32:, 32:, 0] = 200
    Image.fromarray(s2_img).save(s2_dir / "RGB.png")

    return tmp_path / "Sentinel-1", tmp_path / "Sentinel-2"


def test_bigearthnet_metadata_detected_and_stats():
    """Verify BigEarthNet.txt.parquet metadata loading and row count."""
    dataset = BigEarthNetDataset()
    if dataset.is_available():
        status = dataset.get_status()
        assert status.metadata_available is True
        assert status.total_samples is not None
        assert status.total_samples > 9000000
        assert status.status in ["metadata_only", "imagery_available"]

        info = dataset.get_dataset_info()
        assert info.total_samples > 9000000
        assert len(info.sample_categories) > 0


def test_bigearthnet_sample_lookup_and_filtering():
    """Test sample retrieval and pushdown filtering."""
    dataset = BigEarthNetDataset()
    if not dataset.is_available():
        pytest.skip("BigEarthNet metadata parquet not present in test environment")

    # Sample ID 1 lookup
    sample = dataset.get_sample(1)
    assert sample is not None
    assert sample.id == 1
    assert "S1B" in sample.s1_name
    assert "S2A" in sample.patch_id
    assert sample.split == "test"
    assert sample.country == "Austria"

    # Filtered retrieval
    samples = dataset.get_samples(split="test", country="Austria", limit=5)
    assert len(samples) > 0
    assert len(samples) <= 5
    for s in samples:
        assert s.split == "test"
        assert s.country == "Austria"

    # Patch ID lookup
    by_patch = dataset.find_by_patch_id(sample.patch_id, limit=3)
    assert len(by_patch) > 0
    assert by_patch[0].patch_id == sample.patch_id

    # S1 Name lookup
    by_s1 = dataset.find_by_s1_name(sample.s1_name, limit=3)
    assert len(by_s1) > 0
    assert by_s1[0].s1_name == sample.s1_name


def test_dataset_unconfigured_fallback(tmp_path):
    """Verify graceful handling when dataset parquet is missing."""
    empty_cfg = BigEarthNetConfig(BIGEARTHNET_METADATA_PATH=str(tmp_path / "non_existent.parquet"))
    ds = BigEarthNetDataset(config=empty_cfg)
    assert ds.is_available() is False
    assert ds.get_total_samples() == 0

    status = ds.get_status()
    assert status.status == "not_configured"
    assert status.metadata_available is False

    assert ds.get_sample(1) is None
    assert ds.get_samples() == []


def test_metadata_only_resolution():
    """Verify resolver reports metadata_only when raw images are not on disk."""
    dataset = BigEarthNetDataset()
    if not dataset.is_available():
        pytest.skip("BigEarthNet metadata parquet not present")

    # Resolver with non-existent imagery roots
    cfg = BigEarthNetConfig(
        BIGEARTHNET_S1_ROOT="/non/existent/s1",
        BIGEARTHNET_S2_ROOT="/non/existent/s2",
    )
    resolver = BigEarthNetResolver(dataset=dataset, config=cfg)
    resolved = resolver.resolve_sample(1)

    assert resolved is not None
    assert resolved.status == "metadata_only"
    assert resolved.s1_actual_path is None
    assert resolved.s2_actual_path is None
    assert "S1B" in resolved.s1_expected_path


def test_imagery_available_resolution(temp_bigearthnet_roots):
    """Verify resolver reports imagery_available when image files exist."""
    dataset = BigEarthNetDataset()
    if not dataset.is_available():
        pytest.skip("BigEarthNet metadata parquet not present")

    s1_root, s2_root = temp_bigearthnet_roots
    cfg = BigEarthNetConfig(
        BIGEARTHNET_S1_ROOT=str(s1_root),
        BIGEARTHNET_S2_ROOT=str(s2_root),
    )
    resolver = BigEarthNetResolver(dataset=dataset, config=cfg)
    resolved = resolver.resolve_sample(1)

    assert resolved is not None
    assert resolved.status == "imagery_available"
    assert resolved.s1_actual_path is not None
    assert resolved.s2_actual_path is not None
    assert Path(resolved.s1_actual_path).exists()
    assert Path(resolved.s2_actual_path).exists()


@pytest.mark.asyncio
async def test_optical_sar_tool_with_bigearthnet_sample():
    """Verify tool behavior on metadata-only BigEarthNet sample."""
    dataset = BigEarthNetDataset()
    if not dataset.is_available():
        pytest.skip("BigEarthNet metadata parquet not present")

    tool = OpticalSARTool()
    ctx = AnalysisContext.create(
        query="Analyze BigEarthNet sample 1",
        image_paths=[],
        metadata={"sample_id": 1},
    )

    result = await tool.run(ctx)
    assert result.status == "metadata_only"
    assert result.confidence == 1.0
    assert "BigEarthNet sample #1 metadata retrieved" in result.answer
    assert "operating in metadata-only mode without fabricating image analysis" in result.answer
    assert result.structured_output["dataset"] == "BigEarthNet.txt"
    assert result.structured_output["sample_id"] == 1


@pytest.mark.asyncio
async def test_optical_sar_tool_with_imagery_available(temp_bigearthnet_roots, tmp_path):
    """Verify tool runs full analytical pipeline when imagery is resolved."""
    dataset = BigEarthNetDataset()
    if not dataset.is_available():
        pytest.skip("BigEarthNet metadata parquet not present")

    s1_root, s2_root = temp_bigearthnet_roots
    cfg = BigEarthNetConfig(
        BIGEARTHNET_S1_ROOT=str(s1_root),
        BIGEARTHNET_S2_ROOT=str(s2_root),
    )
    resolver = BigEarthNetResolver(dataset=dataset, config=cfg)
    from app.tools.optical_sar.bigearthnet_adapter import BigEarthNetToolAdapter
    tool = OpticalSARTool(dataset_adapter=BigEarthNetToolAdapter(resolver=resolver))

    ctx = AnalysisContext.create(
        query="Analyze BigEarthNet sample 1",
        image_paths=[],
        metadata={"sample_id": 1},
        output_dir=str(tmp_path),
    )

    result = await tool.run(ctx)
    assert result.status == "success"
    assert result.confidence > 0.70
    assert "BigEarthNet Sample #1" in result.answer
    assert result.structured_output["imagery_status"] == "imagery_available"
    assert "measured_features" in result.structured_output


def test_model_adapter_interfaces():
    """Verify model adapter availability and registry status."""
    analytical = AnalyticalOpticalSARModel()
    assert analytical.is_available() is True
    assert analytical.name == "optical_sar_analytical"
    assert "sentinel-1" in analytical.supported_modalities()

    deep_future = FutureDeepOpticalSARModel()
    assert deep_future.is_available() is False
    assert deep_future.name == "optical_sar_deep_model"

    pred = deep_future.predict("test query", "opt.png", "sar.png")
    assert pred["status"] == "not_configured"
    assert "not configured" in pred["answer"]

    # Verify models listed in model_registry
    models = model_registry.list_models()
    assert "optical_sar_analytical" in models
    assert models["optical_sar_analytical"]["status"] == "available"
    assert "optical_sar_deep_model" in models
    assert models["optical_sar_deep_model"]["status"] == "not_configured"


@pytest.mark.asyncio
async def test_bigearthnet_api_endpoints(async_client):
    """Test BigEarthNet REST API endpoints."""
    # 1. Status endpoint
    status_resp = await async_client.get("/api/v1/datasets/bigearthnet/status")
    assert status_resp.status_code == 200
    st_data = status_resp.json()
    assert "status" in st_data
    assert "metadata_available" in st_data

    # 2. Info endpoint
    info_resp = await async_client.get("/api/v1/datasets/bigearthnet/info")
    assert info_resp.status_code == 200

    # 3. Samples endpoint
    samples_resp = await async_client.get("/api/v1/datasets/bigearthnet/samples?limit=3")
    if samples_resp.status_code == 200:
        s_data = samples_resp.json()
        assert len(s_data) <= 3
        if len(s_data) > 0:
            sample_id = s_data[0]["id"]
            # 4. Single sample lookup endpoint
            one_resp = await async_client.get(f"/api/v1/datasets/bigearthnet/samples/{sample_id}")
            assert one_resp.status_code == 200
            assert one_resp.json()["id"] == sample_id

            # 5. Resolve endpoint
            res_resp = await async_client.get(f"/api/v1/datasets/bigearthnet/resolve/{sample_id}")
            assert res_resp.status_code == 200
            assert "s1_name" in res_resp.json()
            assert "patch_id" in res_resp.json()
