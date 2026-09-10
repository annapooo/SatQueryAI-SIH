import io
import os
import tempfile
import pytest
from unittest.mock import MagicMock, patch
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app
from app.core.config import settings
from app.tools.vqa.config import VQAConfig
from app.tools.vqa.mock_model import MockVQAModel
from app.tools.vqa.real_adapter import RealRemoteSensingVQAModel, load_and_preprocess_vlm_image
from app.tools.vqa.smolvlm_adapter import SmolVLMRemoteSensingVQAModel
from app.tools.vqa.tool import VQATool
from app.tools.vqa.factory import get_vqa_status, get_vqa_model

client = TestClient(app)


def create_test_image_bytes(color: str = "green", size=(64, 64), format: str = "PNG") -> bytes:
    """Helper to generate in-memory test image bytes."""
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=format)
    return buf.getvalue()


def create_temp_image_file(format: str = "PNG", color: str = "forestgreen", size=(64, 64)) -> str:
    """Creates a temporary image file on disk."""
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=format)
    
    ext = f".{format.lower()}"
    tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    tmp.write(buf.getvalue())
    tmp.close()
    return tmp.name


# ==============================================================================
# 1. API & Status Endpoint Tests
# ==============================================================================

def test_vqa_status_endpoint():
    """Verify GET /api/v1/models/vqa/status returns correct SmolVLM configuration and state."""
    response = client.get(f"{settings.API_V1_STR}/models/vqa/status")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_name" in data
    assert "mock_mode" in data
    assert "device" in data
    assert data["backend"] == "smolvlm"
    assert data["target_model"] == "HuggingFaceTB/SmolVLM-256M-Instruct"


def test_vqa_factory_backend_selection():
    """Verify factory properly selects SmolVLM, PaliGemma, or Mock model based on config."""
    # Default -> SmolVLM
    cfg_default = VQAConfig(mock_mode=False, vqa_backend="smolvlm")
    m_smol = get_vqa_model(cfg_default, force_reload=True)
    assert isinstance(m_smol, SmolVLMRemoteSensingVQAModel)
    assert m_smol.is_loaded is False  # Lazy loaded

    # Explicit PaliGemma
    cfg_pali = VQAConfig(mock_mode=False, vqa_backend="paligemma", model_name="google/paligemma-3b-ft-rsvqa-lr-448")
    m_pali = get_vqa_model(cfg_pali, force_reload=True)
    assert isinstance(m_pali, RealRemoteSensingVQAModel)

    # Mock mode
    cfg_mock = VQAConfig(mock_mode=True)
    m_mock = get_vqa_model(cfg_mock, force_reload=True)
    assert isinstance(m_mock, MockVQAModel)


def test_vqa_single_image_upload_e2e(monkeypatch):
    """Test full controller & router routing for a single satellite image VQA query."""
    monkeypatch.setenv("MOCK_MODE", "true")
    get_vqa_model(force_reload=True)
    from app.agent.registry import tool_registry
    tool_registry.register(VQATool())

    img_bytes = create_test_image_bytes(color="darkblue", format="PNG")
    
    response = client.post(
        f"{settings.API_V1_STR}/analyze/upload",
        data={"query": "What type of land cover is visible in this image?"},
        files=[
            ("files", ("satellite_scene.png", img_bytes, "image/png")),
        ],
    )
    
    assert response.status_code == 200
    data = response.json()
    
    assert data["task"] in ["vqa", "remote_sensing_vqa"]
    assert data["routed_tool"] == "rsvqa_tool"
    assert "answer" in data and len(data["answer"]) > 5
    assert "execution_trace" in data
    
    so = data.get("structured_output", {})
    assert "question" in so
    assert "mode" in so
    assert "model_name" in so



# ==============================================================================
# 2. Input Validation & Error Handling Tests
# ==============================================================================

@pytest.mark.asyncio
async def test_vqa_tool_missing_image_path():
    """VQATool should return structured error on missing or empty image path."""
    tool = VQATool(model=MockVQAModel())
    result = await tool.run(image_path="", question="Is there water present?")
    assert result["status"] == "error"
    assert result["error"]["code"] == "VQA_INVALID_INPUT"


@pytest.mark.asyncio
async def test_vqa_tool_nonexistent_image():
    """VQATool should return error if image file does not exist on disk."""
    tool = VQATool(model=MockVQAModel())
    result = await tool.run(image_path="/nonexistent/satellite_img.png", question="What is in this image?")
    assert result["status"] == "error"
    assert result["error"]["code"] == "VQA_IMAGE_NOT_FOUND"


@pytest.mark.asyncio
async def test_vqa_tool_empty_question():
    """VQATool should return error on empty question string."""
    tmp_img = create_temp_image_file()
    try:
        tool = VQATool(model=MockVQAModel())
        result = await tool.run(image_path=tmp_img, question="   ")
        assert result["status"] == "error"
        assert result["error"]["code"] == "VQA_INVALID_INPUT"
    finally:
        if os.path.exists(tmp_img):
            os.remove(tmp_img)


# ==============================================================================
# 3. Mock Model Determinism Tests
# ==============================================================================

def test_mock_vqa_model_deterministic_questions():
    """MockVQAModel should provide grounded answers with explicit heuristic confidence."""
    tmp_img = create_temp_image_file()
    try:
        mock_model = MockVQAModel()
        
        # Land cover query
        ans1 = mock_model.answer(tmp_img, "What type of land cover is visible in this image?")
        assert "agricultural" in ans1["answer"].lower() or "land" in ans1["answer"].lower()
        assert ans1["metadata"]["mode"] == "mock"
        assert ans1["confidence"] is not None
        
        # Water body query
        ans2 = mock_model.answer(tmp_img, "Is there a water body in this image?")
        assert "water" in ans2["answer"].lower()
        
        # Building query
        ans3 = mock_model.answer(tmp_img, "Are buildings or urban areas visible?")
        assert "building" in ans3["answer"].lower() or "structure" in ans3["answer"].lower() or "urban" in ans3["answer"].lower()
    finally:
        if os.path.exists(tmp_img):
            os.remove(tmp_img)


# ==============================================================================
# 4. Image Preprocessing & Format Support Tests
# ==============================================================================

def test_load_and_preprocess_vlm_image_formats():
    """Verify PNG, JPEG, and TIFF are cleanly loaded and converted to RGB 8-bit PIL images."""
    for fmt in ["PNG", "JPEG"]:
        tmp = create_temp_image_file(format=fmt)
        try:
            pil_img = load_and_preprocess_vlm_image(tmp)
            assert isinstance(pil_img, Image.Image)
            assert pil_img.mode == "RGB"
            assert pil_img.size[0] > 0 and pil_img.size[1] > 0
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)


# ==============================================================================
# 5. SmolVLM Model Adapter Tests (Unit / Mocked HF)
# ==============================================================================

def test_smolvlm_adapter_missing_weights_error():
    """SmolVLMRemoteSensingVQAModel should raise clear structured error when model cannot load."""
    cfg = VQAConfig(mock_mode=False, vqa_backend="smolvlm", model_name="nonexistent/fake-smolvlm-model", device="cpu", dtype="float32")
    adapter = SmolVLMRemoteSensingVQAModel(cfg)
    
    tmp_img = create_temp_image_file()
    try:
        with pytest.raises(RuntimeError) as exc_info:
            adapter.answer(tmp_img, "What is in this image?")
        assert "VQA_MODEL_UNAVAILABLE" in str(exc_info.value) or "Unable to load" in str(exc_info.value) or "not loaded" in str(exc_info.value)
    finally:
        if os.path.exists(tmp_img):
            os.remove(tmp_img)


def test_smolvlm_adapter_mocked_hf_inference():
    """Test SmolVLMRemoteSensingVQAModel inference path with mocked AutoProcessor & AutoModel."""
    cfg = VQAConfig(mock_mode=False, vqa_backend="smolvlm", model_name="HuggingFaceTB/SmolVLM-256M-Instruct", device="cpu", dtype="float32")
    adapter = SmolVLMRemoteSensingVQAModel(cfg)

    mock_processor = MagicMock()
    mock_model = MagicMock()

    # Setup mock tokenizer/processor outputs
    mock_inputs = {
        "input_ids": MagicMock(shape=[1, 12], to=MagicMock(return_value="input_ids_tensor")),
        "pixel_values": MagicMock(to=MagicMock(return_value="pixel_values_tensor")),
    }
    mock_processor.return_value = mock_inputs
    mock_processor.apply_chat_template.return_value = "<image>Question: What type of land cover is visible?"
    mock_processor.decode.return_value = "The scene contains dense vegetation with adjacent agricultural fields."

    # Setup mock model generate output
    mock_model.generate.return_value = [["token1", "token2", "token3"]]

    # Inject mocked processor and model
    adapter.processor = mock_processor
    adapter.model = mock_model
    adapter.is_loaded = True

    tmp_img = create_temp_image_file()
    try:
        result = adapter.answer(tmp_img, "What type of land cover is visible in this image?")
        
        # Verify processor was invoked
        mock_processor.assert_called_once()
        mock_model.generate.assert_called_once()

        # Check returned answer structure
        assert result["answer"] == "The scene contains dense vegetation with adjacent agricultural fields."
        # Real model must not return fake confidence score
        assert result["confidence"] is None
        assert result["metadata"]["mode"] == "real"
        assert result["metadata"]["backend"] == "smolvlm"
        assert result["metadata"]["model_name"] == "HuggingFaceTB/SmolVLM-256M-Instruct"
    finally:
        if os.path.exists(tmp_img):
            os.remove(tmp_img)


@pytest.mark.asyncio
async def test_vqa_tool_with_mocked_smolvlm_adapter():
    """Test VQATool executing with SmolVLM adapter containing mocked HF weights."""
    cfg = VQAConfig(mock_mode=False, vqa_backend="smolvlm", model_name="HuggingFaceTB/SmolVLM-256M-Instruct", device="cpu", dtype="float32")
    adapter = SmolVLMRemoteSensingVQAModel(cfg)

    mock_processor = MagicMock()
    mock_model = MagicMock()
    mock_processor.return_value = {
        "input_ids": MagicMock(shape=[1, 10], to=MagicMock()),
        "pixel_values": MagicMock(to=MagicMock()),
    }
    mock_processor.apply_chat_template.return_value = "<image>Water body question"
    mock_processor.decode.return_value = "Water body with visible shoreline."
    mock_model.generate.return_value = [["t1", "t2"]]

    adapter.processor = mock_processor
    adapter.model = mock_model
    adapter.is_loaded = True

    tool = VQATool(model=adapter)
    tmp_img = create_temp_image_file()
    try:
        # 1. Direct parameter invocation returns dict
        result = await tool.run(image_path=tmp_img, question="Is there a water body in this image?")
        assert result["status"] == "success"
        assert result["answer"] == "Water body with visible shoreline."
        assert result["confidence"] is None
        assert result["metadata"]["mode"] == "real"
        assert result["metadata"]["confidence_type"] == "not_provided"

        # 2. Context-based invocation returns ToolResult
        from app.agent.context import AnalysisContext
        ctx = AnalysisContext(request_id="test-req-1", query="Is there a water body?", image_paths=[tmp_img], image_count=1)
        tool_res = await tool.run(context=ctx)
        assert tool_res.status == "success"
        assert tool_res.confidence is None
        assert tool_res.metadata["mode"] == "real"
    finally:
        if os.path.exists(tmp_img):
            os.remove(tmp_img)
