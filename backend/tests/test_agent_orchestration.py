import pytest
from pathlib import Path
from PIL import Image

from app.agent.controller import Controller
from app.agent.router import QueryRouter
from app.agent.registry import ToolRegistry
from app.agent.context import AnalysisContext
from app.agent.validator import InputValidator
from app.tools.vqa.tool import VQATool
from app.tools.change_detection.tool import ChangeDetectionTool
from app.tools.optical_sar.tool import OpticalSARTool
from app.core.exceptions import ValidationError, ToolExecutionError


@pytest.fixture
def dummy_images(tmp_path):
    """Create two sample test images."""
    img1_path = str(tmp_path / "img_t1.png")
    img2_path = str(tmp_path / "img_t2.png")
    Image.new("RGB", (64, 64), color="blue").save(img1_path)
    Image.new("RGB", (64, 64), color="red").save(img2_path)
    return img1_path, img2_path


@pytest.mark.asyncio
async def test_acceptance_change_detection(dummy_images):
    """
    Acceptance test specified in requirements:
    query: "What changed between these two dates?"
    images: 2
    router: change_analysis
    registry: change_detection
    tool: classical pixel-difference change detection
    response: answer + confidence + trace
    """
    img1, img2 = dummy_images
    controller = Controller()

    query = "What changed between these two dates?"
    result = await controller.run(
        query=query,
        image_paths=[img1, img2],
        configuration={"output_dir": str(Path(img1).parent / "outputs")},
    )

    assert result is not None
    assert result["task"] == "change_analysis"
    assert result["routed_tool"] == "change_detection"
    assert "answer" in result
    assert 0 <= result["confidence"] <= 1
    assert "execution_trace" in result
    metrics = result["structured_output"]["metrics"]
    assert "changed_pixels" in metrics
    assert "total_pixels" in metrics
    assert "changed_area_percentage" in metrics
    assert "mean_difference" in metrics
    assert "threshold" in metrics
    assert "mask_shape" in metrics
    assert result["structured_output"]["change_mask"]

    trace = result["execution_trace"]
    steps = trace["steps"]
    assert len(steps) >= 4

    component_names = [s["component"] for s in steps]
    assert "input_validator" in component_names
    assert "context_builder" in component_names
    assert "query_router" in component_names
    assert "tool_registry" in component_names
    assert "tool_execution" in component_names
    assert "evidence_aggregator" in component_names


@pytest.mark.asyncio
async def test_vqa_routing_and_execution(dummy_images, monkeypatch):
    monkeypatch.setenv("MOCK_MODE", "true")
    from app.tools.vqa.factory import get_vqa_model
    get_vqa_model(force_reload=True)
    from app.agent.registry import tool_registry
    from app.tools.vqa.tool import VQATool
    tool_registry.register(VQATool())

    img1, _ = dummy_images
    controller = Controller()

    query = "How many storage tanks are visible in this port area?"
    result = await controller.run(query=query, image_paths=[img1])

    assert result["task"] == "vqa"
    assert result["routed_tool"] == "rsvqa_tool"
    assert "Detected 14" in result["answer"] or "structures" in result["answer"]
    assert result["confidence"] >= 0.85


@pytest.mark.asyncio
async def test_optical_sar_routing_and_execution(dummy_images):
    img1, img2 = dummy_images
    controller = Controller()

    query = "Perform multisensor radar SAR backscatter and optical analysis"
    result = await controller.run(query=query, image_paths=[img1, img2])

    assert result["task"] == "optical_sar"
    assert result["routed_tool"] == "optical_sar_tool"
    assert "SAR" in result["answer"]
    assert result["confidence"] >= 0.8


def test_tool_registry_mapping():
    registry = ToolRegistry()
    assert registry.has("vqa")
    assert registry.has("change_analysis")
    assert registry.has("optical_sar")

    tool_cd = registry.get("change_analysis")
    assert tool_cd is not None
    assert tool_cd.name == "change_detection"

    tool_vqa = registry.get("vqa")
    assert tool_vqa is not None
    assert tool_vqa.name == "rsvqa_tool"

    tool_sar = registry.get("optical_sar")
    assert tool_sar is not None
    assert tool_sar.name == "optical_sar_tool"


@pytest.mark.asyncio
async def test_validator_and_errors(dummy_images):
    img1, _ = dummy_images
    controller = Controller()

    # Empty query should fail
    with pytest.raises(ValidationError):
        await controller.run(query="", image_paths=[img1])

    # Non-existent image should fail
    with pytest.raises(ValidationError):
        await controller.run(query="What is here?", image_paths=["/non/existent/image.png"])


@pytest.mark.asyncio
async def test_auto_routing_vqa_single_image(dummy_images, monkeypatch):
    monkeypatch.setenv("MOCK_MODE", "true")
    from app.tools.vqa.factory import get_vqa_model
    get_vqa_model(force_reload=True)

    img1, _ = dummy_images
    controller = Controller()

    # Case 1: "Is there water?"
    res1 = await controller.run(query="Is there water present in this area?", image_paths=[img1])
    assert res1["task"] == "vqa"
    assert res1["routed_tool"] == "rsvqa_tool"
    assert "agent_decision" in res1
    assert res1["agent_decision"]["detected_intent"] == "Visual Question Answering"
    assert res1["agent_decision"]["inputs"] == "1 image"
    assert res1["agent_decision"]["selected_tool"] == "RSVQA Tool"

    # Case 2: "What type of land cover is visible?"
    res2 = await controller.run(query="What type of land cover is visible in this image?", image_paths=[img1])
    assert res2["task"] == "vqa"
    assert res2["routed_tool"] == "rsvqa_tool"
    assert res2["agent_decision"]["detected_intent"] == "Visual Question Answering"


@pytest.mark.asyncio
async def test_auto_routing_change_detection_two_images(dummy_images):
    img1, img2 = dummy_images
    controller = Controller()

    # Case 1: "What changed between these images?"
    res1 = await controller.run(
        query="What changed between these images?",
        image_paths=[img1, img2],
        configuration={"output_dir": str(Path(img1).parent / "outputs")},
    )
    assert res1["task"] == "change_analysis"
    assert res1["routed_tool"] == "change_detection"
    assert res1["agent_decision"]["detected_intent"] == "Bi-Temporal Change Detection"
    assert "Temporal Pair" in res1["agent_decision"]["inputs"]
    assert res1["agent_decision"]["selected_tool"] == "Change Detection Tool"

    # Case 2: "Compare these two dates"
    res2 = await controller.run(
        query="Compare these two dates",
        image_paths=[img1, img2],
        configuration={"output_dir": str(Path(img1).parent / "outputs")},
    )
    assert res2["task"] == "change_analysis"
    assert res2["routed_tool"] == "change_detection"


@pytest.mark.asyncio
async def test_auto_routing_optical_sar(dummy_images):
    img1, img2 = dummy_images
    controller = Controller()

    # Case 1: "Analyze vegetation using optical and SAR"
    res1 = await controller.run(
        query="Analyze vegetation using optical and SAR",
        image_paths=[img1, img2],
    )
    assert res1["task"] == "optical_sar"
    assert res1["routed_tool"] == "optical_sar_tool"
    assert res1["agent_decision"]["detected_intent"] == "Optical + SAR Analysis"
    assert res1["agent_decision"]["inputs"] == "Optical + SAR"
    assert res1["agent_decision"]["selected_tool"] == "OpticalSAR Tool"

    # Case 2: "Analyze vegetation, water and built-up regions."
    res2 = await controller.run(
        query="Analyze vegetation, water and built-up regions using both images.",
        image_paths=[img1, img2],
    )
    assert res2["task"] == "optical_sar"
    assert res2["routed_tool"] == "optical_sar_tool"


@pytest.mark.asyncio
async def test_auto_routing_captioning_graceful_response(dummy_images):
    img1, _ = dummy_images
    controller = Controller()

    res = await controller.run(
        query="Describe this image in detail.",
        image_paths=[img1],
    )
    assert res["task"] == "captioning"
    assert res["routed_tool"] == "unsupported_capability_tool"
    assert "reserved and not yet active" in res["answer"]
    assert res["agent_decision"]["detected_intent"] == "Scene Captioning"
    assert res["agent_decision"]["selected_tool"] == "Unsupported Capability Notice"
