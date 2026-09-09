from pathlib import Path

import pytest
from PIL import Image

from app.agent.context import AnalysisContext
from app.tools.change_detection.detector import ChangeDetector
from app.tools.change_detection.tool import ChangeDetectionTool


def save_image(path: Path, size: tuple[int, int], color: int = 0) -> None:
    Image.new("L", size, color=color).save(path)


def test_identical_images_have_no_detected_change(tmp_path):
    image_t1 = tmp_path / "t1.png"
    image_t2 = tmp_path / "t2.png"
    save_image(image_t1, (10, 8), color=80)
    save_image(image_t2, (10, 8), color=80)

    result = ChangeDetector(output_dir=str(tmp_path / "output")).predict(
        query="Compare the images",
        img_t1=str(image_t1),
        img_t2=str(image_t2),
    )

    assert result["metrics"]["changed_pixels"] == 0
    assert result["metrics"]["changed_area_percentage"] == 0.0
    assert Path(result["change_mask"]).exists()


def test_modified_region_produces_real_change_metrics(tmp_path):
    image_t1 = tmp_path / "t1.png"
    image_t2 = tmp_path / "t2.png"
    save_image(image_t1, (10, 8), color=80)
    save_image(image_t2, (10, 8), color=80)

    with Image.open(image_t2) as source:
        modified = source.copy()
    modified.paste(255, (2, 2, 6, 5))
    modified.save(image_t2)


    result = ChangeDetector(output_dir=str(tmp_path / "output")).predict(
        query="Compare the images",
        img_t1=str(image_t1),
        img_t2=str(image_t2),
    )

    metrics = result["metrics"]
    assert metrics["changed_pixels"] == 12
    assert metrics["changed_area_percentage"] > 0
    assert metrics["mean_difference"] > 0


def test_different_dimensions_are_aligned_and_mask_shape_is_preserved(tmp_path):
    image_t1 = tmp_path / "t1.png"
    image_t2 = tmp_path / "t2.png"
    save_image(image_t1, (12, 9), color=80)
    save_image(image_t2, (6, 4), color=80)

    result = ChangeDetector(output_dir=str(tmp_path / "output")).predict(
        query="Compare the images",
        img_t1=str(image_t1),
        img_t2=str(image_t2),
    )

    assert result["metrics"]["mask_shape"] == [9, 12]
    with Image.open(result["change_mask"]) as mask:
        assert mask.size == (12, 9)


def test_different_dimensions_are_aligned_for_rgb_images(tmp_path):
    image_t1 = tmp_path / "t1.png"
    image_t2 = tmp_path / "t2.png"
    Image.new("RGB", (12, 9), color=(80, 80, 80)).save(image_t1)
    Image.new("RGBA", (6, 4), color=(80, 80, 80, 255)).save(image_t2)

    result = ChangeDetector(output_dir=str(tmp_path / "output")).predict(
        query="Compare the images",
        img_t1=str(image_t1),
        img_t2=str(image_t2),
    )

    assert result["metrics"]["mask_shape"] == [9, 12]


@pytest.mark.asyncio
async def test_tool_exposes_mask_and_metrics(tmp_path):
    image_t1 = tmp_path / "t1.png"
    image_t2 = tmp_path / "t2.png"
    output_dir = tmp_path / "output"
    save_image(image_t1, (8, 8), color=40)
    save_image(image_t2, (8, 8), color=200)

    context = AnalysisContext.create(
        query="What changed?",
        image_paths=[str(image_t1), str(image_t2)],
        configuration={"output_dir": str(output_dir)},
    )
    result = await ChangeDetectionTool().run(context)

    assert result.tool == "change_detection"
    assert result.models == ["classical-pixel-difference"]
    assert result.structured_output["change_mask"]
    assert result.evidence["visualization"]["mask_path"] == result.structured_output["change_mask"]
    assert Path(result.structured_output["change_mask"]).exists()
    assert 0 <= result.confidence <= 1


def test_missing_image_fails_clearly(tmp_path):
    existing = tmp_path / "existing.png"
    save_image(existing, (4, 4), color=20)

    with pytest.raises(FileNotFoundError, match="Image not found"):
        ChangeDetector(output_dir=str(tmp_path / "output")).predict(
            query="Compare the images",
            img_t1=str(existing),
            img_t2=str(tmp_path / "missing.png"),
        )


def test_invalid_image_fails_clearly(tmp_path):
    invalid = tmp_path / "invalid.png"
    invalid.write_text("not an image", encoding="ascii")

    with pytest.raises(Exception):
        ChangeDetector(output_dir=str(tmp_path / "output")).predict(
            query="Compare the images",
            img_t1=str(invalid),
            img_t2=str(invalid),
        )