"""
SatQuery AI - Remote Sensing VQA Dataset Schema Definition
"""

from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field


class VQAMetadata(BaseModel):
    """Metadata describing the remote sensing image or multispectral patch."""
    sensor: str = Field(default="Sentinel-2", description="Sensor name, e.g., Sentinel-2")
    spatial_resolution: str = Field(default="10m", description="Ground sampling distance")
    dimensions: List[int] = Field(description="[width, height] of the image in pixels")
    channels: int = Field(default=3, description="Number of visual channels")
    dtype: str = Field(default="uint8", description="Data type of visual raster")
    crs: Optional[str] = Field(default=None, description="Coordinate Reference System if georeferenced")
    utm_coords: Optional[List[float]] = Field(default=None, description="[x, y] coordinates in UTM")
    band_paths: Optional[Dict[str, str]] = Field(default=None, description="Mapping of band names to file paths")
    extra: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional dataset-specific metadata")


class VQASample(BaseModel):
    """Normalized internal representation for a single Remote Sensing VQA sample."""
    dataset: str = Field(description="Source dataset name, e.g. 'rsvqa_lr', 'rsvqaxben'")
    split: str = Field(description="Split name: 'train', 'validation', or 'test'")
    sample_id: str = Field(description="Unique deterministic identifier for this QA instance")
    patch_id: str = Field(description="Identifier of the underlying image tile / patch")
    image_path: str = Field(description="Path to readable image raster on disk")
    question: str = Field(description="Normalized question string")
    original_question: str = Field(description="Original question string from source dataset")
    original_answer: str = Field(description="Original answer string from source dataset")
    normalized_answer: str = Field(description="Deterministically normalized ground-truth answer")
    question_type: str = Field(description="Category: 'presence', 'classification', 'counting', 'comparison', 'spatial', 'other'")
    question_type_source: str = Field(default="rule_based", description="Provenance of question category")
    metadata: VQAMetadata = Field(description="Image and acquisition metadata")

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


class VQAManifest(BaseModel):
    """Summary and collection of normalized VQA samples for a dataset split."""
    dataset: str
    split: str
    total_samples: int
    unique_patches: int
    question_types: Dict[str, int]
    samples: List[VQASample] = Field(default_factory=list)
