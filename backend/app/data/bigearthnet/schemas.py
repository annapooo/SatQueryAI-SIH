from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class BigEarthNetSample(BaseModel):
    """Schema representing an individual BigEarthNet.txt annotated sample."""
    id: int = Field(..., description="Unique sample row ID")
    s1_name: str = Field(..., description="Sentinel-1 SAR co-registered patch identifier")
    patch_id: str = Field(..., description="Sentinel-2 multispectral patch identifier")
    input: str = Field(..., description="Natural language prompt/question")
    output: str = Field(..., description="Ground truth answer or annotation")
    type: str = Field(..., description="Question type (e.g. binary, count, area)")
    category: str = Field(..., description="Task category (e.g. presence, adjacency, count)")
    split: str = Field(..., description="Dataset partition (train, val, test)")
    latitude: Optional[float] = Field(None, description="Center geographic latitude")
    longitude: Optional[float] = Field(None, description="Center geographic longitude")
    country: Optional[str] = Field(None, description="Country of acquisition")
    season: Optional[str] = Field(None, description="Acquisition season (e.g. Summer, Winter)")
    climate_zone: Optional[str] = Field(None, description="Köppen-Geiger climate zone")


class BigEarthNetStatusResponse(BaseModel):
    """Schema reporting BigEarthNet operational readiness."""
    status: str = Field(..., description="'not_configured' | 'metadata_only' | 'imagery_available'")
    metadata_available: bool
    imagery_available: bool
    metadata_path: Optional[str] = None
    s1_root: Optional[str] = None
    s2_root: Optional[str] = None
    s1_available: bool = False
    s2_available: bool = False
    total_samples: Optional[int] = None
    details: str


class BigEarthNetDatasetInfo(BaseModel):
    """High-level summary of the BigEarthNet dataset statistics."""
    status: str
    total_samples: int
    splits: Dict[str, int] = Field(default_factory=dict)
    sample_categories: List[str] = Field(default_factory=list)
    sample_types: List[str] = Field(default_factory=list)
    countries: List[str] = Field(default_factory=list)
    seasons: List[str] = Field(default_factory=list)
    metadata_path: Optional[str] = None


class ResolvedSample(BaseModel):
    """Resolved BigEarthNet sample with S1/S2 patch names, paths, and availability status."""
    sample_id: int
    s1_name: str
    patch_id: str
    status: str = Field(..., description="'metadata_only' | 'imagery_available'")
    s1_expected_path: str
    s2_expected_path: str
    s1_actual_path: Optional[str] = None
    s2_actual_path: Optional[str] = None
    metadata: Optional[BigEarthNetSample] = None
