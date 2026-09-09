from fastapi import APIRouter, HTTPException, Query
from typing import Optional, List
from app.data.bigearthnet.schemas import (
    BigEarthNetSample,
    BigEarthNetStatusResponse,
    BigEarthNetDatasetInfo,
    ResolvedSample,
)
from app.data.bigearthnet.dataset import bigearthnet_dataset
from app.data.bigearthnet.metadata import bigearthnet_resolver

router = APIRouter(prefix="/datasets/bigearthnet", tags=["Datasets"])


@router.get("/status", response_model=BigEarthNetStatusResponse)
async def get_bigearthnet_status():
    """Get BigEarthNet dataset configuration and operational readiness status."""
    return bigearthnet_dataset.get_status()


@router.get("/info", response_model=BigEarthNetDatasetInfo)
async def get_bigearthnet_info():
    """Get high-level summary and vocabulary of the BigEarthNet dataset."""
    return bigearthnet_dataset.get_dataset_info()


@router.get("/samples", response_model=List[BigEarthNetSample])
async def list_bigearthnet_samples(
    split: Optional[str] = Query(None, description="Filter by split (train, val, test)"),
    country: Optional[str] = Query(None, description="Filter by country (e.g. Austria, Finland)"),
    season: Optional[str] = Query(None, description="Filter by season (Summer, Winter, Spring, Fall)"),
    climate_zone: Optional[str] = Query(None, description="Filter by climate zone"),
    type: Optional[str] = Query(None, description="Filter by task type (e.g. binary, count, area)"),
    category: Optional[str] = Query(None, description="Filter by category (e.g. presence, adjacency)"),
    limit: int = Query(10, ge=1, le=100, description="Maximum number of samples to retrieve"),
):
    """Retrieve filtered BigEarthNet.txt samples lazily with pushdown projection."""
    if not bigearthnet_dataset.is_available():
        raise HTTPException(
            status_code=503,
            detail="BigEarthNet metadata parquet dataset is not configured or available."
        )

    return bigearthnet_dataset.get_samples(
        split=split,
        country=country,
        season=season,
        climate_zone=climate_zone,
        task_type=type,
        category=category,
        limit=limit,
    )


@router.get("/samples/{sample_id}", response_model=BigEarthNetSample)
async def get_bigearthnet_sample(sample_id: int):
    """Retrieve a single BigEarthNet.txt sample by its integer ID."""
    if not bigearthnet_dataset.is_available():
        raise HTTPException(
            status_code=503,
            detail="BigEarthNet metadata parquet dataset is not configured or available."
        )

    sample = bigearthnet_dataset.get_sample(sample_id)
    if sample is None:
        raise HTTPException(status_code=404, detail=f"BigEarthNet sample #{sample_id} not found.")
    return sample


@router.get("/resolve/{sample_id}", response_model=ResolvedSample)
async def resolve_bigearthnet_sample(sample_id: int):
    """Resolve sample to Sentinel-1 and Sentinel-2 patch names and disk availability."""
    if not bigearthnet_dataset.is_available():
        raise HTTPException(
            status_code=503,
            detail="BigEarthNet metadata parquet dataset is not configured or available."
        )

    resolved = bigearthnet_resolver.resolve_sample(sample_id)
    if resolved is None:
        raise HTTPException(status_code=404, detail=f"BigEarthNet sample #{sample_id} not found.")
    return resolved
