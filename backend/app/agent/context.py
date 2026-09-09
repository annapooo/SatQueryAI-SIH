import uuid
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from pathlib import Path
from PIL import Image
from app.preprocessing.modality import detect_modality


class AnalysisContext(BaseModel):
    """
    Shared analysis context carrying inputs, metadata, geospatial information,
    and runtime configuration across the SatQuery AI agent pipeline.
    """
    request_id: str = Field(default_factory=lambda: f"req-{uuid.uuid4().hex[:12]}")
    query: str
    image_paths: List[str] = Field(default_factory=list)
    image_count: int = 0
    modalities: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    temporal_pair: bool = False
    cross_modal_pair: bool = False
    crs_information: Optional[Dict[str, Any]] = None
    image_dimensions: Optional[List[Dict[str, int]]] = None
    acquisition_dates: Optional[List[str]] = None
    output_dir: Optional[str] = None
    configuration: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def create(
        cls,
        query: str,
        image_paths: Optional[List[str]] = None,
        request_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        configuration: Optional[Dict[str, Any]] = None,
        output_dir: Optional[str] = None,
    ) -> "AnalysisContext":
        """Factory constructor to auto-extract dimensions, modalities, and pair flags."""
        paths = image_paths or []
        count = len(paths)
        detected_modalities: List[str] = []
        dimensions: List[Dict[str, int]] = []
        crs_info: Dict[str, Any] = {}
        acq_dates: List[str] = []

        for p_str in paths:
            path = Path(p_str)
            if path.exists():
                try:
                    with Image.open(path) as img:
                        w, h = img.size
                        dimensions.append({"width": w, "height": h})
                        # Basic modality detection heuristic
                        import numpy as np
                        arr = np.array(img)
                        modality = detect_modality(arr)
                        detected_modalities.append(modality)
                except Exception:
                    detected_modalities.append("UNKNOWN")
                    dimensions.append({"width": 0, "height": 0})
            else:
                detected_modalities.append("NOT_FOUND")
                dimensions.append({"width": 0, "height": 0})

        # Pair flag heuristics
        is_temporal = count == 2 and any(k in query.lower() for k in ["change", "before", "after", "date", "temporal", "difference", "year", "month"])
        is_cross_modal = count == 2 and (
            any(k in query.lower() for k in ["sar", "radar", "optical", "multisensor", "fusion", "vegetation", "water", "built-up", "built up", "land cover", "spectral", "ndvi", "ndwi", "ndbi"])
            or ("SAR_OR_GRAYSCALE" in detected_modalities and any(m in ["OPTICAL_RGB", "MULTISPECTRAL"] for m in detected_modalities))
        )

        meta = metadata or {}
        if "acquisition_dates" in meta and isinstance(meta["acquisition_dates"], list):
            acq_dates = meta["acquisition_dates"]
        if "crs" in meta:
            crs_info = meta["crs"]

        return cls(
            request_id=request_id or f"req-{uuid.uuid4().hex[:12]}",
            query=query,
            image_paths=paths,
            image_count=count,
            modalities=detected_modalities,
            metadata=meta,
            temporal_pair=is_temporal,
            cross_modal_pair=is_cross_modal,
            crs_information=crs_info if crs_info else None,
            image_dimensions=dimensions if dimensions else None,
            acquisition_dates=acq_dates if acq_dates else None,
            output_dir=output_dir,
            configuration=configuration or {},
        )
