import time
import uuid
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field


class AnalysisContext(BaseModel):
    """Context holding the full state of a SatQuery AI analysis run."""
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    query: str
    image_paths: List[str] = Field(default_factory=list)
    routed_tool_name: Optional[str] = None
    intermediate_features: Dict[str, Any] = Field(default_factory=dict)
    tool_results: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    start_time: float = Field(default_factory=time.perf_counter)
    end_time: Optional[float] = None
