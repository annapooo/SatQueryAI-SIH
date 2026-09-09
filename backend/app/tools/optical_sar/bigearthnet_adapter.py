from typing import Optional, Dict, Any, Tuple
from pathlib import Path
from app.data.bigearthnet.schemas import ResolvedSample, BigEarthNetSample
from app.data.bigearthnet.metadata import BigEarthNetResolver, bigearthnet_resolver


class BigEarthNetToolAdapter:
    """
    Adapter bridging BigEarthNet dataset metadata and sample resolution
    with the Optical + SAR analysis tool.
    """

    def __init__(self, resolver: Optional[BigEarthNetResolver] = None):
        self.resolver = resolver or bigearthnet_resolver

    def resolve(self, sample_id: int) -> Optional[ResolvedSample]:
        """Resolve sample metadata and S1/S2 patch paths."""
        return self.resolver.resolve_sample(sample_id)

    def extract_sample_id_from_context(self, context_metadata: Dict[str, Any], query: str) -> Optional[int]:
        """Extract sample_id from analysis context metadata or query string if present."""
        if "sample_id" in context_metadata:
            try:
                return int(context_metadata["sample_id"])
            except (ValueError, TypeError):
                pass

        # Regex search for sample_id = X or sample X
        import re
        match = re.search(r"(?:sample_id|sample)\s*[:=]?\s*#?(\d+)", query, re.IGNORECASE)
        if match:
            try:
                return int(match.group(1))
            except (ValueError, TypeError):
                pass

        return None


bigearthnet_tool_adapter = BigEarthNetToolAdapter()
