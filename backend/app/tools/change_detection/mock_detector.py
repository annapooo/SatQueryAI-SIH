from typing import Dict, Any, List


class MockChangeDetector:
    """Mock detector for bi-temporal change detection."""

    def detect_changes(self, query: str, image_t1_path: str, image_t2_path: str) -> Dict[str, Any]:
        return {
            "answer": "Significant bi-temporal change detected between Time T1 and Time T2: ~18.4% surface alteration observed, primarily new infrastructure developments in the northern quadrants.",
            "confidence": 0.93,
            "metrics": {
                "changed_area_percentage": 18.4,
                "changed_pixels": 48200,
                "confidence_interval": "95%",
                "primary_change_type": "Urban Expansion / Construction"
            },
            "observations": [
                "Co-registration verified with RMS error < 0.3 pixels",
                "Vegetation loss detected in parcel B4 (-12.1%)",
                "Newly surfaced paved roadways identified in parcel C1"
            ]
        }
