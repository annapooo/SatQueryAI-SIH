from typing import Dict, Any, List


class MockOpticalSARModel:
    """Mock model simulating joint Optical + SAR multimodal fusion inference."""

    def analyze_fusion(self, query: str, optical_path: str, sar_path: str) -> Dict[str, Any]:
        return {
            "answer": "Multi-sensor Optical+SAR fusion analysis completed: SAR backscatter penetrates cloud layer revealing 8 hidden metallic structures/vessels; optical layer confirms shoreline topography and vegetation context.",
            "confidence": 0.95,
            "fusion_metrics": {
                "optical_cloud_cover_pct": 34.2,
                "sar_penetration_effective": True,
                "targets_detected_in_sar": 8,
                "targets_visible_in_optical": 2,
                "fusion_gain_score": "+300% target visibility"
            },
            "observations": [
                "Cross-sensor coregistration aligned to sub-pixel accuracy",
                "SAR VV/VH polarization highlights double-bounce scattering from vertical structures",
                "Optical RGB bands provide semantic contextual land-cover classification"
            ]
        }
