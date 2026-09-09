import time
from typing import List, Optional, Dict, Any
from app.tools.base import BaseTool, ToolResult
from app.agent.context import AnalysisContext
from app.tools.optical_sar.model import (
    AnalyticalOpticalSARModel,
    OpticalSARModelAdapter,
)
from app.tools.optical_sar.bigearthnet_adapter import (
    BigEarthNetToolAdapter,
    bigearthnet_tool_adapter,
)
from app.tools.common.evidence import format_evidence


class OpticalSARTool(BaseTool):
    """
    Specialist Tool for Multimodal Cross-Modal Optical + SAR Satellite Analysis.
    Supports both direct imagery analysis and BigEarthNet.txt sample-based resolution.
    """
    name: str = "optical_sar_tool"
    description: str = "Specialist tool for fused cross-modal analysis of co-registered Optical + SAR satellite imagery and BigEarthNet samples."
    supported_tasks: List[str] = ["optical_sar", "optical_sar_fusion"]

    def __init__(
        self,
        adapter: Optional[OpticalSARModelAdapter] = None,
        dataset_adapter: Optional[BigEarthNetToolAdapter] = None,
    ):
        self.adapter = adapter or AnalyticalOpticalSARModel()
        self.dataset_adapter = dataset_adapter or bigearthnet_tool_adapter

    def can_handle(self, context: AnalysisContext) -> bool:
        # Can handle if 2 images provided OR sample_id is present
        has_sample_id = bool(self.dataset_adapter.extract_sample_id_from_context(context.metadata, context.query))
        return context.image_count == 2 or has_sample_id

    async def run(self, context: AnalysisContext) -> ToolResult:
        start = time.perf_counter()

        # Check for BigEarthNet sample identifier in metadata or query
        sample_id = self.dataset_adapter.extract_sample_id_from_context(context.metadata, context.query)

        # Case A: BigEarthNet Sample workflow
        if sample_id is not None:
            resolved = self.dataset_adapter.resolve(sample_id)
            if resolved is None:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                return ToolResult(
                    tool=self.name,
                    status="error",
                    answer=f"BigEarthNet sample ID {sample_id} not found in metadata dataset.",
                    confidence=0.0,
                    evidence=format_evidence(key_observations=[f"Sample ID {sample_id} lookup returned no records."]),
                    structured_output={
                        "task": "optical_sar",
                        "dataset": "BigEarthNet.txt",
                        "sample_id": sample_id,
                        "status": "sample_not_found",
                    },
                    metadata={"dataset": "BigEarthNet.txt", "sample_id": sample_id},
                    models=[self.adapter.name],
                )

            # Subcase A1: Raw imagery available on disk -> Run analytical pipeline
            if resolved.status == "imagery_available" and resolved.s1_actual_path and resolved.s2_actual_path:
                result = self.adapter.predict(
                    query=context.query,
                    optical_path=resolved.s2_actual_path,
                    sar_path=resolved.s1_actual_path,
                    output_dir=context.output_dir,
                    context=context,
                )
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                evidence = format_evidence(
                    visual_artifacts=result.get("visual_artifacts", []),
                    metrics=result.get("fusion_metrics", {}),
                    key_observations=result.get("observations", []),
                )
                return ToolResult(
                    tool=self.name,
                    status=result.get("status", "success"),
                    answer=f"[BigEarthNet Sample #{sample_id} ({resolved.metadata.country if resolved.metadata else ''})] {result.get('answer', '')}",
                    confidence=result.get("confidence", 0.85),
                    evidence=evidence,
                    structured_output={
                        "task": "optical_sar",
                        "dataset": "BigEarthNet.txt",
                        "sample_id": sample_id,
                        "s1_name": resolved.s1_name,
                        "patch_id": resolved.patch_id,
                        "imagery_status": "imagery_available",
                        "measured_features": result.get("measured_features", {}),
                        "heuristic_inference": result.get("heuristic_inference", {}),
                        "regions": result.get("regions", []),
                        "sample_metadata": resolved.metadata.model_dump() if resolved.metadata else {},
                        "elapsed_ms": round(elapsed_ms, 2),
                    },
                    metadata={
                        "dataset": "BigEarthNet.txt",
                        "sample_id": sample_id,
                        "s1_patch_id": resolved.s1_name,
                        "s2_patch_id": resolved.patch_id,
                        "dataset_status": "BigEarthNet.txt",
                        "imagery_status": "imagery_available",
                    },
                    models=[self.adapter.name],
                )

            # Subcase A2: Metadata only (imagery files not on disk) -> Transparent metadata response
            else:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                sample_meta = resolved.metadata
                answer_text = (
                    f"BigEarthNet sample #{sample_id} metadata retrieved successfully. "
                    f"Location: {sample_meta.country if sample_meta else 'Unknown'} ({sample_meta.season if sample_meta else ''}), "
                    f"Task category: '{sample_meta.category if sample_meta else ''}' ({sample_meta.type if sample_meta else ''}), "
                    f"Ground truth label: '{sample_meta.output if sample_meta else ''}'. "
                    f"Co-registered Sentinel-1 SAR patch: '{resolved.s1_name}', Sentinel-2 Optical patch: '{resolved.patch_id}'. "
                    f"Note: Raw imagery rasters are not present on local disk; operating in metadata-only mode without fabricating image analysis."
                )
                return ToolResult(
                    tool=self.name,
                    status="metadata_only",
                    answer=answer_text,
                    confidence=1.0,
                    evidence=format_evidence(
                        key_observations=[
                            f"Sample #{sample_id} metadata verified in BigEarthNet.txt.parquet",
                            f"Expected Sentinel-1 path: {resolved.s1_expected_path}",
                            f"Expected Sentinel-2 path: {resolved.s2_expected_path}",
                            "Imagery status: metadata_only (imagery directories not configured on disk)",
                        ]
                    ),
                    structured_output={
                        "task": "optical_sar",
                        "dataset": "BigEarthNet.txt",
                        "sample_id": sample_id,
                        "s1_name": resolved.s1_name,
                        "patch_id": resolved.patch_id,
                        "imagery_status": "metadata_only",
                        "expected_paths": {
                            "s1": resolved.s1_expected_path,
                            "s2": resolved.s2_expected_path,
                        },
                        "sample_metadata": sample_meta.model_dump() if sample_meta else {},
                        "elapsed_ms": round(elapsed_ms, 2),
                    },
                    metadata={
                        "dataset": "BigEarthNet.txt",
                        "sample_id": sample_id,
                        "s1_patch_id": resolved.s1_name,
                        "s2_patch_id": resolved.patch_id,
                        "dataset_status": "BigEarthNet.txt",
                        "imagery_status": "metadata_only",
                    },
                    models=[self.adapter.name],
                )

        # Case B: Direct image paths workflow
        optical_path = context.image_paths[0] if len(context.image_paths) > 0 else ""
        sar_path = context.image_paths[1] if len(context.image_paths) > 1 else ""

        result = self.adapter.predict(
            query=context.query,
            optical_path=optical_path,
            sar_path=sar_path,
            output_dir=context.output_dir,
            context=context,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        visual_artifacts = result.get("visual_artifacts", [])
        if not visual_artifacts and optical_path and sar_path:
            visual_artifacts = [optical_path, sar_path]

        evidence = format_evidence(
            visual_artifacts=visual_artifacts,
            metrics=result.get("fusion_metrics", {}),
            key_observations=result.get("observations", []),
        )
        if result.get("overlay_url"):
            evidence["overlay_url"] = result.get("overlay_url")
        if result.get("overlay_path"):
            evidence["overlay_path"] = result.get("overlay_path")

        return ToolResult(
            tool=self.name,
            status=result.get("status", "success"),
            answer=result.get("answer", ""),
            confidence=result.get("confidence", 0.85),
            evidence=evidence,
            structured_output={
                "task": "optical_sar",
                "measured_features": result.get("measured_features", {}),
                "heuristic_inference": result.get("heuristic_inference", {}),
                "regions": result.get("regions", []),
                "fusion_metrics": result.get("fusion_metrics", {}),
                "overlay_path": result.get("overlay_path"),
                "overlay_url": result.get("overlay_url"),
                "visual_artifacts": visual_artifacts,
                "elapsed_ms": round(elapsed_ms, 2),
            },
            metadata={
                "sensor_pair": ["OPTICAL", "SAR"],
                "paths": [optical_path, sar_path],
                "cross_modal_pair": context.cross_modal_pair,
                "acquisition_dates": context.acquisition_dates or [],
            },
            models=[self.adapter.name],
        )
