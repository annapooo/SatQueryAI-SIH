from pathlib import Path
from typing import Optional, Union, Dict, Any, List
from app.data.bigearthnet.config import bigearthnet_config, BigEarthNetConfig
from app.data.bigearthnet.schemas import (
    BigEarthNetSample,
    ResolvedSample,
)
from app.data.bigearthnet.dataset import bigearthnet_dataset, BigEarthNetDataset


class BigEarthNetResolver:
    """
    Resolves BigEarthNet samples to Sentinel-1 SAR and Sentinel-2 optical imagery paths.
    Explicitly distinguishes between 'metadata_only' and 'imagery_available'.
    """

    def __init__(
        self,
        dataset: Optional[BigEarthNetDataset] = None,
        config: Optional[BigEarthNetConfig] = None,
    ):
        self.dataset = dataset or bigearthnet_dataset
        self.config = config or bigearthnet_config

    def resolve_sample(self, sample_id_or_sample: Union[int, str, BigEarthNetSample]) -> Optional[ResolvedSample]:
        """
        Resolve sample metadata and determine image availability on disk.
        """
        if isinstance(sample_id_or_sample, BigEarthNetSample):
            sample = sample_id_or_sample
        else:
            sample = self.dataset.get_sample(sample_id_or_sample)

        if sample is None:
            return None

        s1_root = self.config.get_s1_root() or Path("data/bigearthnet/Sentinel-1")
        s2_root = self.config.get_s2_root() or Path("data/bigearthnet/Sentinel-2")

        # Standard BigEarthNet folder conventions
        s1_expected = s1_root / sample.s1_name
        s2_expected = s2_root / sample.patch_id

        s1_actual = None
        s2_actual = None

        # Check for actual raster files (e.g. GeoTIFF / PNG / subfolder bands)
        if s1_expected.exists():
            if s1_expected.is_file():
                s1_actual = str(s1_expected.resolve())
            elif s1_expected.is_dir():
                # Search for single composite or VV band
                rasters = list(s1_expected.glob("*.tif*")) + list(s1_expected.glob("*.png"))
                if rasters:
                    s1_actual = str(rasters[0].resolve())
                else:
                    s1_actual = str(s1_expected.resolve())

        if s2_expected.exists():
            if s2_expected.is_file():
                s2_actual = str(s2_expected.resolve())
            elif s2_expected.is_dir():
                rasters = list(s2_expected.glob("*.tif*")) + list(s2_expected.glob("*.png"))
                if rasters:
                    s2_actual = str(rasters[0].resolve())
                else:
                    s2_actual = str(s2_expected.resolve())

        is_imagery_avail = bool(s1_actual and s2_actual)

        return ResolvedSample(
            sample_id=sample.id,
            s1_name=sample.s1_name,
            patch_id=sample.patch_id,
            status="imagery_available" if is_imagery_avail else "metadata_only",
            s1_expected_path=str(s1_expected),
            s2_expected_path=str(s2_expected),
            s1_actual_path=s1_actual,
            s2_actual_path=s2_actual,
            metadata=sample,
        )


bigearthnet_resolver = BigEarthNetResolver()
