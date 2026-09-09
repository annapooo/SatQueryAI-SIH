import time
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from app.core.logging import logger
from app.data.bigearthnet.config import bigearthnet_config, BigEarthNetConfig
from app.data.bigearthnet.schemas import (
    BigEarthNetSample,
    BigEarthNetStatusResponse,
    BigEarthNetDatasetInfo,
)


class BigEarthNetDataset:
    """
    High-performance lazy dataset reader for BigEarthNet.txt.parquet.
    Uses PyArrow dataset pushdown scanning to retrieve samples and stats
    without loading the 9.5M+ rows into memory.
    """

    COLUMNS = [
        "ID",
        "s1_name",
        "patch_id",
        "input",
        "output",
        "type",
        "category",
        "split",
        "latitude",
        "longitude",
        "country",
        "season",
        "climate_zone",
    ]

    def __init__(self, config: Optional[BigEarthNetConfig] = None):
        self.config = config or bigearthnet_config
        self._dataset = None
        self._total_rows: Optional[int] = None
        self._cached_info: Optional[BigEarthNetDatasetInfo] = None

    def _get_dataset(self):
        if self._dataset is not None:
            return self._dataset

        path = self.config.get_metadata_path()
        if not path or not path.exists():
            return None

        try:
            import pyarrow.dataset as ds
            self._dataset = ds.dataset(str(path), format="parquet")
            return self._dataset
        except Exception as e:
            logger.error(f"Failed to initialize PyArrow dataset for {path}: {e}")
            return None

    def is_available(self) -> bool:
        """Check if BigEarthNet metadata parquet is accessible."""
        p = self.config.get_metadata_path()
        return p is not None and p.exists()

    def get_total_samples(self) -> int:
        """Return total row count in parquet metadata."""
        if self._total_rows is not None:
            return self._total_rows

        p = self.config.get_metadata_path()
        if not p or not p.exists():
            return 0

        try:
            import pyarrow.parquet as pq
            f = pq.ParquetFile(str(p))
            self._total_rows = int(f.metadata.num_rows)
            return self._total_rows
        except Exception as e:
            logger.error(f"Failed to read parquet metadata row count: {e}")
            return 0

    def get_status(self) -> BigEarthNetStatusResponse:
        """Report dataset and imagery availability status."""
        status_str = self.config.get_status()
        meta_p = self.config.get_metadata_path()
        s1_root = self.config.get_s1_root()
        s2_root = self.config.get_s2_root()

        meta_avail = meta_p is not None and meta_p.exists()
        s1_avail = s1_root is not None and s1_root.exists()
        s2_avail = s2_root is not None and s2_root.exists()

        total = self.get_total_samples() if meta_avail else 0

        if status_str == "not_configured":
            details = "BigEarthNet.txt.parquet metadata file not found. Place BigEarthNet.txt under data/bigearthnet/ or configure BIGEARTHNET_METADATA_PATH."
        elif status_str == "metadata_only":
            details = f"BigEarthNet.txt metadata detected ({total:,} samples). Sentinel-1/Sentinel-2 raw image folders not found on disk; operating in metadata-only mode."
        else:
            details = f"BigEarthNet.txt metadata ({total:,} samples) and imagery directories detected."

        return BigEarthNetStatusResponse(
            status=status_str,
            metadata_available=meta_avail,
            imagery_available=s1_avail and s2_avail,
            metadata_path=str(meta_p) if meta_p else None,
            s1_root=str(s1_root) if s1_root else None,
            s2_root=str(s2_root) if s2_root else None,
            s1_available=s1_avail,
            s2_available=s2_avail,
            total_samples=total if meta_avail else None,
            details=details,
        )

    def get_dataset_info(self) -> BigEarthNetDatasetInfo:
        """Get dataset overview and representative categories/splits."""
        if self._cached_info is not None:
            return self._cached_info

        status_resp = self.get_status()
        if not self.is_available():
            return BigEarthNetDatasetInfo(
                status="not_configured",
                total_samples=0,
                splits={},
                sample_categories=[],
                sample_types=[],
                countries=[],
                seasons=[],
                metadata_path=None,
            )

        total = self.get_total_samples()
        # Scan a fast representative sample (e.g. 500 rows) for vocabulary
        categories, types, countries, seasons = set(), set(), set(), set()
        splits_dist = {"train": 0, "val": 0, "test": 0}

        try:
            samples = self.get_samples(limit=200)
            for s in samples:
                if s.category:
                    categories.add(s.category)
                if s.type:
                    types.add(s.type)
                if s.country:
                    countries.add(s.country)
                if s.season:
                    seasons.add(s.season)
        except Exception as e:
            logger.warning(f"Could not scan representative sample vocabulary: {e}")

        self._cached_info = BigEarthNetDatasetInfo(
            status=status_resp.status,
            total_samples=total,
            splits=splits_dist,
            sample_categories=sorted(list(categories)),
            sample_types=sorted(list(types)),
            countries=sorted(list(countries)),
            seasons=sorted(list(seasons)),
            metadata_path=status_resp.metadata_path,
        )
        return self._cached_info

    def _row_to_sample(self, row: Dict[str, Any]) -> BigEarthNetSample:
        row_id = row.get("ID") if "ID" in row else row.get("id", 0)
        return BigEarthNetSample(
            id=int(row_id),
            s1_name=str(row.get("s1_name", "")),
            patch_id=str(row.get("patch_id", "")),
            input=str(row.get("input", "")),
            output=str(row.get("output", "")),
            type=str(row.get("type", "")),
            category=str(row.get("category", "")),
            split=str(row.get("split", "")),
            latitude=float(row["latitude"]) if row.get("latitude") is not None else None,
            longitude=float(row["longitude"]) if row.get("longitude") is not None else None,
            country=str(row.get("country")) if row.get("country") else None,
            season=str(row.get("season")) if row.get("season") else None,
            climate_zone=str(row.get("climate_zone")) if row.get("climate_zone") else None,
        )

    def get_sample(self, sample_id: Union[int, str]) -> Optional[BigEarthNetSample]:
        """Fetch a single sample by its integer ID."""
        ds_obj = self._get_dataset()
        if ds_obj is None:
            return None

        try:
            import pyarrow.dataset as ds
            int_id = int(sample_id)
            scanner = ds_obj.scanner(
                filter=ds.field("ID") == int_id,
                columns=self.COLUMNS,
                batch_size=100,
            )
            table = scanner.head(1)
            pylist = table.to_pylist()
            if pylist:
                return self._row_to_sample(pylist[0])
            return None
        except Exception as e:
            logger.error(f"Error fetching BigEarthNet sample {sample_id}: {e}")
            return None

    def get_samples(
        self,
        split: Optional[str] = None,
        country: Optional[str] = None,
        season: Optional[str] = None,
        climate_zone: Optional[str] = None,
        task_type: Optional[str] = None,
        category: Optional[str] = None,
        limit: int = 10,
    ) -> List[BigEarthNetSample]:
        """Query and filter BigEarthNet samples lazily."""
        ds_obj = self._get_dataset()
        if ds_obj is None:
            return []

        try:
            import pyarrow.dataset as ds
            conditions = []
            if split:
                conditions.append(ds.field("split") == split.strip().lower())
            if country:
                conditions.append(ds.field("country") == country.strip())
            if season:
                conditions.append(ds.field("season") == season.strip())
            if climate_zone:
                conditions.append(ds.field("climate_zone") == climate_zone.strip())
            if task_type:
                conditions.append(ds.field("type") == task_type.strip())
            if category:
                conditions.append(ds.field("category") == category.strip())

            compound_filter = None
            for c in conditions:
                compound_filter = c if compound_filter is None else (compound_filter & c)

            scanner = ds_obj.scanner(
                filter=compound_filter,
                columns=self.COLUMNS,
                batch_size=max(10, min(limit * 2, 500)),
            )
            safe_limit = max(1, min(limit, 100))
            table = scanner.head(safe_limit)
            return [self._row_to_sample(r) for r in table.to_pylist()]
        except Exception as e:
            logger.error(f"Error filtering BigEarthNet samples: {e}")
            return []

    def find_by_patch_id(self, patch_id: str, limit: int = 10) -> List[BigEarthNetSample]:
        """Find samples referencing a specific Sentinel-2 patch ID."""
        ds_obj = self._get_dataset()
        if ds_obj is None:
            return []

        try:
            import pyarrow.dataset as ds
            scanner = ds_obj.scanner(
                filter=ds.field("patch_id") == patch_id.strip(),
                columns=self.COLUMNS,
                batch_size=100,
            )
            table = scanner.head(max(1, min(limit, 100)))
            return [self._row_to_sample(r) for r in table.to_pylist()]
        except Exception as e:
            logger.error(f"Error finding by patch_id {patch_id}: {e}")
            return []

    def find_by_s1_name(self, s1_name: str, limit: int = 10) -> List[BigEarthNetSample]:
        """Find samples referencing a specific Sentinel-1 patch name."""
        ds_obj = self._get_dataset()
        if ds_obj is None:
            return []

        try:
            import pyarrow.dataset as ds
            scanner = ds_obj.scanner(
                filter=ds.field("s1_name") == s1_name.strip(),
                columns=self.COLUMNS,
                batch_size=100,
            )
            table = scanner.head(max(1, min(limit, 100)))
            return [self._row_to_sample(r) for r in table.to_pylist()]
        except Exception as e:
            logger.error(f"Error finding by s1_name {s1_name}: {e}")
            return []


# Global dataset instance
bigearthnet_dataset = BigEarthNetDataset()
