import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from app.core.config import settings


class BigEarthNetConfig(BaseSettings):
    """Configuration for BigEarthNet.txt dataset and imagery roots."""
    BIGEARTHNET_METADATA_PATH: Optional[str] = None
    BIGEARTHNET_S1_ROOT: Optional[str] = None
    BIGEARTHNET_S2_ROOT: Optional[str] = None
    BIGEARTHNET_ENCODED_ROOT: Optional[str] = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="allow",
        case_sensitive=True,
    )

    def get_metadata_path(self) -> Optional[Path]:
        """Auto-detect BigEarthNet.txt.parquet path without hardcoded absolute paths."""
        if self.BIGEARTHNET_METADATA_PATH and self.BIGEARTHNET_METADATA_PATH.strip():
            custom_path = Path(self.BIGEARTHNET_METADATA_PATH.strip())
            return custom_path.resolve() if custom_path.exists() else None

        # Auto-detect candidate relative paths from backend root or data directory
        candidates = [
            settings.DATA_DIR / "bigearthnet" / "BigEarthNet.txt" / "BigEarthNet.txt.parquet",
            settings.BASE_DIR / "data" / "bigearthnet" / "BigEarthNet.txt" / "BigEarthNet.txt.parquet",
            Path("data/bigearthnet/BigEarthNet.txt/BigEarthNet.txt.parquet"),
            Path("backend/data/bigearthnet/BigEarthNet.txt/BigEarthNet.txt.parquet"),
        ]

        for cand in candidates:
            if cand.exists():
                return cand.resolve()
        return None

    def get_s1_root(self) -> Optional[Path]:
        """Retrieve resolved Sentinel-1 imagery directory if present."""
        if self.BIGEARTHNET_S1_ROOT and self.BIGEARTHNET_S1_ROOT.strip():
            p = Path(self.BIGEARTHNET_S1_ROOT.strip())
            return p.resolve() if p.exists() and any(p.iterdir()) else None

        candidates = [
            settings.DATA_DIR / "bigearthnet" / "Sentinel-1",
            settings.DATA_DIR / "bigearthnet" / "S1",
        ]
        for cand in candidates:
            if cand.exists() and any(cand.iterdir()):
                return cand.resolve()
        return None

    def get_s2_root(self) -> Optional[Path]:
        """Retrieve resolved Sentinel-2 imagery directory if present."""
        if self.BIGEARTHNET_S2_ROOT and self.BIGEARTHNET_S2_ROOT.strip():
            p = Path(self.BIGEARTHNET_S2_ROOT.strip())
            return p.resolve() if p.exists() and any(p.iterdir()) else None

        candidates = [
            settings.DATA_DIR / "bigearthnet" / "Sentinel-2",
            settings.DATA_DIR / "bigearthnet" / "S2",
        ]
        for cand in candidates:
            if cand.exists() and any(cand.iterdir()):
                return cand.resolve()
        return None

    def get_status(self) -> str:
        """
        Determine dataset operational status:
          - "not_configured": Parquet metadata file not found.
          - "metadata_only": Parquet metadata exists, but S1/S2 imagery directories are absent/empty.
          - "imagery_available": Both metadata and imagery are present.
        """
        meta_p = self.get_metadata_path()
        if not meta_p or not meta_p.exists():
            return "not_configured"

        s1_p = self.get_s1_root()
        s2_p = self.get_s2_root()

        if s1_p and s2_p:
            return "imagery_available"
        return "metadata_only"


bigearthnet_config = BigEarthNetConfig()
