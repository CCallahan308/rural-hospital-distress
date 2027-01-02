"""Download CMS's Provider of Services file, which gives the city of every CCN."""

from __future__ import annotations

from pathlib import Path

from src import config
from src.data.download import download_file

#: Cached file under /data/raw/.
POS_PATH = config.DATA_RAW_DIR / "provider_of_services" / "provider_of_services.csv"


def download_pos(*, overwrite: bool = False) -> Path:
    """Download the Provider of Services file unless a valid copy is cached."""
    return download_file(config.POS_URL, dest_path=POS_PATH, overwrite=overwrite)


if __name__ == "__main__":
    download_pos()
