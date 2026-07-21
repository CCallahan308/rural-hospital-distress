"""Idempotent, cached HTTP download helpers.

These functions are used by the HCRIS and Sheps acquisition scripts.
They skip re-downloading when a valid cached file already exists.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Final

import requests

from src import config
from src.utils import get_logger, is_valid_file

log = get_logger(__name__)

#: Default browser-like User-Agent; some servers reject default urllib UA.
USER_AGENT: Final[str] = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

#: Default request headers.
DEFAULT_HEADERS: Final[dict[str, str]] = {"User-Agent": USER_AGENT}


def resolve_url(url: str, session: requests.Session) -> str:
    """Follow redirects and return the final resolved URL.

    Uses a GET with a 0-byte range request rather than HEAD because
    some servers (e.g. the Sheps Center DLM download manager) only
    honour redirects on GET, returning 200 HTML for HEAD.

    Parameters
    ----------
    url:
        The initial URL to resolve.
    session:
        An open :class:`requests.Session`.
    """
    # Try HEAD first (cheap); fall back to GET if it doesn't redirect.
    resp = session.head(url, headers=DEFAULT_HEADERS, allow_redirects=True, timeout=config.HTTP_TIMEOUT)
    if resp.url != url:
        return resp.url

    # HEAD didn't redirect → try a minimal GET.
    headers = {**DEFAULT_HEADERS, "Range": "bytes=0-0"}
    resp = session.get(url, headers=headers, allow_redirects=True, timeout=config.HTTP_TIMEOUT, stream=True)
    resp.close()
    return resp.url


def filename_from_url(url: str) -> str:
    """Extract a clean filename from a URL, falling back to 'downloaded.bin'."""
    from urllib.parse import unquote, urlparse

    path = urlparse(url).path
    name = unquote(path.rsplit("/", 1)[-1])
    if not name or "." not in name:
        name = name or "downloaded_file"
        if "." not in name:
            name += ".bin"
    return name


def download_file(
    url: str,
    dest_path: str | Path | None = None,
    *,
    dest_dir: str | Path | None = None,
    overwrite: bool = False,
    timeout: int = config.HTTP_TIMEOUT,
) -> Path:
    """Download *url* to disk, skipping if a valid cached file exists.

    The download is atomic: data is written to a ``.part`` temp file
    first and only renamed on success.

    Parameters
    ----------
    url:
        The URL to download.
    dest_path:
        Explicit destination file path. If ``None``, the filename is
        derived from the resolved (post-redirect) URL.
    dest_dir:
        Directory in which to place the file when *dest_path* is not
        given. Defaults to :data:`config.DATA_RAW_DIR`. Ignored if
        *dest_path* is provided.
    overwrite:
        If ``True``, re-download even when a valid cache exists.

    Returns
    -------
    pathlib.Path
        The path to the downloaded (or cached) file.

    Raises
    ------
    ValueError
        If both *dest_path* and *dest_dir* are explicitly set.
    RuntimeError
        If the download fails or produces an empty file.
    """
    if dest_path is not None and dest_dir is not None:
        raise ValueError("Provide either dest_path or dest_dir, not both.")

    target_dir = Path(dest_dir) if dest_dir is not None else config.DATA_RAW_DIR

    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)

    resolved_url = resolve_url(url, session)

    # Determine final destination.
    if dest_path is not None:
        dest = Path(dest_path)
    else:
        dest = target_dir / filename_from_url(resolved_url)

    # Skip if already cached and valid.
    if not overwrite and is_valid_file(dest):
        log.info("Cache hit — skipping download: %s (%.1f KB)", dest.name, dest.stat().st_size / 1024)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    log.info("Downloading: %s → %s", url, dest)
    try:
        with session.get(resolved_url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            downloaded = 0
            with open(tmp_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 16):  # 64 KB
                    if chunk:
                        fh.write(chunk)
                        downloaded += len(chunk)
            mb = downloaded / (1 << 20)
            if mb >= 0.1:
                log.info("Downloaded %s (%.1f MB)", dest.name, mb)
            else:
                log.info("Downloaded %s (%d bytes)", dest.name, downloaded)

        # Atomic rename.
        tmp_path.replace(dest)
    except Exception:
        # Clean up partial download on failure.
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    if not is_valid_file(dest):
        raise RuntimeError(f"Download produced an invalid (too small) file: {dest}")

    return dest


def extract_zip(zip_path: str | Path, dest_dir: str | Path, *, overwrite: bool = False) -> Path:
    """Extract *zip_path* into *dest_dir* (created if missing).

    Parameters
    ----------
    zip_path:
        Path to the ZIP archive.
    dest_dir:
        Directory to extract into.
    overwrite:
        If ``True``, remove *dest_dir* first.
    """
    dest = Path(dest_dir)
    if overwrite and dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.unpack_archive(str(zip_path), str(dest), "zip")
    log.info("Extracted %s → %s", zip_path, dest)
    return dest
