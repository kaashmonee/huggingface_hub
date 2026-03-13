"""Utilities for parallel chunked downloads from S3 pre-signed URLs.

This module provides XET-like download speeds for files served from S3 by splitting
them into byte-range chunks and downloading in parallel using httpx (already a dependency).
No boto3 required -- pre-signed URLs work with plain HTTP Range requests.
"""

import logging
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import httpx

from huggingface_hub import constants
from huggingface_hub.errors import S3DownloadError
from huggingface_hub.utils.tqdm import _get_progress_bar_context


logger = logging.getLogger(__name__)

# Sub-chunk size for streaming within a single chunk download (1 MB)
_S3_STREAM_CHUNK_SIZE = 1 * 1024 * 1024

# Status codes that are retriable
_RETRIABLE_STATUS_CODES = (429, 500, 502, 503, 504)

# S3 URL patterns
# Pattern 1: https://{bucket}.s3.amazonaws.com/{key}
# Pattern 2: https://{bucket}.s3.{region}.amazonaws.com/{key}
# Pattern 3: https://s3.{region}.amazonaws.com/{bucket}/{key}
# Pattern 4: https://s3.amazonaws.com/{bucket}/{key}
_S3_VIRTUAL_HOSTED_PATTERN = re.compile(
    r"^https?://(?P<bucket>[a-z0-9][a-z0-9.\-]{1,61}[a-z0-9])\.s3(?:\.(?P<region>[a-z0-9-]+))?\.amazonaws\.com/(?P<key>.+?)(?:\?.*)?$"
)
_S3_PATH_STYLE_PATTERN = re.compile(
    r"^https?://s3(?:\.(?P<region>[a-z0-9-]+))?\.amazonaws\.com/(?P<bucket>[a-z0-9][a-z0-9.\-]{1,61}[a-z0-9])/(?P<key>.+?)(?:\?.*)?$"
)

_DEFAULT_REGION = "us-east-1"


@dataclass(frozen=True)
class S3FileInfo:
    """Parsed S3 location from a redirect URL."""

    bucket: str
    key: str
    region: str  # e.g. "us-east-1"
    original_url: str  # full pre-signed URL


@dataclass(frozen=True)
class S3ChunkResult:
    """Result of downloading a single chunk."""

    chunk_index: int
    start_byte: int
    end_byte: int
    bytes_downloaded: int


def is_s3_url(url: str) -> bool:
    """Return True if the URL points to an S3 object.

    Matches virtual-hosted-style and path-style S3 URLs:
    - https://{bucket}.s3.amazonaws.com/{key}
    - https://{bucket}.s3.{region}.amazonaws.com/{key}
    - https://s3.{region}.amazonaws.com/{bucket}/{key}
    - https://s3.amazonaws.com/{bucket}/{key}
    """
    return bool(_S3_VIRTUAL_HOSTED_PATTERN.match(url) or _S3_PATH_STYLE_PATTERN.match(url))


def parse_s3_url(url: str) -> S3FileInfo:
    """Extract bucket, key, and region from an S3 URL.

    Args:
        url: A pre-signed or plain S3 URL.

    Returns:
        S3FileInfo with bucket, key, region, and original URL.

    Raises:
        ValueError: If the URL does not match any known S3 pattern.
    """
    match = _S3_VIRTUAL_HOSTED_PATTERN.match(url)
    if match:
        return S3FileInfo(
            bucket=match.group("bucket"),
            key=match.group("key"),
            region=match.group("region") or _DEFAULT_REGION,
            original_url=url,
        )

    match = _S3_PATH_STYLE_PATTERN.match(url)
    if match:
        return S3FileInfo(
            bucket=match.group("bucket"),
            key=match.group("key"),
            region=match.group("region") or _DEFAULT_REGION,
            original_url=url,
        )

    raise ValueError(
        f"URL does not match any known S3 pattern: {url}\n"
        "Expected one of:\n"
        "  https://{bucket}.s3.amazonaws.com/{key}\n"
        "  https://{bucket}.s3.{region}.amazonaws.com/{key}\n"
        "  https://s3.{region}.amazonaws.com/{bucket}/{key}\n"
        "  https://s3.amazonaws.com/{bucket}/{key}"
    )


def _download_s3_chunk(
    *,
    url: str,
    start_byte: int,
    end_byte: int,
    chunk_path: Path,
    chunk_index: int,
    max_retries: int = 5,
    base_wait_time: float = 1.0,
    progress_callback: Optional[Callable[[int], None]] = None,
) -> S3ChunkResult:
    """Download a single byte-range chunk from an S3 pre-signed URL.

    Uses HTTP Range requests with exponential backoff retry on transient failures.

    Args:
        url: Pre-signed S3 URL.
        start_byte: Start of byte range (inclusive).
        end_byte: End of byte range (inclusive).
        chunk_path: Path to write the chunk data.
        chunk_index: Index of this chunk (for logging/results).
        max_retries: Maximum number of retry attempts.
        base_wait_time: Initial wait time in seconds (doubles each retry, capped at 8s).
        progress_callback: Called with incremental byte counts as data is received.

    Returns:
        S3ChunkResult with download details.

    Raises:
        S3DownloadError: If download fails after all retries or on non-retriable error.
    """
    expected_bytes = end_byte - start_byte + 1
    headers = {"Range": f"bytes={start_byte}-{end_byte}"}

    sleep_time = base_wait_time
    last_exception: Optional[Exception] = None

    for attempt in range(max_retries + 1):
        if attempt > 0:
            logger.warning(
                "Retrying S3 chunk %d (attempt %d/%d) after %.1fs...",
                chunk_index,
                attempt + 1,
                max_retries + 1,
                sleep_time,
            )
            time.sleep(sleep_time)
            sleep_time = min(8.0, sleep_time * 2)

        try:
            with httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0)) as client:
                with client.stream("GET", url, headers=headers) as response:
                    if response.status_code in _RETRIABLE_STATUS_CODES:
                        last_exception = S3DownloadError(
                            f"S3 returned status {response.status_code} for chunk {chunk_index}"
                        )
                        continue

                    if response.status_code not in (200, 206):
                        raise S3DownloadError(
                            f"S3 returned non-retriable status {response.status_code} for chunk {chunk_index}. "
                            f"Response: {response.text[:200] if hasattr(response, 'text') else 'N/A'}"
                        )

                    bytes_downloaded = 0
                    with chunk_path.open("wb") as f:
                        for data in response.iter_bytes(chunk_size=_S3_STREAM_CHUNK_SIZE):
                            if data:
                                f.write(data)
                                bytes_downloaded += len(data)
                                if progress_callback is not None:
                                    progress_callback(len(data))

            if bytes_downloaded != expected_bytes:
                raise S3DownloadError(
                    f"Chunk {chunk_index}: expected {expected_bytes} bytes but received {bytes_downloaded}"
                )

            return S3ChunkResult(
                chunk_index=chunk_index,
                start_byte=start_byte,
                end_byte=end_byte,
                bytes_downloaded=bytes_downloaded,
            )

        except S3DownloadError:
            raise
        except (httpx.TimeoutException, httpx.NetworkError) as e:
            last_exception = e
            continue

    raise S3DownloadError(
        f"Failed to download chunk {chunk_index} after {max_retries + 1} attempts. Last error: {last_exception}"
    )


def s3_get(
    *,
    url: str,
    incomplete_path: Path,
    expected_size: Optional[int] = None,
    displayed_filename: Optional[str] = None,
    tqdm_class=None,
    _tqdm_bar=None,
) -> None:
    """Download a file from S3 using parallel chunked transfers.

    Splits the file into byte-range chunks and downloads them in parallel using a
    thread pool. Supports resume from prior interrupted downloads via chunk files.

    Args:
        url: Pre-signed S3 URL.
        incomplete_path: Path to write the final assembled file.
        expected_size: Expected file size in bytes. Required for chunked download.
        displayed_filename: Filename to show in progress bar.
        tqdm_class: Custom tqdm class for progress bar.
        _tqdm_bar: Existing tqdm bar to update (for aggregated progress).
    """
    if expected_size is None or expected_size <= 0:
        raise S3DownloadError("Cannot perform parallel chunked download without known file size.")

    chunk_size = constants.S3_DOWNLOAD_CHUNK_SIZE
    max_workers = constants.S3_DOWNLOAD_MAX_WORKERS

    # Compute chunk boundaries
    chunks: list[tuple[int, int, int]] = []  # (index, start, end)
    idx = 0
    for start in range(0, expected_size, chunk_size):
        end = min(start + chunk_size - 1, expected_size - 1)
        chunks.append((idx, start, end))
        idx += 1

    # Determine chunk file paths and check for resume
    chunk_paths: list[Path] = []
    already_downloaded = 0
    chunks_to_download: list[tuple[int, int, int]] = []

    for chunk_idx, start, end in chunks:
        chunk_path = incomplete_path.parent / f"{incomplete_path.name}.chunk_{chunk_idx}"
        chunk_paths.append(chunk_path)
        expected_chunk_bytes = end - start + 1

        if chunk_path.exists() and chunk_path.stat().st_size == expected_chunk_bytes:
            already_downloaded += expected_chunk_bytes
            logger.debug("Chunk %d already downloaded, skipping.", chunk_idx)
        else:
            # Remove partial/corrupt chunk file
            chunk_path.unlink(missing_ok=True)
            chunks_to_download.append((chunk_idx, start, end))

    if not chunks_to_download:
        logger.debug("All chunks already downloaded. Assembling file.")
    else:
        logger.debug(
            "Downloading %d/%d chunks (%d bytes already downloaded).",
            len(chunks_to_download),
            len(chunks),
            already_downloaded,
        )

        # Thread-safe progress update
        lock = threading.Lock()

        progress_cm = _get_progress_bar_context(
            desc=displayed_filename or "Downloading",
            log_level=logger.getEffectiveLevel(),
            total=expected_size,
            initial=already_downloaded,
            name="huggingface_hub.s3_get",
            tqdm_class=tqdm_class,
            _tqdm_bar=_tqdm_bar,
        )

        with progress_cm as progress:

            def _progress_callback(nbytes: int) -> None:
                with lock:
                    progress.update(nbytes)

            errors: list[Exception] = []

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {}
                for chunk_idx, start, end in chunks_to_download:
                    chunk_path = chunk_paths[chunk_idx]
                    future = executor.submit(
                        _download_s3_chunk,
                        url=url,
                        start_byte=start,
                        end_byte=end,
                        chunk_path=chunk_path,
                        chunk_index=chunk_idx,
                        progress_callback=_progress_callback,
                    )
                    futures[future] = chunk_idx

                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as e:
                        errors.append(e)
                        # Cancel remaining futures on first error
                        for f in futures:
                            f.cancel()
                        break

            if errors:
                # Clean up chunk files from this failed attempt
                for chunk_idx, _, _ in chunks_to_download:
                    chunk_paths[chunk_idx].unlink(missing_ok=True)
                raise S3DownloadError(
                    f"Failed to download {len(errors)} chunk(s). First error: {errors[0]}"
                ) from errors[0]

    # Assemble chunks into final file
    logger.debug("Assembling %d chunks into %s", len(chunks), incomplete_path)
    with incomplete_path.open("wb") as out:
        for chunk_path in chunk_paths:
            with chunk_path.open("rb") as chunk_file:
                shutil.copyfileobj(chunk_file, out)

    # Verify final size
    actual_size = incomplete_path.stat().st_size
    if actual_size != expected_size:
        incomplete_path.unlink(missing_ok=True)
        raise S3DownloadError(
            f"Assembled file size mismatch: expected {expected_size} bytes but got {actual_size}. "
            f"Please retry with force_download=True."
        )

    # Clean up chunk files
    for chunk_path in chunk_paths:
        chunk_path.unlink(missing_ok=True)

    logger.debug("S3 parallel download complete: %s (%d bytes)", incomplete_path, expected_size)
