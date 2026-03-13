"""Tests for the s3_get() parallel chunked download function."""

from pathlib import Path
from unittest.mock import patch

import pytest

from huggingface_hub.errors import S3DownloadError
from huggingface_hub.utils._s3 import S3ChunkResult, s3_get


FAKE_S3_URL = "https://my-bucket.s3.us-east-1.amazonaws.com/models/file.bin"

# 64 MB chunk size (matching the default constant)
CHUNK_SIZE = 64 * 1024 * 1024


def _make_mock_chunk_download(*, fail_on_chunk: int | None = None, short_bytes_on_chunk: int | None = None):
    """Return a mock _download_s3_chunk that writes the expected bytes to disk.

    Args:
        fail_on_chunk: If set, raise S3DownloadError when this chunk index is processed.
        short_bytes_on_chunk: If set, write 1 fewer byte than expected for this chunk index
            (to simulate size-mismatch after assembly).
    """

    def mock_chunk_download(**kwargs):
        chunk_index = kwargs["chunk_index"]

        if fail_on_chunk is not None and chunk_index == fail_on_chunk:
            raise S3DownloadError(f"Simulated failure on chunk {chunk_index}")

        expected_bytes = kwargs["end_byte"] - kwargs["start_byte"] + 1
        write_bytes = expected_bytes
        if short_bytes_on_chunk is not None and chunk_index == short_bytes_on_chunk:
            write_bytes = expected_bytes - 1

        kwargs["chunk_path"].write_bytes(b"\x00" * write_bytes)
        if kwargs.get("progress_callback"):
            kwargs["progress_callback"](write_bytes)

        return S3ChunkResult(
            chunk_index=chunk_index,
            start_byte=kwargs["start_byte"],
            end_byte=kwargs["end_byte"],
            bytes_downloaded=write_bytes,
        )

    return mock_chunk_download


@patch("huggingface_hub.utils._s3._download_s3_chunk")
class TestS3Get:
    """Tests for huggingface_hub.utils._s3.s3_get."""

    # ------------------------------------------------------------------
    # 1. Basic download: 200 MB -> 4 chunks (3x64MB + 1x8MB)
    # ------------------------------------------------------------------
    def test_basic_download(self, mock_download, tmp_path: Path):
        file_size = 200 * 1024 * 1024  # 200 MB
        dest = tmp_path / "file.bin"

        mock_download.side_effect = _make_mock_chunk_download()

        s3_get(url=FAKE_S3_URL, incomplete_path=dest, expected_size=file_size)

        # 4 calls: chunks 0..2 are 64 MB each, chunk 3 is 8 MB
        assert mock_download.call_count == 4

        # Verify byte ranges
        calls_by_index = {}
        for call in mock_download.call_args_list:
            kw = call.kwargs
            calls_by_index[kw["chunk_index"]] = (kw["start_byte"], kw["end_byte"])

        assert calls_by_index[0] == (0, CHUNK_SIZE - 1)
        assert calls_by_index[1] == (CHUNK_SIZE, 2 * CHUNK_SIZE - 1)
        assert calls_by_index[2] == (2 * CHUNK_SIZE, 3 * CHUNK_SIZE - 1)
        assert calls_by_index[3] == (3 * CHUNK_SIZE, file_size - 1)

        # Final file has correct size
        assert dest.stat().st_size == file_size

        # Chunk files cleaned up
        chunk_files = list(tmp_path.glob("*.chunk_*"))
        assert chunk_files == []

    # ------------------------------------------------------------------
    # 2. Resume support: pre-create 2 of 4 chunk files
    # ------------------------------------------------------------------
    def test_resume_support(self, mock_download, tmp_path: Path):
        file_size = 256 * 1024 * 1024  # 256 MB -> 4 chunks of 64 MB each
        dest = tmp_path / "file.bin"

        # Pre-create chunks 0 and 1 with correct sizes
        for idx in range(2):
            chunk_path = tmp_path / f"file.bin.chunk_{idx}"
            chunk_path.write_bytes(b"\x00" * CHUNK_SIZE)

        mock_download.side_effect = _make_mock_chunk_download()

        s3_get(url=FAKE_S3_URL, incomplete_path=dest, expected_size=file_size)

        # Only chunks 2 and 3 should be downloaded
        assert mock_download.call_count == 2
        downloaded_indices = {call.kwargs["chunk_index"] for call in mock_download.call_args_list}
        assert downloaded_indices == {2, 3}

        # Final file correct
        assert dest.stat().st_size == file_size

        # Chunk files cleaned up
        assert list(tmp_path.glob("*.chunk_*")) == []

    # ------------------------------------------------------------------
    # 3. Corrupt chunk file on resume: wrong-size chunk is deleted and re-downloaded
    # ------------------------------------------------------------------
    def test_corrupt_chunk_redownloaded(self, mock_download, tmp_path: Path):
        file_size = 256 * 1024 * 1024  # 4 chunks
        dest = tmp_path / "file.bin"

        # Pre-create chunk 0 with correct size, chunk 1 with wrong size
        (tmp_path / "file.bin.chunk_0").write_bytes(b"\x00" * CHUNK_SIZE)
        (tmp_path / "file.bin.chunk_1").write_bytes(b"\x00" * 100)  # corrupt

        mock_download.side_effect = _make_mock_chunk_download()

        s3_get(url=FAKE_S3_URL, incomplete_path=dest, expected_size=file_size)

        # Chunks 1, 2, 3 should be downloaded (1 was corrupt)
        assert mock_download.call_count == 3
        downloaded_indices = {call.kwargs["chunk_index"] for call in mock_download.call_args_list}
        assert downloaded_indices == {1, 2, 3}

        assert dest.stat().st_size == file_size
        assert list(tmp_path.glob("*.chunk_*")) == []

    # ------------------------------------------------------------------
    # 4. All chunks already exist: no downloads needed
    # ------------------------------------------------------------------
    def test_all_chunks_exist(self, mock_download, tmp_path: Path):
        file_size = 256 * 1024 * 1024  # 4 chunks of 64 MB
        dest = tmp_path / "file.bin"

        # Pre-create all 4 chunks
        for idx in range(4):
            chunk_path = tmp_path / f"file.bin.chunk_{idx}"
            chunk_path.write_bytes(b"\x00" * CHUNK_SIZE)

        s3_get(url=FAKE_S3_URL, incomplete_path=dest, expected_size=file_size)

        mock_download.assert_not_called()
        assert dest.stat().st_size == file_size
        assert list(tmp_path.glob("*.chunk_*")) == []

    # ------------------------------------------------------------------
    # 5. Chunk failure: S3DownloadError propagated, chunk files cleaned up
    # ------------------------------------------------------------------
    def test_chunk_failure(self, mock_download, tmp_path: Path):
        file_size = 200 * 1024 * 1024
        dest = tmp_path / "file.bin"

        mock_download.side_effect = _make_mock_chunk_download(fail_on_chunk=2)

        with pytest.raises(S3DownloadError, match="Failed to download"):
            s3_get(url=FAKE_S3_URL, incomplete_path=dest, expected_size=file_size)

        # Chunk files from the failed attempt should be cleaned up
        # (only chunks that were in chunks_to_download get cleaned)
        chunk_files = list(tmp_path.glob("*.chunk_*"))
        assert chunk_files == []

    # ------------------------------------------------------------------
    # 6. File size mismatch after assembly
    # ------------------------------------------------------------------
    def test_file_size_mismatch_after_assembly(self, mock_download, tmp_path: Path):
        file_size = 200 * 1024 * 1024
        dest = tmp_path / "file.bin"

        # Chunk 3 writes 1 byte fewer than expected, causing size mismatch
        mock_download.side_effect = _make_mock_chunk_download(short_bytes_on_chunk=3)

        with pytest.raises(S3DownloadError, match="Assembled file size mismatch"):
            s3_get(url=FAKE_S3_URL, incomplete_path=dest, expected_size=file_size)

        # The assembled file should be removed on mismatch
        assert not dest.exists()

    # ------------------------------------------------------------------
    # 7. expected_size=None raises immediately
    # ------------------------------------------------------------------
    def test_expected_size_none(self, mock_download, tmp_path: Path):
        dest = tmp_path / "file.bin"

        with pytest.raises(S3DownloadError, match="Cannot perform parallel chunked download"):
            s3_get(url=FAKE_S3_URL, incomplete_path=dest, expected_size=None)

        mock_download.assert_not_called()

    # ------------------------------------------------------------------
    # 8. Single chunk file (file smaller than chunk_size)
    # ------------------------------------------------------------------
    def test_single_chunk(self, mock_download, tmp_path: Path):
        file_size = 10 * 1024 * 1024  # 10 MB -> 1 chunk
        dest = tmp_path / "file.bin"

        mock_download.side_effect = _make_mock_chunk_download()

        s3_get(url=FAKE_S3_URL, incomplete_path=dest, expected_size=file_size)

        assert mock_download.call_count == 1
        kw = mock_download.call_args_list[0].kwargs
        assert kw["start_byte"] == 0
        assert kw["end_byte"] == file_size - 1

        assert dest.stat().st_size == file_size
        assert list(tmp_path.glob("*.chunk_*")) == []
