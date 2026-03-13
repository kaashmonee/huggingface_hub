from contextlib import contextmanager
from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest

from huggingface_hub.errors import S3DownloadError
from huggingface_hub.utils._s3 import S3ChunkResult, _download_s3_chunk


_FAKE_URL = "https://my-bucket.s3.us-east-1.amazonaws.com/some/key?X-Amz-Signature=abc"


def _make_mock_response(*, status_code=206, chunks=None, text=""):
    """Build a mock httpx response suitable for ``client.stream()``."""
    response = MagicMock()
    response.status_code = status_code
    response.text = text

    if chunks is not None:
        response.iter_bytes = Mock(return_value=iter(chunks))

    return response


@contextmanager
def _patch_httpx_client(responses):
    """Patch ``httpx.Client`` so that successive ``client.stream()`` calls yield *responses* in order.

    Each element of *responses* is either:
    - a mock response object (returned via the stream context manager), or
    - an exception instance (raised when entering the stream context manager).
    """
    response_iter = iter(responses)

    client_instance = MagicMock()

    @contextmanager
    def _stream_side_effect(*args, **kwargs):
        resp = next(response_iter)
        if isinstance(resp, BaseException):
            raise resp
        yield resp

    client_instance.stream = Mock(side_effect=_stream_side_effect)

    # httpx.Client() used as a context manager: __enter__ returns the instance
    client_cm = MagicMock()
    client_cm.__enter__ = Mock(return_value=client_instance)
    client_cm.__exit__ = Mock(return_value=False)

    with patch("huggingface_hub.utils._s3.httpx.Client", return_value=client_cm):
        yield client_instance


class TestS3ChunkDownload:
    """Tests for ``_download_s3_chunk``."""

    # ------------------------------------------------------------------
    # 1. Successful download
    # ------------------------------------------------------------------
    def test_successful_download(self, tmp_path):
        """A single 206 response writes the correct bytes and returns the expected result."""
        data = b"A" * 1024
        chunk_path = tmp_path / "chunk_0"

        resp = _make_mock_response(status_code=206, chunks=[data])

        with _patch_httpx_client([resp]):
            result = _download_s3_chunk(
                url=_FAKE_URL,
                start_byte=0,
                end_byte=1023,
                chunk_path=chunk_path,
                chunk_index=0,
            )

        assert chunk_path.read_bytes() == data
        assert isinstance(result, S3ChunkResult)
        assert result.chunk_index == 0
        assert result.start_byte == 0
        assert result.end_byte == 1023
        assert result.bytes_downloaded == 1024

    # ------------------------------------------------------------------
    # 2. Progress callback
    # ------------------------------------------------------------------
    def test_progress_callback(self, tmp_path):
        """``progress_callback`` is invoked with incremental byte counts that sum to the total."""
        chunk_a = b"X" * 512
        chunk_b = b"Y" * 512
        chunk_path = tmp_path / "chunk_0"

        resp = _make_mock_response(status_code=206, chunks=[chunk_a, chunk_b])
        recorded = []

        with _patch_httpx_client([resp]):
            _download_s3_chunk(
                url=_FAKE_URL,
                start_byte=0,
                end_byte=1023,
                chunk_path=chunk_path,
                chunk_index=0,
                progress_callback=lambda n: recorded.append(n),
            )

        assert recorded == [512, 512]
        assert sum(recorded) == 1024

    # ------------------------------------------------------------------
    # 3. Retry on 503
    # ------------------------------------------------------------------
    def test_retry_on_503(self, tmp_path):
        """A 503 on the first attempt is retried and the second 206 succeeds."""
        data = b"Z" * 256
        chunk_path = tmp_path / "chunk_1"

        resp_503 = _make_mock_response(status_code=503)
        resp_206 = _make_mock_response(status_code=206, chunks=[data])

        with _patch_httpx_client([resp_503, resp_206]):
            result = _download_s3_chunk(
                url=_FAKE_URL,
                start_byte=0,
                end_byte=255,
                chunk_path=chunk_path,
                chunk_index=1,
                max_retries=2,
                base_wait_time=0.0,
            )

        assert result.bytes_downloaded == 256
        assert chunk_path.read_bytes() == data

    # ------------------------------------------------------------------
    # 4. Non-retriable error (403)
    # ------------------------------------------------------------------
    def test_non_retriable_error_403(self, tmp_path):
        """A 403 raises ``S3DownloadError`` immediately without retrying."""
        chunk_path = tmp_path / "chunk_0"

        resp_403 = _make_mock_response(status_code=403, text="Forbidden")

        with _patch_httpx_client([resp_403]):
            with pytest.raises(S3DownloadError, match="non-retriable status 403"):
                _download_s3_chunk(
                    url=_FAKE_URL,
                    start_byte=0,
                    end_byte=99,
                    chunk_path=chunk_path,
                    chunk_index=0,
                    max_retries=3,
                    base_wait_time=0.0,
                )

    # ------------------------------------------------------------------
    # 5. Retries exhausted
    # ------------------------------------------------------------------
    def test_retries_exhausted(self, tmp_path):
        """When all attempts return 503, ``S3DownloadError`` is raised after exhausting retries."""
        chunk_path = tmp_path / "chunk_0"

        # max_retries=2 means 3 total attempts (initial + 2 retries)
        responses = [_make_mock_response(status_code=503) for _ in range(3)]

        with _patch_httpx_client(responses):
            with pytest.raises(S3DownloadError, match="Failed to download chunk 0 after 3 attempts"):
                _download_s3_chunk(
                    url=_FAKE_URL,
                    start_byte=0,
                    end_byte=99,
                    chunk_path=chunk_path,
                    chunk_index=0,
                    max_retries=2,
                    base_wait_time=0.0,
                )

    # ------------------------------------------------------------------
    # 6. Network error retry
    # ------------------------------------------------------------------
    def test_network_error_retry(self, tmp_path):
        """An ``httpx.NetworkError`` on the first attempt is retried and the second attempt succeeds."""
        data = b"N" * 128
        chunk_path = tmp_path / "chunk_2"

        network_err = httpx.NetworkError("connection reset")
        resp_206 = _make_mock_response(status_code=206, chunks=[data])

        with _patch_httpx_client([network_err, resp_206]):
            result = _download_s3_chunk(
                url=_FAKE_URL,
                start_byte=0,
                end_byte=127,
                chunk_path=chunk_path,
                chunk_index=2,
                max_retries=2,
                base_wait_time=0.0,
            )

        assert result.bytes_downloaded == 128
        assert chunk_path.read_bytes() == data

    # ------------------------------------------------------------------
    # 7. Byte count mismatch
    # ------------------------------------------------------------------
    def test_byte_count_mismatch(self, tmp_path):
        """When the server returns fewer bytes than the expected range, ``S3DownloadError`` is raised."""
        # Expect 256 bytes (0-255) but only receive 100
        short_data = b"S" * 100
        chunk_path = tmp_path / "chunk_0"

        resp = _make_mock_response(status_code=206, chunks=[short_data])

        with _patch_httpx_client([resp]):
            with pytest.raises(S3DownloadError, match="expected 256 bytes but received 100"):
                _download_s3_chunk(
                    url=_FAKE_URL,
                    start_byte=0,
                    end_byte=255,
                    chunk_path=chunk_path,
                    chunk_index=0,
                )
