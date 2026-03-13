from pathlib import Path
from unittest.mock import Mock, patch

from huggingface_hub.file_download import _download_to_tmp_and_move


# Helper constants
S3_URL = "https://s3.us-east-1.amazonaws.com/some-bucket/some-key"
NON_S3_URL = "https://cdn-lfs.huggingface.co/repos/ab/cd/abcdef1234567890"
LARGE_SIZE = 100 * 1024 * 1024  # 100 MB
SMALL_SIZE = 1 * 1024 * 1024  # 1 MB


def _make_file_creator(path: Path):
    """Return a side_effect callable that creates the incomplete_path file so _chmod_and_move succeeds."""

    def _side_effect(*args, **kwargs):
        # Determine incomplete_path from kwargs or positional args
        incomplete = kwargs.get("incomplete_path")
        if incomplete is None:
            # For s3_get the second positional arg is incomplete_path;
            # for xet_get it's also a kwarg. Try to find a Path in args.
            for arg in args:
                if isinstance(arg, Path):
                    incomplete = arg
                    break
        if incomplete is None:
            incomplete = path
        incomplete.write_bytes(b"fake content")

    return _side_effect


class TestS3Integration:
    """Tests for the S3 chunked download integration in _download_to_tmp_and_move."""

    # ------------------------------------------------------------------ #
    # 1. S3 URL + large file -> s3_get called
    # ------------------------------------------------------------------ #
    def test_s3_url_large_file_calls_s3_get(self, tmp_path):
        incomplete = tmp_path / "incomplete"
        destination = tmp_path / "blobs" / "destination"
        destination.parent.mkdir(parents=True)

        with (
            patch("huggingface_hub.file_download.s3_get", side_effect=_make_file_creator(incomplete)) as mock_s3,
            patch("huggingface_hub.file_download.http_get") as mock_http,
            patch("huggingface_hub.file_download.is_s3_url", return_value=True),
            patch("huggingface_hub.file_download.is_xet_available", return_value=False),
        ):
            _download_to_tmp_and_move(
                incomplete_path=incomplete,
                destination_path=destination,
                url_to_download=S3_URL,
                headers={},
                expected_size=LARGE_SIZE,
                filename="test.bin",
                force_download=False,
                etag="mock_etag",
                xet_file_data=None,
            )

            mock_s3.assert_called_once()
            mock_http.assert_not_called()
            assert destination.exists()

    # ------------------------------------------------------------------ #
    # 2. S3 URL + small file -> http_get called
    # ------------------------------------------------------------------ #
    def test_s3_url_small_file_calls_http_get(self, tmp_path):
        incomplete = tmp_path / "incomplete"
        destination = tmp_path / "blobs" / "destination"
        destination.parent.mkdir(parents=True)

        def _http_side_effect(url, f, **kwargs):
            f.write(b"fake content")

        with (
            patch("huggingface_hub.file_download.s3_get") as mock_s3,
            patch("huggingface_hub.file_download.http_get", side_effect=_http_side_effect) as mock_http,
            patch("huggingface_hub.file_download.is_s3_url", return_value=True),
            patch("huggingface_hub.file_download.is_xet_available", return_value=False),
        ):
            _download_to_tmp_and_move(
                incomplete_path=incomplete,
                destination_path=destination,
                url_to_download=S3_URL,
                headers={},
                expected_size=SMALL_SIZE,
                filename="test.bin",
                force_download=False,
                etag="mock_etag",
                xet_file_data=None,
            )

            mock_http.assert_called_once()
            mock_s3.assert_not_called()

    # ------------------------------------------------------------------ #
    # 3. Non-S3 URL -> http_get called
    # ------------------------------------------------------------------ #
    def test_non_s3_url_calls_http_get(self, tmp_path):
        incomplete = tmp_path / "incomplete"
        destination = tmp_path / "blobs" / "destination"
        destination.parent.mkdir(parents=True)

        def _http_side_effect(url, f, **kwargs):
            f.write(b"fake content")

        with (
            patch("huggingface_hub.file_download.s3_get") as mock_s3,
            patch("huggingface_hub.file_download.http_get", side_effect=_http_side_effect) as mock_http,
            patch("huggingface_hub.file_download.is_s3_url", return_value=False),
            patch("huggingface_hub.file_download.is_xet_available", return_value=False),
        ):
            _download_to_tmp_and_move(
                incomplete_path=incomplete,
                destination_path=destination,
                url_to_download=NON_S3_URL,
                headers={},
                expected_size=LARGE_SIZE,
                filename="test.bin",
                force_download=False,
                etag="mock_etag",
                xet_file_data=None,
            )

            mock_http.assert_called_once()
            mock_s3.assert_not_called()

    # ------------------------------------------------------------------ #
    # 4. HF_HUB_DISABLE_S3_CHUNKED=True -> http_get called
    # ------------------------------------------------------------------ #
    def test_disable_s3_chunked_calls_http_get(self, tmp_path):
        incomplete = tmp_path / "incomplete"
        destination = tmp_path / "blobs" / "destination"
        destination.parent.mkdir(parents=True)

        def _http_side_effect(url, f, **kwargs):
            f.write(b"fake content")

        with (
            patch("huggingface_hub.file_download.s3_get") as mock_s3,
            patch("huggingface_hub.file_download.http_get", side_effect=_http_side_effect) as mock_http,
            patch("huggingface_hub.file_download.is_s3_url", return_value=True),
            patch("huggingface_hub.file_download.is_xet_available", return_value=False),
            patch("huggingface_hub.file_download.constants") as mock_constants,
        ):
            mock_constants.HF_HUB_DISABLE_S3_CHUNKED = True
            mock_constants.S3_CHUNKED_DOWNLOAD_THRESHOLD = 25 * 1024 * 1024

            _download_to_tmp_and_move(
                incomplete_path=incomplete,
                destination_path=destination,
                url_to_download=S3_URL,
                headers={},
                expected_size=LARGE_SIZE,
                filename="test.bin",
                force_download=False,
                etag="mock_etag",
                xet_file_data=None,
            )

            mock_http.assert_called_once()
            mock_s3.assert_not_called()

    # ------------------------------------------------------------------ #
    # 5. XET takes priority over S3
    # ------------------------------------------------------------------ #
    def test_xet_takes_priority_over_s3(self, tmp_path):
        incomplete = tmp_path / "incomplete"
        destination = tmp_path / "blobs" / "destination"
        destination.parent.mkdir(parents=True)

        mock_xet_data = Mock()

        with (
            patch("huggingface_hub.file_download.xet_get", side_effect=_make_file_creator(incomplete)) as mock_xet,
            patch("huggingface_hub.file_download.s3_get") as mock_s3,
            patch("huggingface_hub.file_download.http_get") as mock_http,
            patch("huggingface_hub.file_download.is_xet_available", return_value=True),
            patch("huggingface_hub.file_download.is_s3_url", return_value=True),
        ):
            _download_to_tmp_and_move(
                incomplete_path=incomplete,
                destination_path=destination,
                url_to_download=S3_URL,
                headers={},
                expected_size=LARGE_SIZE,
                filename="test.bin",
                force_download=False,
                etag="mock_etag",
                xet_file_data=mock_xet_data,
            )

            mock_xet.assert_called_once()
            mock_s3.assert_not_called()
            mock_http.assert_not_called()

    # ------------------------------------------------------------------ #
    # 6. expected_size=None -> http_get called
    # ------------------------------------------------------------------ #
    def test_expected_size_none_calls_http_get(self, tmp_path):
        incomplete = tmp_path / "incomplete"
        destination = tmp_path / "blobs" / "destination"
        destination.parent.mkdir(parents=True)

        def _http_side_effect(url, f, **kwargs):
            f.write(b"fake content")

        with (
            patch("huggingface_hub.file_download.s3_get") as mock_s3,
            patch("huggingface_hub.file_download.http_get", side_effect=_http_side_effect) as mock_http,
            patch("huggingface_hub.file_download.is_s3_url", return_value=True),
            patch("huggingface_hub.file_download.is_xet_available", return_value=False),
        ):
            _download_to_tmp_and_move(
                incomplete_path=incomplete,
                destination_path=destination,
                url_to_download=S3_URL,
                headers={},
                expected_size=None,
                filename="test.bin",
                force_download=False,
                etag="mock_etag",
                xet_file_data=None,
            )

            mock_http.assert_called_once()
            mock_s3.assert_not_called()

    # ------------------------------------------------------------------ #
    # 7. force_download cleans up chunk files
    # ------------------------------------------------------------------ #
    def test_force_download_cleans_up_chunk_files(self, tmp_path):
        incomplete = tmp_path / "incomplete"
        destination = tmp_path / "blobs" / "destination"
        destination.parent.mkdir(parents=True)

        # Pre-create the incomplete file and some chunk files
        incomplete.write_bytes(b"old data")
        chunk_0 = tmp_path / "incomplete.chunk_0"
        chunk_1 = tmp_path / "incomplete.chunk_1"
        chunk_2 = tmp_path / "incomplete.chunk_2"
        chunk_0.write_bytes(b"chunk0")
        chunk_1.write_bytes(b"chunk1")
        chunk_2.write_bytes(b"chunk2")

        def _http_side_effect(url, f, **kwargs):
            f.write(b"new content")

        with (
            patch("huggingface_hub.file_download.s3_get"),
            patch("huggingface_hub.file_download.http_get", side_effect=_http_side_effect),
            patch("huggingface_hub.file_download.is_s3_url", return_value=False),
            patch("huggingface_hub.file_download.is_xet_available", return_value=False),
        ):
            _download_to_tmp_and_move(
                incomplete_path=incomplete,
                destination_path=destination,
                url_to_download=NON_S3_URL,
                headers={},
                expected_size=SMALL_SIZE,
                filename="test.bin",
                force_download=True,
                etag="mock_etag",
                xet_file_data=None,
            )

            # Chunk files should have been cleaned up
            assert not chunk_0.exists()
            assert not chunk_1.exists()
            assert not chunk_2.exists()
