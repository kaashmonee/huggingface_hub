import pytest

from huggingface_hub import constants
from huggingface_hub.utils._s3 import S3FileInfo, is_s3_url, parse_s3_url


# Pre-signed query string used in tests
_SIGNED_QS = "?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIA1234%2F20260101%2Fus-east-1%2Fs3%2Faws4_request"


class TestS3UrlParsing:
    """Tests for is_s3_url() and parse_s3_url()."""

    # ------------------------------------------------------------------ #
    #  is_s3_url – positive cases
    # ------------------------------------------------------------------ #

    def test_is_s3_url_virtual_hosted(self):
        assert is_s3_url("https://my-bucket.s3.amazonaws.com/path/to/file.bin") is True

    def test_is_s3_url_virtual_hosted_with_region(self):
        assert is_s3_url("https://my-bucket.s3.us-west-2.amazonaws.com/path/to/file.bin") is True

    def test_is_s3_url_path_style(self):
        assert is_s3_url("https://s3.us-east-1.amazonaws.com/my-bucket/path/to/file.bin") is True

    def test_is_s3_url_path_style_no_region(self):
        assert is_s3_url("https://s3.amazonaws.com/my-bucket/path/to/file.bin") is True

    def test_is_s3_url_signed_virtual_hosted(self):
        url = f"https://my-bucket.s3.amazonaws.com/path/to/file.bin{_SIGNED_QS}"
        assert is_s3_url(url) is True

    def test_is_s3_url_signed_virtual_hosted_with_region(self):
        url = f"https://my-bucket.s3.us-west-2.amazonaws.com/path/to/file.bin{_SIGNED_QS}"
        assert is_s3_url(url) is True

    def test_is_s3_url_signed_path_style(self):
        url = f"https://s3.us-east-1.amazonaws.com/my-bucket/path/to/file.bin{_SIGNED_QS}"
        assert is_s3_url(url) is True

    def test_is_s3_url_signed_path_style_no_region(self):
        url = f"https://s3.amazonaws.com/my-bucket/path/to/file.bin{_SIGNED_QS}"
        assert is_s3_url(url) is True

    def test_is_s3_url_http_scheme(self):
        """HTTP (not HTTPS) should still match."""
        assert is_s3_url("http://my-bucket.s3.amazonaws.com/path/to/file.bin") is True
        assert is_s3_url("http://s3.us-east-1.amazonaws.com/my-bucket/path/to/file.bin") is True

    # ------------------------------------------------------------------ #
    #  is_s3_url – negative cases
    # ------------------------------------------------------------------ #

    def test_is_s3_url_huggingface(self):
        assert is_s3_url("https://huggingface.co/file.bin") is False

    def test_is_s3_url_cdn_lfs(self):
        assert is_s3_url("https://cdn-lfs.huggingface.co/repos/ab/cd/sha256") is False

    def test_is_s3_url_s3_in_path_not_host(self):
        """s3.amazonaws.com appearing in path should not match."""
        assert is_s3_url("https://example.com/s3.amazonaws.com/bucket/key") is False

    def test_is_s3_url_empty_string(self):
        assert is_s3_url("") is False

    def test_is_s3_url_random_url(self):
        assert is_s3_url("https://storage.googleapis.com/bucket/file.bin") is False

    # ------------------------------------------------------------------ #
    #  parse_s3_url – virtual-hosted style
    # ------------------------------------------------------------------ #

    def test_parse_virtual_hosted_no_region(self):
        info = parse_s3_url("https://my-bucket.s3.amazonaws.com/path/to/file.bin")
        assert info.bucket == "my-bucket"
        assert info.key == "path/to/file.bin"
        assert info.region == "us-east-1"
        assert info.original_url == "https://my-bucket.s3.amazonaws.com/path/to/file.bin"

    def test_parse_virtual_hosted_with_region(self):
        info = parse_s3_url("https://my-bucket.s3.us-west-2.amazonaws.com/path/to/file.bin")
        assert info.bucket == "my-bucket"
        assert info.key == "path/to/file.bin"
        assert info.region == "us-west-2"

    # ------------------------------------------------------------------ #
    #  parse_s3_url – path style
    # ------------------------------------------------------------------ #

    def test_parse_path_style_with_region(self):
        info = parse_s3_url("https://s3.us-east-1.amazonaws.com/my-bucket/path/to/file.bin")
        assert info.bucket == "my-bucket"
        assert info.key == "path/to/file.bin"
        assert info.region == "us-east-1"

    def test_parse_path_style_no_region(self):
        info = parse_s3_url("https://s3.amazonaws.com/my-bucket/path/to/file.bin")
        assert info.bucket == "my-bucket"
        assert info.key == "path/to/file.bin"
        assert info.region == "us-east-1"

    # ------------------------------------------------------------------ #
    #  parse_s3_url – region default
    # ------------------------------------------------------------------ #

    def test_parse_region_defaults_to_us_east_1(self):
        """Both virtual-hosted and path-style without region should default to us-east-1."""
        info_vh = parse_s3_url("https://my-bucket.s3.amazonaws.com/key")
        info_ps = parse_s3_url("https://s3.amazonaws.com/my-bucket/key")
        assert info_vh.region == "us-east-1"
        assert info_ps.region == "us-east-1"

    # ------------------------------------------------------------------ #
    #  parse_s3_url – deeply nested keys
    # ------------------------------------------------------------------ #

    def test_parse_deeply_nested_key(self):
        url = "https://my-bucket.s3.eu-west-1.amazonaws.com/a/b/c/d/e/model.safetensors"
        info = parse_s3_url(url)
        assert info.key == "a/b/c/d/e/model.safetensors"

    def test_parse_deeply_nested_key_path_style(self):
        url = "https://s3.ap-southeast-1.amazonaws.com/my-bucket/a/b/c/d/e/model.safetensors"
        info = parse_s3_url(url)
        assert info.bucket == "my-bucket"
        assert info.key == "a/b/c/d/e/model.safetensors"

    # ------------------------------------------------------------------ #
    #  parse_s3_url – special characters in key
    # ------------------------------------------------------------------ #

    def test_parse_key_with_special_characters(self):
        url = "https://my-bucket.s3.amazonaws.com/path/to/file%20name+v2.bin"
        info = parse_s3_url(url)
        assert info.key == "path/to/file%20name+v2.bin"

    def test_parse_key_with_dots_and_hyphens(self):
        url = "https://my-bucket.s3.amazonaws.com/models/my-model.v1.0/weights.bin"
        info = parse_s3_url(url)
        assert info.key == "models/my-model.v1.0/weights.bin"

    # ------------------------------------------------------------------ #
    #  parse_s3_url – original_url preserves query string
    # ------------------------------------------------------------------ #

    def test_parse_original_url_preserves_query_string(self):
        url = f"https://my-bucket.s3.amazonaws.com/path/to/file.bin{_SIGNED_QS}"
        info = parse_s3_url(url)
        assert info.original_url == url

    def test_parse_original_url_preserves_query_string_path_style(self):
        url = f"https://s3.us-east-1.amazonaws.com/my-bucket/file.bin{_SIGNED_QS}"
        info = parse_s3_url(url)
        assert info.original_url == url

    # ------------------------------------------------------------------ #
    #  parse_s3_url – signed URLs: query params NOT in key
    # ------------------------------------------------------------------ #

    def test_parse_signed_url_key_excludes_query_params(self):
        url = f"https://my-bucket.s3.amazonaws.com/path/to/file.bin{_SIGNED_QS}"
        info = parse_s3_url(url)
        assert info.key == "path/to/file.bin"
        assert "?" not in info.key
        assert "X-Amz" not in info.key

    def test_parse_signed_url_key_excludes_query_params_path_style(self):
        url = f"https://s3.us-west-2.amazonaws.com/my-bucket/path/to/file.bin{_SIGNED_QS}"
        info = parse_s3_url(url)
        assert info.key == "path/to/file.bin"
        assert "?" not in info.key

    # ------------------------------------------------------------------ #
    #  parse_s3_url – ValueError for non-S3 URLs
    # ------------------------------------------------------------------ #

    def test_parse_raises_for_non_s3_url(self):
        with pytest.raises(ValueError, match="does not match any known S3 pattern"):
            parse_s3_url("https://huggingface.co/file.bin")

    def test_parse_raises_for_empty_string(self):
        with pytest.raises(ValueError, match="does not match any known S3 pattern"):
            parse_s3_url("")

    def test_parse_raises_for_random_url(self):
        with pytest.raises(ValueError, match="does not match any known S3 pattern"):
            parse_s3_url("https://storage.googleapis.com/bucket/file.bin")

    # ------------------------------------------------------------------ #
    #  parse_s3_url – returns frozen dataclass
    # ------------------------------------------------------------------ #

    def test_parse_returns_s3_file_info(self):
        info = parse_s3_url("https://my-bucket.s3.amazonaws.com/key")
        assert isinstance(info, S3FileInfo)

    # ------------------------------------------------------------------ #
    #  Constants existence
    # ------------------------------------------------------------------ #

    def test_s3_download_chunk_size_exists(self):
        assert hasattr(constants, "S3_DOWNLOAD_CHUNK_SIZE")
        assert isinstance(constants.S3_DOWNLOAD_CHUNK_SIZE, int)

    def test_s3_download_max_workers_exists(self):
        assert hasattr(constants, "S3_DOWNLOAD_MAX_WORKERS")
        assert isinstance(constants.S3_DOWNLOAD_MAX_WORKERS, int)

    def test_s3_chunked_download_threshold_exists(self):
        assert hasattr(constants, "S3_CHUNKED_DOWNLOAD_THRESHOLD")
        assert isinstance(constants.S3_CHUNKED_DOWNLOAD_THRESHOLD, int)

    def test_hf_hub_disable_s3_chunked_exists(self):
        assert hasattr(constants, "HF_HUB_DISABLE_S3_CHUNKED")
        assert isinstance(constants.HF_HUB_DISABLE_S3_CHUNKED, bool)
