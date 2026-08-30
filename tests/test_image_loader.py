# coding=utf-8
import base64
import io
from pathlib import Path

import pytest
from PIL import Image

from ddddocr.api.image_loader import (
    assert_url_host_allowed,
    decode_base64_image,
    fetch_image_from_url,
    load_image_bytes_from_upload,
    normalize_http_url,
)
from ddddocr.utils.compat import InvalidImageError

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def _png_bytes() -> bytes:
    image = Image.new("RGB", (20, 10), color=(255, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_decode_base64_plain_and_data_uri():
    raw = _png_bytes()
    encoded = base64.b64encode(raw).decode()
    assert decode_base64_image(encoded) == raw
    assert decode_base64_image(f"data:image/png;base64,{encoded}")[:8] == raw[:8]


def test_reject_empty_and_non_image_base64():
    with pytest.raises(InvalidImageError):
        decode_base64_image("")
    with pytest.raises(InvalidImageError):
        decode_base64_image(base64.b64encode(b"not-an-image").decode())


def test_upload_rejects_non_image():
    with pytest.raises(InvalidImageError):
        load_image_bytes_from_upload(b"hello world")


def test_upload_accepts_sample_png():
    data = (SAMPLES / "yzm1.png").read_bytes()
    assert load_image_bytes_from_upload(data) == data


def test_url_scheme_and_ssrf():
    with pytest.raises(InvalidImageError):
        normalize_http_url("ftp://example.com/a.png")
    with pytest.raises(InvalidImageError):
        assert_url_host_allowed("http://127.0.0.1/captcha.png", allow_private=False)
    with pytest.raises(InvalidImageError):
        assert_url_host_allowed("http://localhost/captcha.png", allow_private=False)
    with pytest.raises(InvalidImageError):
        fetch_image_from_url("http://127.0.0.1:1/captcha.png", timeout=1, allow_private=False)
