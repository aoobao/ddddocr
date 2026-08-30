# coding=utf-8
import base64
import os
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

os.environ["DDDDOCR_PRELOAD"] = "false"
os.environ["DDDDOCR_SHOW_AD"] = "false"

from fastapi.testclient import TestClient

from ddddocr.api.app import app

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
CAPTCHA_PNG = SAMPLES / "yzm1.png"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def sample_png_bytes():
    return CAPTCHA_PNG.read_bytes()


def test_health_and_homepage(client):
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    home = client.get("/")
    assert home.status_code == 200
    assert "验证码识别" in home.text


def test_ocr_base64(client, sample_png_bytes):
    encoded = base64.b64encode(sample_png_bytes).decode()
    response = client.post("/ocr", json={"image": encoded})
    assert response.status_code == 200, response.text
    body = response.json()
    assert isinstance(body["result"], str)
    assert body["result"].lower() == "3n3d"
    assert body["processing_time"] >= 0

    data_uri = client.post("/ocr", json={"image": f"data:image/png;base64,{encoded}"})
    assert data_uri.status_code == 200, data_uri.text
    assert data_uri.json()["result"] == body["result"]


def test_ocr_file_upload(client, sample_png_bytes):
    response = client.post(
        "/ocr/file",
        files={"file": ("yzm1.png", sample_png_bytes, "image/png")},
    )
    assert response.status_code == 200, response.text
    assert isinstance(response.json()["result"], str)
    assert response.json()["result"]

    jpeg_response = client.post(
        "/ocr/file",
        files={"file": ("yzm2.jpeg", (SAMPLES / "yzm2.jpeg").read_bytes(), "image/jpeg")},
    )
    assert jpeg_response.status_code == 200, jpeg_response.text


def test_ocr_rejects_invalid_inputs(client, sample_png_bytes):
    missing = client.post("/ocr", json={})
    assert missing.status_code == 400

    encoded = base64.b64encode(sample_png_bytes).decode()
    both = client.post("/ocr", json={"image": encoded, "url": "http://example.com/a.png"})
    assert both.status_code == 400

    bad_file = client.post("/ocr/file", files={"file": ("a.txt", b"not-image", "text/plain")})
    assert bad_file.status_code == 400


def test_ocr_url(client, sample_png_bytes):
    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/captcha.png":
                self.send_error(404)
                return
            data = sample_png_bytes
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/captcha.png"
        blocked = client.post("/ocr", json={"url": url})
        assert blocked.status_code == 400
        assert "内网" in str(blocked.json())

        os.environ["DDDDOCR_ALLOW_PRIVATE_URLS"] = "true"
        try:
            allowed = client.post("/ocr/url", json={"url": url})
            assert allowed.status_code == 200, allowed.text
            assert allowed.json()["result"]

            get_resp = client.get("/ocr/url", params={"url": url})
            assert get_resp.status_code == 200, get_resp.text
            assert get_resp.json()["result"] == allowed.json()["result"]
        finally:
            os.environ.pop("DDDDOCR_ALLOW_PRIVATE_URLS", None)
    finally:
        server.shutdown()
        server.server_close()
