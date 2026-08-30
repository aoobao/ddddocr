# coding=utf-8
"""
API 图片输入处理：Base64、HTTP(S) URL、原始文件字节。
"""

from __future__ import annotations

import base64
import binascii
import io
import ipaddress
import os
import socket
from typing import Iterable, List, Optional, Sequence, Tuple, Union
from urllib.parse import urljoin, urlparse

import requests
from PIL import Image

from ..utils.compat import ALLOWED_IMAGE_FORMATS, MAX_IMAGE_BYTES, MAX_IMAGE_SIDE, InvalidImageError

DEFAULT_URL_TIMEOUT = float(os.environ.get("DDDDOCR_URL_TIMEOUT", "15"))
MAX_URL_LENGTH = 2048
MAX_REDIRECTS = 5
USER_AGENT = "ddddocr-api/1.6.1"

_BLOCKED_HOSTS = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata.google.com",
}

CustomRangeInput = Union[
    None,
    dict,
    list,
]


def allow_private_urls() -> bool:
    return os.environ.get("DDDDOCR_ALLOW_PRIVATE_URLS", "false").lower() in {
        "1",
        "true",
        "yes",
        "y",
    }


def _strip_data_uri(value: str) -> str:
    stripped = value.strip()
    if stripped.lower().startswith("data:") and "," in stripped:
        return stripped.split(",", 1)[1]
    return stripped


def decode_base64_image(value: str, max_bytes: int = MAX_IMAGE_BYTES) -> bytes:
    """
    将 Base64 字符串解码为图片字节。支持 data URI、空白换行、缺失 padding。
    """
    if not isinstance(value, str) or not value.strip():
        raise InvalidImageError("图片 Base64 不能为空")

    payload = "".join(_strip_data_uri(value).split())
    missing_padding = len(payload) % 4
    if missing_padding:
        payload += "=" * (4 - missing_padding)

    try:
        decoded = base64.b64decode(payload, validate=True)
    except binascii.Error:
        try:
            decoded = base64.b64decode(payload.replace("-", "+").replace("_", "/"), validate=True)
        except binascii.Error as exc:
            raise InvalidImageError("图片 Base64 解码失败") from exc

    if not decoded:
        raise InvalidImageError("图片 Base64 内容为空")
    if len(decoded) > max_bytes:
        raise InvalidImageError(f"图片大小超过 {max_bytes // 1024}KB 限制")
    return validate_image_bytes(decoded, max_bytes=max_bytes)


def validate_image_bytes(data: bytes, max_bytes: int = MAX_IMAGE_BYTES) -> bytes:
    """校验图片字节：非空、大小、格式、最长边。"""
    if not data:
        raise InvalidImageError("图片内容为空")
    if len(data) > max_bytes:
        raise InvalidImageError(f"图片大小超过 {max_bytes // 1024}KB 限制")

    try:
        with Image.open(io.BytesIO(data)) as image:
            fmt = (image.format or "").upper()
            image.load()
            width, height = image.size
    except InvalidImageError:
        raise
    except Exception as exc:
        raise InvalidImageError("无法解析图片，请使用 jpeg/png/webp/gif/bmp/tiff 等常见格式") from exc

    if fmt == "JPG":
        fmt = "JPEG"
    if fmt not in ALLOWED_IMAGE_FORMATS:
        raise InvalidImageError(
            f"不支持的图片格式: {fmt or '未知'}。支持: {', '.join(sorted(ALLOWED_IMAGE_FORMATS))}"
        )
    if max(width, height) > MAX_IMAGE_SIDE:
        raise InvalidImageError(f"图片边长超过 {MAX_IMAGE_SIDE}px 限制")
    return data


def normalize_http_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise InvalidImageError("图片地址不能为空")
    url = url.strip()
    if len(url) > MAX_URL_LENGTH:
        raise InvalidImageError("图片地址过长")
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise InvalidImageError("仅支持 http/https 图片地址")
    if not parsed.netloc or not parsed.hostname:
        raise InvalidImageError("图片地址无效")
    return url


def _is_blocked_ip(ip_obj) -> bool:
    if ip_obj.version == 6 and getattr(ip_obj, "ipv4_mapped", None):
        return _is_blocked_ip(ip_obj.ipv4_mapped)
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def _resolve_host_ips(hostname: str) -> List[str]:
    try:
        infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise InvalidImageError(f"无法解析图片地址: {hostname}") from exc

    ips: List[str] = []
    for info in infos:
        ip = info[4][0]
        if ip not in ips:
            ips.append(ip)
    if not ips:
        raise InvalidImageError(f"无法解析图片地址: {hostname}")
    return ips


def assert_url_host_allowed(url: str, allow_private: Optional[bool] = None) -> None:
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if not hostname:
        raise InvalidImageError("图片地址无效")
    if hostname in _BLOCKED_HOSTS or hostname.endswith(".localhost"):
        if not (allow_private if allow_private is not None else allow_private_urls()):
            raise InvalidImageError("不允许访问内网或本机地址")

    if allow_private if allow_private is not None else allow_private_urls():
        return

    try:
        ip_obj = ipaddress.ip_address(hostname)
        if _is_blocked_ip(ip_obj):
            raise InvalidImageError("不允许访问内网或本机地址")
        return
    except ValueError:
        pass

    for ip in _resolve_host_ips(hostname):
        try:
            ip_obj = ipaddress.ip_address(ip)
        except ValueError:
            continue
        if _is_blocked_ip(ip_obj):
            raise InvalidImageError("不允许访问内网或本机地址")


def fetch_image_from_url(
    url: str,
    timeout: Optional[float] = None,
    max_bytes: int = MAX_IMAGE_BYTES,
    allow_private: Optional[bool] = None,
) -> bytes:
    """
    下载远程图片。仅允许 http/https，默认拒绝内网/回环地址，跟随有限次重定向。
    """
    timeout = DEFAULT_URL_TIMEOUT if timeout is None else timeout
    allow_private = allow_private_urls() if allow_private is None else allow_private
    current = normalize_http_url(url)
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }

    for _ in range(MAX_REDIRECTS + 1):
        assert_url_host_allowed(current, allow_private=allow_private)
        try:
            response = requests.get(
                current,
                headers=headers,
                timeout=timeout,
                stream=True,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise InvalidImageError(f"下载图片失败: {exc}") from exc

        if response.is_redirect or response.status_code in {301, 302, 303, 307, 308}:
            location = response.headers.get("Location")
            response.close()
            if not location:
                raise InvalidImageError("图片地址重定向无效")
            current = normalize_http_url(urljoin(current, location))
            continue

        if response.status_code != 200:
            status = response.status_code
            response.close()
            raise InvalidImageError(f"下载图片失败，HTTP 状态码 {status}")

        content_length = response.headers.get("Content-Length")
        if content_length:
            try:
                if int(content_length) > max_bytes:
                    response.close()
                    raise InvalidImageError(f"图片大小超过 {max_bytes // 1024}KB 限制")
            except ValueError:
                pass

        chunks: List[bytes] = []
        total = 0
        try:
            for chunk in response.iter_content(chunk_size=8192):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise InvalidImageError(f"图片大小超过 {max_bytes // 1024}KB 限制")
                chunks.append(chunk)
        finally:
            response.close()

        return validate_image_bytes(b"".join(chunks), max_bytes=max_bytes)

    raise InvalidImageError("图片地址重定向次数过多")


def load_image_bytes_from_upload(data: bytes, max_bytes: int = MAX_IMAGE_BYTES) -> bytes:
    return validate_image_bytes(data, max_bytes=max_bytes)


def normalize_custom_color_ranges(value: CustomRangeInput) -> Optional[List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]]:
    """将 API 中的自定义颜色范围转换为引擎所需的 [(lower, upper), ...]。"""
    if value in (None, "", "null"):
        return None

    pairs: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []

    if isinstance(value, dict):
        sequences: Iterable[Sequence] = value.values()
        for ranges in sequences:
            points = [tuple(item) for item in ranges]
            if len(points) >= 2 and all(len(point) == 3 for point in points):
                for index in range(0, len(points) - 1, 2):
                    pairs.append((tuple(points[index]), tuple(points[index + 1])))
        return pairs or None

    if isinstance(value, list):
        for item in value:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                lower, upper = item
                pairs.append((tuple(lower), tuple(upper)))
            elif isinstance(item, (list, tuple)) and len(item) == 3:
                # 需要成对出现，留给下一次循环处理不合适；要求调用方传 pair
                raise InvalidImageError("custom_color_ranges 列表项需要是 [lower, upper] 形式")
        return pairs or None

    raise InvalidImageError("custom_color_ranges 格式无效")


def normalize_colors(colors: Optional[Sequence[str]]) -> Optional[List[str]]:
    if not colors:
        return None
    normalized = []
    for item in colors:
        if not isinstance(item, str):
            raise InvalidImageError("colors 必须是字符串列表")
        stripped = item.strip()
        if stripped:
            normalized.append(stripped)
    return normalized or None
