#!/usr/bin/env python3
"""
调用 API 服务的示例（需要先启动 ddddocr api）

用法:
  python -m ddddocr api
  python examples/api_client.py --file <图片路径>
  python examples/api_client.py --url http://example.com/captcha.png
  python examples/api_client.py --file <图片路径> --endpoint http://127.0.0.1:8000/ocr
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DdddOcr API 示例客户端")
    parser.add_argument("--file", type=Path, help="待识别图片路径")
    parser.add_argument("--url", help="待识别的 HTTP 图片地址")
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:8000/ocr",
        help="API 接口地址，默认 http://127.0.0.1:8000/ocr",
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="使用 /ocr/file 上传文件，而不是 Base64",
    )
    parser.add_argument(
        "--probability",
        action="store_true",
        help="是否请求概率输出",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if bool(args.file) == bool(args.url):
        parser.error("请只提供 --file 或 --url 其中之一")

    try:
        if args.url:
            response = requests.post(
                args.endpoint if args.endpoint.endswith("/ocr") else args.endpoint,
                json={"url": args.url, "probability": args.probability},
                timeout=30,
            )
        elif args.upload:
            if not args.file.exists():
                parser.error(f"文件 {args.file} 不存在")
            with args.file.open("rb") as handle:
                endpoint = args.endpoint.rstrip("/")
                if endpoint.endswith("/ocr"):
                    endpoint = endpoint + "/file"
                response = requests.post(
                    endpoint,
                    files={"file": handle},
                    data={"probability": str(args.probability).lower()},
                    timeout=30,
                )
        else:
            if not args.file.exists():
                parser.error(f"文件 {args.file} 不存在")
            payload: Dict[str, Any] = {
                "image": base64.b64encode(args.file.read_bytes()).decode(),
                "probability": args.probability,
            }
            response = requests.post(args.endpoint, json=payload, timeout=30)
    except requests.RequestException as exc:
        parser.error(f"请求 API 失败: {exc}")
        return 1

    if response.status_code != 200:
        parser.error(f"API 返回错误: {response.status_code} {response.text}")
        return 1

    print("API 返回结果:")
    print(json.dumps(response.json(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
