#!/usr/bin/env python
# -*- coding: utf-8 -*-
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
try:
    from pydantic import BaseModel, Field, field_validator
except ImportError:  # pragma: no cover - fallback for older pydantic
    from pydantic import BaseModel, Field, validator as field_validator
import uvicorn
import asyncio
import os
from contextlib import asynccontextmanager
from typing import Optional, List, Union, Dict, Any
import time
import logging
import sys
import json

# 设置日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("ddddocr-api")

# 导入 ddddocr
try:
    from ddddocr import DdddOcr, DdddOcrInputError, InvalidImageError, MAX_IMAGE_BYTES as CORE_MAX_IMAGE_BYTES
except ImportError:
    import ddddocr
    DdddOcr = ddddocr.DdddOcr
    DdddOcrInputError = getattr(ddddocr, 'DdddOcrInputError', Exception)
    InvalidImageError = getattr(ddddocr, 'InvalidImageError', Exception)
    CORE_MAX_IMAGE_BYTES = getattr(ddddocr, 'MAX_IMAGE_BYTES', 8 * 1024 * 1024)

try:
    from ddddocr.utils.exceptions import DDDDOCRError, ImageProcessError
except ImportError:
    DDDDOCRError = Exception
    ImageProcessError = Exception

from .image_loader import (
    decode_base64_image,
    fetch_image_from_url,
    load_image_bytes_from_upload,
    normalize_http_url,
    normalize_colors,
    normalize_custom_color_ranges,
)

# 全局变量存储OCR实例
ocr_instances: Dict[str, Dict[str, Any]] = {}


def _validate_base64_payload(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} 不能为空")
    try:
        decode_base64_image(value)
    except Exception as exc:
        raise ValueError(str(exc)) from exc
    return value


def _decode_base64_bytes(value: str) -> bytes:
    try:
        return decode_base64_image(value)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Base64 内容错误") from exc


def _ensure_colors_list(data: List[Any]) -> List[str]:
    if not isinstance(data, list):
        raise HTTPException(status_code=400, detail="colors 必须是字符串列表")
    normalized = []
    for item in data:
        if not isinstance(item, str):
            raise HTTPException(status_code=400, detail="colors 列表中必须是字符串")
        stripped = item.strip()
        if stripped:
            normalized.append(stripped)
    return normalized


def _validate_custom_range_dict(parsed: Dict[str, List[List[int]]]) -> Dict[str, List[List[int]]]:
    if not isinstance(parsed, dict):
        raise ValueError("custom_color_ranges 必须是字典")
    for key, ranges in parsed.items():
        if not isinstance(key, str):
            raise ValueError("custom_color_ranges 的键必须为字符串")
        if not isinstance(ranges, list):
            raise ValueError("custom_color_ranges 的值必须为列表")
        for segment in ranges:
            if not isinstance(segment, list) or len(segment) != 3:
                raise ValueError("颜色区间必须是长度为3的列表")
            for value in segment:
                if not isinstance(value, int):
                    raise ValueError("颜色区间中的值需要为整数")
                if not 0 <= value <= 255:
                    raise ValueError("颜色区间的值需位于0-255之间")
    return parsed


def _ensure_custom_ranges(data: Any) -> Optional[Dict[str, List[List[int]]]]:
    if data in (None, "null", ""):
        return None
    if isinstance(data, str):
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="custom_color_ranges JSON 解析失败") from exc
    else:
        parsed = data
    if parsed is None:
        return None
    try:
        return _validate_custom_range_dict(parsed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _coerce_bool_param(value: Union[bool, str], field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {'true', '1', 'yes', 'y'}:
            return True
        if lowered in {'false', '0', 'no', 'n'}:
            return False
    raise HTTPException(status_code=400, detail=f"{field_name} 只能是布尔值")

# 定义请求模型
class Base64Image(BaseModel):
    image: str = Field(..., description="Base64编码的图片数据")
    
    @field_validator('image')
    def validate_image(cls, value):
        return _validate_base64_payload(value, 'image')
    
class OCRRequest(BaseModel):
    image: Optional[str] = Field(None, description="Base64 编码的图片，支持 data:image/...;base64, 前缀")
    url: Optional[str] = Field(None, description="可访问的 HTTP/HTTPS 图片地址")
    probability: bool = Field(False, description="是否返回识别概率")
    png_fix: bool = Field(False, description="是否修复透明 PNG 背景")
    colors: List[str] = Field(default_factory=list, description="颜色过滤列表")
    custom_color_ranges: Optional[Dict[str, List[List[int]]]] = Field(None, description="自定义颜色范围")
    charset_range: Optional[Union[int, str]] = Field(None, description="字符集范围，0 表示纯数字")

    @field_validator('image')
    def validate_ocr_image(cls, value):
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return _validate_base64_payload(value, 'image')

    @field_validator('url')
    def validate_ocr_url(cls, value):
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        try:
            return normalize_http_url(value)
        except Exception as exc:
            raise ValueError(str(exc)) from exc

    @field_validator('colors')
    def validate_colors(cls, value):
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError('colors 必须是字符串列表')
        normalized = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError('colors 中的元素必须是字符串')
            stripped = item.strip()
            if not stripped:
                raise ValueError('colors 不允许包含空字符串')
            normalized.append(stripped)
        return normalized

    @field_validator('custom_color_ranges')
    def validate_custom_ranges(cls, value):
        if value is None:
            return value
        return _validate_custom_range_dict(value)


class URLImageRequest(BaseModel):
    url: str = Field(..., description="可访问的 HTTP/HTTPS 图片地址")
    probability: bool = Field(False, description="是否返回识别概率")
    png_fix: bool = Field(False, description="是否修复透明 PNG 背景")
    colors: List[str] = Field(default_factory=list, description="颜色过滤列表")
    custom_color_ranges: Optional[Dict[str, List[List[int]]]] = Field(None, description="自定义颜色范围")
    charset_range: Optional[Union[int, str]] = Field(None, description="字符集范围，0 表示纯数字")

    @field_validator('url')
    def validate_url(cls, value):
        try:
            return normalize_http_url(value)
        except Exception as exc:
            raise ValueError(str(exc)) from exc
    
class SlideMatchRequest(BaseModel):
    target_image: str = Field(..., description="目标图片的Base64编码")
    background_image: str = Field(..., description="背景图片的Base64编码")
    simple_target: bool = Field(False, description="是否使用简化目标")
    flag: bool = Field(False, description="标记选项")

    @field_validator('target_image')
    def validate_target_image(cls, value):
        return _validate_base64_payload(value, 'target_image')

    @field_validator('background_image')
    def validate_background_image(cls, value):
        return _validate_base64_payload(value, 'background_image')
    
class SlideComparisonRequest(BaseModel):
    target_image: str = Field(..., description="目标图片的Base64编码")
    background_image: str = Field(..., description="背景图片的Base64编码")

    @field_validator('target_image')
    def validate_target_image(cls, value):
        return _validate_base64_payload(value, 'target_image')

    @field_validator('background_image')
    def validate_background_image(cls, value):
        return _validate_base64_payload(value, 'background_image')
    
class CharsetRangeRequest(BaseModel):
    charset_range: List[str] = Field(..., description="字符范围")

    @field_validator('charset_range')
    def validate_charset(cls, value):
        if not isinstance(value, list):
            raise ValueError('charset_range 需要为字符串列表')
        normalized = []
        for item in value:
            if not isinstance(item, str) or not item:
                raise ValueError('charset_range 需要为非空字符串')
            normalized.append(item)
        return normalized

class ModelConfig(BaseModel):
    ocr: bool = Field(True, description="是否启用OCR功能")
    det: bool = Field(False, description="是否启用目标检测功能")
    old: bool = Field(False, description="是否使用旧版OCR模型")
    beta: bool = Field(False, description="是否使用Beta版OCR模型")
    use_gpu: bool = Field(False, description="是否使用GPU加速")
    device_id: int = Field(0, description="GPU设备ID")
    show_ad: bool = Field(True, description="是否显示广告")
    import_onnx_path: str = Field("", description="自定义模型路径")
    charsets_path: str = Field("", description="自定义字符集路径")


class OCRResponse(BaseModel):
    result: Union[str, Dict[str, Any]]
    probability: Optional[Any] = None
    processing_time: float


class DetectionResponse(BaseModel):
    result: List[List[int]]
    processing_time: float


class SlideMatchResult(BaseModel):
    target_x: int
    target_y: int
    target: List[int]


class SlideMatchResponse(BaseModel):
    result: SlideMatchResult
    processing_time: float


class SlideComparisonResponse(BaseModel):
    result: Dict[str, List[int]]
    processing_time: float

# 函数：获取OCR实例
def get_ocr_instance(
    config_key: str,
    ocr: bool = True,
    det: bool = False,
    old: bool = False,
    beta: bool = False,
    use_gpu: bool = False,
    device_id: int = 0,
    show_ad: bool = True,
    import_onnx_path: str = "",
    charsets_path: str = ""
):
    """
    获取或创建OCR实例
    """
    if config_key in ocr_instances:
        ocr_instances[config_key]["last_used"] = time.time()
        return ocr_instances[config_key]["instance"]

    logger.info(f"创建新的OCR实例，配置: {config_key}")
    try:
        instance = DdddOcr(
            ocr=ocr,
            det=det,
            old=old,
            beta=beta,
            use_gpu=use_gpu,
            device_id=device_id,
            show_ad=show_ad,
            import_onnx_path=import_onnx_path,
            charsets_path=charsets_path
        )
        ocr_instances[config_key] = {
            "instance": instance,
            "last_used": time.time()
        }
        return instance
    except (DdddOcrInputError, InvalidImageError) as e:
        logger.error(f"创建OCR实例失败: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.error(f"创建OCR实例失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"初始化OCR失败: {str(e)}") from e

# 清理不活跃的OCR实例
def cleanup_inactive_instances(max_idle_time: int = 3600):
    """
    清理长时间不活跃的OCR实例以释放内存
    """
    global ocr_instances
    current_time = time.time()
    instances_to_remove = []
    
    for key, instance_data in ocr_instances.items():
        if current_time - instance_data["last_used"] > max_idle_time:
            instances_to_remove.append(key)
    
    for key in instances_to_remove:
        del ocr_instances[key]
        logger.info(f"已清理不活跃的OCR实例: {key}")


def _ocr_config_key(old: bool, beta: bool, use_gpu: bool, device_id: int) -> str:
    return f"ocr=True-det=False-old={old}-beta={beta}-gpu={use_gpu}-dev={device_id}"


def _map_ocr_error(exc: Exception) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, (DdddOcrInputError, InvalidImageError, ValueError, DDDDOCRError, ImageProcessError)):
        return HTTPException(status_code=400, detail=str(exc))
    logger.error(f"OCR识别失败: {str(exc)}")
    return HTTPException(status_code=500, detail=f"OCR识别失败: {str(exc)}")


async def _run_ocr(
    image_bytes: bytes,
    background_tasks: BackgroundTasks,
    probability: bool = False,
    png_fix: bool = False,
    colors: Optional[List[str]] = None,
    custom_color_ranges: Optional[Any] = None,
    charset_range: Optional[Union[int, str]] = None,
    old: bool = False,
    beta: bool = False,
    use_gpu: bool = False,
    device_id: int = 0,
    show_ad: bool = True,
) -> Dict[str, Any]:
    config_key = _ocr_config_key(old, beta, use_gpu, device_id)
    ocr_instance = get_ocr_instance(
        config_key, True, False, old, beta, use_gpu, device_id, show_ad,
        default_import_onnx_path, default_charsets_path
    )
    start_time = time.time()
    try:
        result = await asyncio.to_thread(
            ocr_instance.classification,
            image_bytes,
            png_fix=png_fix,
            probability=probability,
            colors=normalize_colors(colors),
            custom_color_ranges=normalize_custom_color_ranges(custom_color_ranges),
            charset_range=charset_range,
        )
    except Exception as exc:
        raise _map_ocr_error(exc) from exc

    background_tasks.add_task(cleanup_inactive_instances)
    return {
        "result": result,
        "processing_time": time.time() - start_time
    }


async def _image_bytes_from_ocr_request(request: OCRRequest) -> bytes:
    has_image = bool(request.image)
    has_url = bool(request.url)
    if has_image and has_url:
        raise HTTPException(status_code=400, detail="image 和 url 只能传其中一个")
    if not has_image and not has_url:
        raise HTTPException(status_code=400, detail="请提供 image（Base64）或 url（HTTP 图片地址）")
    if has_url:
        try:
            return await asyncio.to_thread(fetch_image_from_url, request.url)
        except InvalidImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _decode_base64_bytes(request.image)


HOMEPAGE_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>DdddOcr 验证码识别 API</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --line: #334155;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #34d399;
      --err: #f87171;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: linear-gradient(180deg, #0b1224 0%, #0f172a 100%);
      color: var(--text);
    }
    .wrap { max-width: 880px; margin: 0 auto; padding: 32px 20px 64px; }
    h1 { margin: 0 0 8px; font-size: 28px; }
    .sub { color: var(--muted); margin-bottom: 24px; }
    .links a { color: var(--accent); margin-right: 16px; }
    .card {
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 20px;
      margin-top: 20px;
    }
    .tabs { display: flex; gap: 8px; margin-bottom: 16px; }
    .tab {
      background: transparent;
      color: var(--muted);
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 8px 14px;
      cursor: pointer;
    }
    .tab.active { color: #0f172a; background: var(--accent); border-color: var(--accent); }
    label { display: block; margin: 12px 0 6px; color: var(--muted); font-size: 13px; }
    input[type=text], textarea {
      width: 100%;
      border-radius: 10px;
      border: 1px solid var(--line);
      background: #0f172a;
      color: var(--text);
      padding: 10px 12px;
      font: inherit;
    }
    textarea { min-height: 90px; resize: vertical; }
    button.run {
      margin-top: 16px;
      background: var(--accent);
      color: #0f172a;
      border: 0;
      border-radius: 10px;
      padding: 10px 18px;
      font-weight: 700;
      cursor: pointer;
    }
    .result {
      margin-top: 16px;
      padding: 16px;
      border-radius: 10px;
      background: #0b1224;
      border: 1px dashed var(--line);
      word-break: break-all;
    }
    .code { font-size: 32px; font-weight: 700; letter-spacing: 2px; color: var(--ok); }
    .err { color: var(--err); }
    .panel { display: none; }
    .panel.active { display: block; }
    code { color: var(--accent); }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>验证码识别 API</h1>
    <p class="sub">支持 HTTP 图片地址、Base64、以及 jpeg/png 等常见图片文件。</p>
    <div class="links">
      <a href="/docs">Swagger 文档</a>
      <a href="/redoc">ReDoc</a>
      <a href="/health">健康检查</a>
    </div>
    <div class="card">
      <div class="tabs">
        <button class="tab active" data-tab="url">图片地址</button>
        <button class="tab" data-tab="base64">Base64</button>
        <button class="tab" data-tab="file">上传文件</button>
      </div>
      <div id="url" class="panel active">
        <label>HTTP/HTTPS 图片地址</label>
        <input id="urlInput" type="text" placeholder="https://example.com/captcha.png" />
      </div>
      <div id="base64" class="panel">
        <label>图片 Base64（可带 data:image 前缀）</label>
        <textarea id="b64Input" placeholder="iVBORw0KGgo..."></textarea>
      </div>
      <div id="file" class="panel">
        <label>选择图片文件</label>
        <input id="fileInput" type="file" accept="image/png,image/jpeg,image/jpg,image/webp,image/gif,image/bmp,image/tiff,.png,.jpg,.jpeg,.webp,.gif,.bmp,.tif,.tiff" />
      </div>
      <button class="run" id="runBtn">识别验证码</button>
      <div class="result" id="result">等待识别...</div>
    </div>
    <div class="card">
      <p>常用接口：</p>
      <p><code>POST /ocr</code> JSON：<code>{"url":"..."}</code> 或 <code>{"image":"base64"}</code></p>
      <p><code>POST /ocr/url</code> JSON：<code>{"url":"..."}</code></p>
      <p><code>POST /ocr/file</code> multipart 字段名 <code>file</code></p>
    </div>
  </div>
  <script>
    const tabs = document.querySelectorAll('.tab');
    tabs.forEach(btn => btn.addEventListener('click', () => {
      tabs.forEach(t => t.classList.remove('active'));
      document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(btn.dataset.tab).classList.add('active');
    }));
    const resultEl = document.getElementById('result');
    document.getElementById('runBtn').addEventListener('click', async () => {
      const mode = document.querySelector('.tab.active').dataset.tab;
      resultEl.innerHTML = '识别中...';
      try {
        let res;
        if (mode === 'url') {
          const url = document.getElementById('urlInput').value.trim();
          res = await fetch('/ocr', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url })
          });
        } else if (mode === 'base64') {
          const image = document.getElementById('b64Input').value.trim();
          res = await fetch('/ocr', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image })
          });
        } else {
          const file = document.getElementById('fileInput').files[0];
          if (!file) throw new Error('请选择图片文件');
          const form = new FormData();
          form.append('file', file);
          res = await fetch('/ocr/file', { method: 'POST', body: form });
        }
        const data = await res.json();
        if (!res.ok) {
          const detail = data.detail || JSON.stringify(data);
          resultEl.innerHTML = '<div class="err">' + detail + '</div>';
          return;
        }
        const text = typeof data.result === 'string' ? data.result : JSON.stringify(data.result);
        resultEl.innerHTML = '<div class="code">' + text + '</div><div>耗时 ' + Number(data.processing_time).toFixed(3) + 's</div>';
      } catch (err) {
        resultEl.innerHTML = '<div class="err">' + err.message + '</div>';
      }
    });
  </script>
</body>
</html>
"""

# 定义API默认参数
default_ocr = os.environ.get("DDDDOCR_OCR", "true").lower() == "true"
default_det = os.environ.get("DDDDOCR_DET", "false").lower() == "true"
default_old = os.environ.get("DDDDOCR_OLD", "false").lower() == "true"
default_beta = os.environ.get("DDDDOCR_BETA", "false").lower() == "true"
default_use_gpu = os.environ.get("DDDDOCR_USE_GPU", "false").lower() == "true"
default_device_id = int(os.environ.get("DDDDOCR_DEVICE_ID", "0"))
default_show_ad = os.environ.get("DDDDOCR_SHOW_AD", "true").lower() == "true"
default_import_onnx_path = os.environ.get("DDDDOCR_IMPORT_ONNX_PATH", "")
default_charsets_path = os.environ.get("DDDDOCR_CHARSETS_PATH", "")
preload_on_startup = os.environ.get("DDDDOCR_PRELOAD", "true").lower() == "true"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if preload_on_startup:
        logger.info("正在预加载 OCR 模型...")
        get_ocr_instance(
            _ocr_config_key(default_old, default_beta, default_use_gpu, default_device_id),
            True, False, default_old, default_beta, default_use_gpu, default_device_id,
            False, default_import_onnx_path, default_charsets_path
        )
        logger.info("OCR 模型已就绪")
    yield


# 创建FastAPI应用
app = FastAPI(
    title="DdddOcr API",
    description="验证码识别 API：支持 HTTP 图片地址、Base64、以及 jpeg/png 等常见图片文件。",
    version="1.6.1",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse, tags=["服务"])
async def homepage():
    return HOMEPAGE_HTML


@app.get("/health", tags=["服务"])
async def health_check():
    return {"status": "ok", "timestamp": time.time()}


@app.post("/ocr", response_model=OCRResponse, tags=["验证码识别"])
@app.post("/captcha", response_model=OCRResponse, tags=["验证码识别"], include_in_schema=False)
async def ocr_recognition(
    request: OCRRequest,
    background_tasks: BackgroundTasks,
    old: bool = Query(default_old, description="是否使用旧版OCR模型"),
    beta: bool = Query(default_beta, description="是否使用Beta版OCR模型"),
    use_gpu: bool = Query(default_use_gpu, description="是否使用GPU加速"),
    device_id: int = Query(default_device_id, description="GPU设备ID"),
    show_ad: bool = Query(default_show_ad, description="是否显示广告")
):
    """
    验证码识别。JSON 传入以下之一：
    - `url`: 可访问的 HTTP/HTTPS 图片地址
    - `image`: 图片 Base64（支持 data URI）
    """
    image_bytes = await _image_bytes_from_ocr_request(request)
    return await _run_ocr(
        image_bytes,
        background_tasks,
        probability=request.probability,
        png_fix=request.png_fix,
        colors=request.colors,
        custom_color_ranges=request.custom_color_ranges,
        charset_range=request.charset_range,
        old=old,
        beta=beta,
        use_gpu=use_gpu,
        device_id=device_id,
        show_ad=show_ad,
    )


@app.post("/ocr/url", response_model=OCRResponse, tags=["验证码识别"])
@app.post("/captcha/url", response_model=OCRResponse, tags=["验证码识别"], include_in_schema=False)
async def ocr_recognition_url(
    request: URLImageRequest,
    background_tasks: BackgroundTasks,
    old: bool = Query(default_old, description="是否使用旧版OCR模型"),
    beta: bool = Query(default_beta, description="是否使用Beta版OCR模型"),
    use_gpu: bool = Query(default_use_gpu, description="是否使用GPU加速"),
    device_id: int = Query(default_device_id, description="GPU设备ID"),
    show_ad: bool = Query(default_show_ad, description="是否显示广告")
):
    """验证码识别 - 传入可访问的 HTTP/HTTPS 图片地址。"""
    try:
        image_bytes = await asyncio.to_thread(fetch_image_from_url, request.url)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return await _run_ocr(
        image_bytes,
        background_tasks,
        probability=request.probability,
        png_fix=request.png_fix,
        colors=request.colors,
        custom_color_ranges=request.custom_color_ranges,
        charset_range=request.charset_range,
        old=old,
        beta=beta,
        use_gpu=use_gpu,
        device_id=device_id,
        show_ad=show_ad,
    )


@app.get("/ocr/url", response_model=OCRResponse, tags=["验证码识别"])
async def ocr_recognition_url_get(
    background_tasks: BackgroundTasks,
    url: str = Query(..., description="可访问的 HTTP/HTTPS 图片地址"),
    probability: bool = Query(False, description="是否返回识别概率"),
    png_fix: bool = Query(False, description="是否修复透明 PNG 背景"),
    old: bool = Query(default_old, description="是否使用旧版OCR模型"),
    beta: bool = Query(default_beta, description="是否使用Beta版OCR模型"),
    use_gpu: bool = Query(default_use_gpu, description="是否使用GPU加速"),
    device_id: int = Query(default_device_id, description="GPU设备ID"),
    show_ad: bool = Query(default_show_ad, description="是否显示广告")
):
    """验证码识别 - GET 方式传入图片地址，便于浏览器快速测试。"""
    try:
        image_bytes = await asyncio.to_thread(fetch_image_from_url, normalize_http_url(url))
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return await _run_ocr(
        image_bytes,
        background_tasks,
        probability=probability,
        png_fix=png_fix,
        old=old,
        beta=beta,
        use_gpu=use_gpu,
        device_id=device_id,
        show_ad=show_ad,
    )


@app.post("/ocr/file", response_model=OCRResponse, tags=["验证码识别"])
@app.post("/captcha/file", response_model=OCRResponse, tags=["验证码识别"], include_in_schema=False)
async def ocr_recognition_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="验证码图片文件，支持 jpeg/png/webp/gif/bmp/tiff"),
    probability: Union[bool, str] = Form(False),
    png_fix: Union[bool, str] = Form(False),
    colors: str = Form("[]"),
    custom_color_ranges: str = Form("null"),
    charset_range: Optional[str] = Form(None),
    old: bool = Query(default_old, description="是否使用旧版OCR模型"),
    beta: bool = Query(default_beta, description="是否使用Beta版OCR模型"),
    use_gpu: bool = Query(default_use_gpu, description="是否使用GPU加速"),
    device_id: int = Query(default_device_id, description="GPU设备ID"),
    show_ad: bool = Query(default_show_ad, description="是否显示广告")
):
    """验证码识别 - 上传 jpeg/png 等常见网页图片文件。"""
    try:
        contents = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="无法读取上传文件") from exc

    try:
        image_bytes = load_image_bytes_from_upload(contents)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        colors_data = json.loads(colors) if colors else []
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="colors JSON 解析失败") from exc
    colors_list = _ensure_colors_list(colors_data)
    custom_ranges = _ensure_custom_ranges(custom_color_ranges)
    probability_flag = _coerce_bool_param(probability, 'probability')
    png_fix_flag = _coerce_bool_param(png_fix, 'png_fix')
    charset_value: Optional[Union[int, str]] = None
    if charset_range not in (None, "", "null"):
        charset_value = charset_range.strip()
        if charset_value.isdigit():
            charset_value = int(charset_value)

    return await _run_ocr(
        image_bytes,
        background_tasks,
        probability=probability_flag,
        png_fix=png_fix_flag,
        colors=colors_list,
        custom_color_ranges=custom_ranges,
        charset_range=charset_value,
        old=old,
        beta=beta,
        use_gpu=use_gpu,
        device_id=device_id,
        show_ad=show_ad,
    )

# 目标检测端点
# 目标检测端点
# 目标检测端点
@app.post("/det", response_model=DetectionResponse)
async def object_detection(
    request: Base64Image,
    background_tasks: BackgroundTasks,
    ocr: bool = Query(False, description="是否启用OCR功能"),
    det: bool = Query(True, description="是否启用目标检测功能"),
    use_gpu: bool = Query(default_use_gpu, description="是否使用GPU加速"),
    device_id: int = Query(default_device_id, description="GPU设备ID"),
    show_ad: bool = Query(default_show_ad, description="是否显示广告")
):
    """
    目标检测功能 - 接收Base64编码的图片
    """
    try:
        img_data = _decode_base64_bytes(request.image)
    except HTTPException:
        raise

    config_key = f"ocr={ocr}-det={det}-gpu={use_gpu}-dev={device_id}"

    ocr_instance = get_ocr_instance(
        config_key, ocr, det, False, False, use_gpu, device_id, show_ad,
        default_import_onnx_path, default_charsets_path
    )

    start_time = time.time()
    try:
        result = ocr_instance.detection(img_bytes=img_data)
    except (DdddOcrInputError, InvalidImageError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"目标检测失败: {str(exc)}")
        raise HTTPException(status_code=500, detail=f"目标检测失败: {str(exc)}") from exc

    background_tasks.add_task(cleanup_inactive_instances)

    return {
        "result": result,
        "processing_time": time.time() - start_time
    }

# 目标检测端点 - 文件上传
@app.post("/det/file", response_model=DetectionResponse)
async def object_detection_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    ocr: bool = Query(False, description="是否启用OCR功能"),
    det: bool = Query(True, description="是否启用目标检测功能"),
    use_gpu: bool = Query(default_use_gpu, description="是否使用GPU加速"),
    device_id: int = Query(default_device_id, description="GPU设备ID"),
    show_ad: bool = Query(default_show_ad, description="是否显示广告")
):
    """
    目标检测功能 - 接收上传的图片文件
    """
    try:
        contents = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="无法读取上传文件") from exc

    if not contents:
        raise HTTPException(status_code=400, detail="上传文件为空")
    if len(contents) > CORE_MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"图片大小超过 {CORE_MAX_IMAGE_BYTES // 1024}KB 限制"
        )

    config_key = f"ocr={ocr}-det={det}-gpu={use_gpu}-dev={device_id}"

    ocr_instance = get_ocr_instance(
        config_key, ocr, det, False, False, use_gpu, device_id, show_ad,
        default_import_onnx_path, default_charsets_path
    )

    start_time = time.time()
    try:
        result = ocr_instance.detection(img_bytes=contents)
    except (DdddOcrInputError, InvalidImageError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"目标检测文件识别失败: {str(exc)}")
        raise HTTPException(status_code=500, detail=f"目标检测失败: {str(exc)}") from exc

    background_tasks.add_task(cleanup_inactive_instances)

    return {
        "result": result,
        "processing_time": time.time() - start_time
    }

# 滑块匹配端点
@app.post("/slide_match", response_model=SlideMatchResponse)
async def slide_match_recognition(
    request: SlideMatchRequest,
    background_tasks: BackgroundTasks,
    ocr: bool = Query(False, description="是否启用OCR功能"),
    det: bool = Query(False, description="是否启用目标检测功能"),
    use_gpu: bool = Query(default_use_gpu, description="是否使用GPU加速"),
    device_id: int = Query(default_device_id, description="GPU设备ID"),
    show_ad: bool = Query(default_show_ad, description="是否显示广告")
):
    """
    滑块验证码匹配 - 接收Base64编码的目标图和背景图
    """
    target_data = _decode_base64_bytes(request.target_image)
    background_data = _decode_base64_bytes(request.background_image)

    config_key = f"ocr={ocr}-det={det}-gpu={use_gpu}-dev={device_id}"

    ocr_instance = get_ocr_instance(
        config_key, ocr, det, False, False, use_gpu, device_id, show_ad,
        default_import_onnx_path, default_charsets_path
    )

    start_time = time.time()
    try:
        result = ocr_instance.slide_match(
            target_bytes=target_data,
            background_bytes=background_data,
            simple_target=request.simple_target,
            flag=request.flag
        )
    except (DdddOcrInputError, InvalidImageError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"滑块匹配失败: {str(exc)}")
        raise HTTPException(status_code=500, detail=f"滑块匹配失败: {str(exc)}") from exc

    background_tasks.add_task(cleanup_inactive_instances)
    return {
        "result": result,
        "processing_time": time.time() - start_time
    }

# 滑块比较端点
@app.post("/slide_comparison", response_model=SlideComparisonResponse)
async def slide_comparison_recognition(
    request: SlideComparisonRequest,
    background_tasks: BackgroundTasks,
    ocr: bool = Query(False, description="是否启用OCR功能"),
    det: bool = Query(False, description="是否启用目标检测功能"),
    use_gpu: bool = Query(default_use_gpu, description="是否使用GPU加速"),
    device_id: int = Query(default_device_id, description="GPU设备ID"),
    show_ad: bool = Query(default_show_ad, description="是否显示广告")
):
    """
    滑块验证码图像差异比较 - 接收Base64编码的目标图和背景图
    """
    target_data = _decode_base64_bytes(request.target_image)
    background_data = _decode_base64_bytes(request.background_image)

    config_key = f"ocr={ocr}-det={det}-gpu={use_gpu}-dev={device_id}"

    ocr_instance = get_ocr_instance(
        config_key, ocr, det, False, False, use_gpu, device_id, show_ad,
        default_import_onnx_path, default_charsets_path
    )

    start_time = time.time()
    try:
        result = ocr_instance.slide_comparison(
            target_bytes=target_data,
            background_bytes=background_data
        )
    except (DdddOcrInputError, InvalidImageError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error(f"滑块比较失败: {str(exc)}")
        raise HTTPException(status_code=500, detail=f"滑块比较失败: {str(exc)}") from exc

    background_tasks.add_task(cleanup_inactive_instances)

    return {
        "result": result,
        "processing_time": time.time() - start_time
    }

# 设置字符范围端点
# 设置字符范围端点
@app.post("/set_charset_range")
async def set_charset_range(
    request: CharsetRangeRequest,
    background_tasks: BackgroundTasks,
    ocr: bool = Query(True, description="是否启用OCR功能"),
    det: bool = Query(False, description="是否启用目标检测功能"),
    old: bool = Query(default_old, description="是否使用旧版OCR模型"),
    beta: bool = Query(default_beta, description="是否使用Beta版OCR模型"),
    use_gpu: bool = Query(default_use_gpu, description="是否使用GPU加速"),
    device_id: int = Query(default_device_id, description="GPU设备ID"),
    show_ad: bool = Query(default_show_ad, description="是否显示广告")
):
    """
    设置OCR识别的字符范围
    """
    try:
        config_key = f"ocr={ocr}-det={det}-old={old}-beta={beta}-gpu={use_gpu}-dev={device_id}"

        ocr_instance = get_ocr_instance(
            config_key, ocr, det, old, beta, use_gpu, device_id, show_ad,
            default_import_onnx_path, default_charsets_path
        )

        start_time = time.time()
        ocr_instance.set_ranges(request.charset_range)

        background_tasks.add_task(cleanup_inactive_instances)

        return {
            "result": "字符范围设置成功",
            "charset_range": request.charset_range,
            "processing_time": time.time() - start_time
        }

    except (DdddOcrInputError, InvalidImageError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as e:
        logger.error(f"设置字符范围失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"设置字符范围失败: {str(e)}") from e

# 获取当前配置信息
@app.get("/config")
async def get_current_config():
    return {
        "default_config": {
            "ocr": default_ocr,
            "det": default_det,
            "old": default_old,
            "beta": default_beta,
            "use_gpu": default_use_gpu,
            "device_id": default_device_id,
            "show_ad": default_show_ad,
            "import_onnx_path": default_import_onnx_path,
            "charsets_path": default_charsets_path
        },
        "active_instances": len(ocr_instances),
        "environment": {
            "python_version": sys.version,
            "time": time.strftime("%Y-%m-%d %H:%M:%S")
        }
    }

# 主函数，用于直接运行此文件时启动服务
def main():
    # 获取环境变量或使用默认值
    host = os.environ.get("DDDDOCR_HOST", "127.0.0.1")
    port = int(os.environ.get("DDDDOCR_PORT", "8000"))
    workers = int(os.environ.get("DDDDOCR_WORKERS", "1"))
    
    # 启动服务
    print(f"启动DdddOcr API服务在 {host}:{port}，工作进程数: {workers}")
    uvicorn.run("ddddocr.api:app", host=host, port=port, workers=workers)

if __name__ == "__main__":
    main() 
