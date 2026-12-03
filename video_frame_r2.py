"""Load frame inputs from the Studio's signed R2 object URLs."""
from io import BytesIO
import re
from urllib.parse import parse_qs, urlsplit

import requests
from PIL import Image, ImageOps

MAX_FRAME_PIXELS = 40_000_000
MAX_FRAME_BYTES = 20 * 1024 * 1024
R2_HOST = re.compile(r"[a-f0-9]{32}\.r2\.cloudflarestorage\.com")
FRAME_PATH = re.compile(r"/[^/]+/uploads/video-frame-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.(png|jpg|webp)")


def download_frame(url):
    parsed = urlsplit(url if isinstance(url, str) else "")
    query = parse_qs(parsed.query)
    if (parsed.scheme != "https" or not R2_HOST.fullmatch(parsed.netloc)
            or not FRAME_PATH.fullmatch(parsed.path) or parsed.fragment
            or query.get("X-Amz-Algorithm") != ["AWS4-HMAC-SHA256"]
            or not query.get("X-Amz-Signature")):
        raise ValueError("Frame URL must be a signed Studio R2 image URL.")

    data = bytearray()
    try:
        with requests.get(url, timeout=(10, 30), stream=True, allow_redirects=False) as response:
            if response.status_code != 200:
                raise ValueError(f"R2 frame download failed (HTTP {response.status_code}).")
            for chunk in response.iter_content(chunk_size=65536):
                if len(data) + len(chunk) > MAX_FRAME_BYTES:
                    raise ValueError("R2 frame exceeds 20 MiB.")
                data.extend(chunk)
    except requests.RequestException:
        raise ValueError("R2 frame download failed.") from None
    if not data:
        raise ValueError("R2 frame is empty.")
    return bytes(data)


def fit_frame(data, width, height, method):
    """Build a lossless, target-sized input without stretching the source."""
    if method not in (None, "contain", "cover"):
        raise ValueError("Frame fit must be contain or cover.")

    size = (width, height)
    with Image.open(BytesIO(data)) as source:
        if source.format not in ("PNG", "JPEG", "WEBP"):
            raise ValueError("Frame must be PNG, JPEG, or WebP.")
        if source.width * source.height > MAX_FRAME_PIXELS:
            raise ValueError("Frame exceeds 40 million pixels.")
        if method is None:
            return data

        orientation = source.getexif().get(274, 1)
        oriented = ImageOps.exif_transpose(source) if orientation != 1 else source
        if "A" in oriented.getbands() or "transparency" in oriented.info:
            rgba = oriented.convert("RGBA")
            opaque = Image.new("RGB", oriented.size, "black")
            opaque.paste(rgba, mask=rgba.getchannel("A"))
        elif oriented.mode == "RGB":
            if oriented is source and oriented.size == size:
                return data
            opaque = oriented
        else:
            opaque = oriented.convert("RGB")
        if method == "cover":
            fitted = ImageOps.fit(opaque, size, Image.Resampling.LANCZOS)
        else:
            scale = min(width / opaque.width, height / opaque.height)
            scaled_size = (max(1, round(opaque.width * scale)), max(1, round(opaque.height * scale)))
            scaled = opaque.resize(scaled_size, Image.Resampling.LANCZOS)
            fitted = Image.new("RGB", size, "black")
            fitted.paste(scaled, ((width - scaled.width) // 2, (height - scaled.height) // 2))

    output = BytesIO()
    fitted.save(output, format="PNG")
    return output.getvalue()
