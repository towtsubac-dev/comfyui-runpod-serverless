"""Load frame inputs from the Studio's signed R2 object URLs."""
import re
from urllib.parse import parse_qs, urlsplit

import requests

MAX_FRAME_BYTES = 3 * 1024 * 1024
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
                    raise ValueError("R2 frame exceeds 3 MiB.")
                data.extend(chunk)
    except requests.RequestException:
        raise ValueError("R2 frame download failed.") from None
    if not data:
        raise ValueError("R2 frame is empty.")
    return bytes(data)
