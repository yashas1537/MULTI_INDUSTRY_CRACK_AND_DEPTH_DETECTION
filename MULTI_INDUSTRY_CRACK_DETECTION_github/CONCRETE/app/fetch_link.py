"""Download a picture/video from a web link (or decode a 'data:' link) so it can be analysed.

Used when a picture is dragged in from another website, or a link is pasted into the app.
Only the link the user gives is downloaded; nothing about the user is sent.
"""
import base64
import html
import mimetypes
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from analysis import FriendlyError, image_format

# a normal browser name: some websites refuse downloads from unknown programs
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0 Safari/537.36")
UA_PLAIN = "ConcreteCrackAI-local/1.0 (offline crack-inspection app; downloads one picture on user request)"
EXT_FOR_FORMAT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "GIF": ".gif", "BMP": ".bmp", "TIFF": ".tiff",
                  "HEIF": ".heic", "AVIF": ".avif", "JPEG2000": ".jp2", "ICO": ".ico", "PPM": ".ppm", "TGA": ".tga",
                  "PSD": ".psd", "MPO": ".jpg"}
EXT_FOR_TYPE = {"image/jpeg": ".jpg", "image/jpg": ".jpg", "image/pjpeg": ".jpg", "image/png": ".png",
                "image/webp": ".webp", "image/gif": ".gif", "image/bmp": ".bmp", "image/tiff": ".tiff",
                "image/heic": ".heic", "image/heif": ".heif", "image/avif": ".avif", "image/jp2": ".jp2",
                "image/x-icon": ".ico", "image/vnd.microsoft.icon": ".ico", "video/mp4": ".mp4",
                "video/webm": ".webm", "video/quicktime": ".mov", "video/x-msvideo": ".avi",
                "video/x-matroska": ".mkv", "video/mpeg": ".mpg", "video/3gpp": ".3gp"}
PAGE_MSG = ("That link opens a web page, not a picture. In the other website, right-click the picture and choose "
            "'Copy image address' (or 'Copy image link'), then paste that here — or just drag the picture itself "
            "into this page.")


def _ssl_context():
    """Trust the same security certificates as Windows / the web browser (Python's own list misses some)."""
    import ssl
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        try:
            import certifi
            return ssl.create_default_context(cafile=certifi.where())
        except Exception:
            return ssl.create_default_context()


def _unwrap(url):
    """Search-engine result links hide the real picture link inside them (Google 'imgurl', Bing 'mediaurl')."""
    q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    for key in ("imgurl", "mediaurl", "img_url", "image_url"):
        if q.get(key):
            return q[key][0]
    return url


def _safe_name(name, fallback="downloaded"):
    name = urllib.parse.unquote(name or "").split("/")[-1].split("\\")[-1]
    name = re.sub(r"[^\w.\-]+", "_", name).strip("._")[:80]
    return name or fallback


def _ext_ok(ext, cfg):
    return ext.lower() in cfg["image_types"] + cfg["video_types"]


def _finish(tmp, base, ctype, cfg):
    """Give the downloaded file a sensible name + extension, based on its real content."""
    stem, ext = Path(base).stem or "downloaded", Path(base).suffix.lower()
    fmt = image_format(tmp)
    if fmt:
        if not (ext in cfg["image_types"]):
            ext = EXT_FOR_FORMAT.get(fmt, ".png")
    elif not _ext_ok(ext, cfg):
        ext = EXT_FOR_TYPE.get(ctype) or mimetypes.guess_extension(ctype or "") or ""
    final = tmp.with_name(f"{stem}{ext}")
    n = 1
    while final.exists():
        final = tmp.with_name(f"{stem}_{n}{ext}")
        n += 1
    tmp.rename(final)
    return final


def fetch(url, folder, cfg, _depth=0):
    """Download `url` into `folder`. Returns the saved file path. Raises FriendlyError with a simple message."""
    url = (url or "").strip().strip('"').strip("'")
    if not url:
        raise FriendlyError("Please paste a link first.")
    folder = Path(folder) / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    max_bytes = int(cfg.get("max_link_download_mb", 200)) * 2**20
    tmp = folder / "download.part"

    # ---- picture embedded in the link itself (data:image/png;base64,....)
    if url.lower().startswith("data:"):
        m = re.match(r"data:([^;,]*)((?:;[^,]*)*),(.*)", url, re.S)
        if not m:
            raise FriendlyError("This picture data could not be read.")
        ctype, params, data = m.group(1).lower(), m.group(2), m.group(3)
        raw = base64.b64decode(data + "=" * (-len(data) % 4)) if "base64" in params else \
            urllib.parse.unquote_to_bytes(data)
        tmp.write_bytes(raw)
        return _finish(tmp, "pasted_image", ctype, cfg)

    url = _unwrap(url)
    if url.startswith("//"):
        url = "https:" + url
    if not re.match(r"^https?://", url, re.I):
        if re.match(r"^[\w.-]+\.[a-z]{2,}/", url, re.I):
            url = "https://" + url
        else:
            raise FriendlyError("This does not look like a web link. A link starts with http:// or https://")
    host = urllib.parse.urlparse(url).netloc.lower()
    if any(h in host for h in ("youtube.com", "youtu.be", "vimeo.com", "instagram.com", "tiktok.com",
                               "facebook.com")) and not re.search(r"\.(jpe?g|png|webp|gif|mp4)(\?|$)", url, re.I):
        raise FriendlyError("Videos and posts on YouTube / Vimeo / Instagram / Facebook / TikTok cannot be "
                            "downloaded from their page link. Please save the video or picture to this computer "
                            "first and then upload the file.")
    parts = urllib.parse.urlparse(url)
    resp, code = None, None
    # 1st try: browser-like name (many image hosts want this); 2nd try: an honest program name
    # (e.g. Wikipedia/Wikimedia refuse programs that pretend to be a browser).
    for ua in (UA, UA_PLAIN):
        req = urllib.request.Request(url, headers={
            "User-Agent": ua, "Accept": "image/avif,image/webp,image/*,video/*,*/*;q=0.8",
            "Referer": f"{parts.scheme}://{parts.netloc}/"})
        try:
            resp = urllib.request.urlopen(req, timeout=30, context=_ssl_context())
            break
        except urllib.error.HTTPError as e:
            code = e.code
        except Exception:
            raise FriendlyError("The link could not be reached. Check the internet connection and the link, "
                                "or save the picture to this computer and upload the file instead.")
    if resp is None:
        raise FriendlyError(f"The website refused the download (error {code}). Save the picture to this "
                            "computer (right-click → 'Save image as…') and upload the file instead.")
    with resp:
        ctype = (resp.headers.get_content_type() or "").lower()
        length = int(resp.headers.get("Content-Length") or 0)
        if length > max_bytes:
            raise FriendlyError(f"This file is larger than {cfg.get('max_link_download_mb', 200)} MB.")
        if ctype in ("text/html", "application/xhtml+xml"):
            page = resp.read(3 * 2**20).decode("utf-8", "ignore")
            m = re.search(r'<meta[^>]+(?:property|name)=["\'](?:og:image|twitter:image)(?::src)?["\'][^>]*>', page, re.I)
            src = re.search(r'content=["\']([^"\']+)', m.group(0), re.I) if m else None
            if src and _depth == 0:
                img = urllib.parse.urljoin(resp.geturl(), html.unescape(src.group(1)))
                return fetch(img, folder.parent, cfg, _depth=1)
            raise FriendlyError(PAGE_MSG)
        if ctype == "image/svg+xml":
            raise FriendlyError("This is a drawing (SVG), not a photo. Please use a photo of the concrete surface.")
        size = 0
        with open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    f.close()
                    tmp.unlink(missing_ok=True)
                    raise FriendlyError(f"This file is larger than {cfg.get('max_link_download_mb', 200)} MB.")
                f.write(chunk)
        cd = resp.headers.get("Content-Disposition") or ""
        m = re.search(r'filename\*?=(?:UTF-8\'\')?["\']?([^"\';]+)', cd, re.I)
        base = _safe_name(m.group(1) if m else urllib.parse.urlparse(resp.geturl()).path)
    if size == 0:
        tmp.unlink(missing_ok=True)
        raise FriendlyError("The link gave an empty file.")
    return _finish(tmp, base, ctype, cfg)
