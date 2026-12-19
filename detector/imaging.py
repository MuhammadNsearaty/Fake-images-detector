"""Image input helpers: normalise uploads and fetch an image from a URL safely."""

from __future__ import annotations

import io
import ipaddress
import socket
import urllib.request
from urllib.parse import urlparse

from PIL import Image, ImageOps

MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024
USER_AGENT = "fake-image-detector-demo/1.0 (academic thesis demo)"


def prepare_image(image: Image.Image) -> Image.Image:
    """Apply the EXIF orientation (phone photos) and convert to RGB, like the thesis loader."""
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def _assert_public_host(host: str) -> None:
    """Refuse URLs that resolve to private/loopback addresses (basic SSRF guard for a public Space)."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ValueError(f"Cannot resolve host {host!r}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise ValueError("URLs pointing to private or local addresses are not allowed.")


def load_image_from_url(url: str, timeout: float = 15.0) -> Image.Image:
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Please enter a full http(s):// image URL.")
    _assert_public_host(parsed.hostname)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as resp:  # noqa: S310 - scheme checked above
        data = resp.read(MAX_DOWNLOAD_BYTES + 1)
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise ValueError("The image at that URL is larger than 20 MB.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:  # noqa: BLE001
        raise ValueError("The URL did not return a readable image.") from exc
    return image
