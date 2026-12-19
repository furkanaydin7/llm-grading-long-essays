"""Preparation of submission images before they are attached to a call.

D10, decisions of 2026-10-23. The dataset export stored every image that has
transparency in the original PDF as two files: the colour image, whose
transparent area was filled with an arbitrary colour (mostly black), and a
separate black-and-white mask that records the transparency. Sent as they are, the model would see black areas
that hide black lines and borders, and the mask as an additional image of its
own. The expert saw neither. Three steps are applied, in this order, in
memory only; the files in data/ are never changed:

1. Redaction: regions listed in ``docs/image_redactions.yaml`` are blacked
   out, keyed by the SHA-256 of the original file (personal data found in the
   image review, open item 169).
2. Recombination: an image that is directly followed by its mask is placed on
   a white background through that mask, and the mask is not sent.
3. Removal of blank images: an image without visual content (a uniform
   background) is not sent.

Every step is a fixed rule over the image data. No image is selected by hand.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml
from PIL import Image, ImageChops, ImageDraw, ImageStat

from grading_pipeline.adapters.base import ImageInput

REDACTIONS_PATH = Path("docs/image_redactions.yaml")

# A pixel counts as black or as fully transparent at or below this value.
DARK_LEVEL = 8
# Share of the pixels of a mask that are pure black or pure white (at most
# DARK_LEVEL from 0 or 255). Antialiased edges account for the rest.
MASK_BINARY_SHARE = 0.97
# Standard deviation of every colour channel, on an image reduced to at most
# 400 x 400 pixels, below which an image counts as blank. In the 89 images of
# the 16 submissions with images, uniform backgrounds reach at most 7.5 and the
# least varied image with content (a sparse diagram) 17.7. Every value in this
# gap gives the same selection (image review of 2026-10-23, open item 169).
BLANK_STDDEV = 10.0


@dataclass(frozen=True)
class Redaction:
    sha256: str
    box: tuple[int, int, int, int]


def load_redactions(path: Path = REDACTIONS_PATH) -> dict[str, list[Redaction]]:
    """Redaction boxes keyed by the full SHA-256 of the original image file."""
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: dict[str, list[Redaction]] = {}
    for entry in data.get("redactions", []):
        r = Redaction(entry["sha256"], tuple(entry["box"]))
        out.setdefault(r.sha256, []).append(r)
    return out


def _achromatic(im: Image.Image) -> bool:
    if im.mode in ("L", "1"):
        return True
    rgb = im.convert("RGB")
    r, g, b = rgb.split()
    return max(
        ImageChops.difference(r, g).getextrema()[1],
        ImageChops.difference(g, b).getextrema()[1],
    ) <= DARK_LEVEL


def is_mask_of(candidate: Image.Image, image: Image.Image) -> bool:
    """Whether ``candidate`` is the transparency mask of ``image``.

    It must directly follow ``image``, have the same size, contain no colour,
    and either consist almost only of pure black and pure white, or follow
    an image of a single colour. In the second case the colour image is only
    a colour layer and the shape lies in the mask alone, whose antialiased
    edges can lower the share of pure pixels (a logo in the dataset). The fill
    colour of the transparent area in ``image`` is not used, because the
    export filled it with black in some files and with other colours in
    others. Identical files (repeated logos) are excluded by the caller.
    """
    if candidate.size != image.size or not _achromatic(candidate):
        return False
    if is_blank(image):
        return True
    hist = candidate.convert("L").histogram()
    extreme = sum(hist[: DARK_LEVEL + 1]) + sum(hist[255 - DARK_LEVEL :])
    return extreme / sum(hist) >= MASK_BINARY_SHARE


def is_blank(image: Image.Image) -> bool:
    """Whether every colour channel is nearly constant (a uniform area).

    The channels are tested separately, so that two colours of equal
    brightness still count as content.
    """
    small = image.convert("RGB")
    small.thumbnail((400, 400))
    return max(ImageStat.Stat(small).stddev) < BLANK_STDDEV


def _png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


@dataclass(frozen=True)
class PreparedImages:
    images: list[ImageInput]
    n_linked: int
    n_masks: int
    n_blank: int
    n_redacted: int


def prepare_images(
    paths: list[str],
    redactions: Optional[dict[str, list[Redaction]]] = None,
) -> PreparedImages:
    """Apply redaction, recombination and removal of blank images, in order."""
    redactions = redactions or {}
    raw = [Path(p).read_bytes() for p in paths]
    opened = [Image.open(io.BytesIO(b)) for b in raw]
    out: list[ImageInput] = []
    n_masks = n_blank = n_redacted = 0
    i = 0
    while i < len(paths):
        source, data, image = paths[i], raw[i], opened[i]
        changed = False
        full_hash = hashlib.sha256(data).hexdigest()
        if full_hash in redactions:
            image = image.convert("RGB")
            draw = ImageDraw.Draw(image)
            for r in redactions[full_hash]:
                draw.rectangle(r.box, fill=(0, 0, 0))
            changed = True
            n_redacted += 1
        nxt = i + 1
        has_mask = (
            nxt < len(paths)
            and raw[nxt] != data
            and is_mask_of(opened[nxt], opened[i])
        )
        if has_mask:
            alpha = opened[nxt].convert("L")
            if alpha.getextrema()[0] < 255:  # not fully opaque
                white = Image.new("RGB", image.size, "white")
                image = Image.composite(image.convert("RGB"), white, alpha)
                changed = True
            n_masks += 1
        i = nxt + 1 if has_mask else nxt  # a mask is consumed, never sent
        if is_blank(image):
            n_blank += 1
            continue
        payload = _png(image) if changed else data
        out.append(ImageInput.from_bytes(source, payload))
    return PreparedImages(out, len(paths), n_masks, n_blank, n_redacted)
