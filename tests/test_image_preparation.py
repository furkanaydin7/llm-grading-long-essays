"""Unit tests for the preparation of submission images (D10, 2026-10-23).

Synthetic images only: a colour image whose transparent area the export
filled with black, followed by its greyscale mask, as in the dataset.
"""
import hashlib
import io

from PIL import Image, ImageDraw

from grading_pipeline.corpus.images import (
    Redaction,
    is_blank,
    is_mask_of,
    load_redactions,
    prepare_images,
)


def _save(tmp_path, name, image):
    p = tmp_path / name
    image.save(p, format="PNG")
    return str(p)


def _diagram():
    """Yellow box with a black line; the area outside the box is transparent
    in the original and was filled with black by the export."""
    im = Image.new("RGB", (60, 40), (0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rectangle([10, 10, 50, 30], fill=(230, 200, 0))
    d.line([0, 5, 59, 5], fill=(0, 0, 0))  # black line in the transparent area
    mask = Image.new("L", (60, 40), 0)
    md = ImageDraw.Draw(mask)
    md.rectangle([10, 10, 50, 30], fill=255)
    md.line([0, 5, 59, 5], fill=255)
    return im, mask


def _open(img):
    return Image.open(io.BytesIO(img.read_bytes())).convert("RGB")


def test_image_and_mask_are_recombined_on_white(tmp_path):
    im, mask = _diagram()
    paths = [_save(tmp_path, "a.png", im), _save(tmp_path, "b.png", mask)]
    prepared = prepare_images(paths)
    assert prepared.n_linked == 2 and prepared.n_masks == 1
    [img] = prepared.images
    out = _open(img)
    assert out.getpixel((2, 20)) == (255, 255, 255)  # transparent -> white
    assert out.getpixel((30, 20)) == (230, 200, 0)   # box unchanged
    assert out.getpixel((30, 5)) == (0, 0, 0)        # black line now visible
    assert img.sha256 == hashlib.sha256(img.read_bytes()).hexdigest()[:16]


def test_fully_opaque_mask_is_dropped_and_image_sent_unchanged(tmp_path):
    im, _ = _diagram()
    paths = [_save(tmp_path, "a.png", im),
             _save(tmp_path, "b.png", Image.new("L", (60, 40), 255))]
    prepared = prepare_images(paths)
    [img] = prepared.images
    assert img.read_bytes() == open(paths[0], "rb").read()
    assert prepared.n_masks == 1


def test_identical_consecutive_images_are_not_a_mask(tmp_path):
    logo = Image.new("L", (30, 10), 255)
    ImageDraw.Draw(logo).rectangle([2, 2, 12, 8], fill=0)
    a = _save(tmp_path, "a.png", logo)
    b = _save(tmp_path, "b.png", logo)
    prepared = prepare_images([a, b])
    assert len(prepared.images) == 2 and prepared.n_masks == 0


def test_greyscale_photo_or_other_size_is_not_a_mask():
    content = Image.new("RGB", (20, 20), (200, 60, 60))
    ImageDraw.Draw(content).rectangle([0, 0, 9, 19], fill=(20, 120, 220))
    gradient = Image.linear_gradient("L").resize((20, 20))  # grey levels
    assert not is_mask_of(gradient, content)
    binary = Image.new("L", (21, 20), 255)
    assert not is_mask_of(binary, content)  # different size


def test_mask_is_recognised_whatever_the_fill_colour(tmp_path):
    im = Image.new("RGB", (40, 40), (250, 250, 250))  # transparent area light
    ImageDraw.Draw(im).ellipse([5, 5, 35, 35], fill=(20, 20, 20))
    mask = Image.new("L", (40, 40), 0)
    ImageDraw.Draw(mask).ellipse([5, 5, 35, 35], fill=255)
    assert is_mask_of(mask, im)


def test_blank_images_are_not_sent(tmp_path):
    im, mask = _diagram()
    blue = Image.new("RGB", (80, 20), (40, 80, 150))
    paths = [_save(tmp_path, "blue.png", blue), _save(tmp_path, "a.png", im),
             _save(tmp_path, "m.png", mask)]
    prepared = prepare_images(paths)
    assert prepared.n_blank == 1 and len(prepared.images) == 1
    assert is_blank(blue)


def test_redaction_blacks_out_the_listed_box(tmp_path):
    im = Image.new("RGB", (40, 20), (255, 255, 255))
    ImageDraw.Draw(im).rectangle([20, 0, 39, 19], fill=(0, 120, 0))
    path = _save(tmp_path, "t.png", im)
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    prepared = prepare_images([path], {h: [Redaction(h, (0, 0, 9, 9))]})
    out = _open(prepared.images[0])
    assert out.getpixel((5, 5)) == (0, 0, 0)
    assert out.getpixel((15, 15)) == (255, 255, 255)
    assert prepared.n_redacted == 1


def test_redaction_file_of_the_repository_loads():
    r = load_redactions()
    assert all(len(k) == 64 for k in r)
    assert all(len(x.box) == 4 for v in r.values() for x in v)


def test_colour_layer_with_shape_mask_gives_the_shape_in_that_colour(tmp_path):
    layer = Image.new("RGB", (50, 20), (0, 0, 0))  # logo colour only
    mask = Image.new("L", (50, 20), 0)
    ImageDraw.Draw(mask).text((2, 4), "nw", fill=255)  # soft edges
    paths = [_save(tmp_path, "c.png", layer), _save(tmp_path, "m.png", mask)]
    prepared = prepare_images(paths)
    assert prepared.n_masks == 1 and prepared.n_blank == 0
    out = _open(prepared.images[0])
    assert out.getpixel((49, 19)) == (255, 255, 255)  # background white
