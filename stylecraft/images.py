from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MAX_INPUT_BYTES = 80 * 1024 * 1024
MAX_INPUT_PIXELS = 16_000_000
MAX_RESIZED_PIXELS = 1_048_576
NORMALIZE = transforms.Normalize(MEAN, STD)
INPUT_FORMATS = ("PNG", "JPEG", "WEBP", "BMP", "GIF", "TIFF")
OUTPUT_FORMATS = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".webp": "WEBP",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}


def load_image(image_path, size=512, *, min_side=1):
    with Path(image_path).open("rb") as handle:
        handle.seek(0, 2)
        if handle.tell() > MAX_INPUT_BYTES:
            raise ValueError(
                f"{image_path}: input exceeds {MAX_INPUT_BYTES:,} encoded bytes"
            )
        handle.seek(0)
        return _decode_image(handle, image_path, size, min_side)


def _webp_canvas(header):
    # libwebp can allocate the canvas during Image.open, before size is available.
    if header[:4] != b"RIFF" or header[8:12] != b"WEBP":
        return None
    chunk = header[12:16]
    if chunk == b"VP8X" and len(header) >= 30:
        return int.from_bytes(header[24:27], "little") + 1, int.from_bytes(
            header[27:30], "little"
        ) + 1
    if chunk == b"VP8L" and len(header) >= 25 and header[20] == 0x2F:
        bits = int.from_bytes(header[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if chunk == b"VP8 " and len(header) >= 30 and header[23:26] == b"\x9d\x01\x2a":
        return (
            int.from_bytes(header[26:28], "little") & 0x3FFF,
            int.from_bytes(header[28:30], "little") & 0x3FFF,
        )
    raise ValueError("invalid WebP canvas header")


def _validate_input_pixels(dimensions, image_path):
    width, height = dimensions
    if width * height > MAX_INPUT_PIXELS:
        raise ValueError(f"{image_path}: input exceeds {MAX_INPUT_PIXELS:,} pixels")


def _decode_image(handle, image_path, size, min_side):
    canvas = _webp_canvas(handle.read(30))
    handle.seek(0)
    if canvas is not None:
        _validate_input_pixels(canvas, image_path)
    with Image.open(handle, formats=INPUT_FORMATS) as image:
        # Check the pixel count before EXIF transposition decodes the image.
        _validate_input_pixels(image.size, image_path)
        image = ImageOps.exif_transpose(image)
        short, long = sorted(image.size)
        if short < min_side:
            raise ValueError(f"{image_path}: each side must be at least {min_side} px")
        if size * (size * long // short) > MAX_RESIZED_PIXELS:
            raise ValueError(
                f"{image_path}: resized image exceeds {MAX_RESIZED_PIXELS:,} pixels; reduce the size"
            )
        if image.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
            pixels = np.asarray(image, dtype=np.float64)
            if not np.isfinite(pixels).all():
                raise ValueError(f"{image_path}: grayscale intensities must be finite")
            if image.mode.startswith("I;16"):
                white = 65535
            else:
                white = max(1 if image.mode == "F" else 255, pixels.max())
            gray = (np.clip(pixels / white, 0, 1) * 255).round().astype(np.uint8)
            if "transparency" in image.info:
                rgba = Image.fromarray(gray).convert("RGBA")
                rgba.putalpha(
                    Image.fromarray(
                        (pixels != image.info["transparency"]).astype(np.uint8) * 255
                    )
                )
                image = rgba
            else:
                image = Image.fromarray(gray)
        if (
            any(band.lower() == "a" for band in image.getbands())
            or "transparency" in image.info
        ):
            rgba = image.convert("RGBA")
            image = Image.new("RGB", rgba.size, "white")
            image.paste(rgba, mask=rgba.getchannel("A"))
        image = transforms.Resize(size)(image.convert("RGB"))
    return NORMALIZE(transforms.ToTensor()(image)).unsqueeze(0)


def normalization_stats(tensor):
    return tensor.new_tensor(MEAN).view(3, 1, 1), tensor.new_tensor(STD).view(3, 1, 1)


def tensor_to_image(tensor):
    image = tensor.detach().cpu().squeeze(0)
    mean, std = normalization_stats(image)
    return transforms.ToPILImage()((image * std + mean).clamp_(0, 1))


def save_image(image_tensor, output_path):
    output_path = Path(output_path)
    image_format = OUTPUT_FORMATS.get(output_path.suffix.lower())
    if image_format is None:
        raise ValueError(f"unsupported output extension: {output_path.suffix}")
    validate_output_size(image_tensor.shape[-2:], image_format)
    atomic_save(tensor_to_image(image_tensor), output_path, format=image_format)


def luminance(rgb):
    coefficients = rgb.new_tensor((0.299, 0.587, 0.114)).view(3, 1, 1)
    return (rgb * coefficients).sum(dim=-3, keepdim=True)


def validate_output_size(dimensions, image_format):
    limit = {"JPEG": 65_500, "WEBP": 16_383}.get(image_format)
    if limit is not None and max(dimensions) > limit:
        raise ValueError(
            f"{image_format} output sides must be at most {limit:,} px. Reduce --size or use PNG."
        )


def atomic_save(image, output_path, **options):
    with TemporaryDirectory(dir=output_path.parent) as directory:
        temporary = Path(directory) / "image"
        with temporary.open("xb") as handle:
            image.save(handle, **options)
        try:
            mode = S_IMODE(output_path.stat().st_mode)
        except FileNotFoundError:
            pass
        else:
            temporary.chmod(mode)
        temporary.replace(output_path)
